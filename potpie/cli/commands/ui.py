"""``potpie ui`` → open the graph explorer served by the local daemon.

A read-only browser surface to select the active pot and explore the
project-memory graph interactively. The page + its JSON API are served by the
daemon at ``/ui`` (loopback only); this command makes sure the daemon is up,
then points you (and your browser) at the right URL.

The *serving* host is always the local daemon, even when the pot you open
lives on a managed host: the daemon holds that host's key and makes the reads,
so the key never reaches the browser and the browser never leaves loopback.
Which graph you are looking at travels in ``?host=``, exactly as ``--host``
carries it on the command line.

The UI API needs a credential -- it is on loopback, which every other process
on this machine is also on. This command is the one that can read the daemon
token from the owner-only credential file, so it spends the token on a
single-use handoff code and puts that code in the URL it opens. The daemon
swaps the code for an HttpOnly cookie and redirects, leaving no credential in
the browser's address bar, and the token itself never reaches the browser.
"""

from __future__ import annotations

import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import typer

from potpie.cli.commands._common import (
    contract,
    current_origin,
    emit,
    fail,
    get_daemon_service,
    get_root_runtime,
    resolve_pot_id,
)

#: Query parameter the daemon's shell handler redeems (``daemon/http/ui``).
_HANDOFF_PARAM = "k"


def ui_command(
    open_browser: bool = typer.Option(
        True, "--open/--no-open", help="Open the explorer in your browser."
    ),
    pot: str = typer.Option(
        None,
        "--pot",
        help=(
            "Open the explorer against a specific pot ref, e.g. 'api' or 'managed:api'."
        ),
    ),
) -> None:
    """Launch the graph-explorer UI (served by the local daemon)."""
    with contract():
        from potpie.config import host_registry
        from potpie.daemon.http import UI_INSTALL_HINT, ui_installed

        host = get_root_runtime()
        daemon = get_daemon_service(host)
        can_serve_ui = ui_installed()
        if not can_serve_ui and pot:
            # Another installation may already be serving the explorer. Check
            # without starting a daemon that has no UI packages.
            daemon_status = daemon.status()
            if not daemon_status.get("url") or daemon_status["url"] == "none":
                fail(
                    code="ui_not_installed",
                    message="The graph explorer is not installed.",
                    next_action=UI_INSTALL_HINT,
                )
                return

        # A qualified ref like 'managed:api' moves the target origin. The URL
        # must name the host where the pot was looked up.
        pot_id = resolve_pot_id(host, pot) if pot else None
        target = current_origin()
        if can_serve_ui:
            try:
                daemon.ensure()
            except Exception:  # noqa: BLE001 — fall through to the discovery check
                pass
        # Pot lookup can outlast a daemon restart. Discover the URL now and use
        # only the credential that was present throughout authenticated status.
        headers = _auth_headers(daemon)
        daemon_status = daemon.status()
        if headers != _auth_headers(daemon):
            fail(
                code="daemon_changed",
                message="The daemon credential changed while opening the graph explorer.",
                next_action="run 'potpie ui' again",
            )
            return
        if not can_serve_ui and daemon_status.get("url") in (None, "", "none"):
            fail(
                code="ui_not_installed",
                message="The graph explorer is not installed.",
                next_action=UI_INSTALL_HINT,
            )
            return
        if not daemon_status.get("ready") or not daemon_status.get("url"):
            fail(
                code="daemon_unavailable",
                message="Potpie daemon is not running, so the UI can't be served.",
                next_action="run 'potpie setup' (or 'potpie daemon restart'), then 'potpie ui'",
            )
            return
        if daemon_status["url"] == "none":
            fail(
                code="ui_not_served",
                message="The running daemon started without the graph explorer.",
                next_action="run 'potpie daemon restart', then 'potpie ui'",
            )
            return
        base = str(daemon_status["url"]).rstrip("/")
        params: dict[str, str] = {"host": target}
        if pot_id:
            params["pot"] = pot_id
        warning = _probe_ui(base, headers)
        if warning is None:
            code, warning = _handoff_code(base, headers)
            if code:
                # Single-use and short-lived: whoever opens this URL first gets
                # the session, and the code is dead by the time it lands in
                # history. Callers that open the URL themselves (``--no-open``)
                # need it too, or their page would load onto a wall of 401s.
                params[_HANDOFF_PARAM] = code
        url = f"{base}/ui?{urlencode(params)}"
        if open_browser and warning is None:
            try:
                webbrowser.open(url)
            except Exception:  # noqa: BLE001
                pass
        lines = [
            f"Potpie Graph Explorer → {url}",
            f"  host: {host_registry.origin_label(target)}",
        ]
        if warning:
            lines.append(f"  ! {warning}")
        elif open_browser:
            lines.append("  (opening in your browser…)")
        emit(
            {"url": url, "pot_id": pot_id, "origin": target, "warning": warning},
            human="\n".join(lines),
        )


def _auth_headers(daemon: Any) -> dict[str, str]:
    """The bearer header for the daemon this command just checked on.

    Read from the owner-only credential file the daemon writes at boot -- the
    same secret the typed endpoint takes. No credential (an unreadable file)
    means no header: the daemon's 401 is then reported by ``_probe_ui``.
    """
    from potpie.config.local_paths import default_home
    from potpie.daemon.discovery import DaemonDiscoveryError, read_daemon_credential

    home = getattr(daemon, "home", None)
    try:
        token = read_daemon_credential(Path(home) if home else default_home())
    except (DaemonDiscoveryError, OSError):
        return {}
    return {"Authorization": f"Bearer {token}"}


def _probe_ui(base: str, headers: dict[str, str]) -> str | None:
    """Return a warning if the running daemon can't serve the explorer.

    The daemon is long-lived: after an upgrade the process still running may
    be the one from before it. An older daemon answers ``/ui/api/pots`` with
    its own pots only, so a managed graph would silently be missing rather
    than reported; ``active_origin`` in the answer is how host routing shows.
    """
    import httpx

    try:
        resp = httpx.get(f"{base}/ui/api/pots", headers=headers, timeout=3.0)
    except Exception:  # noqa: BLE001 — daemon may still be booting
        return None
    if resp.status_code == 404:
        return "this daemon predates the UI — run 'potpie daemon restart' to enable it."
    if resp.status_code == 401:
        # The credential file and the daemon disagree (or the file could not be
        # read), so nothing this command hands the browser would work either.
        return (
            "the daemon rejected this machine's daemon credential — run "
            "'potpie daemon restart'."
        )
    try:
        knows_hosts = "active_origin" in resp.json()
    except Exception:  # noqa: BLE001 - an unreadable body is not this probe's to judge
        return None
    if not knows_hosts:
        return (
            "this daemon predates host routing, so the explorer will only show "
            "local pots — run 'potpie daemon restart'."
        )
    return None


def _handoff_code(base: str, headers: dict[str, str]) -> tuple[str | None, str | None]:
    """``(code, warning)`` for the browser session this URL should carry.

    The code is what lets the browser authenticate without ever holding the
    daemon token, so *no code* means the explorer opens onto 401s. Exactly one
    silence is honest: a daemon that has never heard of the route predates the
    gate and still serves its API open, so the page works. Every other way of
    coming back empty-handed -- refused, unreachable, or a 200 carrying nothing
    usable -- is reported, rather than announcing a handoff that did not happen.
    """
    import httpx

    try:
        resp = httpx.post(f"{base}/ui/api/handoff", headers=headers, timeout=3.0)
    except Exception as exc:  # noqa: BLE001 — every transport failure is "no session"
        return None, (
            "could not reach the daemon to start a browser session "
            f"({str(exc) or exc.__class__.__name__}) — it may still be starting; "
            "re-run 'potpie ui', or 'potpie daemon restart' if it persists."
        )
    if resp.status_code == 404:
        return None, None
    if resp.status_code != 200:
        return None, (
            "the daemon would not issue a browser session "
            f"(HTTP {resp.status_code}) — run 'potpie daemon restart'."
        )
    try:
        code = str(resp.json().get("code") or "")
    except Exception:  # noqa: BLE001 — an unreadable body is no code either
        code = ""
    if not code:
        return None, (
            "the daemon accepted the handoff but returned no session code — "
            "run 'potpie daemon restart'."
        )
    return code, None


def register(app: typer.Typer) -> None:
    app.command("ui")(ui_command)


__all__ = ["register", "ui_command"]
