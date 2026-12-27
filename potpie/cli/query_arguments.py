"""Pure argument rules shared by the query commands and their fast path.

Nothing here imports the command framework or the engine: both the Typer
commands and the process that answers without them read ``--scope``,
``--detail`` and ``--include`` and choose a context selector through these
functions, so the two cannot disagree about what a caller asked for.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from pathlib import Path


def parse_scope_pairs(scope: str | None) -> dict[str, str]:
    """``key:value[,key:value]`` → dict, refusing anything that is not that.

    One parser for every ``--scope`` flag. A lenient copy on the write path
    dropped a malformed pair and wrote an unscoped claim at exit 0, so the
    caller's narrowing silently became no narrowing at all. A scope the CLI
    cannot read is a refusal, never a smaller filter.

    Raised as ``ValueError`` so the shared ``contract()`` renders it as
    ``validation_error`` in whichever output mode the caller asked for.
    """
    if not scope:
        return {}
    out: dict[str, str] = {}
    for pair in scope.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if ":" not in pair:
            raise ValueError(
                f"invalid --scope entry {pair!r}; expected key:value pairs"
            )
        key, value = pair.split(":", 1)
        key = key.strip()
        if not key:
            raise ValueError(
                f"invalid --scope entry {pair!r}; scope keys must not be empty"
            )
        value = value.strip()
        if not value:
            raise ValueError(
                f"invalid --scope entry {pair!r}; scope values must not be empty"
            )
        out[key] = value
    return out


def parse_detail_pairs(pairs: list[str] | None) -> dict[str, object]:
    """``--detail key=value`` entries → the ``details`` payload of a record.

    Repeating a key builds a list, which is how the list-shaped fields
    (``alternatives_rejected``, ``affects_refs``, ``fix_steps``) are reachable
    from a shell. Split on the *first* ``=`` only: a rationale or a prescription
    routinely contains one, and so does every URL.

    Raised as ``ValueError`` so the shared ``contract()`` renders it as
    ``validation_error``, the same way ``--scope`` does.
    """
    out: dict[str, object] = {}
    for raw in pairs or ():
        entry = raw.strip()
        if not entry:
            continue
        key, sep, value = entry.partition("=")
        if not sep:
            raise ValueError(
                f"invalid --detail entry {entry!r}; expected key=value pairs"
            )
        key = key.strip()
        if not key:
            raise ValueError(
                f"invalid --detail entry {entry!r}; detail keys must not be empty"
            )
        value = value.strip()
        if not value:
            raise ValueError(
                f"invalid --detail entry {entry!r}; detail values must not be empty"
            )
        existing = out.get(key)
        if existing is None:
            out[key] = value
        elif isinstance(existing, list):
            existing.append(value)
        else:
            out[key] = [existing, value]
    return out


def split_includes(value: str | None) -> tuple[str, ...]:
    """Comma-separated ``--include`` families, blanks dropped, order kept."""
    if not value:
        return ()
    return tuple(v.strip() for v in value.split(",") if v.strip())


def canonical_choice(value: str, allowed: Collection[str]) -> str | None:
    """``value`` trimmed and lower-cased when it is in ``allowed``, else ``None``."""
    cleaned = (value or "").strip().lower()
    return cleaned if cleaned in allowed else None


def code_root_candidates() -> tuple[str, ...]:
    """The checkout the caller is in; the host keeps it only if the pot owns it."""
    from potpie_context_engine.domain.git_probe import run_git_probe

    top = run_git_probe(["rev-parse", "--show-toplevel"], cwd=Path.cwd())
    return (top,) if top else ()


def current_repo_identity() -> str | None:
    """The working directory's normalized ``origin`` remote, or its path."""
    from potpie.cli.repo_location import current_git_remote

    try:
        cwd = Path.cwd().resolve()
    except OSError:
        return None
    return current_git_remote(cwd) or str(cwd)


def current_repo_locator() -> str | None:
    """The ``origin`` URL without credentials when it spells out a port."""
    from potpie.cli.repo_location import current_git_remote_locator

    try:
        cwd = Path.cwd().resolve()
    except OSError:
        return None
    return current_git_remote_locator(cwd)


def context_selector_parts(
    explicit_pot: str | None,
    *,
    repo_identity: Callable[[], str | None] = current_repo_identity,
    locator: Callable[[], str | None] = current_repo_locator,
) -> tuple[str, str | None]:
    """``(kind, value)`` of the context selector one invocation sends.

    An explicit pot wins. Otherwise the working directory's repository names
    the pot, and only a process with no working directory asks for the active
    one. The repository is asked for only when no pot was named.
    """
    if explicit_pot:
        return "explicit", explicit_pot
    repo = repo_identity()
    if repo:
        from potpie_context_engine.core.repository_identity import repo_identity_key

        # An origin that spells out its default port goes as a credential-free
        # URL, so the daemon also matches sources stored under the older
        # ``host:443/o/r`` key; the bare key cannot say which default it dropped.
        return "repository", locator() or repo_identity_key(repo)
    return "active", None


__all__ = [
    "canonical_choice",
    "code_root_candidates",
    "context_selector_parts",
    "current_repo_identity",
    "current_repo_locator",
    "parse_detail_pairs",
    "parse_scope_pairs",
    "split_includes",
]
