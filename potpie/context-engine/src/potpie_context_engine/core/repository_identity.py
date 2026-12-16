"""Canonical repository identity shared by graph write and read surfaces.

Only supported spellings are normalized: local paths remain path identities and
git remote spellings collapse to ``host/owner/repo``.  This module does not
look up aliases or inspect stored graph data, so adopting it cannot guess at or
silently migrate an existing repository entity.
"""

from __future__ import annotations

from pathlib import Path
import re
from urllib.parse import urlparse


def github_repository_entity(full_name: str) -> str:
    """Repository key used by the GitHub source-history backfill."""
    return "repo:" + re.sub(r"[^a-z0-9]+", "-", full_name.lower()).strip("-")


def github_scope_name(scope: str) -> str | None:
    match = re.fullmatch(r"(?:repo:)?github\.com/([a-z0-9_.-]+/[a-z0-9_.-]+)", scope)
    return match[1] if match else None


# Each scheme's own default port: ``https://host:443/o/r`` is ``host/o/r``,
# while ``https://host:22/o/r`` is another endpoint and keeps its port.
_DEFAULT_PORTS = {"http": 80, "https": 443, "ssh": 22, "git+ssh": 22, "git": 9418}
# scp-like ``user@host:path`` (``git@``, ``org-123@`` and so on).
_SCP_REMOTE = re.compile(r"[^@/:\s]+@(?P<host>[^@/:\s]+):(?P<path>.+)")


def normalize_repo_ref(value: str) -> str | None:
    """Collapse a git remote to a comparable ``host/owner/repo`` spelling.

    Userinfo never reaches the result: a URL drops it, and any other spelling
    that carries it before the path is not a repository identity (``None``),
    because the key is persisted and sent to hosts. A spelling without a
    scheme keeps any port it has, since which default it meant is unknown.
    """
    return _normalize(value, keep_default_port=False)


def repo_ref_spellings(value: str) -> tuple[str, ...]:
    """The identity of ``value`` and the spelling older versions stored for it.

    Older versions kept a URL's explicit port even when it was the scheme's
    default, so ``https://host:443/o/r`` was stored as ``host:443/o/r``. Only
    a URL that spells its scheme's default port out has that second spelling;
    any other value has one.
    """
    return tuple(
        dict.fromkeys(
            name
            for name in (
                _normalize(value, keep_default_port=False),
                _normalize(value, keep_default_port=True),
            )
            if name
        )
    )


def repo_ref_matches(ref: str, spellings: tuple[str, ...]) -> bool:
    """Whether a stored repo ``ref`` names the repo with these ``spellings``.

    ``spellings`` comes from :func:`repo_ref_spellings`, current key first. A
    URL ref states its scheme, so only its current key counts: the older
    spelling of ``https://host:443/o/r`` is the current key of
    ``ssh://host:443/o/r``. A bare ref may be that older spelling, so it
    matches any of them.
    """
    key = normalize_repo_ref(ref)
    if not key or not spellings:
        return False
    return key == spellings[0] if "://" in ref else key in spellings


def repo_url_locator(value: str | None) -> str | None:
    """``scheme://host:port/path`` without credentials, for a URL with a port.

    A port makes the bare key ambiguous (``host:443/o/r`` is both the current
    key of ``ssh://host:443/o/r`` and the older spelling of
    ``https://host:443/o/r``), so such a remote is stored with its scheme.
    """
    raw = (value or "").strip()
    if "://" not in raw or not normalize_repo_ref(raw):
        return None
    parsed = urlparse(raw)
    try:
        port = parsed.port
    except ValueError:
        return None
    if not port:
        return None
    path = parsed.path.strip("/").removesuffix(".git")
    host = parsed.hostname or ""
    if ":" in host:
        host = f"[{host}]"  # IPv6: unbracketed, the port would read as part of it
    return f"{parsed.scheme.lower()}://{host}:{port}/{path}"


def repo_ref_is_ambiguous(ref: str) -> bool:
    """Whether a stored bare ref cannot say which scheme it belonged to.

    Older versions stored ``https://host:443/o/r`` as ``host:443/o/r``, which
    is also the current key of ``ssh://host:443/o/r``; any bare ref carrying a
    scheme's default port has that problem.
    """
    if "://" in (ref or ""):
        return False
    key = normalize_repo_ref(ref)
    host = key.split("/", 1)[0] if key else ""
    _, sep, port = host.rpartition(":")
    return bool(sep) and port.isdigit() and int(port) in _DEFAULT_PORTS.values()


def _normalize(value: str, *, keep_default_port: bool) -> str | None:
    raw = (value or "").strip()
    if not raw:
        return None
    if raw.startswith("repo:"):
        raw = raw[len("repo:") :]
    raw = raw.rstrip("/")
    if raw.endswith(".git"):
        raw = raw[:-4]
    if "://" in raw:
        parsed = urlparse(raw)
        host = parsed.hostname or ""
        try:
            port = parsed.port
        except ValueError:
            port = None
        default = _DEFAULT_PORTS.get(parsed.scheme.lower())
        if port and (keep_default_port or port != default):
            host = f"{host}:{port}"
        path = parsed.path.strip("/")
        return f"{host}/{path}".lower() if host and path else None
    if scp := _SCP_REMOTE.fullmatch(raw):
        return f"{scp['host']}/{scp['path'].strip('/')}".lower()
    if "@" in raw.split("/", 1)[0]:
        return None
    return raw.strip("/").lower()


def repo_identity_key(value: str) -> str | None:
    """Return a stable comparison key for a local path or remote reference."""
    raw = (value or "").strip()
    if not raw:
        return None
    if raw.startswith((".", "~")) or Path(raw).is_absolute():
        return str(Path(raw).expanduser().resolve(strict=False))
    return normalize_repo_ref(raw)


__all__ = [
    "normalize_repo_ref",
    "repo_identity_key",
    "repo_ref_is_ambiguous",
    "repo_ref_matches",
    "repo_ref_spellings",
    "repo_url_locator",
]
