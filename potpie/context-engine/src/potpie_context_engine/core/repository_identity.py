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


# The ports git's transports imply (ssh, http, https, git). They are dropped
# from every spelling, stored ones included, so ``https://host:443/o/r``,
# ``ssh://git@host:22/o/r`` and an older ``host:443/o/r`` are one ``host/o/r``.
_DEFAULT_PORTS = frozenset({22, 80, 443, 9418})
_HOST_PORT = re.compile(r"(?P<host>[^:/]+):(?P<port>\d+)")
# scp-like ``user@host:path`` (``git@``, ``org-123@`` and so on).
_SCP_REMOTE = re.compile(r"[^@/:\s]+@(?P<host>[^@/:\s]+):(?P<path>.+)")


def normalize_repo_ref(value: str) -> str | None:
    """Collapse a git remote to a comparable ``host/owner/repo`` spelling.

    Userinfo never reaches the result: a URL drops it, and any other spelling
    that carries it before the path is not a repository identity (``None``),
    because the key is persisted and sent to hosts.
    """
    return _normalize(value, keep_default_port=False)


def repo_ref_spellings(value: str) -> tuple[str, ...]:
    """The identity of ``value`` and the spellings older writes stored for it.

    Earlier versions kept a URL's explicit default port (``host:443/o/r``),
    and graph provenance stores that spelling as written. A filter built from
    one name must match each of them, or a repository hidden by name stays
    visible through rows written from a URL that spelled the port out.
    """
    name = normalize_repo_ref(value)
    if not name:
        return ()
    host, sep, path = name.partition("/")
    if not sep or _HOST_PORT.fullmatch(host):
        return (name,)
    return (name, *(f"{host}:{port}/{path}" for port in sorted(_DEFAULT_PORTS)))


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
        if port and (keep_default_port or port not in _DEFAULT_PORTS):
            host = f"{host}:{port}"
        path = parsed.path.strip("/")
        return f"{host}/{path}".lower() if host and path else None
    if scp := _SCP_REMOTE.fullmatch(raw):
        return f"{scp['host']}/{scp['path'].strip('/')}".lower()
    host, sep, path = raw.strip("/").partition("/")
    if "@" in host:
        return None
    hostport = _HOST_PORT.fullmatch(host)
    if hostport and not keep_default_port and int(hostport["port"]) in _DEFAULT_PORTS:
        host = hostport["host"]
    return f"{host}{sep}{path}".lower()


def repo_identity_key(value: str) -> str | None:
    """Return a stable comparison key for a local path or remote reference."""
    raw = (value or "").strip()
    if not raw:
        return None
    if raw.startswith((".", "~")) or Path(raw).is_absolute():
        return str(Path(raw).expanduser().resolve(strict=False))
    return normalize_repo_ref(raw)


__all__ = ["normalize_repo_ref", "repo_identity_key", "repo_ref_spellings"]
