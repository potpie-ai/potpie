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


# Ports a remote URL implies, so ``https://host:443/o/r`` is ``host/o/r``.
_DEFAULT_PORTS = {"http": 80, "https": 443, "ssh": 22, "git+ssh": 22, "git": 9418}
# scp-like ``user@host:path`` (``git@``, ``org-123@`` and so on).
_SCP_REMOTE = re.compile(r"[^@/:\s]+@(?P<host>[^@/:\s]+):(?P<path>.+)")


def normalize_repo_ref(value: str) -> str | None:
    """Collapse a git remote to a comparable ``host/owner/repo`` spelling.

    Userinfo never reaches the result: a URL drops it, and any other spelling
    that carries it before the path is not a repository identity (``None``),
    because the key is persisted and sent to hosts.
    """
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
        if port and port != _DEFAULT_PORTS.get(parsed.scheme.lower()):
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


__all__ = ["normalize_repo_ref", "repo_identity_key"]
