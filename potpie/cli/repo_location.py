"""Repo-source location normalization shared by CLI entrypoints."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from urllib.parse import urlparse

from potpie_context_engine.core.repository_identity import (
    normalize_repo_ref,
    repo_ref_spellings,
)
from potpie_context_engine.domain.git_probe import run_git_probe, run_git_probe_bytes


def resolve_repo_location(location: str) -> str:
    """Resolve repo-source shorthand to a durable, matchable location.

    ``.`` / ``current`` and relative paths registered verbatim are hard to match
    back to a working tree. Prefer the current repo's normalized remote when
    available, otherwise store an absolute path.
    """

    raw = (location or "").strip()
    if raw.lower() in (".", "current"):
        cwd = Path.cwd().resolve()
        # An origin with an explicit port keeps its scheme: the bare
        # ``host:443/o/r`` key of ``ssh://host:443/o/r`` is also the older
        # spelling of ``https://host:443/o/r`` and would match that clone.
        origin = run_git_probe(["remote", "get-url", "origin"], cwd=cwd, timeout=2)
        return _url_with_port(origin) or current_git_remote(cwd) or str(cwd)
    if raw.startswith((".", "~")):
        return str(Path(raw).expanduser().resolve(strict=False))
    return raw


def current_repo_identity(cwd: Path) -> str | None:
    remote = current_git_remote(cwd)
    if remote:
        return remote
    try:
        return str(cwd.resolve())
    except OSError:
        return str(cwd)


def current_git_remote(cwd: Path) -> str | None:
    """The normalized ``origin`` remote of the repository at ``cwd``, or ``None``."""

    remote = run_git_probe(["remote", "get-url", "origin"], cwd=cwd, timeout=2)
    if not remote:
        return None
    return normalize_repo_ref(remote)


def current_git_remote_spellings(cwd: Path) -> tuple[str, ...]:
    """Every key the ``origin`` remote at ``cwd`` was stored under, newest first.

    The scheme is known here, so an ``https://host:443/...`` origin also
    matches the ``host:443/...`` defaults and sources older versions stored.
    """

    remote = run_git_probe(["remote", "get-url", "origin"], cwd=cwd, timeout=2)
    return repo_ref_spellings(remote) if remote else ()


def current_git_remote_locator(cwd: Path) -> str | None:
    """The ``origin`` URL without credentials, only when it spells out its
    scheme's default port (so it has an older ``host:port`` spelling)."""

    remote = run_git_probe(["remote", "get-url", "origin"], cwd=cwd, timeout=2)
    if not remote or len(repo_ref_spellings(remote)) < 2:
        return None
    return _url_with_port(remote)


def _url_with_port(remote: str | None) -> str | None:
    """``scheme://host:port/path`` without credentials, for a URL with a port."""
    if not remote or "://" not in remote or not normalize_repo_ref(remote):
        return None
    parsed = urlparse(remote.strip())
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


def document_source_ref(source: Path, parsed_sha256: str | None) -> str | None:
    """Return an origin reference tied to the bytes the native parser read."""
    if parsed_sha256 is None:
        return None
    source = source.absolute()
    origin = run_git_probe(["remote", "get-url", "origin"], cwd=source.parent)
    if not origin or not origin.startswith(
        ("https://", "http://", "ssh://", "git://", "git@")
    ):
        return None
    try:
        remote = normalize_repo_ref(origin)
    except ValueError:
        return None
    if not remote or any(char in remote for char in ("@", "?", "#", "\n", "\r")):
        return None
    directory = run_git_probe(["rev-parse", "--show-toplevel"], cwd=source.parent)
    if not directory:
        return None
    root = Path(directory)
    try:
        relative = source.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return None
    commit = run_git_probe(["rev-parse", "--verify", "HEAD"], cwd=root)
    if commit and re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit):
        blob_ref = f"{commit}:{relative}"
        size = run_git_probe(["cat-file", "-s", blob_ref], cwd=root)
        if (
            size
            and size.isdecimal()
            and len(size) < 12
            and int(size) <= 64 * 1024 * 1024
        ):
            blob = run_git_probe_bytes(
                ["cat-file", "blob", blob_ref], cwd=root, max_bytes=int(size)
            )
            if blob is not None and hashlib.sha256(blob).hexdigest() == parsed_sha256:
                return f"{remote}@{commit}:{relative}"
    return f"{remote}@worktree:{relative}"


__all__ = [
    "current_git_remote",
    "current_git_remote_locator",
    "current_git_remote_spellings",
    "current_repo_identity",
    "document_source_ref",
    "resolve_repo_location",
]
