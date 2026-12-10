"""Repo-source location normalization shared by CLI entrypoints."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from potpie_context_engine.domain.git_probe import (
    is_local_path_remote,
    run_git_probe,
    run_git_probe_bytes,
)


def resolve_repo_location(location: str) -> str:
    """Resolve repo-source shorthand to a durable, matchable location.

    ``.`` / ``current`` and relative paths registered verbatim are hard to match
    back to a working tree. Prefer the current repo's normalized remote when
    available, otherwise store an absolute path.
    """

    raw = (location or "").strip()
    if raw.lower() in (".", "current"):
        cwd = Path.cwd().resolve()
        remote = current_git_remote(cwd)
        return remote or checkout_root(cwd)
    if raw.startswith((".", "~")):
        return str(Path(raw).expanduser().resolve(strict=False))
    return raw


def repo_identity_key(value: str) -> str | None:
    """Stable local key for matching repo sources/defaults.

    Git remotes are normalized to ``host/owner/repo`` and lower-cased. Paths are
    resolved but keep their original casing because filesystem semantics vary.
    """

    raw = (value or "").strip()
    if not raw:
        return None
    if raw.startswith((".", "~")) or Path(raw).is_absolute():
        return str(Path(raw).expanduser().resolve(strict=False))
    return normalize_repo_ref(raw)


def current_repo_identity(cwd: Path) -> str | None:
    return current_git_remote(cwd) or checkout_root(cwd)


def checkout_root(cwd: Path) -> str:
    """The root of the git checkout at ``cwd``, or ``cwd`` outside one: what a
    checkout with no remote is known by, from any directory inside it."""

    top = run_git_probe(["rev-parse", "--show-toplevel"], cwd=cwd, timeout=2)
    try:
        return str(Path(top.strip() if top else cwd).resolve())
    except OSError:
        return str(cwd)


def legacy_path_origin_key(root: Path) -> str | None:
    """The key earlier releases gave the checkout at ``root`` when its origin
    is a path on this machine: the origin text, normalized, with a relative
    one resolved from the checkout root (where it was registered)."""

    remote = run_git_probe(["remote", "get-url", "origin"], cwd=root, timeout=2)
    if not remote or not is_local_path_remote(remote.strip()):
        return None
    text = normalize_repo_ref(remote)
    if not text:
        return None
    if text.startswith("."):
        return str((Path(root) / text).resolve(strict=False))
    return repo_identity_key(text)


def legacy_key_is_shared(root: Path) -> bool:
    """Whether the old key of the checkout at ``root`` is the same for every
    checkout with this origin text: a bare relative path (``repos/origin``)
    names a different place from each checkout, yet one key for all."""

    remote = (
        run_git_probe(["remote", "get-url", "origin"], cwd=root, timeout=2) or ""
    ).strip()
    return (
        bool(remote)
        and not remote.startswith(("/", ".", "~", "\\"))
        and not (len(remote) > 1 and remote[1] == ":")
    )


def current_git_remote(cwd: Path) -> str | None:
    """The normalized ``origin`` remote of the repository at ``cwd``, or ``None``.

    An origin that is a path on this machine is no remote: the checkout is then
    known by its own path, in registration, routing and attribution alike, so
    two checkouts whose origin paths differ only by case stay apart.
    """

    remote = run_git_probe(["remote", "get-url", "origin"], cwd=cwd, timeout=2)
    if not remote or is_local_path_remote(remote.strip()):
        return None
    return normalize_repo_ref(remote)


def normalize_repo_ref(value: str) -> str | None:
    raw = (value or "").strip()
    if not raw:
        return None
    if raw.endswith(".git"):
        raw = raw[:-4]
    if raw.startswith("git@") and ":" in raw:
        host, path = raw[4:].split(":", 1)
        return f"{host}/{path}".strip("/").lower()
    if "://" in raw:
        from urllib.parse import urlparse

        parsed = urlparse(raw)
        host = parsed.hostname or ""
        try:
            port = parsed.port
        except ValueError:
            port = None
        if port:
            host = f"{host}:{port}"
        if host and parsed.path:
            return f"{host}/{parsed.path.strip('/')}".lower()
    return raw.strip("/").lower()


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
    "checkout_root",
    "current_git_remote",
    "legacy_key_is_shared",
    "legacy_path_origin_key",
    "current_repo_identity",
    "document_source_ref",
    "normalize_repo_ref",
    "repo_identity_key",
    "resolve_repo_location",
]
