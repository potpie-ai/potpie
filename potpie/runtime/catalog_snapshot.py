"""What this install's operation catalog is, for a client that does not load it.

Computing the catalog fingerprint means importing every request and result
type, which is most of what a ``potpie`` command spends before it sends
anything. A client that loaded the catalog and completed a compatible
handshake records the fingerprint here, together with the vocabularies the
query commands validate against. A later process reads the record instead of
loading the catalog.

The record is believed only while it still describes the code that would
compute it: it lists every module file of this install that was loaded when
it was written, with size, modification time and change time, and one changed
file makes it unusable. That is the rule Python applies to its own bytecode
cache. An upgrade, an edit in a source checkout or another interpreter
therefore falls back to the client that loads the catalog, which writes a new
record.

This is an optimization for the user's own files, not a proof. The record
names the files it is checked against, so whoever can write it, or can
replace a module while keeping its size and both timestamps, can keep a stale
fingerprint alive. The daemon still compares that fingerprint with its own,
so the worst a stale record does is let this client talk to a daemon of the
build the record describes.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
from pathlib import Path

SNAPSHOT_SCHEMA = 1
#: A module file changed later than this long before the process started is
#: too fresh to vouch for: coarse file timestamps could hide a replacement
#: made after the module was loaded.
_SETTLED_NS = 2_000_000_000
_DIRECTORY = "cache"
_PRIVATE_FILE_MODE = 0o600
#: The packages whose module files decide the catalog and the vocabularies.
_PACKAGES = ("potpie", "potpie_context_engine")


class CatalogSnapshot:
    """The catalog facts a client needs to handshake and validate arguments."""

    __slots__ = (
        "capabilities",
        "fingerprint",
        "includes",
        "intents",
        "modes",
        "read_operations",
        "record_types",
    )

    def __init__(
        self,
        *,
        fingerprint: str,
        capabilities: frozenset[str],
        intents: frozenset[str],
        modes: frozenset[str],
        includes: frozenset[str],
        record_types: frozenset[str],
        read_operations: frozenset[str],
    ) -> None:
        self.fingerprint = fingerprint
        self.capabilities = capabilities
        self.intents = intents
        self.modes = modes
        self.includes = includes
        self.record_types = record_types
        #: Operations whose answer a client may stop waiting for and ask
        #: again. Every other operation is a write.
        self.read_operations = read_operations


def snapshot_path(home: Path) -> Path:
    """Where the record for this interpreter and install lives under ``home``."""
    identity = "\0".join((sys.prefix, *_package_roots()))
    digest = hashlib.sha256(identity.encode()).hexdigest()[:16]
    return Path(home) / _DIRECTORY / f"operation-catalog-{digest}.json"


def load_verified(home: Path) -> CatalogSnapshot | None:
    """The recorded snapshot, or ``None`` unless every part of it still holds."""
    path = snapshot_path(home)
    try:
        details = os.lstat(path)
        if not stat.S_ISREG(details.st_mode):
            return None
        if os.name == "posix":
            if details.st_uid != os.getuid():
                return None
            if stat.S_IMODE(details.st_mode) & 0o077:
                return None
        document = json.loads(path.read_text(encoding="utf-8"))
        if document["schema"] != SNAPSHOT_SCHEMA:
            return None
        if document["python"] != list(sys.version_info[:3]):
            return None
        sources = document["sources"]
        if not sources:
            return None
        for source, size, modified_ns, changed_ns in sources:
            current = os.stat(source)
            if (
                current.st_size != size
                or current.st_mtime_ns != modified_ns
                or current.st_ctime_ns != changed_ns
            ):
                return None
        return CatalogSnapshot(
            fingerprint=_text(document["fingerprint"]),
            capabilities=_texts(document["capabilities"]),
            intents=_texts(document["intents"]),
            modes=_texts(document["modes"]),
            includes=_texts(document["includes"]),
            record_types=_texts(document["record_types"]),
            read_operations=_texts(document["read_operations"]),
        )
    except (OSError, ValueError, TypeError, KeyError):
        return None


def store(home: Path, *, unchanged_since_ns: int | None = None) -> bool:
    """Record the live catalog under ``home``; ``True`` when it was written.

    Call only after this process loaded the catalog and a daemon accepted its
    fingerprint: the record lists the module files loaded right now, so it
    must be written by the process that computed what it records.

    ``unchanged_since_ns`` is the wall-clock time at which this process began
    loading the install. When given, nothing is recorded if a listed file
    changed near or after it: an upgrade that ran while this process was
    working would otherwise pair the fingerprint of the modules in memory
    with the files now on disk.

    Never raises; a record that cannot be written costs the next command its
    shortcut and nothing else.
    """
    try:
        from potpie.runtime.operations import (
            ENGINE_OPERATION_CATALOG,
            SafetyClass,
            operation_capabilities,
            operation_catalog_fingerprint,
        )
        from potpie_context_engine.core.agent_context_port import (
            CONTEXT_INCLUDE_VALUES,
            CONTEXT_INTENTS,
        )
        from potpie_context_engine.core.ontology import PUBLIC_RECORD_TYPES
        from potpie_context_engine.core.source_references import RESOLVE_MODES

        document = {
            "schema": SNAPSHOT_SCHEMA,
            "python": list(sys.version_info[:3]),
            "fingerprint": operation_catalog_fingerprint(),
            "capabilities": sorted(operation_capabilities()),
            "intents": sorted(CONTEXT_INTENTS),
            "modes": sorted(RESOLVE_MODES),
            "includes": sorted(CONTEXT_INCLUDE_VALUES),
            "record_types": sorted(PUBLIC_RECORD_TYPES),
            "read_operations": sorted(
                spec.operation.value
                for spec in ENGINE_OPERATION_CATALOG.values()
                if spec.safety is SafetyClass.SHARED_CONTEXT_READ
            ),
            # Last: the imports above are themselves sources.
            "sources": _loaded_sources(),
        }
        if not document["sources"]:
            return False
        if unchanged_since_ns is not None:
            settled_before = unchanged_since_ns - _SETTLED_NS
            for _source, _size, modified_ns, changed_ns in document["sources"]:
                if max(modified_ns, changed_ns) >= settled_before:
                    return False
        import tempfile

        path = snapshot_path(home)
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(document, handle, separators=(",", ":"))
            os.chmod(temporary, _PRIVATE_FILE_MODE)
            os.replace(temporary, path)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
        return True
    except Exception:  # noqa: BLE001 - a missing record only costs speed.
        return False


_store_requested = False
_unchanged_since_ns: int | None = None


def request_store(*, unchanged_since_ns: int | None = None) -> None:
    """Ask the full client of this process to record the catalog it loads.

    ``unchanged_since_ns`` is passed on to :func:`store`.
    """
    global _store_requested, _unchanged_since_ns
    _store_requested = True
    _unchanged_since_ns = unchanged_since_ns


def store_if_requested(home: Path) -> bool:
    """:func:`store`, when an earlier step of this process asked for it."""
    global _store_requested
    if not _store_requested:
        return False
    _store_requested = False
    return store(home, unchanged_since_ns=_unchanged_since_ns)


def _package_roots() -> tuple[str, ...]:
    """Directories of the packages this record describes, without importing more."""
    roots = []
    for name in _PACKAGES:
        module = sys.modules.get(name)
        if module is None:
            try:
                module = __import__(name)
            except ImportError:
                continue
        for location in getattr(module, "__path__", ()):
            roots.append(os.path.realpath(location))
    return tuple(roots)


def _loaded_sources() -> list[list[object]]:
    """``[path, size, mtime_ns, ctime_ns]`` of each loaded module file of this install."""
    roots = tuple(root + os.sep for root in _package_roots())
    sources: dict[str, list[object]] = {}
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if not isinstance(filename, str):
            continue
        resolved = os.path.realpath(filename)
        if not resolved.startswith(roots):
            continue
        details = os.stat(resolved)
        sources[resolved] = [
            resolved,
            details.st_size,
            details.st_mtime_ns,
            details.st_ctime_ns,
        ]
    return [sources[name] for name in sorted(sources)]


def _text(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError("expected a non-empty string")
    return value


def _texts(value: object) -> frozenset[str]:
    if not isinstance(value, list):
        raise TypeError("expected a list of strings")
    return frozenset(_text(item) for item in value)


__all__ = [
    "SNAPSHOT_SCHEMA",
    "CatalogSnapshot",
    "load_verified",
    "request_store",
    "snapshot_path",
    "store",
    "store_if_requested",
]
