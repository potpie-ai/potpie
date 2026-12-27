"""Canonical graph backends, queries, mutation and journal adapters."""

from potpie_context_engine.adapters.outbound.graph.in_memory_reader import (
    InMemoryClaimQueryStore,
)
from potpie_context_engine.adapters.outbound.graph.writer_port import GraphWriterPort

__all__ = [
    "GraphWriterPort",
    "InMemoryClaimQueryStore",
]

# FalkorDB adapters are imported lazily (optional ``falkordb`` extra); they are
# intentionally NOT imported at module load so installs without the extra do
# not require the FalkorDB client. Import them directly from their modules
# (``potpie_context_engine.adapters.outbound.graph.falkordb_writer`` / ``...falkordb_reader``), or
# through the ``falkordb`` / ``falkordb_lite`` GraphBackend profiles.
