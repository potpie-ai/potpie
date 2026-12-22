"""Potpie verified Rust core + LMDB/SQ8 storage + unified parsing SDK (``potpie_rs``)."""

from __future__ import annotations

import json
from typing import Any

from potpie_rs import _native, parsing
from potpie_rs.engine import (
    ContextEngine,
    EndpointResponse,
    OperationEndpoint,
    create_engine,
)
from potpie_rs.outcomes import (
    DependencyError,
    DomainError,
    EngineError,
    EngineLifecycleError,
    Failure,
    Outcome,
    Success,
)

PROTOCOL_VERSION: int = _native.PROTOCOL_VERSION
GRAPH_CONTRACT_VERSION: str = _native.GRAPH_CONTRACT_VERSION
ONTOLOGY_VERSION: str = _native.ONTOLOGY_VERSION

slugify = _native.py_slugify
normalize_external_id = _native.py_normalize_external_id
mint_entity_key = _native.py_mint_entity_key
validate_entity_key = _native.py_validate_entity_key
pot_dir_name = _native.py_pot_dir_name
make_claim_key = _native.py_make_claim_key
operation_catalog_fingerprint = _native.py_operation_catalog_fingerprint


def ontology_catalog() -> dict[str, Any]:
    return json.loads(_native.py_ontology_catalog_json())


__all__ = [
    "ContextEngine",
    "DependencyError",
    "DomainError",
    "EndpointResponse",
    "EngineError",
    "EngineLifecycleError",
    "Failure",
    "GRAPH_CONTRACT_VERSION",
    "ONTOLOGY_VERSION",
    "OperationEndpoint",
    "Outcome",
    "PROTOCOL_VERSION",
    "Success",
    "create_engine",
    "make_claim_key",
    "mint_entity_key",
    "normalize_external_id",
    "ontology_catalog",
    "operation_catalog_fingerprint",
    "parsing",
    "pot_dir_name",
    "slugify",
    "validate_entity_key",
]
