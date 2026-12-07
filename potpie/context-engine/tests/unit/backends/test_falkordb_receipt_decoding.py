"""FalkorDB receipts stored before execution metadata existed still decode."""

import json

import pytest

from potpie_context_engine.adapters.outbound.graph.falkordb_receipts import (
    decode_receipt,
)
from potpie_context_engine.core.mutation_execution import MutationPersistenceError

pytestmark = pytest.mark.unit


def _row(payload: dict, affected: list[str] | None) -> tuple:
    return ("fingerprint", json.dumps(payload), 2, 1, 0, 0, affected)


def _decode(payload: dict, affected: list[str] | None = None):
    return decode_receipt(
        _row(payload, affected),
        pot_id="pot",
        mutation_id="mutation",
        fingerprint="fingerprint",
    )


def test_a_receipt_holding_only_its_summary_decodes_without_execution_metadata():
    # Written by engines before receipts carried execution metadata. A pot
    # holding one must stay writable: every write reads all of its receipts.
    result = _decode(
        {"mutation_summary": {"entity_upserts_applied": 2, "stamp_counts": {}}}
    )

    assert result.ok and result.mutation_id == "mutation" and result.execution is None
    assert result.mutation_summary.entity_upserts_applied == 2
    assert result.mutation_summary.edge_upserts_applied == 1

    # A current receipt (it stores affected claim identities) that lost its
    # metadata is still corrupt.
    with pytest.raises(MutationPersistenceError):
        _decode({"ok": True, "mutation_id": "mutation", "mutation_summary": {}}, [])
