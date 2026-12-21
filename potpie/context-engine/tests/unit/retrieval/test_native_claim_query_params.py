"""Check filter translation at the native FalkorDB driver boundary."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from potpie_context_engine.adapters.outbound.graph.falkordb_reader import (
    FalkorDBClaimQueryStore,
)
from potpie_context_engine.core.ports.claim_query import ClaimQueryFilter


class _Driver:
    def __init__(self):
        self.calls = []

    def ro_query(self, cypher, params):
        self.calls.append(params)
        return SimpleNamespace(header=[], result_set=[])


@pytest.mark.parametrize("include_invalidated", [False, True])
@pytest.mark.parametrize("include_retired", [False, True])
def test_native_reader_preserves_scopes_and_backend_filtering(
    include_invalidated, include_retired
):
    driver = _Driver()
    store = FalkorDBClaimQueryStore(settings=object(), graph=driver)
    point = datetime(2026, 3, 1, tzinfo=timezone.utc)
    filter_ = ClaimQueryFilter(
        pot_id="p1",
        predicate_in=("USES",),
        subject_key_in=("service:web",),
        object_key_in=("service:db",),
        claim_key_in=("claim:1",),
        record_id_in=("record:1",),
        subgraph_in=("infra_topology",),
        subgraph_not_in=("resources",),
        mutation_id_in=("mutation:1",),
        source_ref_in=("repo:config",),
        source_system_in=("github",),
        exact_text_in=("Web",),
        exact_text_pattern=".*web.*",
        environment_in=("PROD",),
        truth_in=("SOURCE_OBSERVATION",),
        subject_label="Service",
        object_label="Database",
        endpoint_label="Entity",
        as_of=point,
        valid_at_after=point,
        valid_at_before=point,
        include_invalidated=include_invalidated,
        include_retired=include_retired,
    )

    assert store.find_claims(filter_) == []
    scopes = {
        "gid": "p1",
        "preds": ["USES"],
        "subjects": ["service:web"],
        "objects": ["service:db"],
        "claim_keys": ["claim:1"],
        "record_ids": ["record:1"],
        "subgraphs": ["infra_topology"],
        "excluded_subgraphs": ["resources"],
        "mutation_ids": ["mutation:1"],
        "source_refs": ["repo:config"],
        "sources": ["github"],
        "subject_label": "Service",
        "object_label": "Database",
        "endpoint_label": "Entity",
    }
    # FalkorDB binds the scopes its query tests, next to what it narrows the
    # scan by. Text, environment, truth and validity are checked on the
    # hydrated rows.
    (bound,) = driver.calls
    assert scopes.items() <= bound.items()
