"""Use-case readers.

These tests exercise the four UC readers (CodingPreferences, InfraTopology,
Timeline, PriorBugs) against the in-memory claim store. The goal is to
prove (a) the canonical edge-shape feeds through the readers cleanly,
(b) ranking + coverage propagate, (c) scope filters work, and (d) the
F1/F2/F4 fix paths produce the right answers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from potpie_context_engine.adapters.outbound.graph.in_memory_reader import (
    InMemoryClaimQueryStore,
)
from potpie_context_engine.application.readers import (
    CodingPreferencesReader,
    DecisionsReader,
    DocsReader,
    FeaturesReader,
    InfraTopologyReader,
    OwnersReader,
    PriorBugsReader,
    TimelineReader,
)
from potpie_context_engine.application.readers._common import (
    ReadRequest,
    claim_corroboration,
    claim_semantic_similarity,
    coverage_status_for,
    dedupe_claim_rows,
    keep_relevant_rows,
    row_matches_query,
)
from potpie_context_engine.core.ports.claim_query import ClaimQueryFilter, ClaimRow
from potpie_context_engine.domain.ranking import Candidate, RankedItem, RankingService


_NOW = datetime(2026, 5, 20, tzinfo=timezone.utc)


def _row(
    *,
    pot_id: str = "pot-1",
    predicate: str,
    subject_key: str,
    object_key: str,
    valid_at: datetime | None = None,
    invalid_at: datetime | None = None,
    evidence_strength: str = "attested",
    source_system: str = "agent",
    source_ref: str | None = None,
    fact: str | None = None,
    claim_key: str | None = None,
    subgraph: str | None = None,
    truth: str = "agent_claim",
    environment: str | None = None,
    properties: dict | None = None,
) -> ClaimRow:
    ref = source_ref or f"src:{predicate}:{subject_key}"
    return ClaimRow(
        pot_id=pot_id,
        predicate=predicate,
        subject_key=subject_key,
        object_key=object_key,
        valid_at=valid_at or _NOW - timedelta(days=1),
        invalid_at=invalid_at,
        evidence_strength=evidence_strength,
        source_system=source_system,
        source_ref=ref,
        fact=fact,
        properties=properties or {},
        claim_key=claim_key or f"claim:{predicate}:{subject_key}:{object_key}",
        subgraph=subgraph,
        truth=truth,
        environment=environment,
        source_refs=(ref,),
    )


def test_dedupe_claim_rows_uses_claim_key_then_triple_and_sources() -> None:
    first = replace(
        _row(
            predicate="RESOLVED",
            subject_key="fix:pool",
            object_key="bug_pattern:pool",
            claim_key="claim:resolved",
            source_ref="src:first",
        ),
        claim_key=None,
    )
    duplicate = replace(first, fact="same claim from duplicate backend row")
    distinct_source = replace(
        first,
        source_ref="src:second",
        source_refs=("src:second",),
        fact="same triple from another source",
    )

    assert dedupe_claim_rows([first, duplicate, distinct_source]) == [
        first,
        distinct_source,
    ]


def test_claim_semantic_similarity_ignores_booleans() -> None:
    row = _row(
        predicate="DEPENDS_ON",
        subject_key="service:a",
        object_key="service:b",
        properties={"semantic_similarity": True},
    )
    assert claim_semantic_similarity(row) is None
    assert not row_matches_query(row, "unrelated query")


# ---------------------------------------------------------------------------
# CodingPreferencesReader
# ---------------------------------------------------------------------------


def _coding_preferences_reader_setup_store() -> InMemoryClaimQueryStore:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="POLICY_APPLIES_TO",
            subject_key="policy:use-httpx",
            object_key="scope:python",
            fact="use httpx not requests in python projects",
            evidence_strength="stated",
            properties={
                "code_scope": {"language": "python"},
                "policy_kind": "library_choice",
                "strength": "strong",
            },
        )
    )
    store.add(
        _row(
            predicate="POLICY_APPLIES_TO",
            subject_key="policy:no-eval",
            object_key="scope:any",
            fact="never use eval in javascript",
            evidence_strength="attested",
            properties={
                "code_scope": {"language": "javascript"},
                "policy_kind": "security",
                "strength": "hard",
            },
        )
    )
    return store


def test_coding_preferences_reader_scope_filters_off_irrelevant_policies() -> None:
    store = _coding_preferences_reader_setup_store()
    reader = CodingPreferencesReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"language": "python"}, max_items=10)
    )
    keys = [r.candidate.payload["subject_key"] for r in response.items]
    assert "policy:use-httpx" in keys
    assert "policy:no-eval" not in keys


def test_coding_preferences_reader_semantic_query_surfaces_matching_fact() -> None:
    store = _coding_preferences_reader_setup_store()
    reader = CodingPreferencesReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"language": "python"},
            query="httpx requests",
            max_items=5,
        )
    )
    assert response.items
    assert "httpx" in (response.items[0].candidate.payload["fact"] or "")


def test_coding_preferences_reader_query_filters_out_non_matching_preferences() -> None:
    store = _coding_preferences_reader_setup_store()
    reader = CodingPreferencesReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"language": "python"},
            # Hyphens split words, so the query must share no word with a rule.
            query="qwzx-vbnm-12345",
            max_items=5,
        )
    )
    assert response.items == ()
    assert response.coverage_status == "empty"


def test_coding_preferences_reader_task_sentence_finds_partial_match() -> None:
    """A task sentence scores far below 0.70 and never contains every token.

    The default floor is relative to the pool's best match, like docs and
    timeline; an explicit ``query_threshold`` stays an absolute cut.
    """
    store = _coding_preferences_reader_setup_store()
    reader = CodingPreferencesReader(claim_query=store, ranker=RankingService())

    def read(threshold: float | None):
        return reader.read(
            ReadRequest(
                pot_id="pot-1",
                scope={"language": "python"},
                query="add retries to the httpx client in the billing job",
                query_threshold=threshold,
                max_items=5,
            )
        )

    default = read(None)
    assert [item.candidate.payload["subject_key"] for item in default.items] == [
        "policy:use-httpx"
    ]
    assert default.items[0].candidate.semantic_similarity < 0.70
    assert read(0.99).items == ()


def test_coding_preferences_reader_empty_pool_reports_empty_coverage() -> None:
    reader = CodingPreferencesReader(
        claim_query=InMemoryClaimQueryStore(), ranker=RankingService()
    )
    response = reader.read(ReadRequest(pot_id="pot-1", scope={"language": "rust"}))
    assert response.items == ()
    assert response.coverage_status == "empty"


def test_coding_preferences_reader_repo_path_scope_excludes_conflicting_preferences() -> (
    None
):
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="POLICY_APPLIES_TO",
            subject_key="preference:alpha-pytest",
            object_key="code:github.com/mock/alpha-checkout:src/checkout",
            fact="add pytest tests for checkout changes",
            properties={
                "code_scope": {
                    "repo": "github.com/mock/alpha-checkout",
                    "service": "checkout-api",
                    "file_path": "src/checkout",
                    "language": "python",
                }
            },
        )
    )
    store.add(
        _row(
            predicate="POLICY_APPLIES_TO",
            subject_key="preference:beta-logging",
            object_key="code:github.com/mock/beta-billing:src/billing",
            fact="add structured logging for billing changes",
            properties={
                "code_scope": {
                    "repo": "github.com/mock/beta-billing",
                    "service": "billing-worker",
                    "file_path": "src/billing",
                    "language": "python",
                }
            },
        )
    )
    store.add(
        _row(
            predicate="POLICY_APPLIES_TO",
            subject_key="preference:global-python",
            object_key="scope:any",
            fact="prefer small focused python tests",
        )
    )
    reader = CodingPreferencesReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={
                "repo": "github.com/mock/alpha-checkout",
                "path": "src/checkout/cache.py",
                "language": "python",
            },
            max_items=10,
        )
    )

    keys = {r.candidate.payload["subject_key"] for r in response.items}
    assert "preference:alpha-pytest" in keys
    assert "preference:global-python" in keys
    assert "preference:beta-logging" not in keys


def test_coding_preferences_reader_beta_scope_excludes_alpha_preference() -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="POLICY_APPLIES_TO",
            subject_key="preference:alpha-pytest",
            object_key="code:github.com/mock/alpha-checkout:src/checkout",
            fact="add pytest tests for checkout changes",
            properties={
                "code_scope": {
                    "repo": "github.com/mock/alpha-checkout",
                    "file_path": "src/checkout",
                }
            },
        )
    )
    store.add(
        _row(
            predicate="POLICY_APPLIES_TO",
            subject_key="preference:beta-logging",
            object_key="code:github.com/mock/beta-billing:src/billing",
            fact="add structured logging for billing changes",
            properties={
                "code_scope": {
                    "repo": "github.com/mock/beta-billing",
                    "file_path": "src/billing",
                }
            },
        )
    )
    reader = CodingPreferencesReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"repo": "github.com/mock/beta-billing", "path": "src/billing"},
            max_items=10,
        )
    )

    keys = {r.candidate.payload["subject_key"] for r in response.items}
    assert keys == {"preference:beta-logging"}


def test_coding_preferences_reader_conflicting_language_framework_and_service_preferences_are_excluded() -> (
    None
):
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="POLICY_APPLIES_TO",
            subject_key="preference:python-fastapi",
            object_key="service:checkout-api",
            fact="python fastapi checkout preference",
            properties={
                "code_scope": {
                    "service": "checkout-api",
                    "language": "python",
                    "framework": "fastapi",
                }
            },
        )
    )
    store.add(
        _row(
            predicate="POLICY_APPLIES_TO",
            subject_key="preference:go-chi",
            object_key="service:billing-worker",
            fact="go chi billing preference",
            properties={
                "code_scope": {
                    "service": "billing-worker",
                    "language": "go",
                    "framework": "chi",
                }
            },
        )
    )
    reader = CodingPreferencesReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={
                "service": "checkout-api",
                "language": "python",
                "framework": "fastapi",
            },
            max_items=10,
        )
    )

    keys = {r.candidate.payload["subject_key"] for r in response.items}
    assert keys == {"preference:python-fastapi"}


def test_coding_preferences_reader_relation_target_scopes_rules_without_duplicate_code_scope() -> (
    None
):
    store = InMemoryClaimQueryStore()
    for subject, target in (
        ("preference:pie", "repo:github.com/acme/pie"),
        ("preference:potpie", "repo:github.com/acme/potpie"),
        ("preference:shared", "scope:any"),
    ):
        store.add(
            _row(
                predicate="POLICY_APPLIES_TO",
                subject_key=subject,
                object_key=target,
                fact=f"rule for {subject}",
            )
        )

    response = CodingPreferencesReader(claim_query=store, ranker=RankingService()).read(
        ReadRequest(
            pot_id="pot-1",
            scope={"repo": "https://github.com/acme/pie.git"},
            max_items=10,
        )
    )

    keys = {item.candidate.payload["subject_key"] for item in response.items}
    assert keys == {"preference:pie", "preference:shared"}


def test_coding_preferences_reader_service_folder_and_environment_are_all_required() -> (
    None
):
    store = InMemoryClaimQueryStore()
    for subject, target, environment in (
        ("preference:match", "code:service:api:src/payments", "prod"),
        ("preference:wrong-folder", "code:service:api:src/ledger", "prod"),
        ("preference:wrong-service", "code:service:worker:src/payments", "prod"),
        ("preference:wrong-env", "code:service:api:src/payments", "staging"),
    ):
        store.add(
            _row(
                predicate="POLICY_APPLIES_TO",
                subject_key=subject,
                object_key=target,
                environment=environment,
                fact=subject,
            )
        )

    response = CodingPreferencesReader(claim_query=store, ranker=RankingService()).read(
        ReadRequest(
            pot_id="pot-1",
            scope={
                "service": "api",
                "path": "src/payments/client.py",
                "environment": "prod",
            },
            max_items=10,
        )
    )

    assert [item.candidate.payload["subject_key"] for item in response.items] == [
        "preference:match"
    ]


def test_coding_preferences_reader_project_target_isolated_from_other_projects() -> (
    None
):
    store = InMemoryClaimQueryStore()
    for project in ("checkout", "billing"):
        store.add(
            _row(
                predicate="POLICY_APPLIES_TO",
                subject_key=f"preference:{project}",
                object_key=f"project:{project}",
                fact=f"{project} project preference",
            )
        )

    response = CodingPreferencesReader(claim_query=store, ranker=RankingService()).read(
        ReadRequest(pot_id="pot-1", scope={"project": "checkout"}, max_items=10)
    )

    assert [item.candidate.payload["subject_key"] for item in response.items] == [
        "preference:checkout"
    ]


def test_coding_preferences_reader_prefixed_and_plain_service_scopes_are_equivalent() -> (
    None
):
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="POLICY_APPLIES_TO",
            subject_key="preference:payments",
            object_key="service:payments",
            fact="payments service preference",
        )
    )
    reader = CodingPreferencesReader(claim_query=store, ranker=RankingService())

    for service in ("payments", "service:payments"):
        response = reader.read(
            ReadRequest(pot_id="pot-1", scope={"service": service}, max_items=10)
        )
        assert [item.candidate.payload["subject_key"] for item in response.items] == [
            "preference:payments"
        ]


def test_coding_preferences_reader_scope_filter_runs_before_output_candidate_limit() -> (
    None
):
    class RecordingStore(InMemoryClaimQueryStore):
        def __init__(self):
            super().__init__()
            self.filters = []

        def find_claims(self, filter_):
            self.filters.append(filter_)
            return super().find_claims(filter_)

    store = RecordingStore()
    for index in range(20):
        store.add(
            _row(
                predicate="POLICY_APPLIES_TO",
                subject_key=f"preference:unrelated-{index}",
                object_key=f"repo:github.com/acme/unrelated-{index}",
                fact="unrelated preference",
            )
        )
    store.add(
        _row(
            predicate="POLICY_APPLIES_TO",
            subject_key="preference:applicable",
            object_key="repo:github.com/acme/pie",
            fact="applicable preference beyond the old candidate cap",
        )
    )

    response = CodingPreferencesReader(claim_query=store, ranker=RankingService()).read(
        ReadRequest(
            pot_id="pot-1",
            scope={"repo": "github.com/acme/pie"},
            query="preference",
            max_items=1,
        )
    )

    assert response.items[0].candidate.payload["subject_key"] == (
        "preference:applicable"
    )
    assert store.filters[0].fact_query is None
    assert store.filters[0].limit is None
    assert store.filters[1].fact_query == "preference"
    assert store.filters[1].claim_key_in == (
        "claim:POLICY_APPLIES_TO:preference:applicable:repo:github.com/acme/pie",
    )


def test_coding_preferences_reader_unknown_missing_scope_is_not_guessed_to_be_shared() -> (
    None
):
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="POLICY_APPLIES_TO",
            subject_key="preference:ambiguous",
            object_key="scope:legacy-unknown",
            fact="legacy rule with unknown applicability",
        )
    )

    response = CodingPreferencesReader(claim_query=store, ranker=RankingService()).read(
        ReadRequest(
            pot_id="pot-1",
            scope={"repo": "github.com/acme/pie"},
            max_items=10,
        )
    )

    assert response.items == ()


# ---------------------------------------------------------------------------
# InfraTopologyReader (F1)
# ---------------------------------------------------------------------------


def _infra_topology_reader_setup_store() -> InMemoryClaimQueryStore:
    store = InMemoryClaimQueryStore()
    # Topology core: Service DEPLOYED_TO Environment, env stamped on edge.
    store.add(
        _row(
            predicate="DEPLOYED_TO",
            subject_key="service:auth-svc",
            object_key="environment:prod",
            fact="service auth-svc deployed to prod",
            evidence_strength="deterministic",
            truth="source_observation",
            environment="prod",
        )
    )
    # Same service in staging (env-filtered out for prod queries).
    store.add(
        _row(
            predicate="DEPLOYED_TO",
            subject_key="service:auth-svc",
            object_key="environment:staging",
            fact="service auth-svc deployed to staging",
            evidence_strength="deterministic",
            truth="source_observation",
            environment="staging",
        )
    )
    # An extra topology edge: Service USES DataStore.
    store.add(
        _row(
            predicate="USES",
            subject_key="service:auth-svc",
            object_key="datastore:auth-pg",
            fact="service auth-svc uses datastore auth-pg",
            evidence_strength="deterministic",
            properties={},
        )
    )
    return store


def test_infra_topology_reader_f1_service_to_env_link_returned() -> None:
    store = _infra_topology_reader_setup_store()
    reader = InfraTopologyReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"services": ["auth-svc"]})
    )
    preds = {r.candidate.payload["predicate"] for r in response.items}
    assert "DEPLOYED_TO" in preds
    # Service → Environment is a direct edge now (no Deployment node).
    assert response.coverage_status != "empty"


def test_infra_topology_reader_keeps_a_lexical_fallback_lexical() -> None:
    class _BrokenEmbedder:
        def embed(self, text: str) -> list[float]:
            raise RuntimeError("model unavailable")

    store = InMemoryClaimQueryStore(embedder=_BrokenEmbedder())  # type: ignore[arg-type]
    store.add(
        _row(
            predicate="USES",
            subject_key="service:web",
            object_key="datastore:web-pg",
            fact="the tooltip uses blue lettering",
        )
    )
    reader = InfraTopologyReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"services": ["web"]}, query="the")
    )

    assert response.items
    assert response.coverage_status != "complete"


def test_infra_topology_reader_environment_filter_excludes_staging() -> None:
    store = _infra_topology_reader_setup_store()
    reader = InfraTopologyReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"services": ["auth-svc"], "environment": "prod"},
        )
    )
    envs = {r.candidate.payload.get("environment") for r in response.items}
    # Only prod should appear; staging and unqualified rows are filtered.
    assert envs == {"prod"}


def test_infra_topology_reader_environment_filter_runs_before_the_store_limit() -> None:
    # More staging claims than one read returns must not crowd out prod.
    store = InMemoryClaimQueryStore()
    for i in range(60):
        store.add(
            _row(
                predicate="DEPLOYED_TO",
                subject_key="service:auth-svc",
                object_key=f"environment:a-staging-{i}",
                fact=f"service auth-svc deployed to staging {i}",
                evidence_strength="deterministic",
                truth="source_observation",
                environment="staging",
            )
        )
    store.add(
        _row(
            predicate="DEPLOYED_TO",
            subject_key="service:auth-svc",
            object_key="environment:prod",
            fact="service auth-svc deployed to prod",
            evidence_strength="deterministic",
            truth="source_observation",
            environment="prod",
        )
    )
    reader = InfraTopologyReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"services": ["auth-svc"], "environment": "prod"},
        )
    )
    assert {r.candidate.payload.get("object_key") for r in response.items} == {
        "environment:prod"
    }


def test_infra_topology_reader_environment_filter_can_include_unqualified_when_explicit() -> (
    None
):
    store = _infra_topology_reader_setup_store()
    reader = InfraTopologyReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={
                "services": ["auth-svc"],
                "environment": "prod",
                "include_unqualified_environment": True,
            },
        )
    )
    envs = {r.candidate.payload.get("environment") for r in response.items}
    assert "prod" in envs
    assert None in envs
    assert "staging" not in envs


def test_infra_topology_reader_environment_filter_applies_during_traversal() -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="DEPENDS_ON",
            subject_key="service:ledger-api",
            object_key="service:cache",
            fact="ledger depends on cache in prod",
            environment="prod",
        )
    )
    store.add(
        _row(
            predicate="DEPENDS_ON",
            subject_key="service:ledger-api",
            object_key="service:queue",
            fact="ledger depends on queue without an environment qualifier",
            properties={},
        )
    )
    store.add(
        _row(
            predicate="DEPENDS_ON",
            subject_key="service:ledger-api",
            object_key="service:staging-worker",
            fact="ledger depends on staging worker",
            environment="staging",
        )
    )
    store.add(
        _row(
            predicate="DEPENDS_ON",
            subject_key="service:queue",
            object_key="service:worker",
            fact="queue depends on worker in prod",
            environment="prod",
        )
    )
    reader = InfraTopologyReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"service": "ledger-api", "environment": "Prod"},
            depth=2,
            direction="out",
        )
    )

    endpoints = {
        (
            r.candidate.payload["subject_key"],
            r.candidate.payload["object_key"],
            r.candidate.payload.get("environment"),
        )
        for r in response.items
    }
    assert ("service:ledger-api", "service:cache", "prod") in endpoints
    assert all("service:queue" not in pair[:2] for pair in endpoints)
    assert all("service:staging-worker" not in pair[:2] for pair in endpoints)


def test_infra_topology_reader_no_anchor_returns_neutral_overlap() -> None:
    store = _infra_topology_reader_setup_store()
    reader = InfraTopologyReader(claim_query=store, ranker=RankingService())
    response = reader.read(ReadRequest(pot_id="pot-1", scope={}))
    # Unscoped: returns all infra predicates, all neutral overlap
    assert len(response.items) >= 2


def _infra_topology_reader_setup_semantic_store() -> InMemoryClaimQueryStore:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="DEPENDS_ON",
            subject_key="service:auth-svc",
            object_key="datastore:redis-cache",
            fact="auth-svc depends on redis cache for session connection pooling",
            evidence_strength="deterministic",
        )
    )
    store.add(
        _row(
            predicate="DEPENDS_ON",
            subject_key="service:auth-svc",
            object_key="service:kafka-broker",
            fact="auth-svc publishes login events to the kafka broker",
            evidence_strength="deterministic",
        )
    )
    return store


def test_infra_topology_reader_query_makes_anchored_ranking_semantic() -> None:
    store = _infra_topology_reader_setup_semantic_store()
    reader = InfraTopologyReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"services": ["auth-svc"]},
            query="redis connection pool for sessions",
        )
    )
    assert len(response.items) == 2
    top, second = response.items
    assert top.candidate.payload["object_key"] == "datastore:redis-cache"
    assert (
        top.breakdown["semantic_similarity"] > second.breakdown["semantic_similarity"]
    )


def test_infra_topology_reader_query_makes_unanchored_ranking_semantic() -> None:
    store = _infra_topology_reader_setup_semantic_store()
    reader = InfraTopologyReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={},
            query="redis connection pool for sessions",
        )
    )
    assert response.items
    top = response.items[0]
    assert top.candidate.payload["object_key"] == "datastore:redis-cache"
    sims = {r.breakdown["semantic_similarity"] for r in response.items}
    assert len(sims) > 1  # not flat-scored


def test_infra_topology_reader_no_query_keeps_neutral_similarity() -> None:
    store = _infra_topology_reader_setup_semantic_store()
    reader = InfraTopologyReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"services": ["auth-svc"]})
    )
    assert response.items
    assert all(r.breakdown["semantic_similarity"] == 0.5 for r in response.items)


def test_infra_topology_reader_query_does_not_change_traversal_discovery() -> None:
    store = _infra_topology_reader_setup_semantic_store()
    reader = InfraTopologyReader(claim_query=store, ranker=RankingService())
    without_query = reader.read(
        ReadRequest(pot_id="pot-1", scope={"services": ["auth-svc"]})
    )
    with_query = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"services": ["auth-svc"]},
            query="redis connection pool for sessions",
        )
    )
    assert {r.candidate.candidate_key for r in without_query.items} == {
        r.candidate.candidate_key for r in with_query.items
    }


# ---------------------------------------------------------------------------
# FeaturesReader
# ---------------------------------------------------------------------------


def test_features_reader_returns_only_feature_claims_for_anchor() -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="PROVIDES",
            subject_key="repo:github.com/acme/widgets",
            object_key="feature:search",
            fact="widgets repo provides search",
            evidence_strength="deterministic",
        )
    )
    store.add(
        _row(
            predicate="DEFINED_IN",
            subject_key="service:search-api",
            object_key="repo:github.com/acme/widgets",
            fact="search api lives in widgets repo",
            evidence_strength="deterministic",
        )
    )
    reader = FeaturesReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"anchor_entity_key": "repo:github.com/acme/widgets"},
        )
    )

    predicates = {r.candidate.payload["predicate"] for r in response.items}
    assert predicates == {"PROVIDES"}


# ---------------------------------------------------------------------------
# TimelineReader (F4)
# ---------------------------------------------------------------------------


def _timeline_reader_setup_store() -> InMemoryClaimQueryStore:
    store = InMemoryClaimQueryStore()
    # F4 fix: MENTIONS provenance — PR Activity mentions service
    store.add(
        _row(
            predicate="MENTIONS",
            subject_key="activity:github:pr:1042",
            object_key="service:auth-svc",
            fact="activity:github:pr:1042 mentions service:auth-svc",
            evidence_strength="attested",
            valid_at=_NOW - timedelta(hours=2),
        )
    )
    # Person authored the activity — non-mentions
    store.add(
        _row(
            predicate="PERFORMED_BY",
            subject_key="activity:github:pr:1042",
            object_key="person:alice",
            fact="alice authored PR 1042",
            evidence_strength="deterministic",
            valid_at=_NOW - timedelta(hours=2),
        )
    )
    # Old activity that mentioned a different service
    store.add(
        _row(
            predicate="MENTIONS",
            subject_key="activity:github:pr:900",
            object_key="service:users-svc",
            fact="activity:github:pr:900 mentions service:users-svc",
            valid_at=_NOW - timedelta(days=14),
        )
    )
    return store


def test_timeline_reader_f4_mentions_link_returns_activity_for_service() -> None:
    store = _timeline_reader_setup_store()
    reader = TimelineReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"services": ["auth-svc"]},
            since=_NOW - timedelta(days=7),
            until=_NOW,
        )
    )
    # The PR-1042 activity (via MENTIONS) is returned
    keys = [r.candidate.payload["subject_key"] for r in response.items]
    assert "activity:github:pr:1042" in keys


def test_timeline_reader_old_activities_outside_window_excluded() -> None:
    store = _timeline_reader_setup_store()
    reader = TimelineReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"services": ["users-svc"]},
            since=_NOW - timedelta(days=2),
            until=_NOW,
        )
    )
    # PR-900 mentioned users-svc but is 14d old → outside the window
    assert response.coverage_status == "empty"


def test_timeline_reader_window_uses_source_occurred_at_when_valid_at_is_ingestion_time() -> (
    None
):
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="TOUCHED",
            subject_key="activity:github:pr:1043",
            object_key="service:auth-svc",
            fact="PR 1043 touched auth on 2026-05-10",
            valid_at=_NOW,
            properties={"occurred_at": "2026-05-10T12:00:00+00:00"},
        )
    )
    reader = TimelineReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"service": "auth-svc"},
            since=datetime(2026, 5, 10, tzinfo=timezone.utc),
            until=datetime(2026, 5, 11, tzinfo=timezone.utc),
        )
    )

    assert response.items
    payload = response.items[0].candidate.payload
    assert payload["occurred_at"] == "2026-05-10T12:00:00+00:00"


def test_timeline_reader_freshness_pref_defaults_to_fresh_for_timeline() -> None:
    store = _timeline_reader_setup_store()
    # Add a stale + recent activity for the same service
    store.add(
        _row(
            predicate="MENTIONS",
            subject_key="activity:github:pr:1100",
            object_key="service:auth-svc",
            fact="x",
            valid_at=_NOW - timedelta(hours=1),
        )
    )
    store.add(
        _row(
            predicate="MENTIONS",
            subject_key="activity:github:pr:0500",
            object_key="service:auth-svc",
            fact="y",
            valid_at=_NOW - timedelta(days=4),
        )
    )
    reader = TimelineReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"services": ["auth-svc"]})
    )
    # The freshest activity should top
    assert response.items[0].candidate.payload["subject_key"] in {
        "activity:github:pr:1042",
        "activity:github:pr:1100",
    }


def test_timeline_reader_query_mode_prioritizes_relevance_over_recency() -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="MENTIONS",
            subject_key="activity:github:pr:new",
            object_key="service:auth-svc",
            fact="dependency maintenance and whitespace cleanup",
            valid_at=_NOW - timedelta(hours=1),
        )
    )
    store.add(
        _row(
            predicate="MENTIONS",
            subject_key="activity:github:pr:old",
            object_key="service:auth-svc",
            fact="token refresh race caused oauth callback failures",
            valid_at=_NOW - timedelta(days=10),
        )
    )
    reader = TimelineReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"service": "auth-svc"},
            query="oauth callback token refresh race",
            max_items=2,
        )
    )

    assert (
        response.items[0].candidate.payload["subject_key"] == "activity:github:pr:old"
    )


def test_timeline_reader_timeline_dedupes_edges_per_activity() -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="MENTIONS",
            subject_key="activity:github:pr:dupe",
            object_key="service:auth-svc",
            fact="PR mentions auth service",
            valid_at=_NOW - timedelta(hours=2),
        )
    )
    store.add(
        _row(
            predicate="TOUCHED",
            subject_key="activity:github:pr:dupe",
            object_key="service:auth-svc",
            fact="PR touched auth service",
            valid_at=_NOW - timedelta(hours=2),
        )
    )
    reader = TimelineReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"service": "auth-svc"}, max_items=10)
    )

    assert len(response.items) == 1
    payload = response.items[0].candidate.payload
    assert payload["activity_key"] == "activity:github:pr:dupe"
    assert payload["properties"]["activity_edge_count"] == 2


def test_timeline_reader_keeps_an_edge_that_ends_after_as_of_as_representative() -> (
    None
):
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="MENTIONS",
            subject_key="activity:github:pr:future-end",
            object_key="service:auth-svc",
            valid_at=_NOW - timedelta(hours=2),
        )
    )
    store.add(
        _row(
            predicate="TOUCHED",
            subject_key="activity:github:pr:future-end",
            object_key="service:auth-svc",
            valid_at=_NOW - timedelta(hours=2),
            invalid_at=_NOW + timedelta(days=1),
        )
    )
    reader = TimelineReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(
            pot_id="pot-1", scope={"service": "auth-svc"}, as_of=_NOW, max_items=10
        )
    )

    assert [item.candidate.payload["predicate"] for item in response.items] == [
        "TOUCHED"
    ]


def test_timeline_reader_corroborates_an_activity_from_its_representative_edge() -> (
    None
):
    store = InMemoryClaimQueryStore()
    for predicate, ref in (("TOUCHED", "pr:7"), ("MENTIONS", "slack:42")):
        store.add(
            _row(
                predicate=predicate,
                subject_key="activity:github:pr:7",
                object_key="service:auth-svc",
                source_ref=ref,
                valid_at=_NOW - timedelta(hours=2),
            )
        )
    reader = TimelineReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"service": "auth-svc"}, max_items=10)
    )

    assert len(response.items) == 1
    assert response.items[0].candidate.corroboration_count == 1


def test_timeline_reader_timeline_scope_filters_by_repo_service_and_path() -> None:
    store = _timeline_scope_store()
    reader = TimelineReader(claim_query=store, ranker=RankingService())

    unscoped = reader.read(ReadRequest(pot_id="pot-1", max_items=10))
    assert _timeline_activity_keys(unscoped) == {
        "activity:github:pr:alpha",
        "activity:github:pr:beta",
    }

    by_service = reader.read(
        ReadRequest(pot_id="pot-1", scope={"service": "checkout-api"}, max_items=10)
    )
    assert _timeline_activity_keys(by_service) == {"activity:github:pr:alpha"}

    by_repo = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"repo": "github.com/mock/alpha-checkout"},
            max_items=10,
        )
    )
    assert _timeline_activity_keys(by_repo) == {"activity:github:pr:alpha"}

    by_path = reader.read(
        ReadRequest(pot_id="pot-1", scope={"path": "src/checkout"}, max_items=10)
    )
    assert _timeline_activity_keys(by_path) == {"activity:github:pr:alpha"}

    by_repo_and_path = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={
                "repo": "github.com/mock/alpha-checkout",
                "path": "src/checkout",
            },
            max_items=10,
        )
    )
    assert _timeline_activity_keys(by_repo_and_path) == {"activity:github:pr:alpha"}

    beta = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"repo": "github.com/mock/beta-billing", "path": "src/billing"},
            max_items=10,
        )
    )
    assert _timeline_activity_keys(beta) == {"activity:github:pr:beta"}


def test_timeline_reader_timeline_anchor_scope_survives_unrelated_activity_cap() -> (
    None
):
    """Scoped repo reads must not drop matches when unrelated rows fill the cap."""
    store = InMemoryClaimQueryStore()
    for index in range(250):
        store.add(
            _row(
                predicate="TOUCHED",
                subject_key=f"activity:github:pr:filler-{index}",
                object_key="repo:github.com/mock/unrelated-repo",
                fact=f"filler activity {index}",
                valid_at=_NOW - timedelta(hours=1),
                properties={"occurred_at": "2026-07-03T12:00:00+00:00"},
            )
        )
    store.add(
        _row(
            predicate="TOUCHED",
            subject_key="activity:github:pr:alpha",
            object_key="repo:github.com/mock/alpha-checkout",
            fact="alpha checkout latency change",
            valid_at=_NOW - timedelta(hours=3),
            properties={"occurred_at": "2026-07-01T10:00:00+00:00"},
        )
    )
    reader = TimelineReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"repo": "github.com/mock/alpha-checkout"},
            max_items=10,
        )
    )

    assert _timeline_activity_keys(response) == {"activity:github:pr:alpha"}


def test_timeline_reader_timeline_scope_includes_performed_edges() -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="PERFORMED",
            subject_key="repo:github.com/mock/alpha-checkout",
            object_key="activity:github:pr:alpha",
            fact="alpha checkout team performed the activity",
        )
    )
    reader = TimelineReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"repo": "github.com/mock/alpha-checkout"},
            max_items=10,
        )
    )

    assert _timeline_activity_keys(response) == {"activity:github:pr:alpha"}


def test_timeline_reader_timeline_source_ref_filter_still_narrows_events() -> None:
    store = _timeline_scope_store()
    reader = TimelineReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            source_refs=("mock:github:mock/alpha-checkout#pr/101",),
            max_items=10,
        )
    )

    assert _timeline_activity_keys(response) == {"activity:github:pr:alpha"}


def test_timeline_reader_timeline_query_filters_activity_groups() -> None:
    store = _timeline_scope_store()
    reader = TimelineReader(claim_query=store, ranker=RankingService())

    alpha = reader.read(
        ReadRequest(pot_id="pot-1", query="ALPHA_SENTINEL", max_items=10)
    )
    assert _timeline_activity_keys(alpha) == {"activity:github:pr:alpha"}

    nonsense = reader.read(
        ReadRequest(pot_id="pot-1", query="does-not-exist-12345", max_items=10)
    )
    assert nonsense.items == ()
    assert nonsense.coverage_status == "empty"


def _timeline_scope_store() -> InMemoryClaimQueryStore:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="TOUCHED",
            subject_key="activity:github:pr:alpha",
            object_key="repo:github.com/mock/alpha-checkout",
            fact="ALPHA_SENTINEL checkout latency change",
            valid_at=_NOW - timedelta(hours=3),
            source_ref="mock:github:mock/alpha-checkout#pr/101",
            properties={"occurred_at": "2026-07-01T10:00:00+00:00"},
        )
    )
    store.add(
        _row(
            predicate="TOUCHED",
            subject_key="activity:github:pr:alpha",
            object_key="service:checkout-api",
            fact="ALPHA_SENTINEL touched checkout service",
            valid_at=_NOW - timedelta(hours=3),
            source_ref="mock:github:mock/alpha-checkout#pr/101",
            properties={"occurred_at": "2026-07-01T10:00:00+00:00"},
        )
    )
    store.add(
        _row(
            predicate="TOUCHED",
            subject_key="activity:github:pr:alpha",
            object_key="code:github.com/mock/alpha-checkout:src/checkout/cache.py",
            fact="ALPHA_SENTINEL touched checkout cache",
            valid_at=_NOW - timedelta(hours=3),
            source_ref="mock:github:mock/alpha-checkout#pr/101",
            properties={"occurred_at": "2026-07-01T10:00:00+00:00"},
        )
    )
    store.add(
        _row(
            predicate="TOUCHED",
            subject_key="activity:github:pr:beta",
            object_key="repo:github.com/mock/beta-billing",
            fact="BETA_SENTINEL invoice retry change",
            valid_at=_NOW - timedelta(hours=2),
            source_ref="mock:github:mock/beta-billing#pr/202",
            properties={"occurred_at": "2026-07-02T11:00:00+00:00"},
        )
    )
    store.add(
        _row(
            predicate="TOUCHED",
            subject_key="activity:github:pr:beta",
            object_key="service:billing-worker",
            fact="BETA_SENTINEL touched billing service",
            valid_at=_NOW - timedelta(hours=2),
            source_ref="mock:github:mock/beta-billing#pr/202",
            properties={"occurred_at": "2026-07-02T11:00:00+00:00"},
        )
    )
    store.add(
        _row(
            predicate="TOUCHED",
            subject_key="activity:github:pr:beta",
            object_key="code:github.com/mock/beta-billing:src/billing/retry.py",
            fact="BETA_SENTINEL touched billing retry",
            valid_at=_NOW - timedelta(hours=2),
            source_ref="mock:github:mock/beta-billing#pr/202",
            properties={"occurred_at": "2026-07-02T11:00:00+00:00"},
        )
    )
    return store


def _timeline_activity_keys(response) -> set[str]:
    return {item.candidate.payload["activity_key"] for item in response.items}


# ---------------------------------------------------------------------------
# Decisions / Owners / Docs readers
# ---------------------------------------------------------------------------


def test_new_use_case_readers_decisions_reader_returns_scope_and_affected_claims() -> (
    None
):
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="DECIDED",
            subject_key="decision:use-neo4j",
            object_key="service:context-engine",
            fact="Use Neo4j for the context graph backend",
        )
    )
    store.add(
        _row(
            predicate="AFFECTS",
            subject_key="decision:use-neo4j",
            object_key="code:context-engine:graph",
            fact="Neo4j decision affects graph adapter code",
        )
    )
    reader = DecisionsReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"service": "context-engine"}, max_items=10)
    )

    predicates = {r.candidate.payload["predicate"] for r in response.items}
    assert {"DECIDED", "AFFECTS"} <= predicates


def test_decisions_reader_ranks_claims_backed_by_more_sources_and_confidence() -> None:
    store = InMemoryClaimQueryStore()
    single = _row(
        predicate="DECIDED",
        subject_key="decision:a-single-source",
        object_key="service:ledger",
        claim_key="claim:single-source",
    )
    store.add(single)
    store.add(
        replace(
            single,
            subject_key="decision:b-three-sources",
            claim_key="claim:three",
            source_refs=("pr:1", "pr:2", "adr:7"),
        )
    )
    store.add(
        replace(
            single,
            subject_key="decision:c-doubtful",
            claim_key="claim:doubtful",
            confidence=0.2,
        )
    )
    reader = DecisionsReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"service": "ledger"}, max_items=10)
    )

    assert [r.candidate.payload["subject_key"] for r in response.items] == [
        "decision:b-three-sources",
        "decision:a-single-source",
        "decision:c-doubtful",
    ]


def test_new_use_case_readers_owners_reader_returns_owner_and_team_context() -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="OWNED_BY",
            subject_key="service:context-engine",
            object_key="person:alice",
            fact="context engine is owned by alice",
        )
    )
    store.add(
        _row(
            predicate="MEMBER_OF",
            subject_key="person:alice",
            object_key="team:platform",
            fact="alice is on the platform team",
        )
    )
    reader = OwnersReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"service": "context-engine"}, max_items=10)
    )

    predicates = {r.candidate.payload["predicate"] for r in response.items}
    assert {"OWNED_BY", "MEMBER_OF"} <= predicates


def test_owners_reader_person_owner_does_not_pull_in_unrelated_team_memberships() -> (
    None
):
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="OWNED_BY",
            subject_key="service:context-engine",
            object_key="person:alice",
        )
    )
    store.add(
        _row(
            predicate="MEMBER_OF",
            subject_key="person:alice",
            object_key="team:platform",
        )
    )
    store.add(
        _row(
            predicate="MEMBER_OF",
            subject_key="person:bob",
            object_key="team:other",
        )
    )
    reader = OwnersReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"service": "context-engine"}, max_items=10)
    )

    members = {
        (r.candidate.payload["subject_key"], r.candidate.payload["object_key"])
        for r in response.items
        if r.candidate.payload["predicate"] == "MEMBER_OF"
    }
    assert members == {("person:alice", "team:platform")}


def test_owners_reader_team_owner_does_not_pull_in_unrelated_memberships() -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="OWNED_BY",
            subject_key="service:context-engine",
            object_key="team:platform",
        )
    )
    store.add(
        _row(
            predicate="MEMBER_OF",
            subject_key="person:carol",
            object_key="team:platform",
        )
    )
    store.add(
        _row(
            predicate="MEMBER_OF",
            subject_key="person:bob",
            object_key="team:other",
        )
    )
    reader = OwnersReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"service": "context-engine"}, max_items=10)
    )

    members = {
        (r.candidate.payload["subject_key"], r.candidate.payload["object_key"])
        for r in response.items
        if r.candidate.payload["predicate"] == "MEMBER_OF"
    }
    assert members == {("person:carol", "team:platform")}


def test_new_use_case_readers_docs_reader_returns_document_references_for_scope() -> (
    None
):
    store = InMemoryClaimQueryStore()
    store.set_entity_label(
        pot_id="pot-1", entity_key="document:graph-runbook", labels=("Document",)
    )
    store.add(
        _row(
            predicate="DOCUMENTS",
            subject_key="document:graph-runbook",
            object_key="service:context-engine",
            fact="Graph runbook documents context engine operations",
        )
    )
    reader = DocsReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"service": "context-engine"},
            query="graph runbook",
        )
    )

    assert response.items
    assert (
        response.items[0].candidate.payload["subject_key"] == "document:graph-runbook"
    )


def test_new_use_case_readers_docs_reader_returns_document_sections_and_their_parent() -> (
    None
):
    store = InMemoryClaimQueryStore()
    store.set_entity_label(
        pot_id="pot-1",
        entity_key="docsection:q3-review:capacity",
        labels=("DocumentSection",),
    )
    store.add(
        _row(
            predicate="DOCUMENTS",
            subject_key="docsection:q3-review:capacity",
            object_key="service:context-engine",
            fact="Q3 capacity planning for the context engine",
        )
    )
    store.add(
        _row(
            predicate="SECTION_OF",
            subject_key="docsection:q3-review:capacity",
            object_key="document:q3-review",
            fact="capacity section of the Q3 review",
        )
    )
    reader = DocsReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"service": "context-engine"})
    )

    predicates = {r.candidate.payload["predicate"] for r in response.items}
    # The section is found on its own label, then expanded one hop so the
    # result carries the document it came from.
    assert {"DOCUMENTS", "SECTION_OF"} <= predicates


def test_new_use_case_readers_docs_reader_returns_sections_with_their_chunk_ids() -> (
    None
):
    """An unscoped read is search-then-get in two calls: the section claim
    an import wrote comes back already holding the ids ``resource get``
    takes, so no ``resource list`` hop sits in between (R13)."""
    store = InMemoryClaimQueryStore()
    store.set_entity_label(
        pot_id="pot-1",
        entity_key="docsection:q3-review:capacity",
        labels=("DocumentSection",),
    )
    store.add(
        _row(
            predicate="SECTION_OF",
            subject_key="docsection:q3-review:capacity",
            object_key="document:q3-review",
            fact="capacity planning for Q3, by team",
            source_ref="potpie://res/q3-review/capacity/0000",
        )
    )
    reader = DocsReader(claim_query=store, ranker=RankingService())

    response = reader.read(ReadRequest(pot_id="pot-1", query="capacity planning"))

    assert response.items
    payload = response.items[0].candidate.payload
    assert payload["subject_key"] == "docsection:q3-review:capacity"
    assert payload["chunk_ids"] == ["potpie://res/q3-review/capacity/0000"]


def test_new_use_case_readers_docs_reader_omits_chunk_ids_when_a_claim_has_none() -> (
    None
):
    store = InMemoryClaimQueryStore()
    store.set_entity_label(
        pot_id="pot-1", entity_key="document:plain", labels=("Document",)
    )
    store.add(
        _row(
            predicate="DOCUMENTS",
            subject_key="document:plain",
            object_key="service:context-engine",
            fact="a document with no stored chunks",
        )
    )
    reader = DocsReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"service": "context-engine"})
    )

    assert "chunk_ids" not in response.items[0].candidate.payload


# ---------------------------------------------------------------------------
# DocsReader relevance floor
#
# A KNN returns k rows whether or not any of them answers the query, so a docs
# read without a floor pads its reply to the limit with whatever the corpus
# holds. Measured on the resource corpus before this landed: a database
# incident question returned 12 hits spanning 0.021 of score, all from a cloud
# cost spreadsheet, with the runbook section holding the literal error string
# absent entirely.
#
# Similarities are set explicitly here rather than computed, because the whole
# point is behaviour across a *scale*: real scores on that corpus top out near
# 0.60 and clamp to exactly 0.0 at orthogonal.
# ---------------------------------------------------------------------------


def _scored(row: ClaimRow, similarity: float | None) -> ClaimRow:
    properties = dict(row.properties)
    if similarity is None:
        properties.pop("semantic_similarity", None)
    else:
        properties["semantic_similarity"] = similarity
    return replace(row, properties=properties)


def _doc_label(entity_key: str) -> str | None:
    if entity_key.startswith("document:"):
        return "Document"
    if entity_key.startswith("docsection:"):
        return "DocumentSection"
    return None


class _StubDocClaimQuery:
    """Claim-query stub with per-row control over the stamped similarity.

    Mirrors the one backend behaviour that matters here: a query carries a
    similarity onto every row it returns, and a lookup **by key** does not —
    which is why the reader's one-hop ``SECTION_OF`` expansion arrives
    unscored.
    """

    def __init__(self, rows: Sequence[tuple[ClaimRow, float | None]]) -> None:
        self._rows = list(rows)

    def find_claims(self, filter_) -> list[ClaimRow]:
        out: list[ClaimRow] = []
        for row, similarity in self._rows:
            if filter_.predicate_in and row.predicate not in filter_.predicate_in:
                continue
            if filter_.subject_key_in and row.subject_key not in filter_.subject_key_in:
                continue
            if filter_.object_key_in and row.object_key not in filter_.object_key_in:
                continue
            if (
                filter_.subject_label
                and _doc_label(row.subject_key) != filter_.subject_label
            ):
                continue
            out.append(_scored(row, similarity if filter_.fact_query else None))
        return out

    def entity_labels(self, *, pot_id: str, entity_keys):  # pragma: no cover - unused
        return {}


def _docs_reader(rows: Sequence[tuple[ClaimRow, float | None]]) -> DocsReader:
    return DocsReader(claim_query=_StubDocClaimQuery(rows), ranker=RankingService())


def _documents_row(subject_key: str, fact: str) -> ClaimRow:
    return _row(
        predicate="DOCUMENTS",
        subject_key=subject_key,
        object_key="service:payments-api",
        fact=fact,
    )


def test_docs_reader_relevance_floor_drops_rows_far_below_the_best_match_in_the_pool() -> (
    None
):
    best = _documents_row("docsection:alpha:one", "quarterly capacity forecast")
    near = _documents_row("docsection:alpha:two", "capacity planning notes")
    filler = _documents_row("docsection:beta:one", "vendor invoice totals")
    reader = _docs_reader([(best, 0.60), (near, 0.31), (filler, 0.10)])

    response = reader.read(
        ReadRequest(pot_id="pot-1", query="quarterly capacity forecast")
    )

    # Floor is half of the pool's best (0.60) — 0.31 clears it, 0.10 does not.
    assert [r.candidate.payload["subject_key"] for r in response.items] == [
        "docsection:alpha:one",
        "docsection:alpha:two",
    ]


def test_docs_reader_relevance_floor_keeps_an_exact_lexical_match_below_the_floor() -> (
    None
):
    """The strongest relevance signal is the weakest embedding signal.

    A rare identifier is one token to a reader and noise to a sentence
    embedder, so a verbatim hit survives on its text even when the vector
    channel scored it near zero.
    """
    best = _documents_row("docsection:alpha:one", "connection pooling overview")
    verbatim = _documents_row(
        "docsection:beta:one",
        "raise pool_max_conns when DBConnectionPoolExhausted fires",
    )
    reader = _docs_reader([(best, 0.60), (verbatim, 0.02)])

    response = reader.read(
        ReadRequest(pot_id="pot-1", query="DBConnectionPoolExhausted")
    )

    assert "docsection:beta:one" in {
        r.candidate.payload["subject_key"] for r in response.items
    }


def test_docs_reader_relevance_floor_returns_nothing_when_the_whole_pool_scored_zero() -> (
    None
):
    """A tail of exact zeros is not a weak answer, it is no answer.

    Every row at or past orthogonal clamps to 0.0, so a purely relative
    floor would admit the entire tail on the strength of its own worst
    member.
    """
    rows = [
        (_documents_row(f"docsection:alpha:{i}", f"unrelated section {i}"), 0.0)
        for i in range(3)
    ]
    reader = _docs_reader(rows)

    response = reader.read(ReadRequest(pot_id="pot-1", query="how to make a cake"))

    assert response.items == ()
    assert response.coverage_status == "empty"


def test_docs_reader_relevance_floor_no_query_returns_the_whole_pool() -> None:
    rows = [
        (_documents_row(f"docsection:alpha:{i}", f"section {i}"), None)
        for i in range(3)
    ]
    reader = _docs_reader(rows)

    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"service": "payments-api"})
    )

    assert len(response.items) == 3


"""The one-hop ``SECTION_OF`` expansion is fetched by key, never scored.

The query here deliberately shares no token with either row, so these
exercise the floor rather than the lexical rescue.
"""

_docs_reader_structural_rows_QUERY = "database connection pooling"


def _docs_reader_structural_rows_rows(
    section_similarity: float,
) -> Sequence[tuple[ClaimRow, float | None]]:
    section = _documents_row("docsection:alpha:one", "quarterly capacity forecast")
    structure = _row(
        predicate="SECTION_OF",
        subject_key="docsection:alpha:one",
        object_key="document:alpha",
        fact="capacity forecast section",
        source_ref="potpie://res/alpha/one/0000",
    )
    return [(section, section_similarity), (structure, None)]


def test_docs_reader_structural_rows_kept_when_its_section_cleared_the_floor() -> None:
    """Dropping it would take the section's fetchable chunk ids with it."""
    reader = _docs_reader(_docs_reader_structural_rows_rows(0.60))

    response = reader.read(
        ReadRequest(pot_id="pot-1", query=_docs_reader_structural_rows_QUERY)
    )

    predicates = [r.candidate.payload["predicate"] for r in response.items]
    assert "SECTION_OF" in predicates
    chunk_ids = [
        ref
        for item in response.items
        for ref in item.candidate.payload.get("chunk_ids", [])
    ]
    assert "potpie://res/alpha/one/0000" in chunk_ids


def test_docs_reader_structural_rows_dropped_when_its_section_did_not() -> None:
    reader = _docs_reader(_docs_reader_structural_rows_rows(0.0))

    response = reader.read(
        ReadRequest(pot_id="pot-1", query=_docs_reader_structural_rows_QUERY)
    )

    assert response.items == ()


def test_docs_reader_structural_rows_is_scored_as_its_section_not_as_unknown() -> None:
    """Regression: an unscored row takes the ranker's neutral 0.5 default.

    On a corpus whose real scores top out near 0.60 that puts "never
    compared to the query" above every row that was compared and matched —
    measured, four such rows held the top of a scoped read. It was admitted
    because its section matched, so it is scored the same way.
    """
    reader = _docs_reader(_docs_reader_structural_rows_rows(0.60))

    response = reader.read(
        ReadRequest(pot_id="pot-1", query=_docs_reader_structural_rows_QUERY)
    )

    structural = next(
        item
        for item in response.items
        if item.candidate.payload["predicate"] == "SECTION_OF"
    )
    assert structural.breakdown["semantic_similarity"] == 0.60


# ---------------------------------------------------------------------------
# PriorBugsReader (UC4)
# ---------------------------------------------------------------------------


def _prior_bugs_reader_setup_store() -> InMemoryClaimQueryStore:
    store = InMemoryClaimQueryStore()
    # A worked fix for the symptom in scope
    store.add(
        _row(
            predicate="RESOLVED",
            subject_key="fix:pool-exhaustion-123",
            object_key="bug_pattern:queuepool",
            fact="connection pool exhausted: raise pool size",
            evidence_strength="attested",
            properties={"scope_keys": ["service:auth-svc"]},
        )
    )
    # A failed attempt — should be labeled
    store.add(
        _row(
            predicate="ATTEMPTED_FIX_FAILED",
            subject_key="fix:pool-restart-456",
            object_key="bug_pattern:queuepool",
            fact="connection pool exhausted: restart didn't help",
            evidence_strength="stated",
            properties={"scope_keys": ["service:auth-svc"]},
        )
    )
    # Two verifications boost the worked fix's corroboration
    for src in ("alice", "bob"):
        store.add(
            _row(
                predicate="VERIFIED",
                subject_key=f"person:{src}",
                object_key="fix:pool-exhaustion-123",
                fact=f"{src} verified the fix",
                properties={"outcome": "passed"},
                evidence_strength="attested",
            )
        )
    return store


def test_prior_bugs_reader_worked_fix_ranked_above_failed_attempt() -> None:
    store = _prior_bugs_reader_setup_store()
    reader = PriorBugsReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"services": ["auth-svc"]},
            query="connection pool exhausted",
        )
    )
    top = response.items[0].candidate.payload
    assert top["predicate"] == "RESOLVED"
    assert top["verification_count"] >= 1


def test_prior_bugs_reader_failed_attempt_labeled() -> None:
    store = _prior_bugs_reader_setup_store()
    reader = PriorBugsReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"services": ["auth-svc"]},
            query="connection pool exhausted",
        )
    )
    failed = [
        r for r in response.items if r.candidate.payload["is_attempted_failed_fix"]
    ]
    assert failed


def test_prior_bugs_reader_narrower_scope_hidden_from_unrelated_scope() -> None:
    store = _prior_bugs_reader_setup_store()
    reader = PriorBugsReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"services": ["billing-svc"]},
            query="connection pool",
        )
    )
    assert response.coverage_status == "empty"


def test_prior_bugs_reader_matching_reproduction_expands_to_known_fix() -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="REPRODUCES",
            subject_key="bug_pattern:ambiguous-pot",
            object_key="service:context-engine",
            fact="ambiguous pot scope causes graph read to fail",
            evidence_strength="attested",
        )
    )
    store.add(
        _row(
            predicate="RESOLVED",
            subject_key="fix:explicit-pot",
            object_key="bug_pattern:ambiguous-pot",
            fact="pass --pot or use active pot resolution to fix ambiguous scope",
            evidence_strength="attested",
        )
    )
    reader = PriorBugsReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"service": "context-engine"},
            query="graph read fails ambiguous pot current repo",
            max_items=10,
        )
    )

    predicates = {r.candidate.payload["predicate"] for r in response.items}
    assert {"REPRODUCES", "RESOLVED"} <= predicates


@pytest.mark.parametrize("query", [None, "search index timeout"])
def test_prior_bugs_reader_scoped_bug_survives_other_services_filling_the_limit(
    query: str | None,
) -> None:
    store = InMemoryClaimQueryStore()
    for index in range(60):
        store.add(
            _row(
                predicate="REPRODUCES",
                subject_key=f"bug_pattern:search-{index}",
                object_key="service:search",
                fact=f"search index timeout {index}",
            )
        )
    # Older and a worse match than every search bug, so it ranks past the limit.
    older = _NOW - timedelta(days=30)
    store.add(
        _row(
            predicate="REPRODUCES",
            subject_key="bug_pattern:payments",
            object_key="service:payments",
            fact="payments timeout",
            valid_at=older,
        )
    )
    store.add(
        _row(
            predicate="RESOLVED",
            subject_key="fix:payments",
            object_key="bug_pattern:payments",
            fact="retry the payments call",
            valid_at=older,
        )
    )
    reader = PriorBugsReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"service": "payments"}, query=query)
    )

    assert {r.candidate.payload["subject_key"] for r in response.items} == {
        "bug_pattern:payments",
        "fix:payments",
    }


def test_prior_bugs_reader_section_claims_do_not_crowd_or_leak_into_prior_bugs() -> (
    None
):
    # P9: a dense knowledge/SECTION_OF corpus that shares symptom text with
    # a real bug must neither appear as prior_bugs items nor empty the
    # reader when the bug claim exists.
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="REPRODUCES",
            subject_key="bug_pattern:pool-timeout",
            object_key="service:auth-svc",
            fact="connection pool exhausted under load timeout",
            evidence_strength="attested",
            subgraph="debugging",
            properties={"scope_keys": ["service:auth-svc"]},
        )
    )
    store.add(
        _row(
            predicate="RESOLVED",
            subject_key="fix:pool-timeout",
            object_key="bug_pattern:pool-timeout",
            fact="raise the pool size when connection pool exhausted",
            evidence_strength="attested",
            subgraph="debugging",
        )
    )
    for i in range(40):
        store.add(
            _row(
                predicate="SECTION_OF",
                subject_key=f"docsection:ops-runbook:pool-{i}",
                object_key="document:ops-runbook",
                fact="connection pool exhausted under load timeout",
                evidence_strength="stated",
                subgraph="knowledge",
            )
        )
        store.set_entity_label(
            pot_id="pot-1",
            entity_key=f"docsection:ops-runbook:pool-{i}",
            labels=("Entity", "DocumentSection"),
        )

    reader = PriorBugsReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"services": ["auth-svc"]},
            query="connection pool exhausted under load timeout",
            max_items=8,
        )
    )

    predicates = {r.candidate.payload["predicate"] for r in response.items}
    assert "SECTION_OF" not in predicates
    assert "DOCUMENTS" not in predicates
    assert {"REPRODUCES", "RESOLVED"} & predicates
    assert response.coverage_status != "empty"


"""The reader reports the walk it ran, so a capped depth is visible."""


def _infra_topology_depth_disclosure_store() -> InMemoryClaimQueryStore:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="DEPENDS_ON",
            subject_key="service:web",
            object_key="service:auth",
            fact="web depends on auth",
            evidence_strength="deterministic",
            truth="source_observation",
        )
    )
    return store


def test_infra_topology_depth_disclosure_depth_above_the_maximum_runs_at_the_maximum_and_says_so() -> (
    None
):
    reader = InfraTopologyReader(
        claim_query=_infra_topology_depth_disclosure_store(), ranker=RankingService()
    )
    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"services": ["web"]}, depth=100)
    )
    assert response.meta["requested_depth"] == 100
    assert response.meta["effective_depth"] == 4
    assert response.meta["max_depth"] == 4
    assert response.meta["direction"] == "both"


def test_infra_topology_depth_disclosure_omitted_depth_reports_the_default_walk() -> (
    None
):
    reader = InfraTopologyReader(
        claim_query=_infra_topology_depth_disclosure_store(), ranker=RankingService()
    )
    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"services": ["web"]}, direction="out")
    )
    assert response.meta["requested_depth"] is None
    assert response.meta["effective_depth"] == 2
    assert response.meta["direction"] == "out"


def test_infra_topology_depth_disclosure_reader_bound_is_the_view_contracts_bound() -> (
    None
):
    from potpie_context_engine.core.graph_views import view_depth_bounds

    reader = InfraTopologyReader(
        claim_query=_infra_topology_depth_disclosure_store(), ranker=RankingService()
    )
    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"services": ["web"]}, depth=99)
    )
    assert view_depth_bounds("infra_topology.service_neighborhood") == (
        2,
        response.meta["effective_depth"],
    )


def test_find_claims_limit_keeps_the_newest_claims_not_storage_order() -> None:
    store = InMemoryClaimQueryStore()
    for day, key in ((1, "old"), (30, "newest"), (10, "middle")):
        store.add(
            _row(
                predicate="DECIDED",
                subject_key=f"decision:{key}",
                object_key="service:ledger",
                valid_at=_NOW - timedelta(days=100 - day),
                claim_key=f"claim:{key}",
            )
        )
    rows = store.find_claims(ClaimQueryFilter(pot_id="pot-1", limit=2))
    assert [row.claim_key for row in rows] == ["claim:newest", "claim:middle"]


def test_newest_first_tells_apart_claims_a_microsecond_apart() -> None:
    from potpie_context_engine.adapters.outbound.graph.canonical_claim_query import (
        newest_first,
    )

    # Far from 1970, so float timestamps of these two instants are equal.
    base = datetime(3000, 1, 1, tzinfo=timezone.utc)
    older = _row(
        predicate="DECIDED",
        subject_key="decision:b",
        object_key="service:x",
        valid_at=base,
        claim_key="claim:a-older",
    )
    newer = replace(
        older, valid_at=base + timedelta(microseconds=1), claim_key="claim:b-newer"
    )
    assert newest_first([older, newer])[0].claim_key == "claim:b-newer"


def test_query_ties_between_keyless_claims_break_on_their_triple() -> None:
    store = InMemoryClaimQueryStore()
    for subject in ("decision:z", "decision:a"):
        row = _row(
            predicate="DECIDED",
            subject_key=subject,
            object_key="service:ledger",
            fact="use postgres for ledger storage",
        )
        store.add(replace(row, claim_key=None))
    rows = store.find_claims(
        ClaimQueryFilter(pot_id="pot-1", fact_query="postgres ledger", limit=1)
    )
    assert [row.subject_key for row in rows] == ["decision:a"]


def test_query_ties_tell_apart_keyless_triples_that_join_to_the_same_text() -> None:
    store = InMemoryClaimQueryStore()
    for subject, obj in (("entity:a:b", "c"), ("entity:a", "b:c")):
        row = _row(
            predicate="DECIDED",
            subject_key=subject,
            object_key=obj,
            fact="use postgres for ledger storage",
        )
        store.add(replace(row, claim_key=None))
    rows = store.find_claims(
        ClaimQueryFilter(pot_id="pot-1", fact_query="postgres ledger", limit=1)
    )
    assert [row.subject_key for row in rows] == ["entity:a"]


def test_prior_bugs_reader_lists_verification_outcomes_newest_first() -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="RESOLVED",
            subject_key="fix:pool-size",
            object_key="bug_pattern:queuepool",
            fact="raise pool size",
        )
    )
    # Stored oldest first, so storage order and time order disagree.
    for hours, fact in ((5, "check passed"), (1, "check failed")):
        store.add(
            _row(
                predicate="VERIFIED",
                subject_key=f"verification:{hours}",
                object_key="fix:pool-size",
                fact=fact,
                valid_at=_NOW - timedelta(hours=hours),
            )
        )
    from potpie_context_engine.application.readers.prior_bugs import (
        _verification_outcomes,
    )

    outcomes = _verification_outcomes(store.rows, entity_details={})
    facts = [item["fact"] for item in outcomes["fix:pool-size"]["items"]]
    assert facts == ["check failed", "check passed"]

    # Far from 1970 a float timestamp cannot tell these apart.
    far = datetime(3000, 1, 1, tzinfo=timezone.utc)
    rows = [
        _row(
            predicate="VERIFIED",
            subject_key=f"verification:{fact}",
            object_key="fix:pool-size",
            fact=fact,
            valid_at=far + timedelta(microseconds=offset),
        )
        for offset, fact in ((0, "earlier"), (1, "later"))
    ]
    outcomes = _verification_outcomes(rows, entity_details={})
    facts = [item["fact"] for item in outcomes["fix:pool-size"]["items"]]
    assert facts == ["later", "earlier"]


def test_newest_first_puts_undated_last_and_compares_offsets_as_instants() -> None:
    from potpie_context_engine.adapters.outbound.graph.canonical_claim_query import (
        newest_first,
    )

    base = _row(predicate="DECIDED", subject_key="decision:x", object_key="service:y")
    utc = replace(
        base,
        claim_key="claim:utc",
        valid_at=datetime(2026, 5, 1, 5, tzinfo=timezone.utc),
    )
    ist = replace(
        base,
        claim_key="claim:ist",
        valid_at=datetime.fromisoformat("2026-05-01T09:00:00+05:30"),
    )
    undated = replace(base, claim_key="claim:none", valid_at=None)
    # 09:00+05:30 is 03:30Z, older than 05:00Z.
    assert [r.claim_key for r in newest_first([undated, ist, utc])] == [
        "claim:utc",
        "claim:ist",
        "claim:none",
    ]


def test_query_ties_between_incarnations_of_one_claim_break_on_record_id() -> None:
    store = InMemoryClaimQueryStore()
    row = _row(
        predicate="DECIDED",
        subject_key="decision:a",
        object_key="service:ledger",
        fact="use postgres for ledger storage",
    )
    for record_id in ("rec:b", "rec:a"):
        store.add(replace(row, record_id=record_id))
    rows = store.find_claims(
        ClaimQueryFilter(pot_id="pot-1", fact_query="postgres ledger", limit=1)
    )
    assert [r.record_id for r in rows] == ["rec:a"]


def test_claim_corroboration_counts_one_document_once() -> None:
    row = replace(
        _row(predicate="SECTION_OF", subject_key="section:a", object_key="doc:a"),
        source_ref=None,
        source_refs=(
            "potpie://res/runbook/intro/0000",
            "potpie://res/runbook/intro/0001 ",
            "potpie://res/runbook/setup/0000",
            "pr:7",
            " pr:7",
        ),
    )
    assert claim_corroboration(row) == 2


def test_decisions_reader_ranks_an_expired_claim_below_a_current_one() -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        replace(
            _row(
                predicate="DECIDED",
                subject_key="decision:a-expired",
                object_key="service:ledger",
                evidence_strength="deterministic",
            ),
            valid_until=_NOW - timedelta(hours=1),
        )
    )
    store.add(
        _row(
            predicate="DECIDED",
            subject_key="decision:b-current",
            object_key="service:ledger",
            evidence_strength="stated",
        )
    )
    reader = DecisionsReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"service": "ledger"},
            include_invalidated=True,
            max_items=10,
        )
    )
    keys = [r.candidate.payload["subject_key"] for r in response.items]
    assert keys == ["decision:b-current", "decision:a-expired"]


def test_timeline_reader_ranks_a_doubtful_activity_below_a_confident_one() -> None:
    store = InMemoryClaimQueryStore()
    for pr, confidence in ((1, 0.1), (2, None)):
        store.add(
            replace(
                _row(
                    predicate="MENTIONS",
                    subject_key=f"activity:github:pr:{pr}",
                    object_key="service:users-svc",
                    valid_at=_NOW - timedelta(hours=2),
                ),
                confidence=confidence,
            )
        )
    reader = TimelineReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"services": ["users-svc"]}, max_items=10)
    )
    assert response.items[0].candidate.candidate_key.endswith("pr:2")


def test_timeline_reader_drops_undated_events_for_either_window_end() -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        replace(
            _row(
                predicate="MENTIONS",
                subject_key="activity:github:pr:7",
                object_key="service:users-svc",
                fact="activity:github:pr:7 mentions service:users-svc",
            ),
            valid_at=None,
        )
    )
    reader = TimelineReader(claim_query=store, ranker=RankingService())
    scope = {"services": ["users-svc"]}

    since = reader.read(ReadRequest(pot_id="pot-1", scope=scope, since=_NOW))
    until = reader.read(ReadRequest(pot_id="pot-1", scope=scope, until=_NOW))

    assert since.items == until.items == ()


def test_timeline_reader_keeps_an_undated_scope_edge_of_an_activity_in_the_window() -> (
    None
):
    store = InMemoryClaimQueryStore()
    store.add(
        replace(
            _row(
                predicate="MENTIONS",
                subject_key="activity:github:pr:7",
                object_key="service:users-svc",
            ),
            valid_at=None,
        )
    )
    store.add(
        _row(
            predicate="TOUCHED",
            subject_key="activity:github:pr:7",
            object_key="repo:acme/api",
            valid_at=_NOW - timedelta(hours=2),
        )
    )
    reader = TimelineReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"services": ["users-svc"]}, until=_NOW)
    )

    assert [r.candidate.payload["activity_key"] for r in response.items] == [
        "activity:github:pr:7"
    ]


def test_decisions_reader_query_drops_far_rows_and_reports_coverage_by_match() -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="DECIDED",
            subject_key="decision:postgres",
            object_key="service:ledger",
            fact="use postgres for ledger storage",
        )
    )
    store.add(
        _row(
            predicate="DECIDED",
            subject_key="decision:react",
            object_key="service:ledger",
            fact="frontend adopts react hooks",
        )
    )
    reader = DecisionsReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(pot_id="pot-1", query="postgres ledger storage", max_items=12)
    )

    keys = [r.candidate.payload["subject_key"] for r in response.items]
    assert keys == ["decision:postgres"]
    assert response.coverage_status == "complete"
    assert response.meta["best_similarity"] > 0.5


def test_keep_relevant_rows_does_not_bring_back_a_cut_decision_through_a_neighbour() -> (
    None
):
    rows = [
        _scored(
            _row(
                predicate="DECIDED",
                subject_key="decision:a",
                object_key="service:ledger",
            ),
            0.9,
        ),
        _scored(
            _row(
                predicate="AUTHORED_BY",
                subject_key="decision:a",
                object_key="person:alice",
            ),
            None,
        ),
        _scored(
            _row(
                predicate="DECIDED", subject_key="decision:b", object_key="service:web"
            ),
            0.1,
        ),
        # Shares alice with decision:a, but belongs to the decision that was cut.
        _scored(
            _row(
                predicate="AUTHORED_BY",
                subject_key="decision:b",
                object_key="person:alice",
            ),
            None,
        ),
        _scored(
            _row(predicate="AFFECTS", subject_key="decision:b", object_key="team:web"),
            None,
        ),
    ]
    kept = keep_relevant_rows(
        rows, ReadRequest(pot_id="pot-1", query="ledger database")
    )
    assert [(r.subject_key, r.object_key) for r in kept] == [
        ("decision:a", "service:ledger"),
        ("decision:a", "person:alice"),
    ]


def test_hashing_embedder_scores_on_unrelated_text_are_not_complete() -> None:
    from potpie_context_engine.adapters.outbound.intelligence.local_embedder import (
        HashingEmbedder,
    )

    store = InMemoryClaimQueryStore(embedder=HashingEmbedder())
    for key, fact in (
        ("tabs", "always use tabs in Makefiles"),
        ("button", "the primary button colour is blue"),
        ("friday", "no deploys on Friday afternoons"),
        ("composition", "prefer composition over inheritance"),
    ):
        store.add(
            _row(
                predicate="DECIDED",
                subject_key=f"decision:{key}",
                object_key="service:ledger",
                fact=fact,
            )
        )
    reader = DecisionsReader(claim_query=store, ranker=RankingService())
    request = ReadRequest(
        pot_id="pot-1", query="how do we rotate kafka consumer offsets", max_items=12
    )

    assert reader.read(request).coverage_status == "sparse"

    store.add(
        _row(
            predicate="DECIDED",
            subject_key="decision:offsets",
            object_key="service:ledger",
            fact="rotate kafka consumer offsets with the reset tool",
        )
    )
    response = reader.read(request)
    assert response.coverage_status == "complete"
    assert response.items[0].candidate.payload["subject_key"] == "decision:offsets"


def test_owners_reader_query_drops_a_far_owner() -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="OWNED_BY",
            subject_key="service:ledger",
            object_key="person:alice",
            fact="alice owns the ledger database",
        )
    )
    store.add(
        _row(
            predicate="OWNED_BY",
            subject_key="service:web",
            object_key="person:bob",
            fact="bob maintains frontend button colours",
        )
    )
    reader = OwnersReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(pot_id="pot-1", query="ledger database", max_items=10)
    )
    assert [r.candidate.payload["subject_key"] for r in response.items] == [
        "service:ledger"
    ]


def test_features_reader_query_drops_a_far_feature() -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="PROVIDES",
            subject_key="service:search-api",
            object_key="feature:search",
            fact="full text search over documents",
        )
    )
    store.add(
        _row(
            predicate="PROVIDES",
            subject_key="service:billing",
            object_key="feature:invoices",
            fact="monthly invoice emails",
        )
    )
    reader = FeaturesReader(claim_query=store, ranker=RankingService())
    response = reader.read(
        ReadRequest(pot_id="pot-1", query="full text search", max_items=10)
    )
    assert [r.candidate.payload["object_key"] for r in response.items] == [
        "feature:search"
    ]


def test_decisions_reader_scoped_query_finds_the_answer_in_a_sibling_record() -> None:
    store = InMemoryClaimQueryStore()
    for predicate, subject, obj, fact in (
        ("AFFECTS", "decision:db", "service:ledger", "database upgrade"),
        ("DECIDED", "decision:db", "repo:acme/api", "use postgres"),
        ("AFFECTS", "decision:ui", "service:ledger", "frontend colours"),
        ("DECIDED", "decision:ui", "repo:acme/web", "adopt react"),
    ):
        store.add(
            _row(predicate=predicate, subject_key=subject, object_key=obj, fact=fact)
        )
    reader = DecisionsReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(pot_id="pot-1", scope={"services": ["ledger"]}, query="postgres")
    )

    # The scoped link holds no query word; the decision's other record does.
    assert sorted(
        (r.candidate.payload["subject_key"], r.candidate.payload["object_key"])
        for r in response.items
    ) == [("decision:db", "repo:acme/api"), ("decision:db", "service:ledger")]
    assert response.coverage_status == "complete"


def test_owners_reader_scoped_query_keeps_the_teams_of_owners_that_match() -> None:
    store = InMemoryClaimQueryStore()
    for predicate, subject, obj, fact in (
        ("OWNED_BY", "service:ledger", "person:alice", "alice runs the ledger"),
        ("MEMBER_OF", "person:alice", "team:payments", "alice is in payments"),
        ("OWNED_BY", "service:ledger", "team:ops", "ops is on call for the ledger"),
        ("MEMBER_OF", "person:carol", "team:ops", "carol is in ops"),
        ("OWNED_BY", "service:ledger", "person:bob", "bob picks button colours"),
        ("MEMBER_OF", "person:bob", "team:web", "bob is in web"),
        ("OWNED_BY", "service:ledger", "team:design", "design reviews mockups"),
        ("MEMBER_OF", "person:dan", "team:design", "dan is in design"),
    ):
        store.add(
            _row(predicate=predicate, subject_key=subject, object_key=obj, fact=fact)
        )
    reader = OwnersReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"services": ["ledger"]},
            query="ledger",
            max_items=12,
        )
    )

    assert sorted(
        (r.candidate.payload["subject_key"], r.candidate.payload["object_key"])
        for r in response.items
    ) == [
        ("person:alice", "team:payments"),
        ("person:carol", "team:ops"),
        ("service:ledger", "person:alice"),
        ("service:ledger", "team:ops"),
    ]


def test_features_reader_scoped_query_keeps_where_a_matching_feature_lives() -> None:
    store = InMemoryClaimQueryStore()
    for predicate, subject, obj, fact in (
        ("PROVIDES", "service:ledger", "feature:billing", "ledger provides billing"),
        ("IMPLEMENTED_IN", "feature:billing", "repo:acme/api", "billing code"),
        ("PROVIDES", "service:ledger", "feature:export", "csv downloads"),
        ("IMPLEMENTED_IN", "feature:export", "repo:acme/export", "export code"),
    ):
        store.add(
            _row(predicate=predicate, subject_key=subject, object_key=obj, fact=fact)
        )
    reader = FeaturesReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"services": ["ledger"]},
            query="ledger",
            max_items=12,
        )
    )

    assert sorted(
        (r.candidate.payload["subject_key"], r.candidate.payload["object_key"])
        for r in response.items
    ) == [
        ("feature:billing", "repo:acme/api"),
        ("service:ledger", "feature:billing"),
    ]


@pytest.mark.parametrize("fact", ("Use Postgres", "Use Postgres."))
def test_decisions_reader_word_match_ignores_punctuation(fact: str) -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="DECIDED",
            subject_key="decision:db",
            object_key="service:ledger",
            fact=fact,
        )
    )
    store.add(
        _row(
            predicate="DECIDED",
            subject_key="decision:ui",
            object_key="service:ledger",
            fact="adopt react hooks",
        )
    )
    reader = DecisionsReader(claim_query=store, ranker=RankingService())

    response = reader.read(ReadRequest(pot_id="pot-1", query="postgres"))

    assert [r.candidate.payload["subject_key"] for r in response.items] == [
        "decision:db"
    ]
    assert response.coverage_status == "complete"


def test_scoring_metadata_is_not_searchable_claim_text() -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="POLICY_APPLIES_TO",
            subject_key="policy:black",
            object_key="scope:any",
            fact="prefer black formatting",
        )
    )
    reader = CodingPreferencesReader(claim_query=store, ranker=RankingService())

    response = reader.read(ReadRequest(pot_id="pot-1", query="lexical"))

    assert response.items == ()


def test_decisions_reader_treats_a_lexical_fallback_as_lexical() -> None:
    class _BrokenEmbedder:
        def embed(self, text: str) -> list[float]:
            raise RuntimeError("model unavailable")

    store = InMemoryClaimQueryStore(embedder=_BrokenEmbedder())  # type: ignore[arg-type]
    store.add(
        _row(
            predicate="DECIDED",
            subject_key="decision:tooltip",
            object_key="service:web",
            fact="the tooltip uses blue lettering",
        )
    )
    reader = DecisionsReader(claim_query=store, ranker=RankingService())

    response = reader.read(ReadRequest(pot_id="pot-1", query="the"))

    assert response.coverage_status != "complete"


@pytest.mark.parametrize(
    "query", ("does the payment endpoint allow retries", "the", "how do")
)
def test_decisions_reader_does_not_report_a_filler_word_overlap_as_complete(
    query: str,
) -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="DECIDED",
            subject_key="decision:tooltip",
            object_key="service:web",
            fact="the tooltip uses blue lettering",
        )
    )
    reader = DecisionsReader(claim_query=store, ranker=RankingService())

    response = reader.read(ReadRequest(pot_id="pot-1", query=query))

    assert response.coverage_status != "complete"


def test_prior_bugs_reader_keeps_a_matching_fix_whose_symptom_scored_low() -> None:
    store = InMemoryClaimQueryStore()
    store.add(
        _row(
            predicate="REPRODUCES",
            subject_key="bug_pattern:queuepool",
            object_key="service:auth-svc",
            fact="login hangs under load",
        )
    )
    store.add(
        _row(
            predicate="RESOLVED",
            subject_key="fix:pool-size",
            object_key="bug_pattern:queuepool",
            fact="connection pool exhausted: raise pool size",
        )
    )
    # A close match for another service must not raise the floor for this one.
    store.add(
        _row(
            predicate="REPRODUCES",
            subject_key="bug_pattern:other",
            object_key="service:billing",
            fact="connection pool exhausted raise pool size billing",
        )
    )
    reader = PriorBugsReader(claim_query=store, ranker=RankingService())

    response = reader.read(
        ReadRequest(
            pot_id="pot-1",
            scope={"services": ["auth-svc"]},
            query="connection pool exhausted raise pool size",
        )
    )

    keys = [r.candidate.payload["subject_key"] for r in response.items]
    assert "fix:pool-size" in keys
    assert "bug_pattern:other" not in keys


def test_coverage_honours_the_callers_threshold() -> None:
    weak_match = RankedItem(
        candidate=Candidate(candidate_key="c", payload={}, semantic_similarity=0.02),
        score=0.3,
        breakdown={},
    )
    req = ReadRequest(pot_id="pot-1", query="ledger storage", query_threshold=0.01)
    # A calibrated embedder, so only the threshold decides.
    assert (
        coverage_status_for(items=[weak_match], req=req, calibrated=True) == "complete"
    )
    default = ReadRequest(pot_id="pot-1", query="ledger storage")
    assert (
        coverage_status_for(items=[weak_match], req=default, calibrated=True)
        == "sparse"
    )
