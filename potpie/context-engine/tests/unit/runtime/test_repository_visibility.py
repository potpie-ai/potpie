"""Knowledge known only from repositories the host hides is left out of reads."""

import pytest

from potpie_context_engine.core.ports.claim_query import ClaimQueryFilter
from potpie_context_engine.core.runtime import build_graph_runtime
from potpie_context_engine.testing import (
    InMemoryGraphInboxStore,
    InMemoryGraphPlanStore,
    build_test_backend,
)

pytestmark = pytest.mark.unit

POT = "pot"
REPO_A = "github.com/acme/a"
REPO_B = "github.com/acme/b"
KEYS = ("service:a", "service:b", "service:c", "service:d")


class _Host:
    """The embedding host's answers for the running request."""

    def __init__(self) -> None:
        self.source: str | None = None
        self.hidden: list[str] = []
        stores = (
            build_test_backend(),
            InMemoryGraphPlanStore(),
            InMemoryGraphInboxStore(),
        )
        self.runtime = build_graph_runtime(
            *stores,
            source_repository=lambda pot_id: self.source,
            hidden_repositories=lambda pot_id: self.hidden,
        )
        # The same pot as a host served it before repositories were recorded.
        self.before = build_graph_runtime(*stores)

    def write(
        self, source: str | None, object_: str, runtime=None, **properties
    ) -> None:
        self.source = source
        runtime = runtime or self.runtime
        operation = {
            "op": "link_entities",
            "subgraph": "infra_topology",
            "subject": {"key": "service:a", "type": "Service"},
            "predicate": "DEPENDS_ON",
            "object": {"key": object_, "type": "Service"},
            "truth": "source_observation",
            "evidence": [{"source_ref": "repo:manifest"}],
            "description": f"service:a depends on {object_}",
        }
        if properties:
            operation["properties"] = properties
        proposal = runtime.propose({"operations": [operation]}, pot_id=POT)
        assert proposal.ok, proposal
        assert runtime.commit(proposal.plan_id, pot_id=POT, verify=True).ok

    def seen(self, *hidden: str) -> tuple[set[str], set[str], set[str]]:
        """What a reader gets: claim objects, entities, neighbourhood nodes."""
        self.hidden = list(hidden)
        backend = self.runtime.backend
        claims = backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
        entities = backend.claim_query.entity_properties_many(
            pot_id=POT, entity_keys=KEYS
        )
        labels = backend.claim_query.entity_labels(pot_id=POT, entity_keys=KEYS)
        around = backend.inspection.neighborhood(pot_id=POT, entity_key="service:a")
        assert {key for key, value in entities.items() if value} == set(labels)
        assert {edge.to_key for edge in around.edges} <= {n.key for n in around.nodes}
        return (
            {row.object_key for row in claims},
            set(labels),
            {node.key for node in around.nodes},
        )


def test_reads_leave_out_what_is_known_only_from_hidden_repositories():
    host = _Host()
    # a→b is known from both repositories (given in two spellings), a→c from B
    # only. The payload's own claim to another repository is not believed.
    host.write("https://github.com/acme/a.git", "service:b")
    host.write("git@github.com:acme/b.git", "service:b")
    host.write(REPO_B, "service:c", prov_repositories=["github.com/other/repo"])

    known = {"service:a", "service:b", "service:c"}
    everything = ({"service:b", "service:c"}, known, known)
    assert host.seen() == everything
    assert host.seen(REPO_A) == everything
    assert host.seen("github.com/other/repo") == everything
    assert host.seen(REPO_B) == (
        {"service:b"},
        {"service:a", "service:b"},
        {"service:a", "service:b"},
    )
    assert host.seen(REPO_A, REPO_B) == (set(), set(), set())


def test_a_write_extends_hidden_knowledge_instead_of_duplicating_it():
    host = _Host()
    host.write(REPO_A, "service:b")
    host.hidden = [REPO_A]
    # Written again while hidden, from another repository: the same claim
    # gains that repository and becomes visible, and nothing is duplicated.
    host.write(REPO_B, "service:b")

    assert host.seen(REPO_A)[0] == {"service:b"}
    claims = host.runtime.backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
    assert len(claims) == 1
    assert claims[0].properties["prov_repositories"] == [REPO_A, REPO_B]


def test_knowledge_also_known_outside_repositories_is_never_hidden():
    host = _Host()
    # b: from a repository, then again by a write tied to none (a person's
    # note). c: stored before repositories were recorded, then from the
    # repository. d: only ever written with no repository. A later write from
    # the repository must not make any of them hideable.
    host.write(REPO_A, "service:b")
    host.write(None, "service:b")
    host.write(REPO_A, "service:c", runtime=host.before)
    host.write(None, "service:d")
    for known in ("service:b", "service:c", "service:d"):
        host.write(REPO_A, known)

    assert host.seen(REPO_A) == (
        {"service:b", "service:c", "service:d"},
        {"service:a", *KEYS[1:], "service:d"},
        {"service:a", *KEYS[1:], "service:d"},
    )
