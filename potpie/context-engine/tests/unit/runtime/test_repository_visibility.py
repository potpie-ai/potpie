"""Reads that filter show only knowledge every source of which the host allows."""

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from potpie_context_engine.adapters.outbound.graph.local_commit_mirror import (
    LocalCommitMirror,
)
from potpie_context_engine.adapters.outbound.graph.local_rollback_previews import (
    LocalRollbackPreviews,
)
from potpie_context_engine.adapters.outbound.graph.plan_stores.local_sqlite import (
    LocalSqliteGraphPlanStore,
)
from potpie_context_engine.api import protocols_definition
from potpie_context_engine.core.definition import DEFAULT_GRAPH_DEFINITION
from potpie_context_engine.core.graph_journal import CommitReceipt, journal_json
from potpie_context_engine.core.graph_plans import GraphMutationPlanRecord
from potpie_context_engine.core.ports.claim_query import (
    AllowedSources,
    ClaimQueryFilter,
)
from potpie_context_engine.core.protocols import protocol_entity
from potpie_context_engine.core.repository_visibility import (
    NoteAuthor,
    is_hidden,
    noting_sources,
    plan_hidden,
    provenance_of,
    visible_receipt,
)
from potpie_context_engine.core.runtime import (
    build_graph_runtime,
    build_graph_runtime_with_sources,
)
from potpie_context_engine.testing import (
    InMemoryGraphInboxStore,
    InMemoryGraphPlanStore,
    build_test_backend,
)

from tests.protocol_fixture import FIXTURE

pytestmark = pytest.mark.unit

POT = "pot"
REPO_A = "github.com/acme/a"
REPO_B = "github.com/acme/b"
REPO_C = "github.com/acme/c"
KEYS = ("service:a", "service:b", "service:c", "service:d")


async def _allow(pot_id: str, access: str) -> None:
    return None


class _Host:
    """The embedding host's answers for the running request."""

    def __init__(
        self,
        commit_mirror=None,
        plan_store=None,
        definition=DEFAULT_GRAPH_DEFINITION,
    ) -> None:
        self.source: str | None = None
        self.source_id: int | None = None
        # ``None`` from both: the read is not filtered.
        self.allowed: list[str] | None = None
        self.allowed_ids: list[int] | None = None
        # Repositories removed from the pot.
        self.hidden: list[str] | None = None
        # Who wrote a note: a write tied to no source.
        self.author: NoteAuthor | None = None
        # Who reads, when notes are their authors' own, and whether the read
        # feeds new work.
        self.viewer: str | None = None
        self.reuse = False
        # Sources the reader may not open that opened some predicates to them.
        self.opened: list | None = None
        self.stores = stores = (
            build_test_backend(),
            plan_store or InMemoryGraphPlanStore(),
            InMemoryGraphInboxStore(),
        )
        self.runtime = build_graph_runtime_with_sources(
            *stores,
            source_repository=lambda pot_id: self.source,
            allowed_repositories=lambda pot_id: self.allowed,
            source_id=lambda pot_id: self.source_id,
            allowed_source_ids=lambda pot_id: self.allowed_ids,
            hidden_repositories=lambda pot_id: self.hidden,
            note_author=lambda pot_id: self.author,
            viewer=lambda pot_id: self.viewer,
            reuse=lambda pot_id: self.reuse,
            opened=lambda pot_id: self.opened,
            commit_mirror=commit_mirror,
            commit_authorize=_allow,
            definition=definition,
        )
        # The same pot as a host served it before repositories were recorded.
        self.before = build_graph_runtime_with_sources(*stores)

    def write(
        self,
        source: str | None,
        object_: str,
        runtime=None,
        subject: str = "service:a",
        name: str | None = None,
        source_id: int | None = None,
        **properties,
    ) -> None:
        self.source = source
        self.source_id = source_id
        runtime = runtime or self.runtime
        operation = {
            "op": "link_entities",
            "subgraph": "infra_topology",
            "subject": {"key": subject, "type": "Service"},
            "predicate": "DEPENDS_ON",
            "object": {"key": object_, "type": "Service"},
            "truth": "source_observation",
            "evidence": [{"source_ref": "repo:manifest"}],
            "description": f"{subject} depends on {object_}",
        }
        if name:
            operation["object"]["name"] = name
        if properties:
            operation["properties"] = properties
        proposal = runtime.propose({"operations": [operation]}, pot_id=POT)
        assert proposal.ok, proposal
        assert runtime.commit(proposal.plan_id, pot_id=POT, verify=True).ok

    def seen(
        self, names: list[str] | None = None, ids: list[int] | None = None
    ) -> tuple[set[str], set[str], set[str]]:
        """What a reader allowed ``names`` and ``ids`` gets: claim objects,
        entities, neighbourhood nodes."""
        self.allowed = names
        self.allowed_ids = ids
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


def test_reads_show_only_what_allowed_repositories_alone_know():
    host = _Host()
    # a→b is known from both repositories (given in two spellings), a→c from B
    # only. The payload's own claim to another repository is not believed.
    host.write("https://github.com/acme/a.git", "service:b")
    host.write("git@github.com:acme/b.git", "service:b")
    host.write(REPO_B, "service:c", prov_repositories=["github.com/other/repo"])

    known = {"service:a", "service:b", "service:c"}
    everything = ({"service:b", "service:c"}, known, known)
    assert host.seen() == everything
    assert host.seen(["git@github.com:acme/a.git", REPO_B]) == everything
    # What A also knows is hidden from a reader allowed only B: a and a→b.
    assert host.seen([REPO_B]) == ({"service:c"},) * 3
    assert host.seen([REPO_A]) == (set(), set(), set())
    assert host.seen(["github.com/other/repo"]) == (set(), set(), set())
    assert host.seen([]) == (set(), set(), set())


def test_each_kind_of_provenance_survives_storage_and_retrieval():
    host = _Host()

    def stored() -> dict:
        host.allowed = host.allowed_ids = None
        claims = host.runtime.backend.claim_query.find_claims(
            ClaimQueryFilter(pot_id=POT)
        )
        entities = host.runtime.backend.claim_query.entity_properties_many(
            pot_id=POT, entity_keys=(*KEYS, "service:e", "service:x")
        )
        return {
            **{row.object_key: provenance_of(row.properties) for row in claims},
            **{f"entity {k}": provenance_of(v) for k, v in entities.items() if v},
        }

    # b: one fact from two sources. c: a note from a run that recorded every
    # source it used, then one from a partially tracked run. d: an untagged
    # import. e: stored before anything was recorded, then a write whose
    # author the host does not name.
    host.write(None, "service:b", source_id=5)
    host.write(REPO_A, "service:b", source_id=9)
    host.author = NoteAuthor("alice", complete=True)
    host.write(None, "service:c")
    assert stored()["service:c"].complete
    host.author = NoteAuthor("bob")
    host.write(None, "service:c")
    host.author = None
    host.write(REPO_A, "service:d")
    host.write(None, "service:e", runtime=host.before, subject="service:x")
    host.write(None, "service:e", subject="service:x")
    # A complete note does not undo a partial one, and a note on an import
    # keeps the import's sources.
    host.author = NoteAuthor("alice", complete=True)
    host.write(None, "service:c")
    host.write(None, "service:b")

    found = stored()
    assert found["service:b"].kind == "import"
    assert found["service:b"].source_ids == (5, 9)
    assert found["service:b"].authors == ("alice",)
    assert (found["service:c"].kind, found["service:c"].authors) == (
        "note",
        ("alice", "bob"),
    )
    assert not found["service:c"].complete
    assert found["service:c"].source_ids == ()
    assert found["service:d"].kind == "untagged_import"
    assert found["service:e"].kind == "legacy_note"
    assert found["entity service:x"].kind == "legacy_note"
    # service:a is the subject of all but e: every source and author that
    # touched it, and still partial.
    assert found["entity service:a"].source_ids == (5, 9)
    assert found["entity service:a"].authors == ("alice", "bob")
    assert (
        host.runtime.backend.claim_query.entity_properties_many(
            pot_id=POT, entity_keys=("service:a",)
        )["service:a"]["prov_partial"]
        is True
    )
    # A reader allowed 5 alone sees neither b nor a; one allowed both sees b.
    # Naming sources by id hides the untagged import even with its
    # repository allowed; notes and legacy notes stay shown.
    notes = {"service:c", "service:e"}
    assert host.seen([REPO_A], [5])[0] == notes
    assert host.seen([REPO_A], [5, 9])[0] == notes | {"service:b"}
    assert host.seen([REPO_A], [])[0] == notes
    host.allowed, host.allowed_ids = [REPO_A], None
    assert "service:d" in {
        row.object_key
        for row in host.runtime.backend.claim_query.find_claims(
            ClaimQueryFilter(pot_id=POT)
        )
    }
    for bad in (NoteAuthor(""), NoteAuthor("a,b"), NoteAuthor('a"'), "alice"):
        host.author = bad
        with pytest.raises(ValueError):
            host.write(None, "service:c")


def test_notes_their_authors_own_show_only_to_them_in_graph_and_history():
    host = _Host()
    host.write(None, "service:old", runtime=host.before, subject="service:x")
    host.author = NoteAuthor("alice")
    host.write(None, "service:alices", subject="service:x")
    host.author = NoteAuthor("bob")
    host.write(None, "service:bobs", subject="service:y")
    host.author = None
    host.write(None, "service:imported", source_id=5, subject="service:z")
    plans = {
        plan.note_author or plan.source_id or "legacy": plan.plan_id
        for plan in host.runtime.plan_store.list(pot_id=POT)
    }

    def history(viewer):
        host.viewer = viewer
        return {
            entry.id
            for entry in host.runtime.history(pot_id=POT, include_claims=False).entries
        }

    everyone = {"service:old", "service:alices", "service:bobs", "service:imported"}
    # Off (no viewer), every note shows as before.
    assert host.seen(ids=[5])[0] == everyone
    # On, a note shows to its verified author alone; one stored before authors
    # were recorded shows to no one. Imports are judged by their sources.
    host.viewer = "alice"
    assert host.seen(ids=[5])[0] == {"service:alices", "service:imported"}
    host.viewer = "carol"
    assert host.seen(ids=[5])[0] == {"service:imported"}
    assert history("alice") == {plans["alice"], plans[5]}
    assert history("bob") == {plans["bob"], plans[5]}
    # Another author's plan answers as one that does not exist.
    host.viewer = "alice"
    assert host.runtime.commit_status(plans["bob"], pot_id=POT).status == "not_found"
    assert (
        host.runtime.verify_commit(plans["bob"], pot_id=POT).status == "not_committed"
    )
    assert host.runtime.commit_status(plans["alice"], pot_id=POT).status != "not_found"
    # Read to feed a new turn, a note from a partially tracked run stays in
    # its author's archive; one from a run that recorded everything is reused.
    host.author = NoteAuthor("alice", complete=True)
    host.write(None, "service:complete", subject="service:w")
    host.viewer, host.reuse = "alice", True
    assert host.seen(ids=[5])[0] == {"service:complete", "service:imported"}
    host.reuse = False
    assert host.seen(ids=[5])[0] == {
        "service:alices",
        "service:complete",
        "service:imported",
    }


def test_a_repository_removed_from_the_pot_is_hidden_until_it_is_added_back():
    host = _Host()
    host.write(REPO_A, "service:b")
    host.write(REPO_B, "service:c")
    host.write(None, "service:d")

    # Removed, with no allow list: everything else is shown; with one, the
    # removal wins over it. service:a is known from A too.
    host.hidden = [REPO_A]
    assert host.seen() == ({"service:c", "service:d"},) * 3
    assert host.seen([REPO_A, REPO_B])[0] == {"service:c", "service:d"}
    # Added back: shown again, nothing was deleted.
    host.hidden = None
    assert host.seen()[0] == {"service:b", "service:c", "service:d"}


def test_a_write_extends_knowledge_a_reader_may_not_see_instead_of_duplicating_it():
    host = _Host()
    host.write(REPO_A, "service:b")
    host.allowed = [REPO_B]
    # Written again while A is not allowed, from B: the same claim gains B,
    # and nothing is duplicated. It stays hidden from a reader allowed B
    # alone, as A knows it too.
    host.write(REPO_B, "service:b")

    assert host.seen([REPO_B])[0] == set()
    assert host.seen([REPO_A, REPO_B])[0] == {"service:b"}
    host.allowed = None
    claims = host.runtime.backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
    assert len(claims) == 1
    assert claims[0].properties["prov_repositories"] == [REPO_A, REPO_B]


def test_knowledge_known_outside_sources_is_hidden_once_a_source_knows_it():
    host = _Host()
    # b: from a repository, then again by a write tied to none (a person's
    # note). c: stored before repositories were recorded. d: only ever
    # written with no repository. What records no source is shown to a
    # reader allowed nothing.
    host.write(REPO_A, "service:b")
    host.write(None, "service:b")
    host.write(REPO_A, "service:c", runtime=host.before)
    host.write(None, "service:d")
    assert host.seen([]) == ({"service:c", "service:d"},) * 3
    # Once the repository writes them too, they record it, and the note or
    # the older record no longer shows what it supplied.
    for known in ("service:c", "service:d"):
        host.write(REPO_A, known)
    assert host.seen([]) == (set(), set(), set())
    assert host.seen([REPO_A])[0] == {"service:b", "service:c", "service:d"}


def test_an_element_is_shown_only_when_every_source_it_records_is_allowed():
    allowed = AllowedSources(ids=frozenset({1, 2}), repositories=frozenset({REPO_A}))
    cases = [
        ({"prov_sources": [1, 2]}, False),
        # Known from an allowed source and one nobody allowed.
        ({"prov_sources": [1, 3]}, True),
        ({"prov_sources": "[1]"}, False),  # a list kept as JSON text
        ({"prov_repositories": [REPO_A]}, False),
        ({"prov_repositories": [REPO_A, REPO_B]}, True),
        ({"prov_sources": [1], "prov_repositories": [REPO_A]}, False),
        ({"prov_sources": [1], "prov_repositories": [REPO_B]}, True),
        ({"prov_sources": [3], "prov_repositories": [REPO_A]}, True),
        # A write tied to no source touched it too: its source still counts.
        ({"prov_sources": [3], "prov_repositories": ["NONE"]}, True),
        ({"prov_sources": [1], "prov_repositories": ["NONE"]}, False),
        # No source recorded, as before recording began.
        ({"name": "x"}, False),
        ({"prov_sources": [], "prov_repositories": []}, False),
        # Sources kept as text graph queries misread.
        ({"prov_sources": '[1, "x"]'}, True),
        ({"prov_repositories": '["NONE"]', "prov_sources": "[1.0]"}, True),
    ]

    assert [is_hidden(props, allowed) for props, _ in cases] == [
        expected for _, expected in cases
    ]
    # A read that allows nothing still shows what records no source; one that
    # does not filter shows everything.
    assert [
        is_hidden(props, AllowedSources())
        for props in (
            {"prov_sources": [1]},
            {"name": "x"},
            {"prov_repositories": ["NONE"]},
        )
    ] == [True, False, False]
    assert not is_hidden({"prov_sources": [3]}, None)


def test_a_kind_the_host_did_not_answer_allows_nothing():
    names_only = AllowedSources(repositories=frozenset({REPO_A}))
    ids_only = AllowedSources(ids=frozenset({7}))
    cases = [
        # Written with both: neither reader allows both.
        ({"prov_sources": [7], "prov_repositories": [REPO_A]}, True, True),
        ({"prov_repositories": [REPO_A]}, False, True),
        ({"prov_sources": [7]}, True, False),
        # Known outside sources too: judged by the source it records.
        ({"prov_sources": [7], "prov_repositories": ["NONE"]}, True, False),
        # No source recorded: never hidden.
        ({"name": "x"}, False, False),
    ]

    assert [
        (is_hidden(props, names_only), is_hidden(props, ids_only))
        for props, _, _ in cases
    ] == [(by_name, by_id) for _, by_name, by_id in cases]
    # A plan is judged the same way, by the source id and repository it has.
    assert [
        plan_hidden(names_only, 7, REPO_A),
        plan_hidden(names_only, None, REPO_A),
        plan_hidden(ids_only, 7, None),
        plan_hidden(ids_only, 7, REPO_A),
        plan_hidden(ids_only, None, None),
        plan_hidden(None, 7, REPO_A),
    ] == [True, False, False, True, False, False]
    # Naming sources by id, a plan from a repository with no id is an
    # untagged import: hidden, as what it wrote is.
    by_id = AllowedSources(
        ids=frozenset({7}), repositories=frozenset({REPO_A}), require_source_ids=True
    )
    assert [
        plan_hidden(by_id, None, REPO_A),
        plan_hidden(by_id, 7, REPO_A),
        plan_hidden(by_id, None, None),
    ] == [True, False, False]


def test_a_reader_allowing_only_names_hides_what_was_written_with_an_id_too():
    host = _Host()
    host.write(REPO_A, "service:b", source_id=7)
    host.write(REPO_B, "service:c", source_id=8)

    assert host.seen([REPO_A, REPO_B]) == (set(), set(), set())
    assert host.runtime.history(pot_id=POT).entries == ()
    assert host.seen([REPO_A, REPO_B], ids=[7])[0] == {"service:b"}
    assert [entry.kind for entry in host.runtime.history(pot_id=POT).entries] == [
        "plan",
        "claim",
    ]


def test_source_ids_merge_on_every_write_and_only_the_host_sets_them():
    host = _Host()
    host.write(None, "service:b", source_id=1)
    # A later write adds its id; the payload's own ids are not believed.
    host.write(None, "service:b", source_id=2, prov_sources=[99])
    # Without the host's callbacks a payload cannot set them either.
    host.write(None, "service:c", runtime=host.before, prov_sources=[99])
    host.write(REPO_A, "service:d", source_id=3)
    claims = {
        row.object_key: row.properties
        for row in host.runtime.backend.claim_query.find_claims(
            ClaimQueryFilter(pot_id=POT)
        )
    }
    entity = host.runtime.backend.claim_query.entity_properties(
        pot_id=POT, entity_key="service:b"
    )

    assert claims["service:b"]["prov_sources"] == [1, 2]
    assert "prov_repositories" not in claims["service:b"]
    assert entity["prov_sources"] == [1, 2]
    assert "prov_sources" not in claims["service:c"]
    assert claims["service:d"]["prov_sources"] == [3]
    assert claims["service:d"]["prov_repositories"] == [REPO_A]
    # b needs ids 1 and 2; d needs id 3 and A; c records no source.
    assert host.seen(ids=[1])[0] == {"service:c"}
    assert host.seen(ids=[1, 2])[0] == {"service:b", "service:c"}
    assert host.seen([REPO_A], ids=[1, 2])[0] == {"service:b", "service:c"}
    assert host.seen([REPO_A], ids=[1, 2, 3])[0] == {
        "service:b",
        "service:c",
        "service:d",
    }
    assert host.seen([], ids=[]) == ({"service:c"},) * 3


def test_host_allow_lists_must_be_well_formed():
    host = _Host()
    host.write(None, "service:b", source_id=1)
    # Ids past the store's signed 64-bit range, bools in any position, too
    # many ids, or one id rather than a collection.
    for bad in ([0], [-1], ["1"], [True], [1, True], [2**63], range(1, 10_002), 1):
        host.allowed_ids = bad
        with pytest.raises(ValueError):
            host.runtime.backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
    host.allowed_ids = None
    for bad in ([REPO_A, 7], [""], ["/"], REPO_A, [REPO_A] * 10_001):
        host.allowed = bad
        with pytest.raises(ValueError):
            host.runtime.backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
    # A malformed list refuses a write too, which judges by it.
    with pytest.raises(ValueError):
        host.write(None, "service:c", source_id=2)
    host.allowed = None
    for bad in (0, True, 2**63):
        with pytest.raises(ValueError):
            host.write(None, "service:c", source_id=bad)
    host.write(None, "service:c", source_id=2**63 - 1)
    assert host.seen(ids=[2**63 - 1])[0] == {"service:c"}


async def test_history_commits_and_previews_judge_by_source_ids(tmp_path):
    host = _Host(LocalCommitMirror(tmp_path / "commits.sqlite"))
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    commits = host.runtime.commit_service
    commits.previews = LocalRollbackPreviews(tmp_path / "previews.sqlite")
    # Source 2 names b, 1 names c, then a note tied to no source names d.
    host.write(None, "service:b", source_id=2, name="first from 2")
    first = host.runtime.plan_store.list(pot_id=POT)[0]
    host.write(None, "service:c", source_id=1, name="secret from 1")
    host.write(None, "service:d", name="public note")
    host.allowed_ids = [2]

    page = await commits.commits_async(pot_id=POT)
    details = [
        await commits.commit_show_async(header["commit_id"], pot_id=POT)
        for header in page["headers"]
    ]
    plans = [e for e in host.runtime.history(pot_id=POT).entries if e.kind == "plan"]
    head = page["headers"][0]["commit_id"]
    preview = await commits.revert_preview_async(head, pot_id=POT, expected_head=head)

    assert first.source_id == 2
    assert GraphMutationPlanRecord.from_dict(first.to_dict()).source_id == 2
    # The commit from source 1 is left out, with its plan.
    assert page["ok"] and len(page["headers"]) == 2
    assert len(plans) == 2
    shown = journal_json([page, details])
    assert "secret from 1" not in shown and "public note" in shown
    assert preview["ok"], preview
    assert "secret from 1" not in journal_json(preview["changes"])


async def test_history_and_commits_show_only_allowed_repositories(tmp_path):
    host = _Host(LocalCommitMirror(tmp_path / "commits.sqlite"))
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    # a→b from A, a→c from B, and x→y from A alone. service:a is known from
    # A too, so a reader allowed only B sees B's commit without it; A's own
    # commits stay hidden.
    host.write(REPO_A, "service:b")
    host.write(REPO_B, "service:c")
    host.write(REPO_A, "service:y", subject="service:x")
    commits = host.runtime.commit_service

    async def seen(
        allowed: list[str] | None = None,
    ) -> tuple[list[str], list[list[str]], set[str]]:
        """History's entry kinds, each listed commit's keys, keys in commit details."""
        host.allowed = allowed
        history = sorted(e.kind for e in host.runtime.history(pot_id=POT).entries)
        page = await commits.commits_async(pot_id=POT)
        assert page["ok"], page
        detailed: set[str] = set()
        for header in page["headers"]:
            detail = await commits.commit_show_async(header["commit_id"], pot_id=POT)
            assert detail["ok"] and detail["header"] == header, detail
            detailed.update(change.logical_key for change in detail["changes"])
        entities = [
            sorted(key for key in header["touched_keys"] if key.startswith("service:"))
            for header in reversed(page["headers"])
        ]
        return history, entities, {k for k in detailed if k.startswith("service:")}

    everything = await seen()
    assert everything == (
        ["claim"] * 3 + ["plan"] * 3,
        [
            ["service:a", "service:b"],
            ["service:a", "service:c"],
            ["service:x", "service:y"],
        ],
        {"service:a", "service:b", "service:c", "service:x", "service:y"},
    )
    assert await seen([REPO_A, REPO_B]) == everything
    assert await seen(["github.com/other/repo"]) == ([], [], set())
    assert await seen([REPO_B]) == (["claim", "plan"], [["service:c"]], {"service:c"})
    # A key filter matches what the reader sees: no commit shows service:a,
    # known from A too, and x→y, known only from A, is listed for no key.
    filtered = await commits.commits_async(pot_id=POT, logical_key="service:c")
    assert filtered["ok"] and len(filtered["headers"]) == 1
    for key in ("service:a", "service:x"):
        filtered = await commits.commits_async(pot_id=POT, logical_key=key)
        assert filtered["ok"] and not filtered["headers"]
    # A commit with nothing left to show cannot be opened by its id either.
    host.allowed = None
    hidden_commit = (await commits.commits_async(pot_id=POT))["headers"][0]
    host.allowed = [REPO_B]
    refused = await commits.commit_show_async(hidden_commit["commit_id"], pot_id=POT)
    assert not refused["ok"]


async def test_commit_details_withhold_values_a_source_not_allowed_supplied(
    tmp_path,
):
    host = _Host(LocalCommitMirror(tmp_path / "commits.sqlite"))
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    # A names b. B then also states a->b and links b->c while b still has A's
    # name, and a note tied to no source renames b. b stays known from A, so
    # neither name shows.
    host.write(REPO_A, "service:b", name="secret from a")
    host.write(REPO_B, "service:b")
    host.write(REPO_B, "service:c", subject="service:b")
    host.write(None, "service:b", name="public note")
    host.allowed = [REPO_B]
    commits = host.runtime.commit_service

    page = await commits.commits_async(pot_id=POT)
    details = [
        await commits.commit_show_async(header["commit_id"], pot_id=POT)
        for header in page["headers"]
    ]

    assert page["ok"] and all(detail["ok"] for detail in details)
    shown = journal_json([page, details])
    # Not as an earlier value, an endpoint's name, or A's own name.
    assert "secret from a" not in shown
    assert REPO_A not in shown
    assert "service:c" in shown and "public note" not in shown


@pytest.mark.parametrize("by_id", [False, True])
async def test_a_note_on_what_a_hidden_source_knows_shows_nothing_of_it(
    tmp_path, by_id
):
    host = _Host(LocalCommitMirror(tmp_path / "commits.sqlite"))
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    # A note tied to no source names b, A renames it, another note renames it
    # again; B alone links a->c. b, and a, stay known from A, so no commit on
    # them shows, the notes' included.
    host.write(None, "service:b", name="public note")
    if by_id:
        host.write(None, "service:b", name="secret from a", source_id=17)
    else:
        host.write(REPO_A, "service:b", name="secret from a")
    host.write(None, "service:b", name="public again")
    if by_id:
        host.write(None, "service:c", source_id=42)
    else:
        host.write(REPO_B, "service:c")
    host.allowed, host.allowed_ids = ([], [42]) if by_id else ([REPO_B], None)
    commits = host.runtime.commit_service

    page = await commits.commits_async(pot_id=POT)
    details = [
        await commits.commit_show_async(header["commit_id"], pot_id=POT)
        for header in page["headers"]
    ]

    assert page["ok"] and len(page["headers"]) == 1, page
    assert all(detail["ok"] for detail in details)
    shown = journal_json([page, details])
    assert "service:c" in shown
    for hidden in ("secret from a", "public note", "public again", REPO_A):
        assert hidden not in shown
    for detail in details:
        for change in detail["changes"]:
            for field in change.fields:
                if field.path[-1] == "prov_sources" and field.after.present:
                    assert 17 not in field.after.value


async def test_a_revert_withholds_the_hidden_value_it_restores(tmp_path):
    host = _Host(LocalCommitMirror(tmp_path / "commits.sqlite"))
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    commits = host.runtime.commit_service
    commits.previews = LocalRollbackPreviews(tmp_path / "previews.sqlite")
    # A renames b, then a note renames it; reverting the note's commit
    # restores A's name. y is only ever known from B.
    host.write(REPO_B, "service:b", name="first from b")
    host.write(REPO_A, "service:b", name="secret from a")
    host.write(None, "service:b", name="public note")
    host.write(REPO_B, "service:y", subject="service:x", name="first y")
    host.write(REPO_B, "service:y", subject="service:x", name="second y")

    async def revert(target: str) -> None:
        head = (await commits.commits_async(pot_id=POT))["headers"][0]
        preview = await commits.revert_preview_async(
            target, pot_id=POT, expected_head=head["commit_id"]
        )
        assert preview["ok"], preview
        applied = await commits.apply_preview_async(
            preview["preview"].preview_id, pot_id=POT
        )
        assert applied["ok"], applied

    listed = (await commits.commits_async(pot_id=POT))["headers"]
    await revert(listed[0]["commit_id"])
    await revert(listed[2]["commit_id"])
    host.allowed = [REPO_B]
    page = await commits.commits_async(pot_id=POT)
    details = [
        await commits.commit_show_async(header["commit_id"], pot_id=POT)
        for header in page["headers"][:2]
    ]

    assert all(detail["ok"] for detail in details)
    shown = journal_json(details)
    assert "secret from a" not in shown and "first y" in shown


async def test_a_revert_preview_withholds_the_hidden_value_it_would_restore(
    tmp_path,
):
    host = _Host(LocalCommitMirror(tmp_path / "commits.sqlite"))
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    commits = host.runtime.commit_service
    commits.previews = LocalRollbackPreviews(tmp_path / "previews.sqlite")
    host.write(REPO_B, "service:b", name="first from b")
    host.write(REPO_A, "service:b", name="secret from a")
    host.write(None, "service:b", name="public note")
    head = (await commits.commits_async(pot_id=POT))["headers"][0]["commit_id"]

    async def preview(allowed: list[str] | None = None):
        host.allowed = allowed
        result = await commits.revert_preview_async(
            head, pot_id=POT, expected_head=head
        )
        assert result["ok"], result
        return result

    assert "secret from a" in journal_json((await preview())["changes"])
    withheld = await preview([REPO_B])
    assert "secret from a" not in journal_json(withheld["changes"])
    applied = await commits.apply_preview_async(
        withheld["preview"].preview_id, pot_id=POT
    )

    # Applying it still restores the real value.
    assert applied["ok"], applied
    host.allowed = None
    restored = host.runtime.backend.claim_query.entity_properties(
        pot_id=POT, entity_key="service:b"
    )
    assert restored["name"] == "secret from a"


async def test_a_revert_that_brings_a_source_back_withholds_its_value(
    tmp_path,
):
    host = _Host(LocalCommitMirror(tmp_path / "commits.sqlite"))
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    commits = host.runtime.commit_service
    commits.previews = LocalRollbackPreviews(tmp_path / "previews.sqlite")
    host.write(REPO_B, "service:b", name="first from b")
    host.write(REPO_A, "service:b", name="secret from a")

    async def revert_head() -> None:
        head = (await commits.commits_async(pot_id=POT))["headers"][0]["commit_id"]
        preview = await commits.revert_preview_async(
            head, pot_id=POT, expected_head=head
        )
        applied = await commits.apply_preview_async(
            preview["preview"].preview_id, pot_id=POT
        )
        assert applied["ok"], applied

    # Undo A's commit, then undo the undo: A and its name come back.
    await revert_head()
    await revert_head()

    async def shown(allowed: list[str] | None = None) -> str:
        host.allowed = allowed
        page = await commits.commits_async(pot_id=POT)
        return journal_json(
            [
                await commits.commit_show_async(header["commit_id"], pot_id=POT)
                for header in page["headers"]
            ]
        )

    assert "secret from a" not in await shown([REPO_B])
    assert "secret from a" in await shown([REPO_A, REPO_B])
    assert "secret from a" in await shown()


@pytest.mark.parametrize(
    ("written", "allowed", "allowed_ids", "shown"),
    [
        # Recorded by a kind the host did not answer: reads hide it.
        ({"source": None, "source_id": 7}, [REPO_A], None, False),
        ({"source": REPO_B, "source_id": None}, None, [7], False),
        # Recorded by both kinds, one not allowed: reads hide it.
        ({"source": REPO_B, "source_id": 7}, [REPO_B], [8], False),
        # Recorded by both kinds, both allowed: reads show it.
        ({"source": REPO_B, "source_id": 7}, [REPO_B], [7], True),
    ],
    ids=[
        "names-only reader, ids recorded",
        "ids-only reader, names recorded",
        "id not allowed",
        "both allowed",
    ],
)
async def test_restores_and_their_commits_hide_what_reads_hide(
    tmp_path, written, allowed, allowed_ids, shown
):
    host = _Host(LocalCommitMirror(tmp_path / "commits.sqlite"))
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    commits = host.runtime.commit_service
    commits.previews = LocalRollbackPreviews(tmp_path / "previews.sqlite")
    host.write(object_="service:b", name="first name", **written)
    host.write(object_="service:b", name="second name", **written)
    listed = (await commits.commits_async(pot_id=POT))["headers"]
    head, first = listed[0]["commit_id"], listed[-1]["commit_id"]

    def read(*results) -> bool:
        text = journal_json(results)
        return "first name" in text or "second name" in text

    graph = host.seen(allowed, allowed_ids)
    revert = await commits.revert_preview_async(head, pot_id=POT, expected_head=head)
    rollback = await commits.rollback_preview_async(
        first, pot_id=POT, expected_head=head
    )
    assert revert["ok"] and rollback["ok"], (revert, rollback)
    # A restore the host authorizes without filtering anything.
    host.allowed, host.allowed_ids = None, None
    unhidden = await commits.revert_preview_async(head, pot_id=POT, expected_head=head)
    applied = await commits.apply_preview_async(
        unhidden["preview"].preview_id, pot_id=POT
    )
    assert applied["ok"], applied
    restore = (await commits.commits_async(pot_id=POT))["headers"][0]["commit_id"]
    host.allowed, host.allowed_ids = allowed, allowed_ids
    page = await commits.commits_async(pot_id=POT)
    detail = await commits.commit_show_async(restore, pot_id=POT)

    assert ("service:b" in graph[0]) == shown
    assert read(revert["changes"]) == shown
    assert read(rollback["changes"]) == shown
    assert read(detail) == shown
    # A change on what reads hide is left out, not only redacted.
    assert bool(page["headers"]) == shown


class _AsyncOnlyPlans:
    """A plan store with only async methods, as a host's database store has."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.lists: list[tuple[dict, tuple[str, ...]]] = []

    async def reserve_idempotency_async(self, **kwargs):
        return self._inner.reserve_idempotency(**kwargs)

    async def save_async(self, record):
        self._inner.save(record)

    async def get_async(self, **kwargs):
        return self._inner.get(**kwargs)

    async def compare_and_set_async(self, **kwargs):
        return self._inner.compare_and_set(**kwargs)

    async def list_async(self, **kwargs):
        found = self._inner.list(**kwargs)
        self.lists.append((kwargs, tuple(plan.plan_id for plan in found)))
        return found


class _AsyncOnlyClaims:
    """A claim reader with only async methods, as a host's may have."""

    def __init__(self, inner) -> None:
        self._inner = inner

    async def find_claims_async(self, filter_):
        return self._inner.find_claims(filter_)

    async def entity_properties_many_async(self, **kwargs):
        return self._inner.entity_properties_many(**kwargs)

    async def entity_properties_async(self, **kwargs):
        return self._inner.entity_properties(**kwargs)

    async def entity_labels_async(self, **kwargs):
        return self._inner.entity_labels(**kwargs)


class _AsyncOnlyClaimsBackend:
    def __init__(self, inner) -> None:
        self._inner = inner
        self.claim_query = _AsyncOnlyClaims(inner.claim_query)

    def bind_definition(self, definition):
        self._inner = self._inner.bind_definition(definition)
        self.claim_query = _AsyncOnlyClaims(self._inner.claim_query)
        return self

    def __getattr__(self, name):
        return getattr(self._inner, name)


@pytest.mark.parametrize(
    ("written", "allowing"),
    [
        ({"source": REPO_B}, {"allowed_repositories": lambda pot_id: [REPO_B]}),
        (
            {"source": None, "source_id": 2},
            {"allowed_source_ids": lambda pot_id: [2]},
        ),
    ],
    ids=["by name", "by id"],
)
async def test_filtered_history_reads_async_only_host_stores(
    tmp_path, written, allowing
):
    mirror = LocalCommitMirror(tmp_path / "commits.sqlite")
    host = _Host(mirror)
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    for key in ("service:b", "service:c", "service:d"):
        host.write(object_=key, **written)
    backend, plans, inbox = host.stores
    # A plan from long before these commits, which history must not read.
    newest = plans.list(pot_id=POT)[0]
    plans.save(
        replace(
            newest,
            plan_id="mutation-plan:old",
            mutation_id="old",
            created_at=newest.created_at - timedelta(days=30),
        )
    )
    plans = _AsyncOnlyPlans(plans)
    served = build_graph_runtime_with_sources(
        _AsyncOnlyClaimsBackend(backend),
        plans,
        inbox,
        **allowing,
        commit_mirror=mirror,
        commit_authorize=_allow,
    )

    page = await served.commit_service.commits_async(pot_id=POT)
    assert page["ok"] and len(page["headers"]) == 3, page
    # The page's commits are matched to their plans in one store read,
    # bounded to the time their plans can have been created in.
    assert len(plans.lists) == 1
    window, found = plans.lists[0]
    times = [
        datetime.fromisoformat(header["committed_at"]) for header in page["headers"]
    ]
    assert window["since"] <= min(times) and window["until"] >= max(times)
    assert "mutation-plan:old" not in found and len(found) == 3
    detail = await served.commit_service.commit_show_async(
        page["headers"][0]["commit_id"], pot_id=POT
    )
    assert detail["ok"], detail
    assert len(plans.lists) == 2


async def test_history_does_not_look_up_plans_for_reverts(tmp_path):
    mirror = LocalCommitMirror(tmp_path / "commits.sqlite")
    host = _Host(mirror)
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    commits = host.runtime.commit_service
    commits.previews = LocalRollbackPreviews(tmp_path / "previews.sqlite")
    host.write(REPO_B, "service:b")
    for _ in range(3):
        head = (await commits.commits_async(pot_id=POT))["headers"][0]["commit_id"]
        preview = await commits.revert_preview_async(
            head, pot_id=POT, expected_head=head
        )
        applied = await commits.apply_preview_async(
            preview["preview"].preview_id, pot_id=POT
        )
        assert applied["ok"], applied
    backend, plans, inbox = host.stores
    plans = _AsyncOnlyPlans(plans)
    served = build_graph_runtime_with_sources(
        backend,
        plans,
        inbox,
        allowed_repositories=lambda pot_id: [REPO_B],
        commit_mirror=mirror,
        commit_authorize=_allow,
    )

    page = await served.commit_service.commits_async(pot_id=POT)

    assert page["ok"] and len(page["headers"]) == 4, page
    # A revert applies no plan, so none is looked up for it.
    assert not [window for window, _ in plans.lists if "mutation_id" in window]


def test_plan_history_counts_and_scopes_only_visible_plans():
    host = _Host()
    host.write(REPO_B, "service:c")
    host.write(REPO_A, "service:b")
    hidden_plan = host.runtime.plan_store.list(pot_id=POT)[0].plan_id
    host.allowed = [REPO_B]

    # The newest plan is hidden; the limit still finds B's.
    newest = host.runtime.history(pot_id=POT, limit=1, include_claims=False)
    # Naming the hidden plan returns nothing, not other plans' claims.
    scoped = host.runtime.history(
        pot_id=POT, plan_id=hidden_plan, entity_key="service:a"
    )

    assert [entry.kind for entry in newest.entries] == ["plan"]
    assert scoped.entries == ()


@pytest.mark.parametrize("store", ["memory", "sqlite"])
def test_plan_history_never_names_a_hidden_plan_to_continue_from(tmp_path, store):
    plans = (
        LocalSqliteGraphPlanStore(tmp_path)
        if store == "sqlite"
        else InMemoryGraphPlanStore()
    )
    host = _Host(plan_store=plans)
    host.write(REPO_B, "service:b")
    visible = plans.list(pot_id=POT)[0]
    host.allowed = [REPO_B]
    # History orders plans by commit time, so the hidden plans must be newer
    # than the visible plan's commit, however long that commit took.
    newest = visible.committed_at or visible.created_at

    def hide_newer(start: int, stop: int) -> None:
        for n in range(start, stop):
            at = newest + timedelta(milliseconds=n + 1)
            plans.save(
                replace(
                    visible,
                    plan_id=f"mutation-plan:hidden-{n:04d}",
                    source_repository=REPO_A,
                    created_at=at,
                    committed_at=at,
                )
            )

    def history():
        return host.runtime.history(pot_id=POT, limit=1, include_claims=False)

    # Within one scan the visible plan is found behind the hidden ones.
    hide_newer(0, 999)
    found = history()
    assert [entry.plan_id for entry in found.entries] == [visible.plan_id]
    # Past the scan, the page reads as the end of history: no cursor, no
    # warning, nothing naming or timing a hidden plan.
    hide_newer(999, 1200)
    stopped = history()
    assert stopped.entries == () and stopped.next_until is None
    assert stopped.next_until_plan_id is None and stopped.warnings == ()
    assert "hidden" not in str(stopped.to_dict())
    # A reader allowed both sees the hidden plans.
    host.allowed = [REPO_A, REPO_B]
    assert [entry.id for entry in history().entries] == ["mutation-plan:hidden-1199"]


def test_a_commit_with_no_changes_is_left_out_when_a_read_filters():
    host = _Host()
    receipt = CommitReceipt(
        "resource-complete:op",
        POT,
        "generation",
        1,
        None,
        "fingerprint",
        datetime.now(timezone.utc),
        "actor",
        "resource complete",
        "resource",
        "write",
        False,
    )
    query = host.runtime.backend.claim_query

    for allowed in (AllowedSources(repositories=frozenset({REPO_A})), AllowedSources()):
        assert visible_receipt(receipt, allowed=allowed, query=query) is None
    assert visible_receipt(receipt, allowed=None, query=query) is receipt


def test_a_rejected_proposal_is_hidden_unless_its_repository_is_allowed():
    host = _Host()
    host.source = REPO_A
    for description in ("first", "second"):
        operation = {
            "op": "upsert_entity",
            "subject": {"key": "service:a", "type": "Service"},
            "description": description,
        }
        host.runtime.propose(
            {"operations": [operation], "idempotency_key": "same-request"},
            pot_id=POT,
        )
    # The second reuses the key with other content and is refused.
    host.allowed = [REPO_B]

    assert host.runtime.history(pot_id=POT).entries == ()


async def test_an_entity_only_commit_does_not_read_every_claim(tmp_path):
    host = _Host(LocalCommitMirror(tmp_path / "commits.sqlite"))
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    host.write(REPO_B, "service:b")
    host.source = REPO_B
    operation = {
        "op": "upsert_entity",
        "subject": {"key": "service:z", "type": "Service"},
    }
    proposal = host.runtime.propose({"operations": [operation]}, pot_id=POT)
    assert host.runtime.commit(proposal.plan_id, pot_id=POT, verify=True).ok
    host.allowed = [REPO_B]
    commits = host.runtime.commit_service
    filters = []
    find_claims = commits.claim_query.find_claims
    commits.claim_query = _ServerReads(commits.claim_query)
    commits.claim_query.find_claims = lambda f: filters.append(f) or find_claims(f)

    newest = (await commits.commits_async(pot_id=POT))["headers"][0]
    detail = await commits.commit_show_async(newest["commit_id"], pot_id=POT)

    assert detail["ok"] and newest["touched_keys"] == ["service:z"]
    assert all(f.record_id_in for f in filters)


class _ServerReads:
    """Leaves unknown keys out of bulk entity reads, as server backends do."""

    def __init__(self, query) -> None:
        self._query = query

    def __getattr__(self, name):
        return getattr(self._query, name)

    def entity_properties_many(self, *, pot_id, entity_keys):
        found = self._query.entity_properties_many(
            pot_id=pot_id, entity_keys=entity_keys
        )
        return {key: props for key, props in found.items() if props}


async def test_a_commit_shows_an_endpoint_whose_key_the_journal_shortened(tmp_path):
    host = _Host(LocalCommitMirror(tmp_path / "commits.sqlite"))
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    # Commit context keeps only the first 256 characters of a key.
    long_key = "service:" + "x" * 300
    host.write(REPO_B, "service:c", subject=long_key)
    host.write(REPO_B, "service:d", subject=long_key)
    host.allowed = [REPO_B]
    commits = host.runtime.commit_service
    commits.claim_query = _ServerReads(commits.claim_query)

    newest = (await commits.commits_async(pot_id=POT))["headers"][0]
    detail = await commits.commit_show_async(newest["commit_id"], pot_id=POT)

    assert detail["ok"], detail
    assert long_key[:256] in {c["logical_key"] for c in detail["display_context"]}


async def test_a_commit_page_reads_past_hidden_commits(tmp_path, monkeypatch):
    host = _Host(LocalCommitMirror(tmp_path / "commits.sqlite"))
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    # Two visible commits, then the three newest from A alone.
    for n, source in enumerate((REPO_B, REPO_B, REPO_A, REPO_A, REPO_A)):
        host.write(source, f"service:q{n}", subject=f"service:p{n}")
    host.allowed = [REPO_B]
    commits = host.runtime.commit_service

    async def pages(limit: int = 1) -> list[list[str]]:
        """Every page of ``limit`` commits: the subjects each one touched."""
        out, cursor = [], None
        while True:
            page = await commits.commits_async(pot_id=POT, cursor=cursor, limit=limit)
            assert page["ok"], page
            out.append(
                [
                    key
                    for header in page["headers"]
                    for key in header["touched_keys"]
                    if key.startswith("service:p")
                ]
            )
            cursor = page["next_cursor"]
            if cursor is None:
                return out

    # The hidden newest commits do not leave the first page empty.
    assert await pages() == [["service:p1"], ["service:p0"]]
    # Past the scan bound a page comes back short, and the next one resumes
    # where it stopped: nothing is skipped or listed twice.
    monkeypatch.setattr(
        "potpie_context_engine.core.journal_history._MAX_REDACTED_SCAN", 2
    )
    assert await pages() == [[], ["service:p1"], ["service:p0"]]
    # A batch never reads past the bound: two hidden commits, then only one
    # more of the next batch.
    monkeypatch.setattr(
        "potpie_context_engine.core.journal_history._MAX_REDACTED_SCAN", 3
    )
    assert await pages(limit=2) == [[], ["service:p1", "service:p0"]]


class _CountingPlans:
    """A plan store that counts the plans its reads return."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.rows = 0

    def list(self, **kwargs):
        found = self._inner.list(**kwargs)
        self.rows += len(found)
        return found

    async def list_async(self, **kwargs):
        return self.list(**kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


async def test_filtered_history_reads_a_bounded_number_of_plans(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "potpie_context_engine.core.workbench_service._MAX_HISTORY_PLAN_SCAN", 50
    )
    monkeypatch.setattr(
        "potpie_context_engine.core.commit_service._MAX_PLAN_WINDOW_ROWS", 50
    )
    mirror = LocalCommitMirror(tmp_path / "commits.sqlite")
    host = _Host(mirror)
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    host.write(REPO_B, "service:b", source_id=2)
    backend, plans, inbox = host.stores
    # Many more plans in the same window, none of which commits.
    newest = plans.list(pot_id=POT)[0]
    for n in range(500):
        plans.save(
            replace(
                newest,
                plan_id=f"mutation-plan:other-{n}",
                mutation_id=f"other-{n}",
                created_at=newest.created_at + timedelta(milliseconds=n + 1),
            )
        )
    counting = _CountingPlans(plans)
    served = build_graph_runtime_with_sources(
        backend,
        counting,
        inbox,
        allowed_repositories=lambda pot_id: [REPO_B],
        allowed_source_ids=lambda pot_id: [2],
        commit_mirror=mirror,
        commit_authorize=_allow,
    )

    # No plan matches the filter: the page comes back short.
    history = served.history(
        pot_id=POT, limit=1, entity_key="service:none", include_claims=False
    )
    assert history.ok and history.entries == ()
    assert counting.rows <= 2 * 50

    counting.rows = 0
    page = await served.commit_service.commits_async(pot_id=POT, limit=1)
    assert page["ok"] and len(page["headers"]) == 1, page
    # The commit's own plan is found by its mutation past the window bound.
    assert counting.rows <= 50 + 1


def test_the_stable_builder_takes_no_source_settings() -> None:
    """Source settings are internal: the stable builder refuses them, so no
    host comes to depend on them through the public API."""
    stores = (build_test_backend(), InMemoryGraphPlanStore(), InMemoryGraphInboxStore())
    for name in (
        "source_id",
        "allowed_source_ids",
        "source_repository",
        "allowed_repositories",
    ):
        with pytest.raises(TypeError, match=name):
            build_graph_runtime(*stores, **{name: lambda pot_id: None})


def test_a_repository_hidden_by_url_hides_provenance_stored_with_its_port() -> None:
    """Older writes stored ``host:443/o/r``; hiding the URL must hide them too."""
    from potpie_context_engine.core.repository_visibility import allowed_lookup

    lookup = allowed_lookup(
        None, None, lambda _pot: ["https://git.example.com:443/acme/repo"]
    )
    allowed = lookup("pot")

    assert not allowed.allows_repository("git.example.com:443/acme/repo")
    assert not allowed.allows_repository("git.example.com/acme/repo")
    assert allowed.allows_repository("git.example.com:8443/acme/repo")

    # An opening reaches the same stored names, for its own predicates only.
    opened = allowed_lookup(
        lambda _pot: [],
        None,
        opened=lambda _pot: [(2, "https://git.example.com:443/acme/repo", ["USES"])],
    )("pot")
    for name in ("git.example.com:443/acme/repo", "git.example.com/acme/repo"):
        assert opened.allows_repository(name, "USES")
        assert not opened.allows_repository(name, "OWNED_BY")


def test_a_portless_hidden_url_does_not_hide_another_endpoint() -> None:
    from potpie_context_engine.core.repository_visibility import allowed_lookup

    lookup = allowed_lookup(None, None, lambda _pot: ["https://git.example.com/a/r"])
    allowed = lookup("pot")

    assert not allowed.allows_repository("git.example.com/a/r")
    assert allowed.allows_repository("git.example.com:22/a/r")


def test_documents_show_in_a_filtered_read_only_to_a_reader_of_the_whole_pot(
    tmp_path,
):
    from potpie_context_engine.adapters.outbound.resources.index.sqlite_fts import (
        SqliteFtsResourceIndex,
    )
    from potpie_context_engine.core.ports.agent_context import SearchRequest
    from potpie_context_engine.testing.conformance import build_conformance_document

    index = SqliteFtsResourceIndex(home=tmp_path)
    manifest, chunks = build_conformance_document(pot_id=POT, doc="runbook")
    index.index_document(pot_id=POT, manifest=manifest, chunks=chunks)
    host: dict = {"ids": None, "whole": False}
    runtime = build_graph_runtime_with_sources(
        build_test_backend(),
        InMemoryGraphPlanStore(),
        InMemoryGraphInboxStore(),
        resource_index=index,
        allowed_source_ids=lambda pot_id: host["ids"],
        whole_pot=lambda pot_id: host["whole"],
    )

    def passages() -> int:
        request = SearchRequest(
            pot_id=POT, query="ERR_QUOTA_EXCEEDED", include=("resources",)
        )
        return len(runtime.graph.search(request).items)

    def numbers() -> tuple:
        return (
            runtime.backend.analytics.counts(POT),
            runtime.history(pot_id=POT, include_claims=False).subgraph_versions,
        )

    # Not filtered: documents and pot-wide numbers show. Filtered, only to a
    # reader of the whole pot; anyone else finds no passage and no number.
    assert passages() > 0
    host["ids"] = [1]
    assert passages() == 0
    assert numbers() == ({}, {})
    host["whole"] = True
    assert passages() > 0
    counts, versions = numbers()
    assert counts and versions


def test_a_write_ends_only_what_its_writer_can_see():
    host = _Host()

    def owner(team: str, source_id: int) -> None:
        host.source, host.source_id = None, source_id
        proposal = host.runtime.propose(
            {
                "operations": [
                    {
                        "op": "link_entities",
                        "subgraph": "owners",
                        "subject": {"key": "service:payments-api", "type": "Service"},
                        "predicate": "OWNED_BY",
                        "object": {"key": team, "type": "Team"},
                        "truth": "source_observation",
                        "evidence": [{"source_ref": "repo:owners"}],
                        "description": f"payments-api is owned by {team}",
                    }
                ]
            },
            pot_id=POT,
        )
        assert proposal.ok, proposal
        assert host.runtime.commit(proposal.plan_id, pot_id=POT, verify=True).ok

    def current(ids: list[int]) -> set[str]:
        host.allowed, host.allowed_ids = None, ids
        return {
            row.object_key
            for row in host.runtime.backend.claim_query.find_claims(
                ClaimQueryFilter(pot_id=POT, predicate_in=("OWNED_BY",))
            )
        }

    def refused(proposal) -> bool:
        return not proposal.ok and "hidden_from_writer" in str(proposal.to_dict())

    # Source 1 names team:a the owner. Source 2, which cannot see that, may
    # not replace it by naming team:b; a writer who can see it may.
    host.allowed_ids = [1]
    owner("team:a", 1)
    host.allowed_ids, host.source_id = [2], 2
    assert refused(
        host.runtime.propose(
            {
                "operations": [
                    {
                        "op": "link_entities",
                        "subgraph": "owners",
                        "subject": {"key": "service:payments-api", "type": "Service"},
                        "predicate": "OWNED_BY",
                        "object": {"key": "team:b", "type": "Team"},
                        "truth": "source_observation",
                        "evidence": [{"source_ref": "repo:owners"}],
                        "description": "payments-api is owned by team:b",
                    }
                ]
            },
            pot_id=POT,
        )
    )
    assert current([1, 2]) == {"team:a"}
    host.allowed_ids = [1, 2]
    owner("team:c", 2)
    assert current([1, 2]) == {"team:c"}
    # Retracting a fact the writer cannot see is refused.
    host.allowed_ids, host.source_id = [1], 1
    retract = host.runtime.propose(
        {
            "operations": [
                {
                    "op": "retract_claim",
                    "subgraph": "owners",
                    "subject": {"key": "service:payments-api", "type": "Service"},
                    "predicate": "OWNED_BY",
                    "object": {"key": "team:c", "type": "Team"},
                    "reason": "moved",
                }
            ]
        },
        pot_id=POT,
    )
    assert refused(retract)
    assert current([1, 2]) == {"team:c"}


def _link(name: str, description: str = "a uses b") -> dict:
    return {
        "op": "link_entities",
        "subgraph": "infra_topology",
        "subject": {"key": "service:a", "type": "Service"},
        "predicate": "DEPENDS_ON",
        "object": {"key": "service:b", "type": "Service", "name": name},
        "truth": "source_observation",
        "evidence": [{"source_ref": "repo:manifest"}],
        "description": description,
    }


@pytest.mark.parametrize("notes", [True, False])
def test_a_plan_a_caller_may_not_see_can_be_neither_used_nor_learned_of(notes):
    host = _Host()

    def as_(who: str) -> None:
        if notes:
            host.author = NoteAuthor(who)
            host.viewer = who
        else:
            host.source, host.source_id = {
                "bob": (REPO_B, 2),
                "alice": (REPO_A, 1),
            }[who]
            host.allowed, host.allowed_ids = [host.source], [host.source_id]

    def propose(name: str, **extra):
        return host.runtime.propose({"operations": [_link(name)], **extra}, pot_id=POT)

    as_("bob")
    pending = propose("bobs draft")
    applied = propose("bobs name", idempotency_key="k")
    assert host.runtime.commit(applied.plan_id, pot_id=POT).ok

    as_("alice")
    for plan in (pending, applied):
        answer = host.runtime.commit(plan.plan_id, pot_id=POT, verify=True)
        missing = host.runtime.commit("mutation-plan:none", pot_id=POT, verify=True)
        assert json.dumps(answer.to_dict(), default=str) == json.dumps(
            missing.to_dict(), default=str
        ).replace("mutation-plan:none", plan.plan_id)
    # The same key, with the same content or other content, is a plan of her
    # own, and a retry finds it.
    for name in ("bobs name", "alices name"):
        key = {"idempotency_key": "k"} if name == "bobs name" else {}
        mine = propose(name, **key)
        assert mine.ok and mine.plan_id != applied.plan_id
        assert applied.plan_id not in json.dumps(mine.to_dict(), default=str)
    retried = propose("bobs name", idempotency_key="k")
    again = propose("bobs name", idempotency_key="k")
    assert retried.plan_id == again.plan_id != applied.plan_id
    other = propose("something else", idempotency_key="k")
    assert not other.ok and applied.plan_id not in str(other.to_dict())
    # A conflict does not name the plan that caused it.
    as_("bob")
    assert host.runtime.commit(propose("bobs next").plan_id, pot_id=POT).ok
    named = [plan.plan_id for plan in host.runtime.plan_store.list(pot_id=POT)]
    as_("alice")
    conflict = host.runtime.commit(retried.plan_id, pot_id=POT)
    assert conflict.status == "conflict"
    assert not any(plan in conflict.detail for plan in named)


class _RacedPlans(InMemoryGraphPlanStore):
    """The next lookup of a key misses, as when its plan is saved just after."""

    miss = False

    def get_reservation(self, *, pot_id: str, idempotency_key: str):
        if self.miss:
            self.miss = False
            return None
        for plan in self.list(pot_id=pot_id):
            if plan.original_payload.get("idempotency_key") == idempotency_key:
                return plan
        return None


@pytest.mark.parametrize("readable", [True, False])
def test_a_key_taken_by_a_hidden_plan_during_a_proposal_is_not_told(readable):
    host = _Host(plan_store=_RacedPlans())

    def propose(who: str, name: str):
        host.author, host.viewer = NoteAuthor(who), who
        operation = _link(name) if readable else name
        return host.runtime.propose(
            {"operations": [operation], "idempotency_key": "k"}, pot_id=POT
        )

    bobs = propose("bob", "b")
    for who, name in (("alice", "b"), ("carol", "other")):
        host.stores[1].miss = True
        mine = propose(who, name)
        assert not host.stores[1].miss
        assert mine.ok is readable and bobs.plan_id not in str(mine.to_dict())


def test_a_hidden_plan_under_a_callers_own_key_is_not_told_either():
    def propose(host: _Host, who: str, name: str, key: str):
        host.author, host.viewer = NoteAuthor(who), who
        return host.runtime.propose(
            {"operations": [_link(name)], "idempotency_key": key}, pot_id=POT
        )

    # The key alice's write goes on under when a hidden plan holds "k".
    host = _Host()
    propose(host, "bob", "b", "k")
    mine = propose(host, "alice", "a", "k")
    saved = host.runtime.plan_store.get(pot_id=POT, plan_id=mine.plan_id)
    own = saved.original_payload["idempotency_key"]
    assert own != "k"

    host = _Host()
    bobs = [propose(host, "bob", "b", key).plan_id for key in ("k", own)]
    for name in ("b", "a"):
        mine = propose(host, "alice", name, "k")
        assert not any(plan in str(mine.to_dict()) for plan in bobs)
    assert propose(host, "alice", "b", "k").plan_id not in bobs


def test_an_import_can_commit_its_own_plan_whatever_its_caller_may_read():
    host = _Host()
    host.allowed, host.allowed_ids = [REPO_A], [1]
    host.write(REPO_B, "service:b", source_id=2)


@pytest.mark.parametrize("notes", [True, False])
def test_verification_tells_only_that_a_hidden_writer_changed_the_content(notes):
    host = _Host()

    def write(who: str, name: str) -> str:
        if notes:
            # While notes still show to everyone, one may replace another's.
            host.author = NoteAuthor(who)
        else:
            host.source, host.source_id = {"b": (REPO_B, 2), "a": (REPO_A, 1)}[who]
        plan = host.runtime.propose({"operations": [_link(name)]}, pot_id=POT)
        assert plan.ok and host.runtime.commit(plan.plan_id, pot_id=POT).ok
        return plan.plan_id

    mine = write("a", "my name")
    write("b", "their secret")
    if notes:
        host.author, host.viewer = NoteAuthor("a"), "a"
    else:
        host.source, host.source_id = REPO_A, 1
        host.allowed, host.allowed_ids = [REPO_A], [1]

    verified = host.runtime.verify_commit(mine, pot_id=POT)
    committed = host.runtime.commit(mine, pot_id=POT, verify=True)
    for result in (verified, committed.verification):
        (entity,) = [
            item
            for item in result.content_readback["mismatches"]
            if item.get("entity_key") == "service:b"
        ]
        assert entity["fields"]["properties.name"] == {
            "expected": "my name",
            "actual": "[redacted]",
        }
        shown = json.dumps(result.to_dict(), default=str)
        assert "their secret" not in shown and REPO_B not in shown
        # Counts over the whole pot are for a reader of the whole pot.
        assert bool(result.quality_counts) is notes
    # A reader of everything still sees what is stored.
    host.viewer = host.allowed = host.allowed_ids = None
    assert "their secret" in str(host.runtime.verify_commit(mine, pot_id=POT))


def test_verification_does_not_move_with_what_hidden_sources_write(monkeypatch):
    host = _Host()
    # A source the reader may not open knew service:b before their own did.
    host.write(REPO_B, "service:b", subject="service:x", name="b", source_id=2)
    host.source, host.source_id = REPO_A, 1
    plan = host.runtime.propose({"operations": [_link("b")]}, pot_id=POT)
    # Saves the quality of the pot to compare with.
    assert host.runtime.commit(
        plan.plan_id, pot_id=POT, verify=True, defer_verification=True
    ).ok

    def verify(allowed: list[str] | None, ids: list[int] | None) -> dict:
        host.allowed, host.allowed_ids = allowed, ids
        answer = host.runtime.verify_commit(plan.plan_id, pot_id=POT).to_dict()
        host.allowed = host.allowed_ids = None
        answer.pop("verified_at")
        return answer

    before = verify([REPO_A], [1])
    whole = verify(None, None)
    assert before["ok"] and before["quality_status"] == "not_checked"

    # Another one adds a finding, and says what service:b is already called.
    host.write(REPO_C, "service:b", subject="service:y", name="b", source_id=3)
    weak = _link("d") | {"truth": "agent_claim", "confidence": 0.1}
    weak["object"] = {"key": "service:d", "type": "Service"}
    finding = host.runtime.propose({"operations": [weak]}, pot_id=POT)
    assert finding.ok, finding
    assert host.runtime.commit(finding.plan_id, pot_id=POT).ok
    assert verify([REPO_A], [1]) == before
    changed = verify(None, None)
    assert changed["checked_revision"] > whole["checked_revision"]
    assert changed["quality_counts"] != whole["quality_counts"]

    # Nor does one that writes every time the check reads.
    queries = type(host.runtime.backend.claim_query)
    find_claims, raced, writing = queries.find_claims, [], []

    def write_then_find(self, *args, **kwargs):
        if not writing:
            writing.append(True)
            allowed, ids = host.allowed, host.allowed_ids
            host.allowed = host.allowed_ids = None
            host.write(REPO_C, "service:v", subject="service:u", source_id=3)
            host.allowed, host.allowed_ids = allowed, ids
            writing.clear()
            raced.append(True)
        return find_claims(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(queries, "find_claims", write_then_find)
        assert verify([REPO_A], [1]) == before and len(raced) > 1
        # A reader of the whole pot is still told to check again.
        raced.clear()
        assert verify(None, None)["outcome"] == "inconclusive" and raced

    # Once it renames service:b, that it did is told, and not who knew it.
    host.write(REPO_C, "service:b", subject="service:w", name="c", source_id=3)
    renamed = verify([REPO_A], [1])
    assert renamed["status"] == "degraded"
    assert REPO_B not in str(renamed) and REPO_C not in str(renamed)


def test_verification_never_mixes_what_was_stored_before_and_after_a_write(
    monkeypatch,
):
    host = _Host()
    host.source, host.source_id = REPO_A, 1

    def write(subject: str, b: str, c: str) -> str:
        links = [_link(b), _link(c)]
        links[1]["object"] = {**links[1]["object"], "key": "service:c"}
        for link in links:
            link["subject"] = {"key": subject, "type": "Service"}
        plan = host.runtime.propose({"operations": links}, pot_id=POT)
        assert plan.ok and host.runtime.commit(plan.plan_id, pot_id=POT).ok
        return plan.plan_id

    mine = write("service:a", "b0", "c0")
    write("service:x", "b0", "c1")
    queries = type(host.runtime.backend.claim_query)
    entity_properties = queries.entity_properties
    # Written between the reads of service:b and service:c.
    pending = [("service:y", "b1", "c0")]

    def read_then_write(self, *, pot_id, entity_key):
        read = entity_properties(self, pot_id=pot_id, entity_key=entity_key)
        if entity_key == "service:b" and pending:
            names = pending.pop()
            allowed, ids = host.allowed, host.allowed_ids
            host.allowed = host.allowed_ids = None
            write(*names)
            host.allowed, host.allowed_ids = allowed, ids
        return read

    monkeypatch.setattr(queries, "entity_properties", read_then_write)
    host.allowed, host.allowed_ids = [REPO_A], [1]
    # service:b read before it, and service:c after it, are as the plan left them.
    result = host.runtime.verify_commit(mine, pot_id=POT)
    assert not pending and result.outcome == "mismatched"
    # While the writes do not stop, nothing is established.
    pending += [("service:y", f"b{n}", "c0") for n in range(100)]
    result = host.runtime.verify_commit(mine, pot_id=POT)
    assert not result.ok and result.outcome == "inconclusive" and pending


async def test_commit_details_withhold_another_authors_previous_note(tmp_path):
    host = _Host(LocalCommitMirror(tmp_path / "commits.sqlite"))
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    commits = host.runtime.commit_service
    commits.previews = LocalRollbackPreviews(tmp_path / "previews.sqlite")
    host.author = NoteAuthor("bob")
    host.write(None, "service:b", name="bobs private name")
    host.author = NoteAuthor("alice")
    host.write(None, "service:b", name="alices name")
    host.viewer = "alice"

    page = await commits.commits_async(pot_id=POT)
    head = page["headers"][0]["commit_id"]
    details = await commits.commit_show_async(head, pot_id=POT)
    preview = await commits.revert_preview_async(head, pot_id=POT, expected_head=head)

    assert "alices name" in journal_json(details)
    assert details["ok"] and preview["ok"]
    assert "bobs private name" not in journal_json([page, details, preview["changes"]])


def test_history_gives_the_pots_revisions_only_to_a_reader_of_the_whole_pot():
    host = _Host()
    host.write(REPO_A, "service:b", source_id=1)

    def revisions() -> list:
        page = host.runtime.history(pot_id=POT, include_claims=False)
        return [
            page.subgraph_versions,
            *(
                entry.payload[name]
                for entry in page.entries
                for name in (
                    "expected_subgraph_versions",
                    "current_subgraph_versions",
                    "final_subgraph_versions",
                )
            ),
        ]

    assert len(revisions()) == 4 and all(revisions())
    host.allowed, host.allowed_ids = [REPO_A], [1]
    assert len(revisions()) == 4 and not any(revisions())


def test_an_opened_source_shows_only_the_structure_of_the_claims_it_opened():
    host = _Host()
    host.write(REPO_A, "service:b", source_id=1)
    host.write(REPO_B, "service:c", source_id=2, note="moved after the Dec 12 outage")
    host.source, host.source_id = REPO_B, 2
    proposal = host.runtime.propose(
        {
            "operations": [
                {
                    "op": "link_entities",
                    "subgraph": "owners",
                    "subject": {"key": "service:a", "type": "Service"},
                    "predicate": "OWNED_BY",
                    "object": {"key": "team:x", "type": "Team"},
                    "truth": "source_observation",
                    "evidence": [{"source_ref": "repo:owners"}],
                    "description": "team:x owns service:a",
                }
            ]
        },
        pot_id=POT,
    )
    assert proposal.ok, proposal
    assert host.runtime.commit(proposal.plan_id, pot_id=POT, verify=True).ok
    backend = host.runtime.backend

    def read():
        claims = backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
        around = backend.inspection.neighborhood(pot_id=POT, entity_key="service:a")
        return {row.object_key: row for row in claims}, around

    # Without an opening, source 2 shows nothing to a reader of source 1 alone.
    host.allowed, host.allowed_ids = [REPO_A], [1]
    claims, around = read()
    assert set(claims) == {"service:b"}
    assert {edge.to_key for edge in around.edges} == {"service:b"}

    # Source 2 opens DEPENDS_ON: that claim shows by its structure alone; its
    # OWNED_BY claim stays hidden, and so does service:c's own entity, which
    # only source 2 knows, so the claim names it by key.
    host.opened = [(2, REPO_B, ["DEPENDS_ON"])]
    claims, around = read()
    assert set(claims) == {"service:b", "service:c"}
    opened = claims["service:c"]
    assert opened.fact == "service:a depends on service:c"
    assert (opened.description, opened.evidence, opened.valid_at) == (None, (), None)
    assert opened.properties["opened"] is True
    assert "outage" not in repr(opened) and "outage" not in repr(around)
    assert "service:c depends on" not in repr(claims["service:b"])
    assert claims["service:b"].description == "service:a depends on service:b"
    edges = {edge.to_key: edge for edge in around.edges}
    assert set(edges) == {"service:b", "service:c"}
    assert edges["service:c"].properties["fact"] == "service:a depends on service:c"
    assert "service:c" not in {node.key for node in around.nodes}

    # A path through it shows no more than that. Its ends must be the
    # reader's own, or there is no path to show.
    for key in ("service:a", "service:c"):
        host.stores[0].store.entity_property_index[(POT, key)].update(
            prov_sources=[1], prov_repositories=[REPO_A]
        )
    path = backend.inspection.path(pot_id=POT, from_key="service:a", to_key="service:c")
    assert len(path.edges) == 1 and path.edges[0].properties["opened"] is True
    assert "repo:manifest" not in repr(path)

    # A write never sees through an opening: the opened claim is not the
    # writer's to end.
    host.source, host.source_id = REPO_A, 1
    retract = host.runtime.propose(
        {
            "operations": [
                {
                    "op": "retract_claim",
                    "subgraph": "infra_topology",
                    "subject": {"key": "service:a", "type": "Service"},
                    "predicate": "DEPENDS_ON",
                    "object": {"key": "service:c", "type": "Service"},
                    "reason": "gone",
                }
            ]
        },
        pot_id=POT,
    )
    assert not retract.ok and "hidden_from_writer" in str(retract.to_dict())


def test_what_an_opened_claim_hides_cannot_be_found_out_by_asking():
    host = _Host()
    host.write(REPO_B, "service:c", source_id=2, note="after the Dec 12 outage")
    host.allowed, host.allowed_ids = [REPO_A], [1]
    host.opened = [(2, REPO_B, ["DEPENDS_ON"])]
    query = host.runtime.backend.claim_query

    def found(**asked) -> list:
        return query.find_claims(ClaimQueryFilter(pot_id=POT, **asked))

    (row,) = found()
    # Its key tells nothing the structure does not: the same whatever wrote it.
    assert row.claim_key.startswith("opened:") and row.record_id == ""
    assert "semantic_similarity" not in row.properties
    now = datetime.now(timezone.utc)
    for asked in (
        {"valid_at_after": now - timedelta(days=1)},
        {"valid_at_before": now + timedelta(days=1)},
        {"source_ref_in": ("repo:manifest",)},
        {"truth_in": ("source_observation",)},
        {"exact_text_in": ("outage",)},
        # The other end shows by its key alone, so not what kind it is.
        {"subject_label": "Service"},
        {"object_label": "Service"},
        {"endpoint_label": "Service"},
        {"predicate_in": ("OWNED_BY",)},
    ):
        assert found(**asked) == [], asked
        around = host.runtime.backend.inspection.slice(
            pot_id=POT, filter_=ClaimQueryFilter(pot_id=POT, **asked)
        )
        assert around.edges == (), asked
    # A search meets its structure, never the words its source wrote.
    assert [r.object_key for r in found(fact_query="what does service c do")]
    assert found(fact_query="december outage") == []

    # One that ended is not opened: when it ended is not structure.
    host.allowed_ids, host.source, host.source_id = None, REPO_B, 2
    host.allowed, host.opened = None, None
    retract = host.runtime.propose(
        {
            "operations": [
                {
                    "op": "retract_claim",
                    "subgraph": "infra_topology",
                    "subject": {"key": "service:a", "type": "Service"},
                    "predicate": "DEPENDS_ON",
                    "object": {"key": "service:c", "type": "Service"},
                    "reason": "gone",
                }
            ]
        },
        pot_id=POT,
    )
    assert retract.ok, retract
    assert host.runtime.commit(retract.plan_id, pot_id=POT, approved_by="user:1").ok
    host.allowed, host.allowed_ids = [REPO_A], [1]
    host.opened = [(2, REPO_B, ["DEPENDS_ON"])]
    assert found(include_invalidated=True, include_retired=True) == []


def test_a_commit_ends_only_what_its_writer_can_still_see():
    host = _Host()
    host.write(REPO_B, "service:c", source_id=2)
    host.source, host.source_id = REPO_A, 1
    host.allowed, host.allowed_ids = [REPO_A, REPO_B], [1, 2]
    retract = host.runtime.propose(
        {
            "operations": [
                {
                    "op": "retract_claim",
                    "subgraph": "infra_topology",
                    "subject": {"key": "service:a", "type": "Service"},
                    "predicate": "DEPENDS_ON",
                    "object": {"key": "service:c", "type": "Service"},
                    "reason": "gone",
                }
            ]
        },
        pot_id=POT,
    )
    assert retract.ok, retract
    # They lose the source before the plan takes effect.
    host.allowed, host.allowed_ids = [REPO_A], [1]
    refused = host.runtime.commit(retract.plan_id, pot_id=POT, approved_by="user:1")
    assert not refused.ok and "its writer can see" in str(refused.detail)
    host.allowed, host.allowed_ids = None, None
    claims = host.runtime.backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
    assert {row.object_key for row in claims} == {"service:c"}
    # With it back, the same plan goes through.
    host.allowed, host.allowed_ids = [REPO_A, REPO_B], [1, 2]
    assert host.runtime.commit(retract.plan_id, pot_id=POT, approved_by="user:1").ok


def test_an_answer_names_the_sources_behind_only_what_it_shows():
    host = _Host()
    host.write(REPO_A, "service:b", source_id=1)
    host.write(REPO_B, "service:c", source_id=2)
    host.write("github.com/acme/c", "service:d", source_id=3)
    host.allowed, host.allowed_ids = [REPO_A, REPO_B], [1, 2]
    host.opened = [(3, "github.com/acme/c", ["DEPENDS_ON"])]
    with noting_sources() as shown_by:
        rows = host.runtime.backend.claim_query.find_claims(
            ClaimQueryFilter(pot_id=POT)
        )
        assert len(rows) == 3
        by_object = {row.object_key: row for row in rows}
        # A read fetches more than its answer names, and an answer may name a
        # claim by its key, its words or its two ends.
        assert shown_by(json.dumps({"key": by_object["service:b"].claim_key})) == [1]
        assert shown_by(json.dumps([{"text": by_object["service:c"].fact}])) == [2]
        assert shown_by(json.dumps({"service:a": ["service:c"]})) == [2]
        assert shown_by(json.dumps(["service:a", "service:b", "service:c"])) == [1, 2]
        # What another source only opened is not the reader's to lose.
        assert shown_by(json.dumps(by_object["service:d"].properties)) == []
        assert shown_by(json.dumps({"nothing": "here"})) == []
        assert shown_by("not json") == [1, 2]
    with noting_sources() as shown_by:
        host.runtime.backend.claim_query.entity_properties_many(
            pot_id=POT, entity_keys=["service:b", "service:c"]
        )
        assert shown_by(json.dumps({"entities": [{"key": "service:c"}]})) == [2]


def test_a_plan_shown_without_its_claims_names_its_source():
    """Plan history alone holds what a source said, so an answer made from it
    rests on that source, and only on the plans it names."""
    host = _Host()
    host.write(REPO_A, "service:b", source_id=1)
    host.write(REPO_B, "service:c", source_id=2)
    host.allowed, host.allowed_ids = [REPO_A, REPO_B], [1, 2]
    with noting_sources() as shown_by:
        page = host.runtime.history(pot_id=POT, include_claims=False)
        ids = {entry.id for entry in page.entries}
        by_source = {
            plan.source_id: plan.plan_id
            for plan in host.runtime.plan_store.list(pot_id=POT)
        }
        assert ids == set(by_source.values())
        assert shown_by(json.dumps({"entries": sorted(ids)})) == [1, 2]
        assert shown_by(json.dumps({"entries": [by_source[2]]})) == [2]
    with noting_sources() as shown_by:
        host.runtime.commit_status(by_source[1], pot_id=POT)
        assert shown_by(json.dumps({"plan": by_source[1]})) == [1]


def test_a_retracted_claim_is_not_shown_by_the_source_that_opened_it():
    host = _Host()
    host.write(REPO_B, "service:c", source_id=2)
    host.allowed, host.allowed_ids = [REPO_A], [1]
    host.opened = [(2, REPO_B, ["DEPENDS_ON"])]
    backend = host.runtime.backend

    def shown() -> set[str]:
        claims = backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
        around = backend.inspection.neighborhood(pot_id=POT, entity_key="service:a")
        whole = backend.inspection.slice(
            pot_id=POT, filter_=ClaimQueryFilter(pot_id=POT, include_invalidated=True)
        )
        return {
            *(row.object_key for row in claims),
            *(edge.to_key for part in (around, whole) for edge in part.edges),
        }

    # service:a is the reader's own, so what hangs on it can be looked up.
    host.stores[0].store.entity_property_index[(POT, "service:a")].update(
        prov_sources=[1], prov_repositories=[REPO_A]
    )
    assert shown() == {"service:c"}
    host.allowed = host.allowed_ids = host.opened = None
    host.source, host.source_id = REPO_B, 2
    retract = host.runtime.propose(
        {
            "operations": [
                {
                    "op": "retract_claim",
                    "subgraph": "infra_topology",
                    "subject": {"key": "service:a", "type": "Service"},
                    "predicate": "DEPENDS_ON",
                    "object": {"key": "service:c", "type": "Service"},
                    "reason": "gone",
                }
            ]
        },
        pot_id=POT,
        approved_by="owner",
    )
    assert host.runtime.commit(retract.plan_id, pot_id=POT, approved_by="owner").ok, (
        retract
    )
    host.allowed, host.allowed_ids = [REPO_A], [1]
    host.opened = [(2, REPO_B, ["DEPENDS_ON"])]
    assert shown() == set()


def test_an_entity_shows_what_a_note_wrote_about_it_only_to_its_author():
    """Two people's notes, and an import, may touch one entity. It is shown
    to all of them; what each note wrote about it is its author's alone, so
    each sees their own words, and no note replaces what someone else wrote."""
    host = _Host()
    host.allowed_ids = [1]

    def write(who: str | None, **fields) -> None:
        host.author = NoteAuthor(who) if who else None
        host.source, host.source_id = (None, None) if who else (REPO_A, 1)
        host.viewer = who
        subject = f"service:{who or 'import'}"
        operation = {
            **_link("x"),
            "subject": {"key": subject, "type": "Service"},
            "object": {"key": "service:b", "type": "Service", **fields},
            "description": f"{subject} needs it",
        }
        plan = host.runtime.propose({"operations": [operation]}, pot_id=POT)
        assert plan.ok, plan
        assert host.runtime.commit(plan.plan_id, pot_id=POT, verify=True).ok

    def shown(who: str) -> dict:
        host.viewer = who
        host.allowed, host.allowed_ids = [REPO_A], [1]
        backend = host.runtime.backend
        props = backend.claim_query.entity_properties(
            pot_id=POT, entity_key="service:b"
        )
        around = backend.inspection.neighborhood(pot_id=POT, entity_key="service:b")
        (node,) = [node for node in around.nodes if node.key == "service:b"]
        fields = ("name", "summary", "description", "tier", "name=x")
        out = {field: props[field] for field in fields if field in props}
        assert out == {f: node.properties[f] for f in fields if f in node.properties}
        told = repr((props, node.properties))
        assert "prov_note_v" not in told
        for other in {"alice", "bob"} - {who}:
            assert f"{other}s " not in told
        return out

    # A bare mention first: a store fills in the key, which nobody wrote.
    write("bob")
    write("alice", name="alices name", summary="alices words", properties={"tier": "x"})
    # The description a store fills in from her summary is hers as well.
    alices = {
        "name": "alices name",
        "summary": "alices words",
        "description": "alices words",
        "tier": "x",
    }
    assert shown("alice") == alices
    assert shown("bob") == {}
    # Bob's own words are kept beside hers, and each may change their own.
    write("bob", name="bobs name", description="bobs words", properties={"team": "t"})
    assert shown("alice") == alices
    bobs = {
        "name": "bobs name",
        "summary": "bobs words",
        "description": "bobs words",
    }
    assert shown("bob") == bobs
    write("bob", name="bobs new name", properties={"tier": "y"})
    write("alice", properties={"tier": "z"})
    assert shown("alice") == {**alices, "tier": "z"}
    assert shown("bob") == {**bobs, "name": "bobs new name", "tier": "y"}
    # An import's words are everyone's who may read it, whoever wrote before.
    write(None, name="the name", summary="its summary")
    public = {
        "name": "the name",
        "summary": "its summary",
        "description": "its summary",
    }
    assert shown("alice") == {**public, "tier": "z"}
    assert shown("bob") == {**public, "tier": "y"}
    # A name alone does not hide the import's summary from who gave it.
    write("alice", name="alices again")
    assert shown("alice") == {**public, "name": "alices again", "tier": "z"}
    assert shown("bob") == {**public, "tier": "y"}
    # Importing the same words again takes no one's own; new ones replace them.
    write(None, name="the name", summary="its summary")
    assert shown("alice")["name"] == "alices again"
    write(None, name="its new name", summary="its summary")
    public["name"] = "its new name"
    assert shown("alice") == {**public, "tier": "z"}
    # A summary she gives is hers, even when it is only the name again.
    write("alice", name="alices", summary="alices", properties={"name=x": "alices own"})
    given = dict.fromkeys(("name", "summary", "description"), "alices")
    # A value's name may hold any character and still be its author's alone.
    assert shown("alice") == {**given, "tier": "z", "name=x": "alices own"}
    assert shown("bob") == {**public, "tier": "y"}
    # Read to feed new work, a note's values stay with the note.
    host.reuse = True
    assert shown("alice") == shown("bob") == public


# Her words may equal the key, which a store also fills in by itself.
@pytest.mark.parametrize(
    ("words", "imported"),
    [("alices words", True), ("alices words", False), ("service:b", True)],
)
def test_an_authors_own_words_outlast_what_others_note(words, imported):
    host = _Host()
    host.author, host.viewer = NoteAuthor("alice", complete=True), "alice"
    host.write(None, "service:b", name=words)
    # Bob's run missed a source; hers did not.
    host.author, host.viewer = NoteAuthor("bob"), "bob"
    host.write(None, "service:b", subject="service:c", name="bobs words")
    if imported:
        host.write(REPO_A, "service:b", subject="service:d", source_id=1)
    host.allowed, host.allowed_ids = [REPO_A], [1]

    def name(who: str, reuse: bool) -> str | None:
        host.viewer, host.reuse = who, reuse
        return host.runtime.backend.claim_query.entity_properties(
            pot_id=POT, entity_key="service:b"
        ).get("name")

    assert name("alice", False) == name("alice", True) == words
    assert name("bob", False) == "bobs words"
    # A read that feeds new work leaves out only what his run wrote.
    assert name("bob", True) is None


def test_a_correction_keeps_no_evidence_of_another_authors():
    """A correction is stored with the evidence of those before it. What a
    note corrected, and why, is its author's alone."""
    host = _Host(definition=protocols_definition())
    # A run that feeds new work still builds on its author's own words.
    host.reuse = True
    field = protocol_entity(
        "ProtocolField",
        properties={
            "message_key": FIXTURE["names"]["request"],
            "path": "header.Extra",
            "type": "uint8",
        },
    )

    def write(who: str, op: str, subject: dict, **fields) -> None:
        host.author, host.viewer = NoteAuthor(who), who
        operation = {"op": op, "subgraph": "protocols", "subject": subject, **fields}
        plan = host.runtime.propose(
            {"operations": [operation]}, pot_id=POT, approved_by=who
        )
        assert plan.ok, plan
        assert host.runtime.commit(plan.plan_id, pot_id=POT, approved_by=who).ok

    def correct(who: str, **patch) -> None:
        shared = FIXTURE["evidence"]
        evidence = {**shared, "metadata": {**shared["metadata"], "seen_by": who}}
        target = {"key": field["key"], "type": "ProtocolField"}
        write(who, "patch_entity", target, patch=patch, evidence=[evidence])

    write("alice", "upsert_entity", field)
    correct("alice", type="uint16")
    correct("bob", type="uint32")
    correct("bob", byte_offset=3)
    host.reuse = False
    for who, type_, corrected in (
        ("alice", "uint16", {"type"}),
        ("bob", "uint32", {"type", "byte_offset"}),
    ):
        host.viewer = who
        props = host.runtime.backend.claim_query.entity_properties(
            pot_id=POT, entity_key=field["key"]
        )
        assert props["type"] == type_
        evidence = props["correction_evidence"]
        assert set(evidence) == corrected
        assert {item["seen_by"] for kept in evidence.values() for item in kept} == {who}


async def test_a_commit_does_not_name_an_end_it_left_alone(tmp_path):
    """A commit names the ends of the claims it changed. One it did not write
    to may be named by someone else's note."""
    host = _Host(LocalCommitMirror(tmp_path / "commits.sqlite"))
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    host.author = NoteAuthor("bob")
    host.write(None, "service:b", name="bobs name")
    host.author = NoteAuthor("alice")
    host.write(None, "service:b", subject="service:c")
    retract = {**_link("x"), "op": "retract_claim", "reason": "gone"}
    retract["subject"] = {"key": "service:c", "type": "Service"}
    plan = host.runtime.propose(
        {"operations": [retract]}, pot_id=POT, approved_by="alice"
    )
    done = host.runtime.commit(plan.plan_id, pot_id=POT, approved_by="alice")
    assert done.ok, done
    host.viewer, host.allowed_ids = "alice", [1]
    commits = host.runtime.commit_service
    page = await commits.commits_async(pot_id=POT)
    assert len(page["headers"]) == 2
    for header in page["headers"]:
        shown = await commits.commit_show_async(header["commit_id"], pot_id=POT)
        assert shown["ok"] and "service:b" in repr(shown["display_context"])
        assert "bobs name" not in repr(shown)


def test_what_was_noted_before_values_named_their_authors_shows_to_one_author():
    host = _Host()
    host.author = NoteAuthor("alice")
    host.write(None, "service:b", name="alices name")
    host.author = NoteAuthor("bob")
    host.write(None, "service:b")
    stored = host.stores[0].store.entity_property_index
    for key in ("service:a", "service:b"):
        stored[(POT, key)].pop("prov_note_values")
    stored[(POT, "service:a")]["prov_authors"] = ["alice"]
    host.viewer, host.allowed_ids = "alice", [1]
    query = host.runtime.backend.claim_query
    props = query.entity_properties_many(pot_id=POT, entity_keys=KEYS)
    assert props["service:a"]["name"] == "service:a"
    assert "name" not in props["service:b"]


def test_plans_from_a_run_that_missed_a_source_are_not_reused():
    host = _Host()
    plans = {}
    for complete in (False, True):
        host.author = NoteAuthor("alice", complete=complete)
        host.write(None, f"service:{complete}", subject=f"service:s{complete}")
        plans[complete] = max(
            host.runtime.plan_store.list(pot_id=POT), key=lambda plan: plan.created_at
        ).plan_id
    host.viewer, host.allowed_ids = "alice", [1]

    def history() -> str:
        page = host.runtime.history(pot_id=POT, include_claims=True)
        return json.dumps(page.to_dict(), default=str)

    assert plans[False] in history() and plans[True] in history()
    host.reuse = True
    assert plans[False] not in history() and "service:False" not in history()
    assert plans[True] in history()
    # The run that made a plan can still ask what became of it.
    status = host.runtime.commit_status(plans[False], pot_id=POT)
    assert status.status == "committed"
    # Work that writes as no one may use only the complete one again.
    host.author = None
    for complete, answer in ((False, "not_found"), (True, "committed")):
        again = host.runtime.commit(plans[complete], pot_id=POT)
        assert again.status == answer


def test_a_stored_conflict_does_not_tell_what_landed():
    """Found while the writer could read everything, a conflict names the
    revision and plans that caused it. Who reads it later may not."""
    host = _Host()
    host.author = NoteAuthor("alice")
    mine = host.runtime.propose(
        {"operations": [_link("a")], "idempotency_key": "k"}, pot_id=POT
    )
    host.author = NoteAuthor("bob")
    bobs = host.runtime.propose({"operations": [_link("b")]}, pot_id=POT)
    assert host.runtime.commit(bobs.plan_id, pot_id=POT).ok
    host.author = NoteAuthor("alice")
    first = host.runtime.commit(mine.plan_id, pot_id=POT)
    assert first.status == "conflict" and bobs.plan_id in first.detail

    host.viewer, host.allowed_ids = "alice", [1]
    again = host.runtime.propose(
        {"operations": [_link("a")], "idempotency_key": "k"}, pot_id=POT
    )
    for later in (
        host.runtime.commit_status(mine.plan_id, pot_id=POT),
        host.runtime.commit(mine.plan_id, pot_id=POT),
        host.runtime.history(pot_id=POT, include_claims=False),
        again,
    ):
        told = json.dumps(later.to_dict(), default=str)
        assert mine.plan_id in told and "conflict" in told
        assert bobs.plan_id not in told and "now at" not in told
        assert '"_global"' not in told
