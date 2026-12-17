"""Reads that filter show only knowledge every source of which the host allows."""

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
from potpie_context_engine.core.graph_journal import CommitReceipt, journal_json
from potpie_context_engine.core.graph_plans import GraphMutationPlanRecord
from potpie_context_engine.core.ports.claim_query import (
    AllowedSources,
    ClaimQueryFilter,
)
from potpie_context_engine.core.repository_visibility import (
    is_hidden,
    plan_hidden,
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

pytestmark = pytest.mark.unit

POT = "pot"
REPO_A = "github.com/acme/a"
REPO_B = "github.com/acme/b"
KEYS = ("service:a", "service:b", "service:c", "service:d")


async def _allow(pot_id: str, access: str) -> None:
    return None


class _Host:
    """The embedding host's answers for the running request."""

    def __init__(self, commit_mirror=None, plan_store=None) -> None:
        self.source: str | None = None
        self.source_id: int | None = None
        # ``None`` from both: the read is not filtered.
        self.allowed: list[str] | None = None
        self.allowed_ids: list[int] | None = None
        # Repositories removed from the pot.
        self.hidden: list[str] | None = None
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
            commit_mirror=commit_mirror,
            commit_authorize=_allow,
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


def test_a_path_routes_around_a_hidden_shortcut():
    host = _Host()
    # Written with no repository, these never hide, so a and x stay visible.
    host.write(None, "service:m")
    host.write(None, "service:x", subject="service:m")
    # The direct a→x claim is known from A alone.
    host.write(REPO_A, "service:x")
    host.hidden = [REPO_A]

    found = host.runtime.backend.inspection.path(
        pot_id=POT, from_key="service:a", to_key="service:x", max_depth=4
    )

    assert [(edge.from_key, edge.to_key) for edge in found.edges] == [
        ("service:a", "service:m"),
        ("service:m", "service:x"),
    ]


def test_an_entity_that_records_no_source_keeps_its_labels_when_reads_filter():
    host = _Host()
    host.write(REPO_A, "service:b")
    # Labelled, but no write recorded a source or any property on it.
    host.stores[0].store.set_entity_label(
        pot_id=POT, entity_key="service:bare", labels=("Service",)
    )
    host.hidden = [REPO_A]
    claims = host.runtime.backend.claim_query

    keys = ("service:a", "service:bare")
    assert claims.entity_keys(pot_id=POT) == ("service:bare",)
    assert claims.entity_labels(pot_id=POT, entity_keys=keys) == {
        "service:bare": ("Service",)
    }


def test_a_repository_removed_from_the_pot_is_hidden_until_it_is_added_back():
    host = _Host()
    host.write(REPO_A, "service:b")
    host.write(REPO_B, "service:c")
    host.write(None, "service:d")
    known = {"service:a", "service:b", "service:c", "service:d"}

    # Removed, with no allow list: everything else is shown; with one, the
    # removal wins over it.
    host.hidden = [REPO_A]
    assert host.seen() == (
        {"service:c", "service:d"},
        known - {"service:b"},
    ) + (known - {"service:b"},)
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

    assert host.seen([]) == (
        {"service:b", "service:c", "service:d"},
        set(KEYS),
        set(KEYS),
    )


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
        # Known outside sources: a write tied to none touched it.
        ({"prov_sources": [3], "prov_repositories": ["NONE"]}, False),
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
    # A read that allows nothing still shows what no source, or no source
    # alone, knows; one that does not filter shows everything.
    assert [
        is_hidden(props, AllowedSources())
        for props in ({"prov_sources": [1]}, {"name": "x"}, cases[8][0])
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
        # Known outside sources, or no source recorded: never hidden.
        ({"prov_sources": [7], "prov_repositories": ["NONE"]}, False, False),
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
    # Source 2 names b, 1 renames it and adds c, then a note tied to no
    # source renames b again, so b is known outside sources.
    host.write(None, "service:b", source_id=2, name="first from 2")
    first = host.runtime.plan_store.list(pot_id=POT)[0]
    host.write(None, "service:b", source_id=1, name="secret from 1")
    host.write(None, "service:c", source_id=1)
    host.write(None, "service:b", name="public note")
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
    # Both commits from source 1 are left out, with its plans.
    assert page["ok"] and len(page["headers"]) == 2
    assert len(plans) == 2
    shown = journal_json([page, details])
    assert "secret from 1" not in shown and "public note" in shown
    # Reverting the note's rename would restore 1's name: the preview
    # withholds it.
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
    # name, and a note tied to no source renames b. Only the note's name is
    # current; A's must not show.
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
    assert "service:c" in shown and "public note" in shown


async def test_a_commit_from_a_source_not_allowed_on_a_visible_record_is_left_out(
    tmp_path,
):
    host = _Host(LocalCommitMirror(tmp_path / "commits.sqlite"))
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    # A note tied to no source creates a->b and names b; A later restates it
    # and renames b.
    host.write(None, "service:b", name="public note")
    host.write(REPO_A, "service:b", name="secret from a")
    host.write(REPO_B, "service:c")
    host.allowed = [REPO_B]
    commits = host.runtime.commit_service

    page = await commits.commits_async(pot_id=POT)
    details = [
        await commits.commit_show_async(header["commit_id"], pot_id=POT)
        for header in page["headers"]
    ]
    assert page["ok"] and len(page["headers"]) == 2
    assert "secret from a" not in journal_json([page, details])


async def test_a_visible_commit_withholds_a_previous_value_from_a_hidden_one(
    tmp_path,
):
    host = _Host(LocalCommitMirror(tmp_path / "commits.sqlite"))
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    # B names b, A renames it, then a note tied to no source renames it
    # again: that last commit records A's name as the previous value.
    host.write(REPO_B, "service:b", name="first from b")
    host.write(REPO_A, "service:b", name="secret from a")
    host.write(None, "service:b", name="public note")
    commits = host.runtime.commit_service

    async def shown(allowed: list[str] | None = None) -> str:
        host.allowed = allowed
        page = await commits.commits_async(pot_id=POT)
        details = [
            await commits.commit_show_async(header["commit_id"], pot_id=POT)
            for header in page["headers"]
        ]
        assert page["ok"] and all(detail["ok"] for detail in details)
        return journal_json(details)

    with_b_only = await shown([REPO_B])
    assert "secret from a" not in with_b_only
    assert "public note" in with_b_only and "[redacted]" in with_b_only
    # Every source that wrote b is allowed, or nothing is filtered: previous
    # values stay.
    assert "secret from a" in await shown([REPO_A, REPO_B])
    assert "secret from a" in await shown()


@pytest.mark.parametrize("by_id", [False, True])
async def test_a_visible_commit_on_what_a_hidden_source_wrote_first_stays_listed(
    tmp_path, by_id
):
    host = _Host(LocalCommitMirror(tmp_path / "commits.sqlite"))
    host.runtime.backend.journal.activate(pot_id=POT, rollback_enabled=True)
    # A creates b; a note tied to no source later renames it, so b is known
    # from A and outside sources.
    if by_id:
        host.write(None, "service:b", name="secret from a", source_id=17)
        host.allowed_ids = [42]
    else:
        host.write(REPO_A, "service:b", name="secret from a")
        host.allowed = [REPO_B]
    host.write(None, "service:b", name="public from b")
    commits = host.runtime.commit_service

    page = await commits.commits_async(pot_id=POT)
    assert page["ok"] and len(page["headers"]) == 1, page
    detail = await commits.commit_show_async(
        page["headers"][0]["commit_id"], pot_id=POT
    )
    # The note's commit is listed and opens, with A's earlier value withheld.
    assert detail["ok"], detail
    shown = journal_json([detail])
    assert "public from b" in shown and "[redacted]" in shown
    assert "secret from a" not in shown and REPO_A not in shown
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


def test_plan_history_says_when_its_scan_stops_and_where_to_continue():
    host = _Host()
    host.write(REPO_B, "service:b")
    visible = host.runtime.plan_store.list(pot_id=POT)[0]
    host.allowed = [REPO_B]

    def hide_newer(start: int, stop: int) -> None:
        for n in range(start, stop):
            host.runtime.plan_store.save(
                replace(
                    visible,
                    plan_id=f"mutation-plan:hidden-{n}",
                    mutation_id=f"hidden-{n}",
                    source_repository=REPO_A,
                    created_at=visible.created_at + timedelta(milliseconds=n + 1),
                )
            )

    def history(**filters):
        return host.runtime.history(
            pot_id=POT, limit=1, include_claims=False, **filters
        )

    # The visible plan is the last the scan reads.
    hide_newer(0, 999)
    last = history()
    # One more hidden plan moves it past the scan.
    hide_newer(999, 1000)
    stopped = history()
    resumed = history(
        until=stopped.next_until, until_plan_id=stopped.next_until_plan_id
    )

    assert [entry.plan_id for entry in last.entries] == [visible.plan_id]
    assert last.next_until is None and last.warnings == ()
    assert stopped.entries == () and stopped.next_until is not None
    assert stopped.warnings and "no graph history matched" not in str(stopped.to_dict())
    assert stopped.to_dict()["next_until"] == stopped.next_until.isoformat()
    assert [entry.plan_id for entry in resumed.entries] == [visible.plan_id]


@pytest.mark.parametrize("store", ["memory", "sqlite"])
def test_plan_history_continues_past_hidden_plans_that_share_a_time(tmp_path, store):
    plans = (
        LocalSqliteGraphPlanStore(tmp_path)
        if store == "sqlite"
        else InMemoryGraphPlanStore()
    )
    host = _Host(plan_store=plans)
    host.write(REPO_B, "service:b")
    visible = plans.list(pot_id=POT)[0]
    host.allowed = [REPO_B]
    # More hidden plans than one scan reads, all newer than the visible plan
    # and all at the same time.
    tied = visible.committed_at + timedelta(seconds=1)
    for n in range(1200):
        plans.save(
            replace(
                visible,
                plan_id=f"mutation-plan:hidden-{n:04d}",
                source_repository=REPO_A,
                created_at=tied,
                committed_at=tied,
            )
        )

    pages, cursor = [], {}
    for _ in range(3):
        page = host.runtime.history(pot_id=POT, limit=1, include_claims=False, **cursor)
        pages.append(page)
        if page.next_until is None:
            break
        assert page.entries == () and page.next_until == tied
        cursor = {
            "until": page.next_until,
            "until_plan_id": page.next_until_plan_id,
        }

    # The first page stops inside the tie; the next one reads past it.
    assert len(pages) == 2
    assert pages[0].to_dict()["next_until_plan_id"] == "mutation-plan:hidden-0200"
    assert [entry.plan_id for entry in pages[1].entries] == [visible.plan_id]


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
