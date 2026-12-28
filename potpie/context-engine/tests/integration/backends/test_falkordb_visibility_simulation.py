"""Random pots read by random readers, checked against the visibility rule.

Each pot's claims and entities record random sources, notes by random
authors (some from runs that did not record every source), or a repository
with no source id. Each reader allows random sources, may be a note author,
and may read for new work. Every read must show exactly what the rule
allows: claim search, the whole-pot and filtered slices, neighbourhoods at
depth 1 and 2 in every direction (reached through visible claims only), and
paths. SIM_SEEDS runs more pots.
"""

from __future__ import annotations

import json
import os
import random

import pytest
from potpie_context_engine.adapters.outbound.graph.backends import build_backend
from potpie_context_engine.adapters.outbound.graph.falkordb_writer import (
    shutdown_embedded_servers,
)
from potpie_context_engine.core.context_events import EventRef
from potpie_context_engine.core.graph_mutations import EdgeUpsert, EntityUpsert
from potpie_context_engine.core.ports.claim_query import (
    AllowedSources,
    ClaimQueryFilter,
)
from potpie_context_engine.core.reconciliation import MutationBatch
from tests.graph_reliability import backend_factory

pytestmark = pytest.mark.integration

SEEDS = int(os.environ.get("SIM_SEEDS", "5"))
SOURCES = (1, 2, 3, 4)
PEOPLE = ("ada", "bo", "cy")
PREDICATES = ("DEPENDS_ON",)


@pytest.fixture(params=("falkordb_lite", "falkordb"))
def backend(request, tmp_path, monkeypatch):
    backend_factory(request.param, tmp_path, monkeypatch)  # settings; may skip
    built = build_backend(request.param)
    try:
        yield built
    finally:
        for pot_id in built.graph_provider.pot_ids():
            built.graph_provider(pot_id).delete()
        if request.param == "falkordb_lite":
            shutdown_embedded_servers()


def provenance(rng):
    """One element's stored provenance: sources, a note, or an untagged import."""
    kind = rng.random()
    if kind < 0.65:
        return {"prov_sources": sorted(rng.sample(SOURCES, rng.choice((1, 1, 2, 3))))}
    if kind < 0.9:
        return {
            "prov_authors": rng.sample(PEOPLE, rng.choice((1, 2))),
            "prov_partial": rng.random() < 0.3,
        }
    return {"prov_repositories": ["acme/untagged"]}


def visible(props, reader):
    """The reference rule, written from the agreed policy, not the engine's code."""
    ids = props.get("prov_sources") or []
    names = props.get("prov_repositories") or []
    if ids or names:
        return bool(ids) and set(ids) <= reader["ids"]
    if reader["viewer"] is None:
        return True
    if reader["viewer"] not in (props.get("prov_authors") or []):
        return False
    return not (reader["complete"] and props.get("prov_partial"))


def set_props(graph, match, props):
    sets = ", ".join(f"x.{k} = {json.dumps(v)}" for k, v in props.items())
    graph.query(f"{match} SET {sets}")


def build_pot(backend, rng, pot):
    keys = [f"service:s{i}" for i in range(rng.randint(4, 9))]
    # One claim per ordered pair, generated in a fixed order so a seed
    # replays the same pot.
    want, ends, pairs = min(rng.randint(3, 14), len(keys) * (len(keys) - 1)), set(), []
    while len(pairs) < want:
        a, b = rng.sample(keys, 2)
        if (a, b) not in ends:
            ends.add((a, b))
            pairs.append((a, b, rng.choice(PREDICATES)))
    backend.mutation.apply(
        MutationBatch(
            event_ref=EventRef(event_id=f"e-{pot}", source_system="agent", pot_id=pot),
            summary="sim",
            entity_upserts=[
                EntityUpsert(entity_key=k, labels=("Service",)) for k in keys
            ],
            edge_upserts=[
                EdgeUpsert(
                    edge_type=p,
                    from_entity_key=a,
                    to_entity_key=b,
                    properties={"fact": f"{a} {p} {b}"},
                )
                for a, b, p in pairs
            ],
        ),
        expected_pot_id=pot,
    )
    graph = backend.graph_provider(pot)
    # Keyed by the predicate the graph stored: the ontology may rename one.
    stored = {
        (a, b): name
        for a, b, name in graph.query(
            "MATCH ()-[x:RELATES_TO]->() RETURN x.subject_key, x.object_key, x.name"
        ).result_set
    }
    assert len(stored) == len(pairs)
    entities = {k: provenance(rng) for k in keys}
    claims = {(a, b, stored[(a, b)]): provenance(rng) for a, b, _ in pairs}
    for k, props in entities.items():
        set_props(graph, f"MATCH (x:Entity {{entity_key:'{k}'}})", props)
    for (a, b, p), props in claims.items():
        set_props(
            graph,
            f"MATCH ()-[x:RELATES_TO {{subject_key:'{a}', object_key:'{b}'}}]->()",
            props,
        )
    return keys, entities, claims


def random_reader(rng):
    ids = frozenset(rng.sample(SOURCES, rng.randint(0, len(SOURCES))))
    viewer = rng.choice((None, *PEOPLE))
    complete = rng.random() < 0.5
    allowed = AllowedSources(
        ids=ids, require_source_ids=True, viewer=viewer, complete_notes_only=complete
    )
    return allowed, {"ids": set(ids), "viewer": viewer, "complete": complete}


def edge_set(graph_slice):
    return {(e.from_key, e.to_key, e.predicate) for e in graph_slice.edges}


def leaked(graph_slice, entities, claims, reader, where):
    for node in graph_slice.nodes:
        assert visible(entities[node.key], reader), (
            where,
            "hidden node",
            node.key,
            entities[node.key],
        )
    for edge in graph_slice.edges:
        key = (edge.from_key, edge.to_key, edge.predicate)
        assert visible(claims[key], reader), (where, "hidden edge", key, claims[key])


def reachable(center, claims, shown, depth, direction):
    seen_edges, frontier, seen_nodes = set(), {center}, {center}
    for _ in range(depth):
        nxt = set()
        for a, b, p in claims:
            if (a, b, p) not in shown:
                continue
            for here, there, ok in (
                (a, b, direction in ("out", "both")),
                (b, a, direction in ("in", "both")),
            ):
                if ok and here in frontier:
                    seen_edges.add((a, b, p))
                    if there not in seen_nodes:
                        nxt.add(there)
        seen_nodes |= nxt
        frontier = nxt
    return seen_edges


@pytest.mark.parametrize("seed", range(SEEDS))
def test_every_read_matches_the_reference_model(backend, seed):
    rng = random.Random(seed)
    pot = f"pot-sim-{seed}"
    keys, entities, claims = build_pot(backend, rng, pot)
    for _ in range(6):
        allowed, reader = random_reader(rng)
        shown_claims = {k for k, props in claims.items() if visible(props, reader)}
        shown_entities = {k for k, props in entities.items() if visible(props, reader)}
        where = (seed, reader)

        rows = backend.claim_query.find_claims(
            ClaimQueryFilter(pot_id=pot, allowed=allowed)
        )
        assert {
            (r.subject_key, r.object_key, r.predicate) for r in rows
        } == shown_claims, where

        whole = backend.inspection.slice(
            pot_id=pot, filter_=ClaimQueryFilter(pot_id=pot), allowed=allowed
        )
        leaked(whole, entities, claims, reader, ("slice", where))
        assert edge_set(whole) == shown_claims, ("slice edges", where)
        assert {n.key for n in whole.nodes} == shown_entities, ("slice nodes", where)

        subjects = tuple(rng.sample(keys, 2))
        filtered = backend.inspection.slice(
            pot_id=pot,
            filter_=ClaimQueryFilter(pot_id=pot, subject_key_in=subjects),
            allowed=allowed,
        )
        leaked(filtered, entities, claims, reader, ("filtered", where))
        assert edge_set(filtered) == {c for c in shown_claims if c[0] in subjects}, (
            "filtered",
            where,
        )
        ends = {k for c in edge_set(filtered) for k in c[:2]}
        assert {n.key for n in filtered.nodes} == ends & shown_entities, (
            "filtered nodes",
            where,
        )

        center = rng.choice(keys)
        for depth in (1, 2):
            for direction in ("both", "out", "in"):
                near = backend.inspection.neighborhood(
                    pot_id=pot,
                    entity_key=center,
                    depth=depth,
                    direction=direction,
                    allowed=allowed,
                )
                leaked(
                    near,
                    entities,
                    claims,
                    reader,
                    ("neighborhood", center, depth, direction, where),
                )
                expect = reachable(center, claims, shown_claims, depth, direction)
                assert edge_set(near) == expect, (
                    "neighborhood",
                    center,
                    depth,
                    direction,
                    sorted(edge_set(near) ^ expect),
                    where,
                )

        a, b = rng.sample(keys, 2)
        path = backend.inspection.path(
            pot_id=pot, from_key=a, to_key=b, allowed=allowed
        )
        leaked(path, entities, claims, reader, ("path", a, b, where))
