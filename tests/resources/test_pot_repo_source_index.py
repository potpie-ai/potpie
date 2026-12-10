"""The repo→pot index: every live pot's repo sources in one pot-service call.

Callers resolving "which pot owns this working tree" need the repo sources of
every pot. Asking pot by pot costs one read per pot, so the pot service answers
it once, from one load of its state.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from potpie.pots.contracts import PotRepoSource
from potpie.pots.local_service import LocalPotManagementService
from potpie.pots.local_store import LocalPotStore
from potpie.runtime.root_services import PotResourceService

pytestmark = pytest.mark.unit


def _service(tmp_path) -> LocalPotManagementService:
    return LocalPotManagementService(
        store=LocalPotStore(home=tmp_path / "home"),
        backend=SimpleNamespace(),
    )


def test_index_joins_every_repo_source_to_its_pot(tmp_path) -> None:
    pots = _service(tmp_path)
    shop = pots.create_pot(name="shop", use=True)
    fork = pots.create_pot(name="shop-fork")
    pots.add_source(pot_id=shop.pot_id, kind="repo", location="github.com/acme/shop")
    pots.add_source(pot_id=fork.pot_id, kind="repo", location="github.com/acme/shop")
    pots.add_source(
        pot_id=fork.pot_id, kind="repo", location="/srv/acme/ops", name="ops"
    )

    assert pots.list_repo_sources() == [
        PotRepoSource(
            pot_id=shop.pot_id,
            pot_name="shop",
            name="github.com/acme/shop",
            location="github.com/acme/shop",
        ),
        PotRepoSource(
            pot_id=fork.pot_id,
            pot_name="shop-fork",
            name="github.com/acme/shop",
            location="github.com/acme/shop",
        ),
        PotRepoSource(
            pot_id=fork.pot_id,
            pot_name="shop-fork",
            name="ops",
            location="/srv/acme/ops",
        ),
    ]


def test_index_carries_only_repo_sources(tmp_path) -> None:
    pots = _service(tmp_path)
    pot = pots.create_pot(name="shop", use=True)
    pots.add_source(pot_id=pot.pot_id, kind="github", location="acme/shop")
    pots.add_source(pot_id=pot.pot_id, kind="linear", location="ACME")

    assert pots.list_repo_sources() == []
    assert len(pots.list_sources(pot_id=pot.pot_id)) == 2


def test_index_agrees_with_the_per_pot_walk_it_replaces(tmp_path) -> None:
    pots = _service(tmp_path)
    for name, location in (("shop", "github.com/acme/shop"), ("ops", "/srv/ops")):
        pot = pots.create_pot(name=name)
        pots.add_source(pot_id=pot.pot_id, kind="repo", location=location)
    pots.create_pot(name="empty")

    walked = [
        (pot.pot_id, pot.name, source.name, source.location)
        for pot in pots.list_pots()
        for source in pots.list_sources(pot_id=pot.pot_id)
        if source.kind == "repo"
    ]

    assert [
        (row.pot_id, row.pot_name, row.name, row.location)
        for row in pots.list_repo_sources()
    ] == walked


def test_index_is_empty_before_any_pot_exists(tmp_path) -> None:
    assert _service(tmp_path).list_repo_sources() == []


def test_the_root_pot_service_serves_the_same_index(tmp_path) -> None:
    pots = _service(tmp_path)
    pot = pots.create_pot(name="shop", use=True)
    pots.add_source(pot_id=pot.pot_id, kind="repo", location="github.com/acme/shop")

    assert PotResourceService(pots).list_repo_sources() == pots.list_repo_sources()


def test_a_source_added_by_pot_name_is_filed_under_the_pot_id(tmp_path) -> None:
    pots = _service(tmp_path)
    shop = pots.create_pot(name="shop", use=True)

    source = pots.add_source(pot_id="shop", kind="repo", location="/srv/acme/shop")

    assert [row.pot_id for row in pots.list_repo_sources()] == [shop.pot_id]
    assert [s.source_id for s in pots.list_sources(pot_id=shop.pot_id)] == [
        source.source_id
    ]
    assert pots.list_sources(pot_id="shop") == pots.list_sources(pot_id=shop.pot_id)
    pots.remove_source(pot_id="shop", source_id=source.source_id)
    assert pots.list_repo_sources() == []


def test_a_default_stored_with_an_explicit_default_port_still_routes(
    tmp_path,
) -> None:
    """Older versions kept ``:443``; the repo must keep reaching its pot."""
    pots = _service(tmp_path)
    shop = pots.create_pot(name="shop", use=True)
    other = pots.create_pot(name="other")
    pots.store.set_repo_default(repo="/unused", pot_id=other.pot_id)
    state = pots.store._load()
    state["repo_defaults"] = {
        "github.com:443/acme/shop": shop.pot_id,
        "github.com:8443/acme/shop": other.pot_id,
    }
    pots.store._path.write_text(json.dumps(state), encoding="utf-8")

    assert pots.repo_default(repo="https://github.com/acme/shop.git") == shop.pot_id
    assert pots.repo_default(repo="github.com:8443/acme/shop") == other.pot_id
