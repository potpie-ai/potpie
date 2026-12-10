"""Stage 5 CLI ergonomics: source shorthand, pot-resolution errors, templates.

Pins the harness-facing conveniences of the harness-led repo ingestion plan:
``source add repo .`` resolves before storing, ambiguous pot inference fails
with a structured error instead of guessing, ``source list`` exposes the
registered location, and ``graph mutation-template`` emits schema-only
skeletons that validate against the real semantic-mutation contract.
"""

from __future__ import annotations

import json
import re

import pytest
import typer
from typer.testing import CliRunner

from potpie.cli import repo_location
from potpie.cli.commands import _common, bootstrap, graph, pots, ui
from potpie.runtime import DestructiveConfirmation
from potpie_context_engine import Success
from potpie_context_engine.results import ResetContextResult
from potpie_context_engine.core.semantic_mutation_validator import (
    validate_semantic_request,
)
from potpie_context_engine.core.semantic_mutations import SemanticMutationRequest

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _reset_state():
    yield
    _common.set_json(False)
    _common.set_runtime(None)


class _ResetClient:
    def __init__(self) -> None:
        self.calls = []

    async def reset_context(self, request, *, confirmation=None):
        self.calls.append((request, confirmation))
        return Success(ResetContextResult(context_id="p1", reset=True))


class _Pot:
    def __init__(self, pot_id: str, name: str, active: bool = False) -> None:
        self.pot_id = pot_id
        self.name = name
        self.active = active


class _Source:
    def __init__(self, kind: str, name: str, location: str | None = None) -> None:
        self.source_id = f"src_{name}"
        self.kind = kind
        self.name = name
        self.location = location or name


class _Pots:
    def __init__(self, pots, sources_by_pot, active=None) -> None:
        self._pots = pots
        self._sources = sources_by_pot
        self._active = active
        self.added = []
        self.repo_defaults = {}

    def list_pots(self):
        return self._pots

    def active_pot(self):
        return self._active

    def use_pot(self, *, ref):
        for pot in self._pots:
            if ref in (pot.pot_id, pot.name):
                for row in self._pots:
                    row.active = row.pot_id == pot.pot_id
                pot.active = True
                self._active = pot
                return pot
        raise ValueError(f"No pot matching '{ref}'.")

    def list_sources(self, *, pot_id):
        return self._sources.get(pot_id, [])

    def add_source(self, *, pot_id, kind, location, name=None):
        self.added.append({"pot_id": pot_id, "kind": kind, "location": location})
        return _Source(kind, name or location, location)

    def repo_default(self, *, repo):
        return self.repo_defaults.get(repo)

    def set_repo_default(self, *, repo, pot_id):
        self.repo_defaults[repo] = pot_id

    def clear_repo_default(self, *, repo):
        return self.repo_defaults.pop(repo, None) is not None

    def list_repo_defaults(self):
        return dict(self.repo_defaults)


class _Host:
    def __init__(self, pots_service, daemon=None, graph=None) -> None:
        self.pots = pots_service
        self.daemon = daemon
        if graph is not None:
            self.graph = graph


class _Daemon:
    def ensure(self):
        return None

    def status(self):
        return {"ready": True, "url": "http://127.0.0.1:8765"}


class _Status:
    def __init__(self, claims: int = 7, entities: int = 3) -> None:
        self.counts = {"claims": claims, "entities": entities}


class _Graph:
    def __init__(self) -> None:
        self.status_calls = []

    def data_plane_status(self, pot_id):
        self.status_calls.append(pot_id)
        return _Status()


# --- source add repo . / current --------------------------------------------


def test_source_add_repo_dot_resolves_before_storing(monkeypatch) -> None:
    monkeypatch.setattr(
        repo_location, "current_git_remote", lambda cwd: "github.com/acme/shop"
    )
    pots_service = _Pots(
        [_Pot("p1", "shop", True)], {}, active=_Pot("p1", "shop", True)
    )
    _common.set_runtime(_Host(pots_service))
    _common.set_json(True)

    result = CliRunner().invoke(pots.source_app, ["add", "repo", "."])
    assert result.exit_code == 0, result.output
    assert pots_service.added[0]["location"] == "github.com/acme/shop"
    payload = json.loads(result.output)
    assert payload["location"] == "github.com/acme/shop"
    assert payload["repo_default_set"] is True
    assert payload["registration_only"] is True
    assert pots_service.repo_defaults == {"github.com/acme/shop": "p1"}


def test_source_add_repo_current_falls_back_to_cwd(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(repo_location, "current_git_remote", lambda cwd: None)
    monkeypatch.chdir(tmp_path)
    pots_service = _Pots(
        [_Pot("p1", "shop", True)], {}, active=_Pot("p1", "shop", True)
    )
    _common.set_runtime(_Host(pots_service))

    result = CliRunner().invoke(pots.source_app, ["add", "repo", "current"])
    assert result.exit_code == 0, result.output
    assert pots_service.added[0]["location"] == str(tmp_path.resolve())
    assert pots_service.repo_defaults == {str(tmp_path.resolve()): "p1"}


def _checkout_with_origin(path, origin: str):
    import subprocess

    path.mkdir(parents=True)
    for args in (["init", "-q"], ["remote", "add", "origin", origin]):
        subprocess.run(["git", *args], cwd=path, check=True)  # noqa: S603, S607
    return path.resolve()


@pytest.mark.parametrize("registered_as", [".", "full path"])
def test_a_checkout_with_a_path_origin_routes_to_the_pot_it_was_registered_to(
    monkeypatch, tmp_path, registered_as
) -> None:
    """A checkout whose origin is a path on this machine is known by its own
    path, whether registered as ``.`` or by its full path, so later writes
    from it route to the default pot it set. Two checkouts whose origins share
    the same relative text stay apart."""
    first = _checkout_with_origin(tmp_path / "one", "repos/origin")
    second = _checkout_with_origin(tmp_path / "two", "repos/origin")
    pots_service = _Pots(
        [_Pot("p1", "one", False), _Pot("p2", "two", False)], {}, active=None
    )
    _common.set_runtime(_Host(pots_service))
    for checkout, pot in ((first, "p1"), (second, "p2")):
        monkeypatch.chdir(checkout)
        location = "." if registered_as == "." else str(checkout)
        result = CliRunner().invoke(
            pots.source_app, ["add", "repo", location, "--pot", pot]
        )
        assert result.exit_code == 0, result.output

    for checkout, pot in ((first, "p1"), (second, "p2")):
        # From any directory inside the checkout, not only its root.
        nested = checkout / "src" / "deep"
        nested.mkdir(parents=True)
        for where in (checkout, nested):
            monkeypatch.chdir(where)
            identity = _common.current_repo_identity_for_cli()
            assert pots_service.repo_defaults.get(identity) == pot, (where, identity)


def _asks_for_a_pot(capsys) -> bool:
    _common.set_json(True)
    try:
        _common.current_repo_identity_for_cli()
    except _common.CliExpectedFailureExit:
        return "ambiguous_pot" in capsys.readouterr().out
    finally:
        _common.set_json(False)
    return False


@pytest.mark.parametrize(
    "case",
    [
        "absolute origin default",
        "trailing .git differs",
        "dot-relative default saved in a subdirectory",
        "registration without a default",
    ],
)
def test_a_link_saved_before_the_upgrade_asks_for_a_pot_instead_of_routing(
    monkeypatch, tmp_path, capsys, case
) -> None:
    """Earlier releases keyed a checkout with a local origin by the origin's
    text, which cannot say which checkout it meant (``/srv/a`` and
    ``/srv/a.git`` share one key). State saved only under it is never
    followed: the CLI asks for a pot, from anywhere in the checkout, until
    the checkout is linked under its own path; clearing that link asks again
    rather than reviving the old one. A managed host never looks it up."""
    origin = {
        "absolute origin default": "/srv/git/Shop.git",
        "trailing .git differs": "/srv/git/Shop",
        "dot-relative default saved in a subdirectory": "./upstream",
        "registration without a default": "/srv/git/Shop.git",
    }[case]
    checkout = _checkout_with_origin(tmp_path / "shop", origin)
    nested = checkout / "src"
    nested.mkdir()
    old_key = (
        str(nested / "upstream") if case.startswith("dot-relative") else "srv/git/shop"
    )
    pots_service = _Pots([_Pot("p1", "shop", False)], {"p1": []}, active=None)
    if case == "registration without a default":
        pots_service._sources["p1"] = [
            _Source("repo", old_key, old_key)  # as main stored '.'
        ]
    else:
        pots_service.repo_defaults[old_key] = "p1"
    _common.set_runtime(_Host(pots_service))
    # Wherever the old link applied (a relative one only where it was saved).
    places = (nested,) if case.startswith("dot-relative") else (checkout, nested)
    for where in places:
        monkeypatch.chdir(where)
        assert _asks_for_a_pot(capsys), where

    # Linked under its own path: it routes there.
    pots_service.repo_defaults[str(checkout)] = "p1"
    monkeypatch.chdir(nested)
    assert _common.current_repo_identity_for_cli() == str(checkout)
    # Cleared again: the old link does not come back.
    del pots_service.repo_defaults[str(checkout)]
    assert _asks_for_a_pot(capsys)
    # A managed host never looks the old key up.
    monkeypatch.setattr(_common, "current_origin", lambda: _common.MANAGED_ORIGIN)
    assert _common.current_repo_identity_for_cli() == str(checkout)


def test_source_add_non_repo_kind_keeps_location_verbatim() -> None:
    pots_service = _Pots(
        [_Pot("p1", "shop", True)], {}, active=_Pot("p1", "shop", True)
    )
    _common.set_runtime(_Host(pots_service))

    result = CliRunner().invoke(pots.source_app, ["add", "linear", "ENG"])
    assert result.exit_code == 0, result.output
    assert pots_service.added[0]["location"] == "ENG"
    assert pots_service.repo_defaults == {}


def test_source_add_repo_no_default_skips_repo_default(monkeypatch) -> None:
    monkeypatch.setattr(
        repo_location, "current_git_remote", lambda cwd: "github.com/acme/shop"
    )
    pots_service = _Pots(
        [_Pot("p1", "shop", True)], {}, active=_Pot("p1", "shop", True)
    )
    _common.set_runtime(_Host(pots_service))
    _common.set_json(True)

    result = CliRunner().invoke(pots.source_app, ["add", "repo", ".", "--no-default"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["repo_default_set"] is False
    assert pots_service.repo_defaults == {}


def test_source_list_includes_location() -> None:
    src = _Source("repo", "shop", "github.com/acme/shop")
    pots_service = _Pots(
        [_Pot("p1", "shop", True)], {"p1": [src]}, active=_Pot("p1", "shop", True)
    )
    _common.set_runtime(_Host(pots_service))
    _common.set_json(True)

    result = CliRunner().invoke(pots.source_app, ["list"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["sources"][0]["location"] == "github.com/acme/shop"


def test_source_list_plain_output_includes_location() -> None:
    src = _Source("repo", "shop", "github.com/acme/shop")
    pots_service = _Pots(
        [_Pot("p1", "shop", True)], {"p1": [src]}, active=_Pot("p1", "shop", True)
    )
    _common.set_runtime(_Host(pots_service))

    result = CliRunner().invoke(pots.source_app, ["list"])

    assert result.exit_code == 0, result.output
    assert "repo: github.com/acme/shop (src_shop)" in result.output


def test_source_list_plain_output_shows_active_pot_resolution(monkeypatch) -> None:
    monkeypatch.setattr(_common, "_current_git_remote", lambda cwd: None)
    src = _Source("repo", "shop", "github.com/acme/shop")
    pots_service = _Pots(
        [_Pot("p1", "shop", True)], {"p1": [src]}, active=_Pot("p1", "shop", True)
    )
    _common.set_runtime(_Host(pots_service))

    result = CliRunner().invoke(pots.source_app, ["list"])

    assert result.exit_code == 0, result.output
    assert "via active pot" in result.output


def test_source_list_plain_output_shows_repo_default_resolution(monkeypatch) -> None:
    monkeypatch.setattr(
        _common, "_current_git_remote", lambda cwd: "github.com/acme/shop"
    )
    match = _Source("repo", "github.com/acme/shop")
    active = _Pot("p3", "fresh", True)
    pots_service = _Pots(
        [_Pot("p1", "shop"), _Pot("p2", "shop-fork"), active],
        {"p1": [match], "p2": [match]},
        active=active,
    )
    pots_service.repo_defaults["github.com/acme/shop"] = "p2"
    _common.set_runtime(_Host(pots_service))

    result = CliRunner().invoke(pots.source_app, ["list"])

    assert result.exit_code == 0, result.output
    assert "via repo default for github.com/acme/shop" in result.output
    assert "shop-fork (p2)" in result.output


def test_source_list_json_includes_resolved_via(monkeypatch) -> None:
    monkeypatch.setattr(
        _common, "_current_git_remote", lambda cwd: "github.com/acme/shop"
    )
    match = _Source("repo", "github.com/acme/shop")
    pots_service = _Pots(
        [_Pot("p1", "shop"), _Pot("p2", "shop-fork")],
        {"p1": [match], "p2": [match]},
        active=None,
    )
    pots_service.repo_defaults["github.com/acme/shop"] = "p2"
    _common.set_runtime(_Host(pots_service))
    _common.set_json(True)

    result = CliRunner().invoke(pots.source_app, ["list"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["resolved_via"] == "repo_default"
    assert payload["repo"] == "github.com/acme/shop"
    assert payload["pot_id"] == "p2"


def test_source_add_targets_active_pot_even_when_repo_matches_other_pots(
    monkeypatch,
) -> None:
    """Registration establishes the mapping: other pots tracking the same repo
    must not divert (or block) `source add repo .` from the active pot."""
    monkeypatch.setattr(
        _common, "_current_git_remote", lambda cwd: "github.com/acme/shop"
    )
    match = _Source("repo", "github.com/acme/shop")
    active = _Pot("p3", "fresh", True)
    pots_service = _Pots(
        [_Pot("p1", "shop"), _Pot("p2", "shop-fork"), active],
        {"p1": [match], "p2": [match]},
        active=active,
    )
    _common.set_runtime(_Host(pots_service))

    result = CliRunner().invoke(pots.source_app, ["add", "repo", "."])
    assert result.exit_code == 0, result.output
    assert pots_service.added[0]["pot_id"] == "p3"


# --- pot resolution errors ----------------------------------------------------


def test_resolve_pot_fails_structured_when_repo_matches_multiple_pots(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        _common, "_current_git_remote", lambda cwd: "github.com/acme/shop"
    )
    match = _Source("repo", "github.com/acme/shop")
    pots_service = _Pots(
        [_Pot("p1", "shop"), _Pot("p2", "shop-fork")],
        {"p1": [match], "p2": [match]},
        active=None,
    )
    _common.set_runtime(_Host(pots_service))
    _common.set_json(True)

    result = CliRunner().invoke(pots.source_app, ["list"])
    assert result.exit_code != 0
    payload = json.loads(result.output)
    assert payload["code"] == "ambiguous_pot"
    assert "shop" in payload["message"] and "shop-fork" in payload["message"]
    assert "--pot" in payload["recommended_next_action"]


def test_resolve_pot_uses_repo_default_before_ambiguous_matches(monkeypatch) -> None:
    monkeypatch.setattr(
        _common, "_current_git_remote", lambda cwd: "github.com/acme/shop"
    )
    match = _Source("repo", "github.com/acme/shop")
    pots_service = _Pots(
        [_Pot("p1", "shop"), _Pot("p2", "shop-fork")],
        {"p1": [match], "p2": [match]},
        active=None,
    )
    pots_service.repo_defaults["github.com/acme/shop"] = "p2"
    host = _Host(pots_service)

    assert _common.resolve_pot_id(host) == "p2"


def test_pot_default_set_and_clear_current_repo(monkeypatch) -> None:
    monkeypatch.setattr(
        _common, "_current_git_remote", lambda cwd: "github.com/acme/shop"
    )
    pots_service = _Pots([_Pot("p1", "shop")], {}, active=None)
    _common.set_runtime(_Host(pots_service))
    _common.set_json(True)

    result = CliRunner().invoke(pots.pot_app, ["default", "set", "p1"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["repo"] == "github.com/acme/shop"
    assert payload["default_pot"]["id"] == "p1"
    assert pots_service.repo_defaults == {"github.com/acme/shop": "p1"}

    result = CliRunner().invoke(pots.pot_app, ["default", "clear"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["cleared"] is True
    assert pots_service.repo_defaults == {}


def test_pot_linked_lists_candidates_and_default(monkeypatch) -> None:
    monkeypatch.setattr(
        _common, "_current_git_remote", lambda cwd: "github.com/acme/shop"
    )
    match = _Source("repo", "github.com/acme/shop")
    pots_service = _Pots(
        [_Pot("p1", "shop"), _Pot("p2", "shop-fork")],
        {"p1": [match], "p2": [match]},
        active=None,
    )
    pots_service.repo_defaults["github.com/acme/shop"] = "p2"
    _common.set_runtime(_Host(pots_service))
    _common.set_json(True)

    result = CliRunner().invoke(pots.pot_app, ["linked"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["repo"] == "github.com/acme/shop"
    assert payload["default_pot_id"] == "p2"
    assert [row["pot_id"] for row in payload["candidates"]] == ["p1", "p2"]
    assert payload["candidates"][1]["default"] is True


def test_pot_info_shows_current_repo_effective_pot(monkeypatch) -> None:
    monkeypatch.setattr(
        _common, "_current_git_remote", lambda cwd: "github.com/acme/shop"
    )
    match = _Source("repo", "github.com/acme/shop")
    active = _Pot("p1", "active-shop", True)
    pots_service = _Pots(
        [active, _Pot("p2", "repo-default")],
        {"p1": [match], "p2": [match]},
        active=active,
    )
    pots_service.repo_defaults["github.com/acme/shop"] = "p2"
    _common.set_runtime(_Host(pots_service))
    _common.set_json(True)

    result = CliRunner().invoke(pots.pot_app, ["info"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["active_pot"]["id"] == "p1"
    assert payload["current_repo"]["effective_pot"]["id"] == "p2"
    assert payload["current_repo"]["reason"] == "repo_default"


def test_pot_use_warns_when_repo_default_differs(monkeypatch) -> None:
    monkeypatch.setattr(
        _common, "_current_git_remote", lambda cwd: "github.com/acme/shop"
    )
    match = _Source("repo", "github.com/acme/shop")
    pots_service = _Pots(
        [_Pot("p1", "fresh"), _Pot("p2", "repo-default")],
        {"p1": [match], "p2": [match]},
        active=None,
    )
    pots_service.repo_defaults["github.com/acme/shop"] = "p2"
    _common.set_runtime(_Host(pots_service))
    _common.set_json(True)

    result = CliRunner().invoke(pots.pot_app, ["use", "p1"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["id"] == "p1"
    assert payload["current_repo"]["effective_pot"]["id"] == "p2"
    assert payload["warnings"]
    assert (
        "repo github.com/acme/shop default remains repo-default (p2)"
        in payload["warnings"][0]
    )
    assert payload["recommended_next_action"] == payload["warnings"][0]


def test_top_level_use_alias_warns_when_repo_default_differs(monkeypatch) -> None:
    monkeypatch.setattr(
        _common, "_current_git_remote", lambda cwd: "github.com/acme/shop"
    )
    match = _Source("repo", "github.com/acme/shop")
    pots_service = _Pots(
        [_Pot("p1", "fresh"), _Pot("p2", "repo-default")],
        {"p1": [match], "p2": [match]},
        active=None,
    )
    pots_service.repo_defaults["github.com/acme/shop"] = "p2"
    _common.set_runtime(_Host(pots_service))
    _common.set_json(True)
    app = typer.Typer()
    bootstrap.register(app)

    result = CliRunner().invoke(app, ["use", "p1"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["id"] == "p1"
    assert payload["origin"] == "local"
    assert payload["warnings"]
    assert payload["recommended_next_action"] == payload["warnings"][0]


def test_pot_use_can_also_set_current_repo_default(monkeypatch) -> None:
    monkeypatch.setattr(
        _common, "_current_git_remote", lambda cwd: "github.com/acme/shop"
    )
    match = _Source("repo", "github.com/acme/shop")
    pots_service = _Pots(
        [_Pot("p1", "fresh"), _Pot("p2", "repo-default")],
        {"p1": [match], "p2": [match]},
        active=None,
    )
    pots_service.repo_defaults["github.com/acme/shop"] = "p2"
    _common.set_runtime(_Host(pots_service))
    _common.set_json(True)

    result = CliRunner().invoke(
        pots.pot_app, ["use", "p1", "--also-default-for-current-repo"]
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["repo_default_set"] is True
    assert payload["warnings"] == []
    assert pots_service.repo_defaults == {"github.com/acme/shop": "p1"}
    assert payload["current_repo"]["effective_pot"]["id"] == "p1"


def test_pot_use_also_default_requires_current_repo(monkeypatch) -> None:
    monkeypatch.setattr(_common, "_current_repo_identity", lambda: None)
    pots_service = _Pots([_Pot("p1", "fresh")], {}, active=None)
    _common.set_runtime(_Host(pots_service))
    _common.set_json(True)

    result = CliRunner().invoke(
        pots.pot_app, ["use", "p1", "--also-default-for-current-repo"]
    )

    assert result.exit_code == 1
    payload = json.loads(result.output)
    assert payload["code"] == "validation_error"
    assert "--also-default-for-current-repo requires a repo" in payload["message"]
    assert pots_service._active is None


def test_pot_reset_dispatches_typed_operation_for_exact_resolved_context(
    monkeypatch,
) -> None:
    selected = _Pot("p1", "shop")
    pots_service = _Pots([selected], {}, active=selected)
    _common.set_runtime(_Host(pots_service))
    _common.set_json(True)
    client = _ResetClient()
    selected_contexts = []

    def engine_client(context_id):
        selected_contexts.append(context_id)
        return client

    monkeypatch.setattr(pots, "get_engine_client", engine_client)

    result = CliRunner().invoke(pots.pot_app, ["reset", "shop", "--confirm"])

    assert result.exit_code == 0, result.output
    assert selected_contexts == ["p1"]
    assert len(client.calls) == 1
    from potpie.runtime.codec import compact_payload

    assert compact_payload(client.calls[0][0]) == {}
    assert client.calls[0][1] == DestructiveConfirmation(confirmed=True)


def test_pot_reset_non_tty_fails_before_dispatch_without_confirmation(
    monkeypatch,
) -> None:
    selected = _Pot("p1", "shop")
    pots_service = _Pots([selected], {}, active=selected)
    _common.set_runtime(_Host(pots_service))
    _common.set_json(True)
    dispatched = False

    def engine_client(context_id):
        nonlocal dispatched
        del context_id
        dispatched = True
        return _ResetClient()

    monkeypatch.setattr(pots, "get_engine_client", engine_client)

    result = CliRunner().invoke(pots.pot_app, ["reset", "shop"])

    assert result.exit_code == 1
    assert json.loads(result.output)["code"] == "destructive_confirmation_required"
    assert dispatched is False


def test_pot_linked_summary_skips_graph_counts(monkeypatch) -> None:
    monkeypatch.setattr(
        _common, "_current_git_remote", lambda cwd: "github.com/acme/shop"
    )
    match = _Source("repo", "github.com/acme/shop")
    graph = _Graph()
    pots_service = _Pots(
        [_Pot("p1", "shop"), _Pot("p2", "shop-fork")],
        {"p1": [match], "p2": [match]},
        active=None,
    )
    _common.set_runtime(_Host(pots_service, graph=graph))
    _common.set_json(True)

    result = CliRunner().invoke(pots.pot_app, ["linked", "--summary"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["counts_included"] is False
    assert "counts" not in payload["candidates"][0]
    assert graph.status_calls == []


def test_ui_pot_option_opens_selected_pot_url(monkeypatch) -> None:
    monkeypatch.setattr(ui, "_auth_headers", lambda daemon: {})
    monkeypatch.setattr(ui, "_probe_ui", lambda base, headers: None)
    monkeypatch.setattr(ui, "_handoff_code", lambda base, headers: ("code-1", None))
    pots_service = _Pots(
        [_Pot("p1", "shop", True)], {}, active=_Pot("p1", "shop", True)
    )
    _common.set_runtime(_Host(pots_service, daemon=_Daemon()))
    _common.set_json(True)

    app = typer.Typer()
    ui.register(app)
    result = CliRunner().invoke(app, ["--pot", "p1", "--no-open"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["pot_id"] == "p1"
    assert payload["url"] == "http://127.0.0.1:8765/ui?host=local&pot=p1&k=code-1"


def test_resolve_pot_prefers_active_when_among_multiple_matches(monkeypatch) -> None:
    monkeypatch.setattr(
        _common, "_current_git_remote", lambda cwd: "github.com/acme/shop"
    )
    match = _Source("repo", "github.com/acme/shop")
    active = _Pot("p2", "shop-fork", True)
    pots_service = _Pots(
        [_Pot("p1", "shop"), active],
        {"p1": [match], "p2": [match]},
        active=active,
    )
    host = _Host(pots_service)
    _common.set_runtime(host)
    assert _common.resolve_pot_id(host) == "p2"


def test_resolve_pot_error_mentions_source_add_when_nothing_resolves(
    monkeypatch,
) -> None:
    monkeypatch.setattr(_common, "_current_git_remote", lambda cwd: None)
    pots_service = _Pots([_Pot("p1", "shop")], {}, active=None)
    _common.set_runtime(_Host(pots_service))
    _common.set_json(True)

    result = CliRunner().invoke(pots.source_app, ["list"])
    assert result.exit_code != 0
    payload = json.loads(result.output)
    assert payload["code"] == "no_active_pot"
    assert "source add repo ." in payload["recommended_next_action"]


# --- mutation templates --------------------------------------------------------


def _fill_placeholders(value):
    """Replace <placeholder> text with schema-conformant dummy values."""
    if isinstance(value, dict):
        return {k: _fill_placeholders(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_fill_placeholders(v) for v in value]
    if isinstance(value, str):
        if value == "<ISO-8601 timestamp>":
            return "2026-06-10T00:00:00+00:00"
        if value.startswith("<verb"):
            return "merged_pr"
        if value == "<pot-id>":
            return "pot-test"
        return re.sub(r"<[^>]+>", "x", value)
    return value


@pytest.mark.parametrize("kind", sorted(graph._MUTATION_TEMPLATES))
def test_mutation_template_validates_against_contract(kind: str) -> None:
    template = _fill_placeholders(graph._MUTATION_TEMPLATES[kind])
    request = SemanticMutationRequest.parse(template, pot_id="pot-test")
    plan = validate_semantic_request(request)
    assert plan.ok, (
        f"{kind} template fails validation: {[i.message for i in plan.errors]}"
    )
    # user_decision claims are medium-risk by contract, so the decision
    # template honestly lands in review_required; everything else auto-applies.
    expected = "review_required" if kind == "decision" else "apply"
    assert plan.decision == expected, f"{kind}: {plan.decision} != {expected}"


def test_mutation_template_command_emits_json() -> None:
    _common.set_json(True)
    result = CliRunner().invoke(
        graph.graph_app, ["mutation-template", "--kind", "repo-baseline"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["result"]["kind"] == "repo-baseline"
    ops = payload["result"]["template"]["operations"]
    assert any(op.get("predicate") == "PROVIDES" for op in ops)


def test_mutation_template_unknown_kind_fails_with_next_action() -> None:
    _common.set_json(True)
    result = CliRunner().invoke(
        graph.graph_app, ["mutation-template", "--kind", "nope"]
    )
    assert result.exit_code != 0
    payload = json.loads(result.output)
    assert payload["error"]["code"] == "unknown_template_kind"
    assert "repo-baseline" in payload["recommended_next_action"]


@pytest.mark.parametrize("kind", sorted(graph._MUTATION_TEMPLATES))
def test_emitted_mutation_template_uses_the_selected_context(kind, tmp_path) -> None:
    from tests.graph_cli_support import _Graph, _Host as GraphHost
    from tests.graph_cli_workbench_doubles import ProposalRecorder, _proposal

    _common.set_json(True)
    emitted = CliRunner().invoke(graph.graph_app, ["mutation-template", "--kind", kind])
    assert emitted.exit_code == 0, emitted.output
    template = _fill_placeholders(json.loads(emitted.output)["result"]["template"])
    assert "pot_id" not in template
    payload_file = tmp_path / "mutation.json"
    payload_file.write_text(json.dumps(template), encoding="utf-8")
    workbench = ProposalRecorder(proposal=_proposal())
    _common.set_runtime(GraphHost(_Graph(), graph_workbench=workbench))

    proposed = CliRunner().invoke(
        graph.graph_app, ["propose", "--file", str(payload_file), "--pot", "p"]
    )

    assert proposed.exit_code == 0, proposed.output
    assert len(workbench.propose_calls) == 1
    assert workbench.propose_calls[0][:2] == (template, "p")


@pytest.mark.parametrize("payload_pot", ["p", "another-pot", None])
def test_mutation_body_cannot_override_context_selection(payload_pot, tmp_path):
    from tests.graph_cli_support import _Graph, _Host as GraphHost
    from tests.graph_cli_workbench_doubles import ProposalRecorder, _proposal

    _common.set_json(True)
    template = _fill_placeholders(graph._MUTATION_TEMPLATES["feature"])
    template["pot_id"] = payload_pot
    payload_file = tmp_path / "mutation.json"
    payload_file.write_text(json.dumps(template), encoding="utf-8")
    workbench = ProposalRecorder(proposal=_proposal())
    _common.set_runtime(GraphHost(_Graph(), graph_workbench=workbench))

    proposed = CliRunner().invoke(
        graph.graph_app, ["propose", "--file", str(payload_file), "--pot", "p"]
    )

    assert proposed.exit_code != 0
    assert json.loads(proposed.output)["error"]["code"] == "validation_error"
    assert workbench.propose_calls == []
