"""Whether search reads code, which checkouts it reads, and how it says so."""

from __future__ import annotations

import subprocess

from potpie.agent_context import AgentContextService
from potpie.config.settings import SettingsResolver
from potpie.pots.contracts import SourceInfo
from potpie_context_engine.core.ports.agent_context import SearchRequest


class _Graph:
    def __init__(self) -> None:
        self.requests: list[SearchRequest] = []

    def search(self, request):
        self.requests.append(request)
        return request


class _Pots:
    def __init__(self, sources, settings=None) -> None:
        self.sources = sources
        self.settings = settings or {}

    def list_sources(self, *, pot_id):
        return self.sources

    def pot_settings(self, *, pot_id):
        return self.settings


def _service(tmp_path, *, pot_settings=None, global_settings=None):
    registered = tmp_path / "registered"
    other = tmp_path / "other"
    for path in (registered, other):
        path.mkdir()
        subprocess.run(["git", "init", "-q", str(path)], check=True)
    pots = _Pots(
        [SourceInfo(source_id="s", kind="repo", name="r", location=str(registered))],
        pot_settings,
    )
    graph = _Graph()
    service = AgentContextService(
        graph=graph,
        pots=pots,
        settings=SettingsResolver(
            config=dict(global_settings or {}), pots=pots, environ={}
        ),
    )
    return service, graph, registered, other


def _search(service, query, **kwargs):
    return service.search(SearchRequest(pot_id="p", query=query, **kwargs))


def test_the_request_flag_beats_the_pot_setting(tmp_path) -> None:
    service, _, _, _ = _service(tmp_path, pot_settings={"search.code": "on"})

    off = _search(service, "retry budget", code=False)
    on = _search(service, "retry budget")

    assert "code" not in off.include
    assert off.metadata["sources"]["code"] == {"enabled": False, "reason": "request"}
    assert "code" in on.include
    assert on.metadata["sources"]["code"]["reason"] == "pot"
    assert on.metadata["family_max_share"] == {"code": 0.33}


def test_auto_searches_code_for_identifiers_and_paths_only(tmp_path) -> None:
    service, _, _, _ = _service(tmp_path, global_settings={"search.code": "auto"})

    for query in ("retry_budget", "billing/retry.py", "parseRefund"):
        assert "code" in _search(service, query).include, query
    prose = _search(service, "why do refunds fail")
    assert "code" not in prose.include
    assert prose.metadata["sources"]["code"]["reason"] == "auto:no_match"


def test_only_checkouts_registered_to_the_pot_are_searched(tmp_path) -> None:
    service, _, registered, other = _service(tmp_path)

    request = _search(service, "x", code=True, code_roots=(str(other),))

    assert request.code_roots == (str(registered),)
    assert request.metadata["sources"]["code"]["roots"] == 1
