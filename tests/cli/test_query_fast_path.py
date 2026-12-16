"""The fast path reads a command line exactly as the Typer commands do, or not at all."""

# ruff: noqa: S101 - pytest tests use assertions intentionally.

from __future__ import annotations

import random
from typing import Any

import pytest
from potpie_context_engine import Success
from potpie_context_engine.core.agent_context_port import (
    CONTEXT_INCLUDE_VALUES,
    CONTEXT_INTENTS,
)
from potpie_context_engine.core.agent_envelope import AgentEnvelope
from potpie_context_engine.core.ontology import PUBLIC_RECORD_TYPES
from potpie_context_engine.core.ports.agent_context import RecordReceipt
from potpie_context_engine.core.source_references import RESOLVE_MODES
from typer.testing import CliRunner

from potpie.cli import app as cli_app
from potpie.cli import fast_path
from potpie.cli.commands import _common, query
from potpie.runtime.catalog_snapshot import CatalogSnapshot
from potpie.runtime.codec import compact_payload

SNAPSHOT = CatalogSnapshot(
    fingerprint="unused",
    capabilities=frozenset(),
    intents=frozenset(CONTEXT_INTENTS),
    modes=frozenset(RESOLVE_MODES),
    includes=frozenset(CONTEXT_INCLUDE_VALUES),
    record_types=frozenset(PUBLIC_RECORD_TYPES),
    read_operations=frozenset({"resolve", "search"}),
)

#: Ordinary invocations. The fast path exists for these, so it must take them.
PLAIN = [
    ["resolve", "fix the retry policy"],
    ["--json", "resolve", "fix the retry policy"],
    ["resolve", "add rate limiting", "--intent", "debugging", "--mode", "balanced"],
    ["--json", "resolve", "add rate limiting", "--limit=5", "--pot", "payments"],
    ["resolve", "--include", "decisions,docs", "what changed"],
    ["search", "retry policy"],
    ["--json", "search", "retry policy", "--limit", "3"],
    ["-v", "--json", "search", "rate limiter", "--scope", "service:checkout"],
    ["search", "passage", "--include", "resources", "--scope", "doc:handbook"],
    ["--json", "search", "ADR", "--intent=docs", "--pot=default"],
    ["record", "--type", "fix", "--summary", "retries need jitter"],
    [
        "--json",
        "record",
        "--type",
        "decision",
        "--summary",
        "use one write path",
        "--detail",
        "rationale=a=b keeps one owner",
        "--detail",
        "alternatives_rejected=two paths",
        "--detail",
        "alternatives_rejected=a queue",
        "--scope",
        "service:inventory-svc, team:core",
    ],
    ["record", "--summary=tabs in makefiles", "--type=Preference"],
]

#: Invocations Click reads in a way a second parser could get wrong.
AMBIGUOUS = [
    # ``--json`` is the summary, the output is text, and the pot is empty.
    ["record", "--type", "fix", "--summary", "--json", "--pot="],
    ["search", "--limit", "-1", "query"],
    ["search", "query", "--scope", "--include"],
    ["resolve", "--", "--intent"],
    ["resolve", "task", "--mode", "fast", "--mode", "deep"],
    ["resolve", "-v", "task"],
    ["--json", "--json", "search", "query"],
    ["--host", "local", "search", "query"],
    ["search", "query", "--profile"],
    ["search", "query", "--profile-plan", "2"],
    ["search", "query", "--code"],
    ["resolve", "task", "--no-code"],
    ["search", "query", "--pot", "managed:api"],
    ["search", "query", "--pot", "local:api"],
    ["search", "one", "two"],
    ["search", "query", "--limit", " 5"],
    ["search", "query", "--limit", "0"],
    ["search", "query", "--intent", "nonsense"],
    ["resolve", "task", "--mode", "turbo"],
    ["search", "query", "--include", "decisions,not_a_family"],
    ["search", "query", "--scope", "malformed"],
    ["search", "query", "--scope", "doc:handbook"],
    ["search", "   "],
    ["record", "--type", "nonsense", "--summary", "text"],
    ["record", "--type", "fix", "--summary", "text", "--detail", "novalue"],
    ["record", "--type", "fix"],
    ["record", "stray", "--type", "fix", "--summary", "text"],
    ["search", "--help"],
    ["search"],
]

_WORDS = [
    "resolve",
    "search",
    "record",
    "--json",
    "-v",
    "--verbose",
    "--host",
    "--intent",
    "--include",
    "--mode",
    "--limit",
    "--scope",
    "--pot",
    "--type",
    "--summary",
    "--detail",
    "--profile",
    "--",
    "--pot=",
    "--limit=7",
    "--mode=DEEP",
    "--type=fix",
    "--intent= docs ",
    "debugging",
    "docs",
    "balanced",
    "fast",
    "decisions, docs",
    "resources",
    "service:checkout",
    "doc:handbook",
    "rationale=because",
    "fix",
    "decision",
    "preference",
    "12",
    "5",
    "0",
    "default",
    "the retry policy",
    "Grüße → ↳",
    "",
    "-",
]


_TEXTS = ["the retry policy", " padded ", "Grüße → ↳", "a=b", "", "x"]
_VALUES: dict[str, dict[str, list[str]]] = {
    "resolve": {
        "--intent": ["debugging", " Docs ", "nonsense"],
        "--include": ["decisions", "decisions, docs", ",", "not_a_family"],
        "--mode": ["fast", "DEEP", "balanced", "turbo"],
        "--limit": ["12", "5", "0", "007", "x"],
        "--pot": ["default", "managed:api", "a:b"],
    },
    "search": {
        "--intent": ["docs", "nonsense"],
        "--include": ["resources", "decisions,docs", "not_a_family"],
        "--limit": ["12", "3", "-1"],
        "--scope": ["service:checkout", "doc:handbook", "a:b, c:d", "malformed"],
        "--pot": ["default", "local:api"],
    },
    "record": {
        "--type": ["fix", "Decision", "nonsense"],
        "--summary": ["retries need jitter", " ", "--json"],
        "--detail": ["rationale=because", "k=a=b", "novalue", "=x"],
        "--scope": ["service:inventory-svc", "bad"],
        "--pot": ["default"],
    },
}


def _random_argv(rng: random.Random) -> list[str]:
    """Mostly well-formed invocations, each with a few things wrong or odd."""
    argv = [flag for flag in ("--json", "-v") if rng.random() < 0.3]
    command = rng.choice(sorted(_VALUES))
    argv.append(command)
    parts: list[list[str]] = []
    if command != "record" and rng.random() < 0.95:
        parts.append([rng.choice(_TEXTS)])
    for option, values in _VALUES[command].items():
        required = command == "record" and option in ("--type", "--summary")
        for _ in range(rng.choice((1, 1, 1, 2)) if option == "--detail" else 1):
            if required or rng.random() < 0.35:
                value = rng.choice(values)
                joined = rng.random() < 0.3
                parts.append([f"{option}={value}"] if joined else [option, value])
    if rng.random() < 0.15:
        parts.append([rng.choice(_WORDS)])
    rng.shuffle(parts)
    return argv + [token for part in parts for token in part]


class _Capture:
    """An engine client that keeps what a command sends instead of sending it."""

    def __init__(self, pot: str | None, sent: list[tuple[Any, ...]]) -> None:
        self._pot = pot
        self._sent = sent

    def _keep(self, operation: str, request: Any, result: Any) -> Any:
        self._sent.append(
            (operation, compact_payload(request), self._pot, _common.is_json())
        )

        async def answer() -> Any:
            return Success(result)

        return answer()

    def resolve(self, request: Any) -> Any:
        return self._keep("resolve", request, _envelope())

    def search(self, request: Any) -> Any:
        return self._keep("search", request, _envelope())

    def record(self, request: Any) -> Any:
        return self._keep(
            "record",
            request,
            RecordReceipt(pot_id="pot", record_type="fix", accepted=True),
        )

    def catalog(self, _request: Any) -> Any:
        async def answer() -> Any:
            raise AssertionError("the catalog is asked only for an unknown include")

        return answer()


def _envelope() -> AgentEnvelope:
    return AgentEnvelope(pot_id="pot", intent="unknown", items=(), coverage=())


def _sent_by_command(
    argv: list[str], monkeypatch: pytest.MonkeyPatch
) -> tuple[Any, ...] | None:
    """``(operation, payload, pot, json)`` the Typer command sends, if it sends."""
    sent: list[tuple[Any, ...]] = []
    monkeypatch.setattr(query, "get_engine_client", lambda pot: _Capture(pot, sent))
    CliRunner().invoke(cli_app.build_app(("resolve",)), argv)
    assert len(sent) <= 1
    return sent[0] if sent else None


def _sent_by_fast_path(argv: list[str]) -> tuple[Any, ...] | None:
    invocation = fast_path.parse(argv)
    if invocation is None:
        return None
    pot = invocation.options.get("--pot")
    if pot is not None and pot.startswith(("local:", "managed:")):
        return None
    payload = fast_path.operation_payload(invocation, SNAPSHOT)
    if payload is None:
        return None
    return invocation.command, payload, pot, invocation.json_output


@pytest.mark.parametrize("argv", PLAIN, ids=" ".join)
def test_a_plain_invocation_is_taken_and_read_as_the_command_reads_it(
    argv: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fast = _sent_by_fast_path(argv)

    assert fast is not None
    assert fast == _sent_by_command(argv, monkeypatch)


@pytest.mark.parametrize("argv", AMBIGUOUS, ids=" ".join)
def test_an_invocation_click_could_read_differently_is_left_to_click(
    argv: list[str],
) -> None:
    assert _sent_by_fast_path(argv) is None


def test_whatever_the_fast_path_takes_it_reads_as_the_command_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Declining is always allowed. Taking an invocation is a claim that the
    # Typer command would send this same operation, payload, pot and mode.
    rng = random.Random(20261213)  # noqa: S311 - a fixed test corpus
    taken = 0
    for _ in range(1500):
        argv = _random_argv(rng)
        fast = _sent_by_fast_path(argv)
        if fast is None:
            continue
        taken += 1
        assert fast == _sent_by_command(argv, monkeypatch), argv
    # The corpus has to reach the claim often enough to test it.
    assert taken >= 300


def test_a_payload_is_what_the_typed_codec_sends_and_the_daemon_decodes(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Outside a checkout, so no code root is sent.
    monkeypatch.chdir(tmp_path)
    from potpie.runtime.codec import decode_request_payload
    from potpie.runtime.operations import EngineOperation
    from potpie_context_engine.requests import SearchRequest

    invocation = fast_path.parse(
        ["search", " rate limiter ", "--include", "decisions", "--limit", "3"]
    )
    assert invocation is not None
    payload = fast_path.operation_payload(invocation, SNAPSHOT)

    assert payload == {
        "query": "rate limiter",
        "include": ["decisions"],
        "max_items": 3,
    }
    decoded = decode_request_payload(EngineOperation.SEARCH, SearchRequest, payload)
    assert decoded.value == SearchRequest(
        query="rate limiter", include=("decisions",), max_items=3
    )
