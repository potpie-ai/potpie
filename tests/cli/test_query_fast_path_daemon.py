"""The fast path against a daemon: same answers as the full CLI, one dispatch.

Each test runs ``potpie`` as a process, twice: through the console entry
point, which tries the fast path, and through ``potpie.cli.app``, which never
does. A stand-in daemon scripts the answer and counts what it was sent.
"""

# ruff: noqa: S101 - pytest tests use assertions intentionally.

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

import pytest
from potpie_context_engine import Success
from potpie_context_engine.core.agent_envelope import (
    DEFAULT_OUTPUT_BUDGET_BYTES,
    AgentEnvelope,
    CoverageReport,
    EvidenceItem,
)
from potpie_context_engine.core.ports.agent_context import RecordReceipt

from potpie.cli.telemetry.preferences import TelemetryPreferences, save_preferences
from potpie.runtime import catalog_snapshot
from potpie.runtime.codec import encode_response
from potpie.runtime.protocol import SuccessResponse
from tests.support.scripted_daemon import (
    DROP,
    ScriptedDaemon,
    failure,
    scripted_daemon,
    success,
)

pytestmark = pytest.mark.integration

FAST = "potpie.cli.main"
FULL = "potpie.cli.app"
#: Loading any of these is the cost the fast path exists to avoid.
_HEAVY = ("typer", "httpx", "potpie.runtime.operations", "potpie.cli.app")
_MARKER = "\nLOADED="
_SCRIPT = """
import signal
import sys
signal.signal(signal.SIGINT, signal.default_int_handler)
sys.argv[0] = "potpie"
{prelude}
from {module} import main
try:
    main()
    code = 0
except SystemExit as stop:
    code = stop.code
try:
    sys.stdout.flush()
except OSError:
    pass
loaded = [name for name in {heavy!r} if name in sys.modules]
sys.stderr.write({marker!r} + ",".join(loaded) + "\\n")
raise SystemExit(code)
"""


@dataclass(frozen=True)
class Run:
    stdout: str
    stderr: str
    code: int
    loaded: tuple[str, ...]

    @property
    def shown(self) -> tuple[str, str, int]:
        """What the caller of ``potpie`` can observe."""
        return self.stdout, self.stderr, self.code


@pytest.fixture
def home(tmp_path: Path) -> Path:
    home = tmp_path / "state"
    home.mkdir(mode=0o700)
    # What the full CLI leaves behind after its first compatible handshake.
    assert catalog_snapshot.store(home)
    return home


def _start(
    module: str,
    argv: list[str],
    home: Path,
    prelude: str = "",
    stdout: IO[str] | int = subprocess.PIPE,
    **env: str,
) -> subprocess.Popen[str]:
    """Start ``potpie``; ``prelude`` is Python the child runs before the CLI."""
    root = home.parent
    return subprocess.Popen(  # noqa: S603 - this interpreter and fixed arguments
        [
            sys.executable,
            "-c",
            _SCRIPT.format(
                module=module, heavy=_HEAVY, marker=_MARKER, prelude=prelude
            ),
            *argv,
        ],
        cwd=root,
        env={
            **os.environ,
            "HOME": str(root / "user"),
            "XDG_CONFIG_HOME": str(root / "xdg"),
            "CONTEXT_ENGINE_HOME": str(home),
            "CONTEXT_ENGINE_HOST_MODE": "daemon",
            "POTPIE_TELEMETRY_DISABLED": "1",
            # The developer's own output switches must not reach the child.
            "POTPIE_PLAIN": "",
            "POTPIE_FORCE_UI": "",
            # CI sets this. With it, a failed write leaves nothing for the
            # interpreter to flush at exit, so the exit code and stderr of an
            # unwritable stdout would depend on where the tests run.
            "PYTHONUNBUFFERED": "",
            "NO_COLOR": "1",
            "COLUMNS": "100",
            **env,
        },
        stdout=stdout,
        stderr=subprocess.PIPE,
        # The CLI writes UTF-8 whatever the locale of this process is.
        encoding="utf-8",
    )


def _wait(process: subprocess.Popen[str]) -> Run:
    try:
        stdout, raw_stderr = process.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        raise
    # The marker line is the child script's. What the interpreter writes after
    # it, while it shuts down, is the command's stderr too.
    before, _, marked = raw_stderr.rpartition(_MARKER)
    loaded, _, after = marked.partition("\n")
    return Run(
        stdout=stdout or "",
        stderr=before + after,
        code=process.returncode,
        loaded=tuple(name for name in loaded.split(",") if name),
    )


def _potpie(module: str, argv: list[str], home: Path, **env: str) -> Run:
    return _wait(_start(module, argv, home, **env))


def _wait_until_the_install_is_settled() -> None:
    """A snapshot is not written for a module file that changed moments ago."""
    import potpie
    import potpie_context_engine

    newest = max(
        max(details.st_mtime_ns, details.st_ctime_ns)
        for package in (potpie, potpie_context_engine)
        for root in package.__path__
        for source in Path(root).rglob("*.py")
        for details in (source.stat(),)
    )
    settled_in = (newest + 3_000_000_000 - time.time_ns()) / 1e9
    time.sleep(min(max(settled_in, 0.0), 3.0))


def _wire(value: object) -> object:
    """``value`` as the daemon writes it into a response."""
    response = SuccessResponse(
        protocol_version=3, request_id="-", outcome=Success(value)
    )
    return encode_response(response)["outcome"]["value"]


def _envelope(items: int, *, text: str = "retries need jitter") -> dict[str, Any]:
    envelope = AgentEnvelope(
        pot_id="pot_1",
        intent="debugging",
        items=tuple(
            EvidenceItem(
                include="decisions",
                candidate_key=f"decision:{index}",
                score=0.5,
                payload={"summary": f"{text} {index}", "source_ref": f"adr/{index}"},
                coverage_status="complete",
                breakdown={"semantic": 0.5},
            )
            for index in range(items)
        ),
        coverage=(
            CoverageReport(
                include="decisions", status="complete", candidate_pool=items
            ),
        ),
        overall_confidence="high",
        as_of=datetime(2026, 12, 13, 9, 30, tzinfo=UTC),
    )
    wire = _wire(envelope)
    assert isinstance(wire, dict)
    for item in wire["items"]:
        # A store may hand back whole numbers; JSON carries them as integers.
        item["score"] = 1
    return wire


def _receipt(**changes: Any) -> object:
    fields: dict[str, Any] = {
        "pot_id": "pot_1",
        "record_type": "fix",
        "accepted": True,
        "record_id": "rec_1",
        "mutations_applied": 2,
    }
    return _wire(RecordReceipt(**{**fields, **changes}))


RECORD = ["record", "--type", "fix", "--summary", "retries need jitter"]


@pytest.mark.parametrize(
    ("argv", "value"),
    [
        (["--json", "search", "retry policy", "--limit", "3"], _envelope(3)),
        (["search", "retry policy"], _envelope(3)),
        (
            ["--json", "resolve", "fix the retry policy", "--pot", "payments"],
            _envelope(2),
        ),
        (["resolve", "fix the retry policy", "--mode", "balanced"], _envelope(0)),
        (["--json", *RECORD, "--detail", "why=a=b"], _receipt()),
        (RECORD, _receipt(status="duplicate", mutations_applied=0)),
    ],
    ids=lambda case: " ".join(case) if isinstance(case, list) else "",
)
def test_a_plain_success_is_answered_without_the_command_framework_or_catalog(
    argv: list[str], value: object, home: Path
) -> None:
    with scripted_daemon(home, lambda _request: success(value)) as daemon:
        fast = _potpie(FAST, argv, home)
        full = _potpie(FULL, argv, home)

    assert fast.loaded == ()
    assert {"typer", "potpie.runtime.operations"} <= set(full.loaded)
    assert fast.code == 0
    assert fast.stdout.strip()
    assert fast.shown == full.shown
    by_fast, by_full = _operations(daemon)
    assert _sent(by_fast) == _sent(by_full)


@pytest.mark.parametrize("output", [["--json"], []], ids=["json", "text"])
@pytest.mark.parametrize("items", [80, 90, 400])
def test_a_result_near_the_output_budget_is_cut_exactly_as_the_full_cli_cuts_it(
    items: int, output: list[str], home: Path
) -> None:
    # 87 of these items fit the budget: 80 pass whole, 90 and 400 are cut.
    value = _envelope(items, text="x" * 180)
    argv = [*output, "search", "retry policy"]
    with scripted_daemon(home, lambda _request: success(value)):
        fast = _potpie(FAST, argv, home)
        full = _potpie(FULL, argv, home)

    assert fast.loaded == ()
    assert fast.shown == full.shown
    if output:
        assert len(fast.stdout.encode()) <= DEFAULT_OUTPUT_BUDGET_BYTES + 1


@pytest.mark.parametrize("output", [["--json"], []], ids=["json", "text"])
def test_a_failure_the_daemon_reports_is_shown_as_the_full_cli_shows_it(
    output: list[str], home: Path
) -> None:
    refused = failure(
        category="selection",
        code="pot_not_found",
        message="no pot named 'payments'",
    )
    argv = [*output, "search", "retry policy", "--pot", "payments"]
    with scripted_daemon(home, lambda _request: refused) as daemon:
        fast = _potpie(FAST, argv, home)
        full = _potpie(FULL, argv, home)

    assert fast.code != 0
    assert "no pot named 'payments'" in fast.stdout + fast.stderr
    assert fast.shown == full.shown
    by_fast, by_full = _operations(daemon)
    assert _sent(by_fast) == _sent(by_full)


@pytest.mark.parametrize("output", [["--json"], []], ids=["json", "text"])
def test_a_write_whose_reply_is_lost_is_sent_once_and_reported_as_unknown(
    output: list[str], home: Path
) -> None:
    argv = [*output, *RECORD]
    with scripted_daemon(home, lambda _request: DROP) as daemon:
        fast = _potpie(FAST, argv, home)
        sent_by_fast = len(daemon.operations("record"))
        full = _potpie(FULL, argv, home)

    assert sent_by_fast == 1
    assert fast.code != 0
    assert "inspect operation state before retrying" in fast.stdout + fast.stderr
    assert fast.shown == full.shown


def test_a_write_the_store_refuses_is_not_reported_as_written(home: Path) -> None:
    refused = _receipt(
        accepted=False, status="rejected", mutations_applied=0, detail="unknown scope"
    )
    argv = ["--json", *RECORD]
    with scripted_daemon(home, lambda _request: success(refused)) as daemon:
        fast = _potpie(FAST, argv, home)
        sent_by_fast = len(daemon.operations("record"))
        full = _potpie(FULL, argv, home)

    assert sent_by_fast == 1
    assert fast.code != 0
    assert fast.shown == full.shown


def test_a_daemon_with_another_catalog_is_left_to_the_full_cli(home: Path) -> None:
    argv = ["--json", "search", "retry policy"]
    answer = lambda _request: success(_envelope(1))  # noqa: E731
    with scripted_daemon(home, answer, fingerprint="0" * 64) as daemon:
        fast = _potpie(FAST, argv, home)
        full = _potpie(FULL, argv, home)

    assert daemon.operations("search") == []
    assert fast.code != 0
    assert "potpie.cli.app" in fast.loaded
    assert fast.shown == full.shown


@pytest.mark.parametrize(
    "decline",
    [
        {
            "CONTEXT_ENGINE_HOST_MODE": "in_process",
            "CONTEXT_ENGINE_BACKEND": "embedded",
        },
        {"POTPIE_FORCE_UI": "1"},
    ],
    ids=["in-process host", "styled output"],
)
def test_what_the_fast_path_does_not_cover_runs_the_full_cli(
    decline: dict[str, str], home: Path
) -> None:
    with scripted_daemon(home, lambda _request: success(_envelope(1))):
        declined = _potpie(FAST, ["search", "retry policy"], home, **decline)

    assert "potpie.cli.app" in declined.loaded


def test_the_first_command_records_the_catalog_and_the_next_one_is_fast(
    tmp_path: Path,
) -> None:
    home = tmp_path / "state"
    argv = ["--json", "search", "retry policy"]
    _wait_until_the_install_is_settled()
    with scripted_daemon(home, lambda _request: success(_envelope(1))):
        first = _potpie(FAST, argv, home)
        second = _potpie(FAST, argv, home)

    assert "potpie.runtime.operations" in first.loaded
    assert second.loaded == ()
    assert first.shown == second.shown


@pytest.mark.parametrize(
    ("argv", "decline"),
    [
        # What a shell runs to ask for completions; the words are not a command.
        (RECORD, {"_POTPIE_COMPLETE": "source_bash"}),
        (["--json", *RECORD, "--pot", " "], {}),
    ],
    ids=["shell completion", "blank pot"],
)
def test_a_write_the_full_cli_would_not_send_is_not_sent(
    argv: list[str], decline: dict[str, str], home: Path
) -> None:
    with scripted_daemon(home, lambda _request: success(_receipt())) as daemon:
        fast = _potpie(FAST, argv, home, **decline)
        full = _potpie(FULL, argv, home, **decline)

    assert daemon.operations("record") == []
    assert fast.shown == full.shown


def test_json_output_does_not_depend_on_the_text_layout(home: Path) -> None:
    # The text layout cannot draw this payload; ``--json`` never lays it out.
    value = _envelope(1)
    value["items"][0]["payload"]["relations"] = 1
    argv = ["--json", "search", "retry policy"]
    with scripted_daemon(home, lambda _request: success(value)):
        fast = _potpie(FAST, argv, home)
        full = _potpie(FULL, argv, home)

    assert fast.code == 0
    assert json.loads(fast.stdout)["items"][0]["payload"]["relations"] == 1
    assert fast.shown == full.shown


#: A sink is configured, and the flusher that would ship the spool is not
#: started, so the spool is what the command recorded.
_TELEMETRY = {
    "POTPIE_TELEMETRY_DISABLED": "0",
    "POTPIE_PRODUCT_ANALYTICS_ENABLED": "1",
    "POTPIE_POSTHOG_API_KEY": "phc_scripted",
    "POTPIE_POSTHOG_HOST": "http://127.0.0.1:9",
    "POTPIE_SENTRY_ENABLED": "1",
    "POTPIE_SENTRY_DSN": "http://scripted@127.0.0.1:9/1",
    "POTPIE_TELEMETRY_FLUSHER": "1",
}
_NOT_FOUND = failure(
    category="selection", code="pot_not_found", message="no pot named 'payments'"
)


def _take_spool(home: Path) -> list[dict[str, Any]]:
    path = home.parent / "xdg" / "potpie" / "telemetry" / "spool.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    path.unlink()
    return [json.loads(line) for line in lines]


def _recorded(spool: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    """What was recorded, without the ids and durations that differ per run."""
    recorded: list[tuple[Any, ...]] = []
    for record in spool:
        if record["kind"] == "analytics":
            event = record["event"]
            recorded.append(("analytics", event["event"], sorted(event["properties"])))
        else:
            recorded.append(("metric", record["name"], record["attributes"]))
    return sorted(recorded, key=repr)


@pytest.mark.parametrize(
    ("argv", "outcome"),
    [
        (["--json", "search", "retry policy"], success(_envelope(3))),
        (["resolve", "fix the retry policy"], success(_envelope(2))),
        (["--json", *RECORD], success(_receipt())),
        (["--json", "search", "retry policy", "--pot", "payments"], _NOT_FOUND),
    ],
    ids=["search", "resolve", "record", "failure"],
)
def test_both_paths_record_the_same_telemetry(
    argv: list[str], outcome: object, home: Path
) -> None:
    with scripted_daemon(home, lambda _request: outcome):
        _potpie(FAST, argv, home, **_TELEMETRY)
        by_fast = _take_spool(home)
        _potpie(FULL, argv, home, **_TELEMETRY)
        by_full = _take_spool(home)

    assert by_fast
    assert _recorded(by_fast) == _recorded(by_full)


def test_a_failure_finished_by_the_full_cli_is_timed_from_the_start(
    home: Path,
) -> None:
    def slow(_request: dict[str, Any]) -> object:
        time.sleep(0.4)
        return _NOT_FOUND

    with scripted_daemon(home, slow):
        _potpie(FAST, ["--json", "search", "retry policy"], home, **_TELEMETRY)

    spool = _take_spool(home)
    activation = [
        record["event"]["properties"]["duration_ms"]
        for record in spool
        if record["kind"] == "analytics"
        and "duration_ms" in record["event"]["properties"]
    ]
    contract = [
        record["value"]
        for record in spool
        if record["kind"] == "metric" and record["name"] == "ce.cli.duration_ms"
    ]
    assert activation and contract
    assert min(activation + contract) >= 400


@pytest.mark.parametrize(
    "outcome", [success(_envelope(1)), _NOT_FOUND], ids=["success", "failure"]
)
def test_consent_given_while_the_daemon_answers_applies_to_the_next_command(
    outcome: object, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home.parent / "xdg"))
    argv = ["--json", "search", "retry policy"]

    def opt_in_then_answer(_request: dict[str, Any]) -> object:
        save_preferences(TelemetryPreferences(enabled=True))
        return outcome

    recorded = {}
    with scripted_daemon(home, opt_in_then_answer):
        for module in (FAST, FULL):
            save_preferences(TelemetryPreferences(enabled=False))
            _potpie(module, argv, home, **_TELEMETRY)
            recorded[module] = _take_spool(home)

    assert recorded == {FAST: [], FULL: []}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize(
    "argv",
    [["--json", "search", "retry policy"], ["--json", *RECORD]],
    ids=["search", "record"],
)
def test_a_command_interrupted_while_the_daemon_answers_ends_as_the_full_cli_ends_it(
    argv: list[str], home: Path
) -> None:
    asked = threading.Event()
    release = threading.Event()

    def hold(_request: dict[str, Any]) -> object:
        asked.set()
        release.wait(60)
        return DROP

    ended = {}
    with scripted_daemon(home, hold) as daemon:
        for module in (FAST, FULL):
            asked.clear()
            process = _start(module, argv, home, **_TELEMETRY)
            assert asked.wait(60)
            process.send_signal(signal.SIGINT)
            run = _wait(process)
            ended[module] = (run.shown, _recorded(_take_spool(home)))
        release.set()
        sent = len(daemon.operations(argv[1]))

    assert sent == 2
    shown, recorded = ended[FAST]
    assert shown == ("", "", 130)
    assert recorded
    assert ended[FAST] == ended[FULL]


def _analytics(spool: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The properties of each analytics event in ``spool``, by event name."""
    return {
        record["event"]["event"]: record["event"]["properties"]
        for record in spool
        if record["kind"] == "analytics"
    }


#: Ctrl+C arriving while the answer is decoded and bounded.
_INTERRUPT_BEFORE_THE_RESULT = """
import potpie_context_engine.core.agent_envelope as agent_envelope
def interrupted(*arguments, **options):
    raise KeyboardInterrupt
agent_envelope.bound_agent_envelope = interrupted
"""
#: Ctrl+C arriving while the result is laid out as text.
_INTERRUPT_DURING_LAYOUT = """
import potpie.cli.query_presenter as query_presenter
def interrupted(*arguments, **options):
    raise KeyboardInterrupt
query_presenter._envelope_human = interrupted
query_presenter._record_human = interrupted
"""


def test_a_command_interrupted_before_it_has_its_result_is_recorded_as_cancelled(
    home: Path,
) -> None:
    argv = ["--json", "search", "retry policy"]
    ended = {}
    spooled = {}
    with scripted_daemon(home, lambda _request: success(_envelope(2))) as daemon:
        for module in (FAST, FULL):
            run = _wait(
                _start(
                    module,
                    argv,
                    home,
                    prelude=_INTERRUPT_BEFORE_THE_RESULT,
                    **_TELEMETRY,
                )
            )
            spooled[module] = _take_spool(home)
            ended[module] = (run.shown, _recorded(spooled[module]))
        sent = len(daemon.operations("search"))

    assert sent == 2
    assert ended[FAST][0] == ("", "", 130)
    for module in (FAST, FULL):
        events = _analytics(spooled[module])
        outcome = events["cli_onboarding_activation_command_outcome"]
        assert outcome["outcome"] == "cancelled"
        assert outcome["failure_category"] == "cancellation"
        assert "cli_usage_command_succeeded" not in events
    assert ended[FAST] == ended[FULL]


@pytest.mark.parametrize(
    ("argv", "outcome"),
    [
        (["search", "retry policy"], success(_envelope(2))),
        (RECORD, success(_receipt())),
    ],
    ids=["search", "record"],
)
def test_a_command_interrupted_after_it_has_its_result_is_recorded_as_succeeded(
    argv: list[str], outcome: object, home: Path
) -> None:
    ended = {}
    spooled = {}
    with scripted_daemon(home, lambda _request: outcome) as daemon:
        for module in (FAST, FULL):
            run = _wait(
                _start(
                    module, argv, home, prelude=_INTERRUPT_DURING_LAYOUT, **_TELEMETRY
                )
            )
            spooled[module] = _take_spool(home)
            ended[module] = (run.shown, _recorded(spooled[module]))
        sent = len(daemon.operations(argv[0]))

    assert sent == 2
    assert ended[FAST][0] == ("", "", 130)
    for module in (FAST, FULL):
        events = _analytics(spooled[module])
        assert events["cli_usage_command_succeeded"]["command"] == argv[0]
        activation = events.get("cli_onboarding_activation_command_outcome")
        if argv[0] == "search":
            assert activation is not None
            assert activation["outcome"] == "succeeded"
        else:
            assert activation is None
    assert ended[FAST] == ended[FULL]


def _unwritable(kind: str) -> IO[str]:
    """A stdout that refuses what the command writes to it."""
    if kind == "full disk":
        return open("/dev/full", "w", encoding="utf-8")  # noqa: SIM115
    read, write = os.pipe()
    os.close(read)
    return os.fdopen(write, "w", encoding="utf-8")


_FULL_DISK = pytest.mark.skipif(
    not os.path.exists("/dev/full"), reason="needs /dev/full"
)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipes and devices")
@pytest.mark.parametrize(
    ("kind", "argv", "outcome", "counted_as"),
    [
        pytest.param(
            "full disk",
            ["--json", "search", "retry policy"],
            success(_envelope(2)),
            "unexpected",
            marks=_FULL_DISK,
            id="full disk, json search",
        ),
        pytest.param(
            "full disk",
            ["search", "retry policy"],
            success(_envelope(2)),
            "unexpected",
            marks=_FULL_DISK,
            id="full disk, search",
        ),
        pytest.param(
            "full disk",
            RECORD,
            success(_receipt()),
            "unexpected",
            marks=_FULL_DISK,
            id="full disk, record",
        ),
        pytest.param(
            "closed pipe",
            ["--json", "search", "retry policy"],
            success(_envelope(2)),
            "unexpected",
            id="closed pipe, json search",
        ),
        pytest.param(
            "closed pipe",
            ["search", "retry policy"],
            success(_envelope(2)),
            "ok",
            id="closed pipe, search",
        ),
    ],
)
def test_a_result_that_cannot_be_written_is_still_recorded_as_succeeded(
    kind: str, argv: list[str], outcome: object, counted_as: str, home: Path
) -> None:
    command = next(word for word in argv if not word.startswith("--"))
    ended = {}
    spooled = {}
    with scripted_daemon(home, lambda _request: outcome) as daemon:
        for module in (FAST, FULL):
            with _unwritable(kind) as stdout:
                run = _wait(_start(module, argv, home, stdout=stdout, **_TELEMETRY))
            spooled[module] = _take_spool(home)
            ended[module] = (run.stderr, run.code, _recorded(spooled[module]))
        sent = len(daemon.operations(command))

    assert sent == 2
    for module in (FAST, FULL):
        assert ended[module][1] != 0
        events = _analytics(spooled[module])
        assert events["cli_usage_command_succeeded"]["command"] == command
        assert {
            record["attributes"]["result"]
            for record in spooled[module]
            if record["kind"] != "analytics"
        } == {counted_as}
    if kind == "full disk" and "--json" in argv:
        # The full CLI reports the failure on stdout again and dies of that
        # with a traceback. The fast path adds nothing to what the interpreter
        # says when it exits with the answer still unwritten.
        assert "Traceback" not in ended[FAST][0]
        assert ended[FAST][0]
        assert ended[FULL][0].endswith(ended[FAST][0])
        assert ended[FAST][1:] == ended[FULL][1:]
    else:
        assert ended[FAST] == ended[FULL]


#: Ctrl+C arriving while the output failure is reported as a crash.
_INTERRUPT_DURING_THE_CRASH_REPORT = """
import potpie.cli.telemetry.sentry_runtime as sentry_runtime
def interrupted(*arguments, **options):
    raise KeyboardInterrupt
sentry_runtime.capture_unexpected_cli_error = interrupted
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipes and devices")
@pytest.mark.parametrize(
    ("kind", "argv"),
    [
        pytest.param(
            "closed pipe", ["--json", "search", "retry policy"], id="closed pipe"
        ),
        pytest.param(
            "full disk", ["search", "retry policy"], marks=_FULL_DISK, id="full disk"
        ),
    ],
)
def test_an_unwritten_result_is_counted_when_its_crash_report_is_interrupted(
    kind: str, argv: list[str], home: Path
) -> None:
    ended = {}
    spooled = {}
    with scripted_daemon(home, lambda _request: success(_envelope(2))) as daemon:
        for module in (FAST, FULL):
            with _unwritable(kind) as stdout:
                run = _wait(
                    _start(
                        module,
                        argv,
                        home,
                        prelude=_INTERRUPT_DURING_THE_CRASH_REPORT,
                        stdout=stdout,
                        **_TELEMETRY,
                    )
                )
            spooled[module] = _take_spool(home)
            ended[module] = (run.stderr, run.code, _recorded(spooled[module]))
        sent = len(daemon.operations("search"))

    assert sent == 2
    for module in (FAST, FULL):
        assert ended[module][1] != 0
        names = [
            record["event"]["event"] if record["kind"] == "analytics" else "metric"
            for record in spooled[module]
        ]
        assert names.count("cli_usage_command_succeeded") == 1
        assert {
            record["attributes"]["result"]
            for record in spooled[module]
            if record["kind"] != "analytics"
        } == {"unexpected"}
    assert ended[FAST] == ended[FULL]


def _operations(daemon: ScriptedDaemon) -> tuple[dict[str, Any], dict[str, Any]]:
    """The one operation each of the two runs sent, in order."""
    sent = [
        request
        for request, _agent in daemon.received
        if request["operation"] != "daemon.handshake"
    ]
    assert len(sent) == 2, sent
    return sent[0], sent[1]


def _sent(request: dict[str, Any]) -> tuple[Any, ...]:
    return (
        request["operation"],
        request["selector"],
        request["payload"],
        request["destructive_intent"],
    )
