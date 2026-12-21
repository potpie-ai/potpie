"""Answer ``resolve``, ``search`` and ``record`` without the command framework.

These three commands are what an agent runs on every turn, and against a
running daemon nearly all of their time was spent importing: the command
framework, the HTTP stack, and above all the whole typed operation catalog,
loaded to compute one fingerprint. :func:`try_run` does the same work with
none of that loaded, for the one case that needs none of it: plain arguments,
the local daemon, and a result that prints as it is.

It is an optimistic path, not a second CLI:

* Until the operation is sent it may decline by returning ``None``, having
  printed nothing and changed nothing. The caller then runs the full CLI,
  which produces every refusal, suggestion and help text. It declines on any
  argument it does not parse the obvious way, on anything but the local
  daemon, and whenever the verified catalog snapshot is missing.
* Once the operation is sent it is never sent again. A success this module
  can print is printed. Every other outcome is finished by the full CLI from
  the recorded exchange (``commands.query.resume_recorded``).

The rules a caller relies on are not restated here. Arguments are read with
:mod:`potpie.cli.query_arguments`, results are decoded into the engine's own
types and bounded by the engine's own function, text comes from
:mod:`potpie.cli.query_presenter`, and telemetry is recorded by the functions
the full CLI calls.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from potpie.runtime.catalog_snapshot import CatalogSnapshot
    from potpie.runtime.fast_client import RecordedExchange

#: Root flags that may precede the command. ``--host`` and ``--version`` are
#: not here: they change where or whether the command runs.
_ROOT_FLAGS = {"--json": "json_output", "--verbose": "verbose", "-v": "verbose"}
#: Per command: how many positional arguments, and the options that take one
#: value. Flags such as ``--profile`` are absent on purpose.
_COMMANDS: dict[str, tuple[int, frozenset[str]]] = {
    "resolve": (1, frozenset({"--intent", "--include", "--mode", "--limit", "--pot"})),
    "search": (1, frozenset({"--include", "--intent", "--limit", "--scope", "--pot"})),
    "record": (
        0,
        frozenset({"--type", "--summary", "--detail", "--scope", "--pot"}),
    ),
}
_REPEATABLE = frozenset({"--detail"})
_ORIGIN_PREFIXES = ("local:", "managed:")
#: ``potpie.config.host_registry.REGISTRY_FILE``, which is loaded only when
#: the file exists.
_HOST_REGISTRY_FILE = "cli_hosts.json"
_DEFAULT_MODE = "fast"
_DEFAULT_LIMIT = 12
#: The exit code the command framework gives a command stopped with Ctrl+C.
_EXIT_INTERRUPTED = 130
#: Telemetry consent has not been read yet.
_UNSETTLED: Any = object()
#: Wall-clock time at which this process began loading the install. A
#: snapshot is stored only when every module file it lists was last changed
#: well before this (see ``catalog_snapshot.store``).
_LOADED_AT_NS = time.time_ns()


class Invocation:
    """One command line this module is willing to read."""

    __slots__ = ("command", "json_output", "options", "positional", "verbose")

    def __init__(self, command: str) -> None:
        self.command = command
        self.json_output = False
        self.verbose = False
        self.positional: str | None = None
        #: Option name to its value; ``--detail`` to the list of its values.
        self.options: dict[str, Any] = {}


def parse(argv: Sequence[str]) -> Invocation | None:
    """Read ``argv`` when it can only mean one thing, else ``None``.

    Click accepts more than this: an option value that starts with a dash,
    an empty value, a repeated option, ``--``. Each of those is something a
    second parser could read differently, so each is left to Click.
    """
    seen_flags: set[str] = set()
    index = 0
    while index < len(argv) and argv[index] in _ROOT_FLAGS:
        name = _ROOT_FLAGS[argv[index]]
        if name in seen_flags:
            return None
        seen_flags.add(name)
        index += 1
    if index >= len(argv) or argv[index] not in _COMMANDS:
        return None
    invocation = Invocation(argv[index])
    invocation.json_output = "json_output" in seen_flags
    invocation.verbose = "verbose" in seen_flags
    positionals, options = _COMMANDS[invocation.command]
    index += 1
    while index < len(argv):
        token = argv[index]
        index += 1
        if not token.startswith("-"):
            if positionals == 0 or invocation.positional is not None:
                return None
            invocation.positional = token
            continue
        name, separator, value = token.partition("=")
        if name not in options:
            return None
        if not separator:
            if index >= len(argv):
                return None
            value = argv[index]
            index += 1
            if value.startswith("-"):
                return None
        if not value:
            return None
        if name in _REPEATABLE:
            invocation.options.setdefault(name, []).append(value)
        elif name in invocation.options:
            return None
        else:
            invocation.options[name] = value
    if positionals and invocation.positional is None:
        return None
    return invocation


def operation_payload(
    invocation: Invocation, snapshot: CatalogSnapshot
) -> dict[str, Any] | None:
    """The operation's wire payload, or ``None`` for arguments to refuse.

    The payload is what the typed codec sends for the request the command
    would build: a field still at its default is left off. A value outside
    the vocabulary is not refused here, because the refusal's wording and
    suggestions belong to the full CLI.
    """
    from potpie.cli.query_arguments import (
        canonical_choice,
        code_root_candidates,
        parse_detail_pairs,
        parse_scope_pairs,
        split_includes,
    )

    options = invocation.options
    payload: dict[str, Any] = {}
    try:
        if invocation.command == "record":
            record_type = canonical_choice(
                options.get("--type", ""), snapshot.record_types
            )
            summary = options.get("--summary", "").strip()
            if record_type is None or not summary:
                return None
            payload["record_type"] = record_type
            payload["summary"] = summary
            details = parse_detail_pairs(options.get("--detail"))
            if details:
                payload["details"] = details
            scope = parse_scope_pairs(options.get("--scope"))
            if scope:
                payload["scope"] = scope
            return payload

        text = (invocation.positional or "").strip()
        if not text:
            return None
        intent = options.get("--intent")
        if intent is not None:
            intent = canonical_choice(intent, snapshot.intents)
            if intent is None:
                return None
        limit = _limit(options.get("--limit"))
        includes = split_includes(options.get("--include"))
        if limit is None or not snapshot.includes.issuperset(includes):
            return None
        if invocation.command == "resolve":
            mode = canonical_choice(
                options.get("--mode", _DEFAULT_MODE), snapshot.modes
            )
            if mode is None:
                return None
            payload["task"] = text
            if intent is not None:
                payload["intent"] = intent
            if includes:
                payload["include"] = list(includes)
            if mode != _DEFAULT_MODE:
                payload["mode"] = mode
            if limit != _DEFAULT_LIMIT:
                payload["max_items"] = limit
            code_roots = code_root_candidates()
            if code_roots:
                payload["code_roots"] = list(code_roots)
            return payload

        scope = parse_scope_pairs(options.get("--scope"))
        if {"doc", "document"} & scope.keys() and set(includes) != {"resources"}:
            return None
        payload["query"] = text
        if includes:
            payload["include"] = list(includes)
        if scope:
            payload["scope"] = scope
        if limit != _DEFAULT_LIMIT:
            payload["max_items"] = limit
        if intent is not None:
            payload["intent"] = intent
        code_roots = code_root_candidates()
        if code_roots:
            payload["code_roots"] = list(code_roots)
        return payload
    except ValueError:
        return None


def try_run(argv: Sequence[str]) -> int | None:
    """Run the invocation and return its exit code, or ``None`` to decline.

    ``None`` is returned only while nothing has been sent or printed.
    """
    started_at = time.perf_counter()
    if any(value and name.endswith("_COMPLETE") for name, value in os.environ.items()):
        # Shell completion (``_POTPIE_COMPLETE=...``): the command framework
        # answers it instead of running the command.
        return None
    invocation = parse(argv)
    if invocation is None:
        return None
    client = None
    telemetry: tuple[Any, Any] | None = _UNSETTLED
    try:
        try:
            prepared = _prepare(invocation)
            if prepared is None:
                return None
            client, selector, payload = prepared
            if not client.handshake():
                # The snapshot may describe another catalog than the daemon
                # serves; the full CLI records a new one if it gets through.
                _request_snapshot()
                return None
            operation = client.prepare(
                invocation.command, selector=selector, payload=payload
            )
            # Consent is settled before the operation is sent, as the full
            # CLI settles it; a preference changed meanwhile applies next time.
            telemetry = _consented_telemetry()
        except Exception:  # noqa: BLE001 - nothing was sent; the full CLI explains.
            return None
        exchange = client.dispatch(operation)
    except KeyboardInterrupt:
        return _interrupted(invocation, started_at, telemetry)
    finally:
        if client is not None:
            client.close()
    if not exchange.sent:
        # No connection could be opened for the operation, so it never left.
        return None

    # The operation was sent. From here every path ends in an exit code.
    try:
        finished = _finish(invocation, exchange, started_at, telemetry)
    except KeyboardInterrupt:
        return _EXIT_INTERRUPTED
    except Exception:  # noqa: BLE001 - the recorded exchange is finished below.
        finished = None
    if finished is not None:
        return finished
    return _resume(invocation, exchange, started_at, telemetry)


def _prepare(
    invocation: Invocation,
) -> tuple[Any, tuple[str, str | None], dict[str, Any]] | None:
    """Everything up to an open client, or ``None`` when this path is not it."""
    from pathlib import Path

    from potpie.cli.ui.terminal import configure_output_streams, rich_ui_enabled
    from potpie.config.local_paths import default_home
    from potpie.runtime.settings import ensure_runtime_environment_loaded

    configure_output_streams()
    # A source checkout's ``.env`` may name the home and the host mode.
    ensure_runtime_environment_loaded()
    mode = os.getenv("CONTEXT_ENGINE_HOST_MODE", "daemon").strip().lower()
    if mode == "in_process":
        return None
    pot = invocation.options.get("--pot")
    if pot is not None and (not pot.strip() or pot.startswith(_ORIGIN_PREFIXES)):
        # A blank pot is refused, and a prefixed one names where to look.
        return None
    if (default_home() / _HOST_REGISTRY_FILE).exists():
        # Only a stored registry can point this invocation at a managed host.
        from potpie.config import host_registry

        if host_registry.current_origin() != host_registry.LOCAL:
            return None
    if not invocation.json_output and rich_ui_enabled(as_json=False):
        # Styled terminal output is the full CLI's.
        return None

    from potpie.runtime import catalog_snapshot

    home = Path(os.getenv("CONTEXT_ENGINE_HOME") or default_home()).resolve()
    snapshot = catalog_snapshot.load_verified(home)
    if snapshot is None:
        _request_snapshot()
        return None
    payload = operation_payload(invocation, snapshot)
    if payload is None:
        return None

    from potpie.cli.query_arguments import context_selector_parts
    from potpie.daemon.discovery import load_daemon_connection
    from potpie.runtime.fast_client import FastDaemonClient

    selector = context_selector_parts(pot)
    connection = load_daemon_connection(home)
    client = FastDaemonClient(
        endpoint=connection.discovery.endpoint,
        bearer_token=connection.bearer_token,
        expected_instance_id=connection.discovery.instance_id,
        snapshot=snapshot,
    )
    return client, selector, payload


def _request_snapshot() -> None:
    """Have the full CLI of this process record the catalog it loads."""
    from potpie.runtime import catalog_snapshot

    catalog_snapshot.request_store(unchanged_since_ns=_LOADED_AT_NS)


def _consented_telemetry() -> tuple[Any, Any] | None:
    """``(crash report, analytics)`` settings when a sink may be used, else ``None``.

    Read in the process the user ran, with the user's preference.
    """
    from potpie.runtime.settings import load_runtime_settings

    runtime = load_runtime_settings()
    if not (runtime.crash_reports_on or runtime.product_analytics_on):
        # No sink can be enabled, whatever the user's preference says. The
        # preference is not read, which saves loading what reads it.
        return None

    from potpie.cli.telemetry import settings

    return (
        settings.load_sentry_settings(),
        settings.load_product_analytics_settings(),
    )


def _finish(
    invocation: Invocation,
    exchange: RecordedExchange,
    started_at: float,
    telemetry: tuple[Any, Any] | None,
) -> int | None:
    """Print a plain success and return 0, or ``None`` when it is not one."""
    try:
        result = _result(invocation, exchange)
    except KeyboardInterrupt:
        # The full CLI counts a command stopped before its result is decoded
        # and bounded as cancelled. Nothing is printed yet.
        return _interrupted(invocation, started_at, telemetry)
    if result is None:
        return None
    activation_ms = int(max((time.perf_counter() - started_at) * 1000.0, 0.0))

    # The command has its result, so the full CLI has recorded a success by
    # now. Whatever cuts the output short changes how the command ends, and
    # the success is recorded all the same.
    exit_code = 0
    output_error: OSError | None = None
    try:
        text = _text(invocation, result)
        # Nothing below may send the caller back to the full CLI: the answer
        # is about to be on stdout.
        if invocation.json_output:
            sys.stdout.write(text + "\n")
            sys.stdout.flush()
        else:
            from rich.console import Console

            # What ``print_human_block`` does when styling is off.
            Console().print(text, markup=False)
    except KeyboardInterrupt:
        exit_code = _EXIT_INTERRUPTED
    except SystemExit as stop:
        # Rich leaves this way when the reader of the pipe has gone.
        exit_code = stop.code if isinstance(stop.code, int) else 1
    except OSError as error:
        output_error = error
        exit_code = 1
    try:
        _record_telemetry(
            invocation.command,
            result,
            telemetry,
            json_output=invocation.json_output,
            started_at=started_at,
            activation_ms=activation_ms,
            output_error=output_error,
        )
    except Exception:  # noqa: BLE001, S110 - telemetry never fails a command.
        pass
    if output_error is not None:
        _report_output_error(invocation, output_error)
    return exit_code


def _report_output_error(invocation: Invocation, error: OSError) -> None:
    """Say what the full CLI says when stdout cannot be written."""
    import errno

    try:
        if error.errno == errno.EPIPE:
            # The reader has gone, as in ``potpie --json search ... | head``.
            # That is not worth a message, and the text that is still
            # buffered must not fail again when the interpreter exits.
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        elif not invocation.json_output:
            from potpie.cli.ui.format import print_structured_error

            # ``--json`` reports an error on stdout, which is what failed.
            message = "Unexpected internal error."
            print_structured_error(title=message, message=message)
    except Exception:  # noqa: BLE001, S110 - the exit code already says it failed.
        pass


def _result(invocation: Invocation, exchange: RecordedExchange) -> Any | None:
    """The receipt or bounded envelope of a plain success, else ``None``."""
    from potpie.runtime.fast_client import success_value

    value = success_value(exchange)
    if value is None:
        return None

    from potpie_context_engine.typed_serialization import decode_typed_value

    if invocation.command == "record":
        from potpie_context_engine.core.ports.agent_context import RecordReceipt

        receipt = decode_typed_value(value, RecordReceipt, unknown="ignore")
        # A refused write has its own exit code and its own metrics.
        return receipt if receipt.accepted else None

    from potpie_context_engine.core.agent_envelope import (
        AgentEnvelope,
        bound_agent_envelope,
    )

    from potpie.cli.query_presenter import with_resource_rebuild_hint

    return with_resource_rebuild_hint(
        bound_agent_envelope(decode_typed_value(value, AgentEnvelope, unknown="ignore"))
    )


def _text(invocation: Invocation, result: Any) -> str:
    """What the command prints for ``result``."""
    from potpie.cli import query_presenter

    record = invocation.command == "record"
    if invocation.json_output:
        import json

        payload = query_presenter.record_payload(result) if record else result.to_dict()
        return json.dumps(payload, default=str)
    if record:
        return query_presenter.record_human(result)
    return query_presenter.envelope_human(result)


def _record_telemetry(
    command: str,
    result: Any,
    telemetry: tuple[Any, Any] | None,
    *,
    json_output: bool,
    started_at: float,
    activation_ms: int,
    output_error: OSError | None = None,
) -> None:
    """What the root callback, the command and its boundary record on success.

    ``output_error`` is what stopped the answer from being written. The
    success is recorded with it too, and the command boundary counts the
    invocation as an unexpected error.
    """
    if telemetry is None:
        return

    from potpie.cli.telemetry.contract_metrics import record_cli_contract_metrics
    from potpie.cli.telemetry.query_events import (
        capture_context_result,
        capture_record_succeeded,
    )

    _bind_telemetry(command, telemetry, json_output=json_output)
    if command == "record":
        capture_record_succeeded(item_count=result.mutations_applied)
    else:
        from potpie.cli.telemetry.onboarding_events import (
            capture_activation_command_outcome,
        )

        capture_activation_command_outcome(
            command=command,  # type: ignore[arg-type]
            outcome="succeeded",
            result_kind="context_result",
            duration_ms=activation_ms,
        )
        capture_context_result(
            command=command,  # type: ignore[arg-type]
            item_count=len(result.items),
            confidence=result.overall_confidence,
        )
    if output_error is None:
        record_cli_contract_metrics(
            started_at=started_at, result="ok", error_code="none"
        )
        return

    from potpie.cli.telemetry.sentry_runtime import capture_unexpected_cli_error

    code = "unexpected_cli_error"
    try:
        capture_unexpected_cli_error(
            output_error, error_code=code, error_kind="unexpected"
        )
    finally:
        # Counted even when Ctrl+C stops the report, as the command boundary
        # of the full CLI counts it.
        record_cli_contract_metrics(
            started_at=started_at, result="unexpected", error_code=code
        )


def _bind_telemetry(
    command: str, telemetry: tuple[Any, Any], *, json_output: bool
) -> None:
    """What the root callback does for telemetry before a command body runs."""
    from potpie.cli.telemetry import sentry_runtime
    from potpie.cli.telemetry.context import bind_command_telemetry_context
    from potpie.cli.telemetry.product_analytics import configure_product_analytics

    bind_command_telemetry_context(
        command=command, subcommand=None, json_output=json_output
    )
    crash_reports, analytics = telemetry
    sentry_runtime.configure_cli_sentry(crash_reports)
    configure_product_analytics(analytics)


def _interrupted(
    invocation: Invocation, started_at: float, telemetry: tuple[Any, Any] | None
) -> int:
    """Ctrl+C before an answer arrived: record it and exit as the full CLI does.

    Nothing is printed and nothing is sent again. If the operation had left,
    the daemon may still act on it.
    """
    try:
        if telemetry is _UNSETTLED:
            telemetry = _consented_telemetry()
        if telemetry is not None:
            from potpie.cli.telemetry.contract_metrics import (
                record_cli_contract_metrics,
            )

            command = invocation.command
            _bind_telemetry(command, telemetry, json_output=invocation.json_output)
            if command != "record":
                from potpie.cli.telemetry.onboarding_events import (
                    capture_activation_command_outcome,
                )

                capture_activation_command_outcome(
                    command=command,  # type: ignore[arg-type]
                    outcome="cancelled",
                    result_kind="context_result",
                    duration_ms=int(
                        max((time.perf_counter() - started_at) * 1000.0, 0.0)
                    ),
                    failure_category="cancellation",
                )
            # The command boundary counts an interrupted command this way.
            record_cli_contract_metrics(
                started_at=started_at, result="ok", error_code="none"
            )
    except BaseException:  # noqa: BLE001, S110 - telemetry, or a second Ctrl+C.
        pass
    return _EXIT_INTERRUPTED


def _resume(
    invocation: Invocation,
    exchange: RecordedExchange,
    started_at: float,
    telemetry: tuple[Any, Any] | None,
) -> int:
    """Let the full CLI finish the recorded exchange; never sends anything."""
    try:
        from potpie.cli.commands.query import resume_recorded

        return resume_recorded(
            command=invocation.command,
            json_output=invocation.json_output,
            verbose=invocation.verbose,
            positional=invocation.positional,
            options=invocation.options,
            exchange=exchange,
            started_at=started_at,
            telemetry=telemetry,
        )
    except KeyboardInterrupt:
        return _EXIT_INTERRUPTED
    except Exception:  # noqa: BLE001 - the request was sent; say so and stop.
        sys.stderr.write(
            f"potpie {invocation.command}: the request was sent, but its result "
            "could not be reported. Check before retrying.\n"
        )
        return 1


def _limit(value: str | None) -> int | None:
    if value is None:
        return _DEFAULT_LIMIT
    if not value.isascii() or not value.isdigit():
        return None
    limit = int(value)
    return limit if limit >= 1 else None


__all__ = ["Invocation", "operation_payload", "parse", "try_run"]
