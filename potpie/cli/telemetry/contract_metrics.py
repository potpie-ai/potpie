"""The two metrics every command boundary records.

Kept apart from the shared command helpers so a process that answers without
the command framework records the same metrics from the same code.
"""

from __future__ import annotations

import time
from typing import Final

_CLI_METRIC_ATTRIBUTE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "arch",
        "cli_version",
        "command",
        "error_code",
        "os",
        "output_mode",
        "result",
        "subcommand",
    }
)


def record_cli_contract_metrics(
    *,
    started_at: float,
    result: str,
    error_code: str,
) -> None:
    from potpie_context_engine.bootstrap import sentry_metrics_runtime

    attributes = cli_metric_attributes(result=result, error_code=error_code)
    duration_ms = max((time.perf_counter() - started_at) * 1000.0, 0.0)
    # No flush here: the CLI routes these to the telemetry spool, which a
    # detached flusher ships after the command has already answered.
    try:
        sentry_metrics_runtime.count(
            "ce.cli.invocations_total",
            attributes=attributes,
        )
        sentry_metrics_runtime.distribution(
            "ce.cli.duration_ms",
            duration_ms,
            unit="millisecond",
            attributes=attributes,
        )
    except Exception:  # noqa: BLE001
        pass


def cli_metric_attributes(
    *,
    result: str,
    error_code: str,
) -> dict[str, str | int | float | bool]:
    from potpie.cli.telemetry.context import current_telemetry_context

    telemetry = current_telemetry_context()
    attributes: dict[str, str | int | float | bool] = {
        "error_code": error_code,
        "result": result,
    }
    if telemetry is None:
        return attributes
    for key, value in telemetry.fields().items():
        if key in _CLI_METRIC_ATTRIBUTE_KEYS:
            attributes[key] = value
    return attributes


__all__ = ["cli_metric_attributes", "record_cli_contract_metrics"]
