"""Graph commands through ``EngineClient`` plus root-owned backend administration.

CLI code never touches a store directly; everything goes through the capability
ports. Unbuilt projections (semantic/inspection/analytics/snapshot on profiles
that lack them) surface as the structured not-implemented contract.
"""

from __future__ import annotations

import json
import re
import shlex
import sys
import time
from contextlib import contextmanager
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any

import typer

from potpie_context_engine.bootstrap.observability_runtime import get_observability
from potpie_context_engine.core.workbench_service import (
    graph_error_envelope,
    graph_not_implemented_envelope,
    graph_success_envelope,
    new_graph_request_id,
    normalize_catalog_result,
    normalize_workbench_result,
)
from potpie.cli.commands._common import (
    CliCancellationExit,
    EngineClientError,
    EXIT_UNAVAILABLE,
    EXIT_VALIDATION,
    confirm_destructive_operation,
    contract,
    current_origin,
    empty_pot_warnings,
    emit,
    fail,
    get_engine_client,
    get_root_runtime,
    get_pot_service,
    is_json,
    json_error_formatter,
    parse_scope_pairs,
    pot_scope_human,
    pot_scope_info,
    resolve_pot_id,
    run_engine_operation,
    run_engine_outcome,
    set_json,
)
from potpie.config.host_registry import MANAGED, persisted_origin, qualify
from potpie.cli.commands.graph_commits import register_commit_commands
from potpie.cli.catalog_presenter import render_catalog
from potpie.cli.snapshot_io import (
    check_export_destination,
    local_path,
    read_snapshot,
    recover_interrupted_replace,
    write_snapshot,
)
from potpie.cli.read_presenter import (
    build_presentation_context,
    engine_fetch_was_full,
    prepare_items,
    render_items_bullets,
    render_items_table,
    render_timeline_events,
    render_timeline_table,
)
from potpie.cli.telemetry.product_analytics import AnalyticsValue
from potpie.cli.telemetry.usage_events import (
    capture_usage_command_succeeded,
)
from potpie_context_engine.core.adjustments import (
    REASON_CANONICAL_ALIAS,
    REASON_CANONICAL_CASE,
    REASON_EXPLICIT_SINCE,
    REASON_MACHINE_JSON,
    REASON_MAXIMUM_SUPPORTED,
    REASON_UNIT_ALIAS,
    Adjustment,
    adjustment_dicts,
    adjustment_lines,
    with_adjustments,
)
from potpie_context_engine.core.agent_envelope import DEFAULT_OUTPUT_BUDGET_BYTES
from potpie_context_engine.core.cli_commands import (
    append_pot,
    graph_neighborhood_command,
    graph_read_command,
    graph_search_entities_command,
    is_template,
    join_command,
)
from potpie_context_engine.core.errors import CapabilityNotImplemented
from potpie_context_engine.core.graph_contract import (
    GRAPH_CONTRACT_VERSION as DATA_PLANE_CONTRACT_VERSION,
)
from potpie_context_engine.core.graph_contract import ONTOLOGY_VERSION
from potpie_context_engine.core.graph_workbench_ontology import ontology_contract
from potpie_context_engine.core.ports.graph_service import bound_graph_read_result
from potpie_context_engine.core.resource_projection import project_public_metadata
from potpie_context_engine.core.vocabulary import (
    local_claim_subgraphs,
    local_entity_types,
    local_predicates,
    resolve_claim_subgraph,
    resolve_entity_type,
    resolve_predicate,
    vocabulary_from_catalog,
)
from potpie_context_engine.core.graph_workbench import (
    GRAPH_WORKBENCH_COMMANDS,
    GraphUnsupported,
    GraphWorkbenchStatus,
)
from potpie_context_engine.domain.ports.observability import SPAN_KIND_INTERNAL
from potpie_context_engine.core.graph_views import (
    INCLUDE_TO_VIEW,
    resolve_subgraph_name,
    resolve_view_selector,
    view_depth_bounds,
)
from potpie_context_engine.requests import (
    CatalogRequest as EngineCatalogRequest,
    DataPlaneStatusRequest as EngineDataPlaneStatusRequest,
    DescribeRequest as EngineDescribeRequest,
    ExportSnapshotRequest as EngineExportSnapshotRequest,
    GraphPathRequest as EngineGraphPathRequest,
    HistoryRequest as EngineHistoryRequest,
    ImportSnapshotRequest as EngineImportSnapshotRequest,
    InboxAddRequest as EngineInboxAddRequest,
    InboxClaimRequest as EngineInboxClaimRequest,
    InboxCloseRequest as EngineInboxCloseRequest,
    InboxListRequest as EngineInboxListRequest,
    InboxMarkAppliedRequest as EngineInboxMarkAppliedRequest,
    InboxMarkRejectedRequest as EngineInboxMarkRejectedRequest,
    InboxShowRequest as EngineInboxShowRequest,
    NeighborhoodRequest as EngineNeighborhoodRequest,
    NudgeRequest as EngineNudgeRequest,
    ProposeRequest as EngineProposeRequest,
    QualityRequest as EngineQualityRequest,
    ReadRequest as EngineReadRequest,
    RepairRequest as EngineRepairRequest,
    SearchEntitiesRequest as EngineSearchEntitiesRequest,
    StatsRequest as EngineStatsRequest,
)
from potpie_context_engine.domain.nudge import NUDGE_EVENT_HELP

graph_app = typer.Typer(help="Graph reads/admin via capability ports.")
inbox_app = typer.Typer(help="Pending graph-work inbox.")
quality_app = typer.Typer(help="Read-only graph quality reports.")
stats_app = typer.Typer(
    help="Read-only graph stats over one cohort, from one full claim scan."
)
bulk_app = typer.Typer(help="Chunked semantic graph mutation application.")
backend_app = typer.Typer(help="GraphBackend profile selection + health.")
timeline_app = typer.Typer(help="Timeline reads over the active project pot.")

graph_app.add_typer(inbox_app, name="inbox")
graph_app.add_typer(quality_app, name="quality")
graph_app.add_typer(stats_app, name="stats")
graph_app.add_typer(bulk_app, name="bulk")

# Graph command bodies are bounded to the shared agent output budget minus a
# reserve for the workbench envelope wrapped around them, so the emitted JSON
# as a whole stays within ``DEFAULT_OUTPUT_BUDGET_BYTES``.
_ENVELOPE_RESERVE_BYTES = 2_048
_GRAPH_BODY_BUDGET_BYTES = DEFAULT_OUTPUT_BUDGET_BYTES - _ENVELOPE_RESERVE_BYTES


def _emitted_size(value: Any) -> int:
    """Bytes ``value`` takes as ``emit`` writes it: ASCII JSON, escapes included."""
    return len(json.dumps(value, default=str))


def _rerun_pot(pot_id: str) -> str:
    """The ``--pot`` value a follow-up command needs to reach the same host.

    A ref such as ``managed:api`` moves only this invocation to its host, so
    a rerun that names the bare id would run against the default host.
    """
    from potpie.config import host_registry

    if host_registry.origin_overridden():
        return host_registry.qualify(host_registry.current_origin(), pot_id)
    return pot_id


#: Batched ``graph neighborhood``: the most anchors one call takes (search's
#: own ceiling) and the default edge total across them (the query API's cap).
_NEIGHBORHOOD_MAX_ENTITIES = 50
_NEIGHBORHOOD_TOTAL_LIMIT = 200


class _GraphCliCommandContext:
    def __init__(self, command: str) -> None:
        self.command = command
        self.request_id = new_graph_request_id()
        self.pot_id: str | None = None
        self.subgraph_versions: dict[str, int] = {}
        self.telemetry_result = "ok"
        self.telemetry_error_code = "none"
        self.telemetry_attributes: dict[str, str] = {}

    def set_pot_id(self, pot_id: str | None) -> None:
        self.pot_id = pot_id

    def set_subgraph_versions(self, versions: Mapping[str, Any] | None) -> None:
        if not versions:
            return
        clean: dict[str, int] = {}
        for key, value in versions.items():
            try:
                clean[str(key)] = int(value)
            except (TypeError, ValueError):
                continue
        self.subgraph_versions = clean

    def format_error(self, payload: dict[str, Any]) -> dict[str, Any]:
        code = str(payload.get("code") or "error")
        self.mark_result(result=code, error_code=code)
        return graph_error_envelope(
            command=self.command,
            request_id=self.request_id,
            pot_id=self.pot_id,
            code=code,
            message=str(payload.get("message") or "Graph command failed."),
            detail=payload.get("detail"),
            subgraph_versions=self.subgraph_versions,
            recommended_next_action=payload.get("recommended_next_action"),
        ).to_dict()

    def mark_result(
        self,
        *,
        result: str,
        error_code: str = "none",
        attributes: Mapping[str, Any] | None = None,
    ) -> None:
        self.telemetry_result = result
        self.telemetry_error_code = error_code
        if attributes:
            for key, value in attributes.items():
                if value is None:
                    continue
                self.telemetry_attributes[str(key)] = str(value)


@contextmanager
def _graph_command(command: str):
    ctx = _GraphCliCommandContext(command)
    obs = get_observability()
    span_name, base_attrs = _graph_telemetry_shape(command)
    started_at = time.perf_counter()
    with obs.span(
        span_name,
        kind=SPAN_KIND_INTERNAL,
        attributes={
            **base_attrs,
            "command": command,
            "request_id": ctx.request_id,
        },
    ) as span:
        try:
            with json_error_formatter(ctx.format_error):
                with contract():
                    yield ctx
        except BaseException as exc:
            if ctx.telemetry_error_code == "none":
                if isinstance(exc, CliCancellationExit):
                    ctx.mark_result(result="cancelled")
                elif isinstance(exc, typer.Exit):
                    result = "ok" if (exc.exit_code in (None, 0)) else "exit"
                    ctx.mark_result(result=result, error_code="exit")
                else:
                    ctx.mark_result(
                        result="unexpected",
                        error_code=exc.__class__.__name__,
                    )
                    span.record_exception(exc)
                    span.set_error(repr(exc))
            raise
        finally:
            duration_ms = max((time.perf_counter() - started_at) * 1000.0, 0.0)
            attrs = {
                **base_attrs,
                **ctx.telemetry_attributes,
                "command": command,
                "request_id": ctx.request_id,
                "result": ctx.telemetry_result,
                "error_code": ctx.telemetry_error_code,
            }
            if ctx.pot_id:
                attrs["pot_id"] = ctx.pot_id
            span.set_attributes(attrs)
            if ctx.telemetry_error_code != "none":
                span.set_error(ctx.telemetry_error_code)
            _record_graph_command_telemetry(
                obs,
                command=command,
                duration_ms=duration_ms,
                attributes=attrs,
            )
            _record_graph_command_usage_event(
                command=command,
                duration_ms=duration_ms,
                result=ctx.telemetry_result,
                error_code=ctx.telemetry_error_code,
                attributes=attrs,
            )


def _graph_telemetry_shape(command: str) -> tuple[str, dict[str, str]]:
    raw = command.removeprefix("graph.").replace("-", "_")
    parts = raw.split(".")
    if not parts:
        return "graph.unknown", {}
    if parts[0] == "inbox":
        attrs = {"operation": parts[1] if len(parts) > 1 else "unknown"}
        return "graph.inbox", attrs
    if parts[0] == "quality":
        attrs = {"report": parts[1] if len(parts) > 1 else "summary"}
        return "graph.quality", attrs
    if parts[0] == "stats":
        attrs = {"report": parts[1] if len(parts) > 1 else "unknown"}
        return "graph.stats", attrs
    return f"graph.{parts[0]}", {}


def _record_graph_command_telemetry(
    obs,
    *,
    command: str,
    duration_ms: float,
    attributes: Mapping[str, str],
) -> None:
    _span_name, base_attrs = _graph_telemetry_shape(command)
    raw = command.removeprefix("graph.").replace("-", "_")
    root = raw.split(".", 1)[0] if raw else "unknown"
    metric_root = root
    metric_attrs = dict(base_attrs)
    metric_attrs.update(
        {
            key: value
            for key, value in attributes.items()
            if key
            in {
                "result",
                "error_code",
                "pot_id",
                "subgraph",
                "view",
                "risk",
                "status",
                "operation",
                "report",
                "backend_profile",
                "match_mode",
            }
        }
    )
    try:
        obs.counter(f"ce.graph.{metric_root}_total", 1, attributes=metric_attrs)
        obs.histogram(
            f"ce.graph.{metric_root}_ms",
            duration_ms,
            attributes=metric_attrs,
        )
    except Exception:  # noqa: BLE001 - observability must never fail a command
        pass
    try:
        from potpie_context_engine.bootstrap import sentry_metrics_runtime

        sentry_metrics_runtime.count(
            f"ce.graph.{metric_root}_total",
            attributes=metric_attrs,
        )
        sentry_metrics_runtime.distribution(
            f"ce.graph.{metric_root}_ms",
            duration_ms,
            unit="millisecond",
            attributes=metric_attrs,
        )
    except Exception:  # noqa: BLE001 - Sentry metrics must never fail a command
        pass


_GRAPH_USAGE_ATTRIBUTE_KEYS: frozenset[str] = frozenset(
    {
        "backend_profile",
        "backend_ready",
        "match_mode",
        "operation",
        "report",
        "risk",
        "status",
        "subgraph",
        "view",
    }
)


def _record_graph_command_usage_event(
    *,
    command: str,
    duration_ms: float,
    result: str,
    error_code: str,
    attributes: Mapping[str, Any],
) -> None:
    if result != "ok" or error_code != "none":
        return
    props: dict[str, AnalyticsValue] = {
        "command_family": _graph_command_family(command),
        "duration_ms": round(duration_ms, 3),
        "error_code": error_code,
        "result": result,
    }
    for key in sorted(_GRAPH_USAGE_ATTRIBUTE_KEYS):
        value = attributes.get(key)
        if value is None:
            continue
        if isinstance(value, (bool, int, float, str)):
            props[key] = value
        else:
            props[key] = str(value)
    capture_usage_command_succeeded(
        command=command,
        result_kind="graph_command",
        properties=props,
    )


def _graph_command_family(command: str) -> str:
    raw = command.removeprefix("graph.").replace("-", "_")
    return raw.split(".", 1)[0] if raw else "unknown"


def _graph_telemetry_attributes(result: Mapping[str, Any]) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for key in (
        "subgraph",
        "view",
        "risk",
        "status",
        "report",
        "action",
        "backend_profile",
        "match_mode",
    ):
        value = result.get(key)
        if value is not None:
            target = "operation" if key == "action" else key
            attrs[target] = str(value)
    backend = result.get("backend")
    if isinstance(backend, Mapping):
        if backend.get("profile") is not None:
            attrs["backend_profile"] = str(backend["profile"])
        if backend.get("ready") is not None:
            attrs["backend_ready"] = str(bool(backend["ready"])).lower()
    graph_service = result.get("graph_service")
    if (
        isinstance(graph_service, Mapping)
        and graph_service.get("match_mode") is not None
    ):
        attrs["match_mode"] = str(graph_service["match_mode"])
    return attrs


def _emit_graph_result(
    ctx: _GraphCliCommandContext,
    payload: Mapping[str, Any],
    *,
    human: str,
    warnings: tuple[str, ...] = (),
    unsupported: tuple[GraphUnsupported, ...] = (),
    recommended_next_action: str | None = None,
    adjustments: tuple[Adjustment, ...] = (),
) -> None:
    result, versions, payload_warnings, payload_unsupported = (
        normalize_workbench_result(payload)
    )
    if versions:
        ctx.set_subgraph_versions(versions)
    merged_warnings = tuple(warnings) + payload_warnings
    merged_unsupported = tuple(unsupported) + payload_unsupported
    result_label = "ok"
    error_code = "none"
    if payload.get("ok", True) is False:
        result_label = str(payload.get("status") or _error_code_from_result(payload))
        error_code = _error_code_from_result(payload)
    ctx.mark_result(
        result=result_label,
        error_code=error_code,
        attributes=_graph_telemetry_attributes(result),
    )

    if payload.get("ok", True) is False:
        env = graph_error_envelope(
            command=ctx.command,
            request_id=ctx.request_id,
            pot_id=ctx.pot_id,
            code=_error_code_from_result(payload),
            message=_error_message_from_result(payload),
            detail=result or None,
            subgraph_versions=ctx.subgraph_versions,
            warnings=merged_warnings,
            unsupported=merged_unsupported,
            recommended_next_action=recommended_next_action
            or payload.get("recommended_next_action"),
        )
    else:
        env = graph_success_envelope(
            command=ctx.command,
            request_id=ctx.request_id,
            pot_id=ctx.pot_id,
            result=result,
            subgraph_versions=ctx.subgraph_versions,
            warnings=merged_warnings,
            unsupported=merged_unsupported,
            recommended_next_action=recommended_next_action
            or payload.get("recommended_next_action"),
            adjustments=adjustment_dicts(adjustments),
        )
    emit(
        env.to_dict(),
        human=_with_graph_warnings(human, merged_warnings, adjustments=adjustments),
    )
    if payload.get("ok", True) is False:
        raise typer.Exit(code=EXIT_VALIDATION)


def _with_graph_warnings(
    human: str,
    warnings: tuple[str, ...],
    *,
    adjustments: tuple[Adjustment, ...] = (),
) -> str:
    """``human`` plus one ``~`` line per adjustment and one ``!`` per warning.

    Adjustments come first because they describe what the result *is*
    (depth-4 context, the canonical view); warnings describe what to do next.
    """
    lines = [human, *adjustment_lines(adjustments)]
    lines.extend(f"! {warning}" for warning in warnings)
    return "\n".join(lines)


def _emit_inbox_result(ctx: _GraphCliCommandContext, result) -> None:
    _emit_graph_result(ctx, result.to_dict(), human=_inbox_human(result))
    if not result.ok:
        raise typer.Exit(code=EXIT_VALIDATION)


def _emit_quality_result(ctx: _GraphCliCommandContext, result) -> None:
    _emit_graph_result(ctx, result.to_dict(), human=_quality_human(result))
    if not result.ok:
        raise typer.Exit(code=EXIT_VALIDATION)


def _emit_graph_not_implemented(
    ctx: _GraphCliCommandContext,
    *,
    detail: str | None = None,
    recommended_next_action: str | None = None,
) -> None:
    env = graph_not_implemented_envelope(
        command=ctx.command,
        request_id=ctx.request_id,
        pot_id=ctx.pot_id,
        detail=detail,
        recommended_next_action=recommended_next_action,
    )
    emit(env.to_dict(), human=detail or f"{ctx.command} is not implemented yet")
    raise typer.Exit(code=EXIT_UNAVAILABLE)


def _error_code_from_result(payload: Mapping[str, Any]) -> str:
    issues = payload.get("issues")
    if isinstance(issues, list) and issues:
        first = issues[0]
        if isinstance(first, Mapping) and first.get("code"):
            return str(first["code"])
    return str(payload.get("status") or "graph_command_failed")


def _error_message_from_result(payload: Mapping[str, Any]) -> str:
    if payload.get("message"):
        return str(payload["message"])
    if payload.get("detail"):
        return str(payload["detail"])
    issues = payload.get("issues")
    if isinstance(issues, list) and issues:
        first = issues[0]
        if isinstance(first, Mapping) and first.get("message"):
            return str(first["message"])
    status = payload.get("status")
    return f"Graph command failed with status {status!r}."


# --- Graph Surface Lite (V1.5) ----------------------------------------------


@graph_app.command("catalog")
def graph_catalog(
    task: str = typer.Option(None, "--task", help="(accepted, ignored in V1.5)"),
    subgraph: str = typer.Option(None, "--subgraph"),
    profile: str = typer.Option(
        "full",
        "--profile",
        help="full | read",
    ),
    format_: str = typer.Option(
        "auto",
        "--format",
        help="auto | table | json (json = the machine envelope, like --json)",
    ),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    """Discover the graph contract: versions, views, mutation ops, ontology."""
    with _graph_command("graph.catalog") as ctx:
        adjustments: list[Adjustment] = []
        # Presentation is decided locally, before the engine is asked: an
        # unknown --format must not cost a catalog fetch.
        format_ = _preflight_machine_format(format_, adjustments)
        profile = _preflight_catalog_profile(profile)
        _preflight_catalog_format(format_)
        if subgraph:
            subgraph, subgraph_adjustments = resolve_subgraph_name(subgraph)
            adjustments.extend(subgraph_adjustments)
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        result = run_engine_operation(
            get_engine_client(pot).catalog(
                EngineCatalogRequest(task=task, subgraph=subgraph)
            )
        )
        payload = normalize_catalog_result(result.to_dict(), task=task)
        payload = _catalog_payload_for_profile(payload, profile=profile, pot_id=pot_id)
        human = render_catalog(payload, format_=format_)
        _emit_graph_result(
            ctx,
            payload,
            human=human,
            adjustments=tuple(adjustments),
        )


@graph_app.command("read")
def graph_read(
    subgraph: str = typer.Option(
        None, "--subgraph", help="Canonical graph subgraph, e.g. debugging"
    ),
    view: str = typer.Option(
        None, "--view", help="View name within --subgraph, e.g. prior_occurrences"
    ),
    query: str = typer.Option(None, "--query"),
    query_threshold: float | None = typer.Option(
        None,
        "--query-threshold",
        help=(
            "Minimum semantic similarity (0.0-1.0). Passage reads require a "
            "calibrated index and exclude hits without measured similarity. "
            "Omit to use the view's default filtering."
        ),
    ),
    scope: str = typer.Option(None, "--scope", help="key:value[,key:value]"),
    current: bool = typer.Option(
        False,
        "--current",
        help="Resolve the pot from the current repo; does not add repo scope.",
    ),
    repo: str = typer.Option(
        None,
        "--repo",
        help="Optional repo scope (owner/repo, URL, or 'current'). Omit for project-wide timeline.",
    ),
    since: str = typer.Option(None, "--since", help="ISO instant lower bound."),
    until: str = typer.Option(None, "--until", help="ISO instant upper bound."),
    time_window: str = typer.Option(
        None,
        "--time-window",
        "--window",
        help="Relative lookback such as 24h, 7d, 2w. Ignored when --since is set.",
    ),
    environment: str = typer.Option(None, "--environment"),
    source_ref: list[str] | None = typer.Option(
        None,
        "--source-ref",
        help="Exact claim source ref such as github:owner/repo#issue/123.",
    ),
    depth: int = typer.Option(
        None, "--depth", help="traversal depth (neighborhood views)"
    ),
    direction: str = typer.Option(None, "--direction", help="out | in | both"),
    limit: int = typer.Option(12, "--limit"),
    sort: str = typer.Option(
        "auto",
        "--sort",
        help="auto | score | occurred_at (timeline defaults to occurred_at)",
    ),
    dedupe: str = typer.Option(
        "auto", "--dedupe", help="auto | none | source_ref | activity"
    ),
    format_: str = typer.Option(
        "auto",
        "--format",
        help=(
            "auto | raw | events | table | jsonl | json (timeline defaults to "
            "events; json = the machine envelope, like --json)"
        ),
    ),
    detail: str = typer.Option(
        "compact",
        "--detail",
        help="compact | full",
    ),
    relations: str = typer.Option(
        "summary",
        "--relations",
        help="summary | full",
    ),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    """V2-style read over a named view (routes through the read trunk)."""
    with _graph_command("graph.read") as ctx:
        adjustments: list[Adjustment] = []
        # Everything decidable without the engine is decided first: a bad
        # --format, --detail or --limit costs zero engine calls, and an
        # accepted alias costs exactly one.
        format_, detail, relations, sort, dedupe = _preflight_read_presentation(
            format_=format_,
            detail=detail,
            relations=relations,
            sort=sort,
            dedupe=dedupe,
            adjustments=adjustments,
        )
        _require_positive_limit(limit)
        if not view:
            raise ValueError("--view is required")
        if not subgraph and "." not in view:
            raise ValueError("--subgraph is required")
        selector = resolve_view_selector(subgraph, view)
        adjustments.extend(selector.adjustments)
        subgraph, view = selector.subgraph, selector.view
        if direction is not None:
            direction = direction.strip().lower()
            if direction not in {"out", "in", "both"}:
                raise ValueError("--direction must be one of: out, in, both")
        depth = _bounded_read_depth(
            subgraph=subgraph, view=view, depth=depth, adjustments=adjustments
        )
        bounds = _resolve_time_bounds(since=since, until=until, window=time_window)
        adjustments.extend(bounds.adjustments)
        since_dt, until_dt = bounds.since, bounds.until
        query_threshold = _normalize_query_threshold(query_threshold)
        parsed_scope = _parse_scope(scope)
        if repo:
            parsed_scope["repo"] = _resolve_repo_scope(repo)
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        del current  # pot resolution already considers the current working tree.
        effective_format = _effective_requested_format(
            subgraph=subgraph, view=view, requested=format_
        )
        read_limit = _service_limit_for_read(
            subgraph=subgraph,
            view=view,
            format_=effective_format,
            requested_limit=limit,
        )
        result = run_engine_operation(
            get_engine_client(pot).read(
                EngineReadRequest(
                    subgraph=subgraph,
                    view=view,
                    query=query,
                    scope=parsed_scope,
                    environment=environment,
                    source_refs=tuple(source_ref or ()),
                    since=since_dt,
                    until=until_dt,
                    depth=depth,
                    direction=direction,
                    limit=read_limit,
                    detail=detail,
                    relations=relations,
                    query_threshold=query_threshold,
                    freshness_preference=(
                        "fresh"
                        if _is_timeline_view(f"{subgraph}.{view}") and not query
                        else "balanced"
                    ),
                )
            )
        )
        result = bound_graph_read_result(
            result, pot_id=pot_id, max_bytes=_GRAPH_BODY_BUDGET_BYTES
        )
        _emit_graph_read(
            ctx,
            result,
            format_=format_,
            sort=sort,
            dedupe=dedupe,
            event_limit=limit,
            human_prefix=pot_scope_human(host, pot_id),
            warnings=_empty_read_warnings(host, pot_id, result),
            adjustments=tuple(adjustments),
        )


@timeline_app.command("recent")
def timeline_recent(
    query: str = typer.Option(None, "--query"),
    query_threshold: float = typer.Option(
        0.70,
        "--query-threshold",
        help="Minimum semantic similarity for --query matches (0.0-1.0).",
    ),
    since: str = typer.Option(None, "--since", help="ISO instant lower bound."),
    until: str = typer.Option(None, "--until", help="ISO instant upper bound."),
    time_window: str = typer.Option(
        None,
        "--time-window",
        "--window",
        help="Relative lookback such as 24h, 7d, 2w. Ignored when --since is set.",
    ),
    service: str = typer.Option(
        None,
        "--service",
        help="Optional service scope. Omit for project-wide timeline across repos.",
    ),
    limit: int = typer.Option(12, "--limit"),
    format_: str = typer.Option(
        "auto", "--format", help="auto | events | table | raw | jsonl"
    ),
    detail: str = typer.Option(
        "compact",
        "--detail",
        help="compact | full",
    ),
    relations: str = typer.Option(
        "summary",
        "--relations",
        help="summary | full",
    ),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    """Recent project events from the active/current pot, across all repo sources."""
    with contract():
        adjustments: list[Adjustment] = []
        format_, detail, relations, _sort, _dedupe = _preflight_read_presentation(
            format_=format_,
            detail=detail,
            relations=relations,
            sort="occurred_at",
            dedupe="source_ref",
            adjustments=adjustments,
        )
        _require_positive_limit(limit)
        bounds = _resolve_time_bounds(since=since, until=until, window=time_window)
        adjustments.extend(bounds.adjustments)
        since_dt, until_dt = bounds.since, bounds.until
        query_threshold = _normalize_query_threshold(query_threshold)
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        scope = {"service": service} if service else {}
        read_limit = _service_limit_for_read(
            subgraph="recent_changes",
            view="timeline",
            format_="events",
            requested_limit=limit,
        )
        result = run_engine_operation(
            get_engine_client(pot).read(
                EngineReadRequest(
                    subgraph="recent_changes",
                    view="timeline",
                    query=query,
                    scope=scope,
                    since=since_dt,
                    until=until_dt,
                    limit=read_limit,
                    detail=detail,
                    relations=relations,
                    query_threshold=query_threshold,
                    freshness_preference=("fresh" if not query else "balanced"),
                )
            )
        )
        if getattr(result, "ok", True) is False:
            # A refused read is an error, as it is for graph read; printed as
            # an empty timeline with exit 0 it reads as "nothing happened".
            payload = _read_payload(
                result,
                format_="raw",
                sort="occurred_at",
                dedupe="source_ref",
                event_limit=limit,
            )
            fail(
                code=_error_code_from_result(payload),
                message=_error_message_from_result(payload),
                detail=with_adjustments(payload, tuple(adjustments)),
                next_action=payload.get("recommended_next_action"),
            )
        _emit_read(
            result,
            format_=format_,
            sort="occurred_at",
            dedupe="source_ref",
            event_limit=limit,
            human_prefix=pot_scope_human(host, pot_id),
            warnings=_empty_read_warnings(host, pot_id, result),
            adjustments=tuple(adjustments),
        )


@graph_app.command("search-entities")
def graph_search_entities(
    query_arg: str = typer.Argument(None, help="text to match entities/claims against"),
    query: str = typer.Option(
        None, "--query", help="text to match entities/claims against"
    ),
    type_: str = typer.Option(None, "--type", help="entity label filter, e.g. Service"),
    predicate: str = typer.Option(None, "--predicate"),
    subgraph: str = typer.Option(None, "--subgraph"),
    scope: str = typer.Option(None, "--scope", help="key:value[,key:value]"),
    truth: str = typer.Option(None, "--truth"),
    source_system: str = typer.Option(None, "--source-system"),
    source_family: str = typer.Option(None, "--source-family"),
    since: str = typer.Option(None, "--since", help="ISO instant lower bound."),
    until: str = typer.Option(None, "--until", help="ISO instant upper bound."),
    environment: str = typer.Option(None, "--environment"),
    external_id: str = typer.Option(None, "--external-id"),
    source_ref: list[str] | None = typer.Option(
        None,
        "--source-ref",
        help="Exact claim source ref such as github:owner/repo#issue/123.",
    ),
    limit: int = typer.Option(10, "--limit"),
    supporting_claims: int = typer.Option(
        0,
        "--supporting-claims",
        help="number of supporting claims per entity to include in JSON",
    ),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    """Narrow entity/claim lookup for identity resolution before a write."""
    with _graph_command("graph.search-entities") as ctx:
        adjustments: list[Adjustment] = []
        effective_query = query or query_arg
        if not effective_query:
            raise ValueError("query is required")
        if supporting_claims < 0:
            raise ValueError("--supporting-claims must be >= 0")
        _require_positive_limit(limit)
        bounds = _resolve_time_bounds(since=since, until=until, window=None)
        since_dt, until_dt = bounds.since, bounds.until
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        type_, predicate, subgraph = _canonical_search_vocabulary(
            pot,
            type_=type_,
            predicate=predicate,
            subgraph=subgraph,
            adjustments=adjustments,
        )
        result = run_engine_operation(
            get_engine_client(pot).search_entities(
                EngineSearchEntitiesRequest(
                    query=effective_query,
                    type=type_,
                    predicate=predicate,
                    subgraph=subgraph,
                    scope=_parse_scope(scope),
                    truth=truth,
                    source_system=source_system,
                    source_family=source_family,
                    since=since_dt,
                    until=until_dt,
                    environment=environment,
                    external_id=external_id,
                    source_refs=tuple(source_ref or ()),
                    limit=limit,
                    supporting_claims=supporting_claims,
                )
            )
        )
        payload = result.to_dict()
        human = (
            "\n".join(
                f"  • [{', '.join(e['labels']) or '?'}] {e['key']} (score={e['score']:.2f})"
                for e in payload["entities"]
            )
            or "(no matching entities)"
        )
        human = f"identity={payload.get('match_status', 'unknown')}\n" + human
        if payload.get("match_status") == "possible_matches":
            human += "\nCandidates only; confirm the canonical key before traversing."
        if payload.get("more_results_available"):
            human += (
                "\nMore candidates exist within the searched pool; narrow the "
                "query or increase --limit."
            )
        warnings = empty_pot_warnings(host, pot_id) if not payload["entities"] else ()
        _emit_graph_result(
            ctx,
            payload,
            human=_with_read_context(
                human,
                human_prefix=pot_scope_human(host, pot_id),
                warnings=(),
            ),
            warnings=warnings,
            recommended_next_action=warnings[0] if warnings else None,
            adjustments=tuple(adjustments),
        )


# Static, schema-only mutation skeletons (Stage 5 ergonomics). These are
# helpers for harnesses writing mutation JSON by hand — placeholders only,
# never values read from the repo. Keys reference the canonical ontology so
# the contract tests can pin them against ENTITY_TYPES / EDGE_TYPES.
_MUTATION_TEMPLATES: dict[str, dict[str, Any]] = {
    "repo-baseline": {
        "idempotency_key": "baseline:<owner>/<repo>:v1",
        "created_by": {"surface": "cli", "harness": "<harness>"},
        "operations": [
            {
                "op": "upsert_entity",
                "subject": {
                    "key": "repo:<host>/<owner>/<repo>",
                    "type": "Repository",
                    "name": "<repo>",
                    "summary": "<one-line repo purpose>",
                    "description": "<retrieval card: what the repo is, app type, synonyms a searcher would type>",
                },
            },
            {
                "op": "assert_claim",
                "subject": {"key": "repo:<host>/<owner>/<repo>", "type": "Repository"},
                "predicate": "PROVIDES",
                "object": {
                    "key": "feature:<feature-slug>",
                    "type": "Feature",
                    "name": "<feature name>",
                    "summary": "<one-line capability>",
                    "description": "<retrieval card: what it does, user-facing synonyms, scope>",
                },
                "truth": "source_observation",
                "confidence": 0.9,
                "description": "<where the source says this — e.g. README features section>",
                "evidence": [
                    {
                        "source_ref": "repo:<owner>/<repo>#README",
                        "authority": "repository_metadata",
                    }
                ],
            },
            {
                "op": "link_entities",
                "subject": {"key": "service:<service-slug>", "type": "Service"},
                "predicate": "DEFINED_IN",
                "object": {"key": "repo:<host>/<owner>/<repo>", "type": "Repository"},
                "truth": "source_observation",
                "confidence": 0.9,
                "description": "<which manifest/workflow defines the service>",
                "evidence": [
                    {
                        "source_ref": "repo:<owner>/<repo>#package.json",
                        "authority": "repository_metadata",
                    }
                ],
            },
        ],
    },
    "feature": {
        "operations": [
            {
                "op": "assert_claim",
                "subject": {"key": "service:<service-slug>", "type": "Service"},
                "predicate": "PROVIDES",
                "object": {
                    "key": "feature:<feature-slug>",
                    "type": "Feature",
                    "name": "<feature name>",
                    "summary": "<one-line capability>",
                    "description": "<retrieval card with synonyms and scope>",
                },
                "truth": "source_observation",
                "confidence": 0.9,
                "description": "<evidence summary>",
                "evidence": [
                    {"source_ref": "<ref>", "authority": "repository_metadata"}
                ],
            }
        ],
    },
    "preference": {
        "idempotency_key": "preference:<owner>/<repo>:<preference-slug>",
        "created_by": {"surface": "cli", "harness": "<harness>"},
        "operations": [
            {
                "op": "assert_claim",
                "subject": {
                    "key": "preference:<preference-slug>",
                    "type": "Preference",
                    "name": "<short preference name>",
                    "summary": "<one-line prescription>",
                    "description": "<retrieval card: when it applies, synonyms, scope>",
                    "properties": {
                        "policy_kind": "<error_handling|logging|testing|library_choice|file_structure>",
                        "prescription": "<specific guidance an agent should follow>",
                        "strength": "<hard|strong|normal|weak>",
                        "audience": "<repo|service|path|language>",
                    },
                },
                "predicate": "POLICY_APPLIES_TO",
                "object": {"key": "repo:<host>/<owner>/<repo>", "type": "Repository"},
                "truth": "preference",
                "confidence": 0.9,
                "description": "<where the preference is stated>",
                "extra": {
                    "repo": "<host>/<owner>/<repo>",
                    "service": "<service-slug>",
                    "file_path": "<optional/path/or/directory>",
                    "language": "<language>",
                },
                "evidence": [{"source_ref": "<ref>", "authority": "user_statement"}],
            }
        ],
    },
    "preference-policy": {
        "idempotency_key": "preference:<owner>/<repo>:<preference-slug>",
        "created_by": {"surface": "cli", "harness": "<harness>"},
        "operations": [
            {
                "op": "assert_claim",
                "subject": {
                    "key": "preference:<preference-slug>",
                    "type": "Preference",
                    "name": "<short preference name>",
                    "summary": "<one-line prescription>",
                    "description": "<retrieval card: task words, scope, synonyms>",
                    "properties": {
                        "policy_kind": "<error_handling|logging|testing|library_choice|file_structure>",
                        "prescription": "<specific guidance an agent should follow>",
                        "strength": "<hard|strong|normal|weak>",
                        "audience": "<repo|service|path|language>",
                    },
                },
                "predicate": "POLICY_APPLIES_TO",
                "object": {
                    "key": "code:<repo-or-service>:<path-or-symbol>",
                    "type": "CodeAsset",
                },
                "truth": "preference",
                "confidence": 0.9,
                "description": "<evidence summary and why this policy applies to this scope>",
                "extra": {
                    "repo": "<host>/<owner>/<repo>",
                    "service": "<service-slug>",
                    "file_path": "<path/or/directory>",
                    "language": "<language>",
                },
                "evidence": [{"source_ref": "<ref>", "authority": "user_statement"}],
            }
        ],
    },
    "infra-snapshot": {
        "idempotency_key": "infra:<owner>/<repo>:<service-slug>:<environment>",
        "created_by": {"surface": "cli", "harness": "<harness>"},
        "operations": [
            {
                "op": "link_entities",
                "subject": {"key": "service:<service-slug>", "type": "Service"},
                "predicate": "DEPLOYED_TO",
                "object": {"key": "environment:<environment>", "type": "Environment"},
                "truth": "source_observation",
                "confidence": 0.95,
                "environment": "<environment>",
                "description": "<source showing service runs in this environment>",
                "evidence": [
                    {"source_ref": "<ref>", "authority": "repository_metadata"}
                ],
            },
            {
                "op": "link_entities",
                "subject": {"key": "service:<service-slug>", "type": "Service"},
                "predicate": "USES_ADAPTER",
                "object": {
                    "key": "adapter:<domain>:<adapter-slug>",
                    "type": "Adapter",
                    "summary": "<adapter/provider selected in this env>",
                    "description": "<retrieval card: adapter, provider, backend, env>",
                },
                "truth": "source_observation",
                "confidence": 0.9,
                "environment": "<environment>",
                "description": "<source showing which adapter/backend is selected>",
                "evidence": [
                    {"source_ref": "<ref>", "authority": "repository_metadata"}
                ],
            },
            {
                "op": "link_entities",
                "subject": {"key": "service:<service-slug>", "type": "Service"},
                "predicate": "DEPLOYED_WITH",
                "object": {
                    "key": "deployment_target:<environment>:<target-slug>",
                    "type": "DeploymentTarget",
                    "summary": "<deployment target/mechanism>",
                    "description": "<retrieval card: platform, workload, deploy mechanism>",
                },
                "truth": "source_observation",
                "confidence": 0.9,
                "environment": "<environment>",
                "description": "<source showing deployment target/mechanism>",
                "evidence": [
                    {"source_ref": "<ref>", "authority": "repository_metadata"}
                ],
            },
            {
                "op": "link_entities",
                "subject": {"key": "service:<service-slug>", "type": "Service"},
                "predicate": "CONFIGURES",
                "object": {
                    "key": "config:<service-or-env>:<config-name>",
                    "type": "ConfigVariable",
                    "summary": "<config variable>",
                    "description": "<retrieval card: env var/config key and behavior it selects>",
                },
                "truth": "source_observation",
                "confidence": 0.8,
                "environment": "<environment>",
                "description": "<source showing this config affects the service/adapter>",
                "evidence": [
                    {"source_ref": "<ref>", "authority": "repository_metadata"}
                ],
            },
        ],
    },
    "bug-fix": {
        "idempotency_key": "bug-fix:<bug-slug>:<fix-hash>",
        "created_by": {"surface": "cli", "harness": "<harness>"},
        "operations": [
            {
                "op": "assert_claim",
                "subject": {
                    "key": "bug_pattern:<bug-slug>",
                    "type": "BugPattern",
                    "name": "<symptom name>",
                    "summary": "<one-line symptom>",
                    "description": "<retrieval card: error text, symptoms, synonyms, where it shows up>",
                    "properties": {
                        "symptom_signature": "<stable symptom/error signature>",
                    },
                },
                "predicate": "REPRODUCES",
                "object": {"key": "service:<service-slug>", "type": "Service"},
                "truth": "agent_claim",
                "confidence": 0.8,
                "description": "<how the bug manifests>",
            },
            {
                "op": "assert_claim",
                "subject": {
                    "key": "fix:<fix-hash>",
                    "type": "Fix",
                    "summary": "<one-line fix>",
                    "description": "<retrieval card: what fixed it, files touched, verification>",
                    "properties": {
                        "fix_steps": "<what changed or what to do>",
                        "verification_status": "<verified|unverified|failed>",
                    },
                },
                "predicate": "RESOLVED",
                "object": {"key": "bug_pattern:<bug-slug>", "type": "BugPattern"},
                "truth": "agent_claim",
                "confidence": 0.8,
                "description": "<fix summary + verification status>",
            },
            {
                "op": "assert_claim",
                "subject": {
                    "key": "activity:<source>:<verification-id>",
                    "type": "Activity",
                },
                "predicate": "VERIFIED",
                "object": {"key": "fix:<fix-hash>", "type": "Fix"},
                "truth": "agent_claim",
                "confidence": 0.8,
                "description": "<how the fix was verified, or what remains unverified>",
            },
        ],
    },
    "decision": {
        "operations": [
            {
                "op": "assert_claim",
                "subject": {
                    "key": "decision:<decision-hash>",
                    "type": "Decision",
                    "name": "<decision title>",
                    "summary": "<one-line decision>",
                    "description": "<retrieval card: rationale, alternatives rejected, synonyms>",
                },
                "predicate": "DECIDED",
                "object": {"key": "repo:<host>/<owner>/<repo>", "type": "Repository"},
                "truth": "user_decision",
                "confidence": 1.0,
                "description": "<who decided and why>",
                "evidence": [{"source_ref": "<ref>", "authority": "user_statement"}],
            }
        ],
    },
    "timeline-event": {
        "operations": [
            {
                "op": "append_event",
                "verb": "<verb e.g. merged_pr|deployed|decided>",
                "occurred_at": "<ISO-8601 timestamp>",
                "description": "<what happened, written for timeline recall>",
                "actor": {"key": "person:<handle>", "type": "Person"},
                "targets": [{"key": "service:<service-slug>", "type": "Service"}],
                "evidence": [{"source_ref": "<ref>", "authority": "external_system"}],
            }
        ],
    },
    "timeline-change": {
        "idempotency_key": "timeline:<source>:<id>",
        "created_by": {"surface": "cli", "harness": "<harness>"},
        "operations": [
            {
                "op": "append_event",
                "verb": "<verb e.g. merged_pr|linear_done|deployed|incident>",
                "occurred_at": "<ISO-8601 timestamp>",
                "description": "<what changed, source title, affected behavior, regression keywords>",
                "actor": {"key": "person:<handle>", "type": "Person"},
                "targets": [
                    {"key": "service:<service-slug>", "type": "Service"},
                    {
                        "key": "code:<repo-or-service>:<path-or-symbol>",
                        "type": "CodeAsset",
                    },
                ],
                "mentions": [{"key": "feature:<feature-slug>", "type": "Feature"}],
                "evidence": [{"source_ref": "<ref>", "authority": "external_system"}],
            }
        ],
    },
}


@graph_app.command("mutation-template")
def graph_mutation_template(
    kind: str = typer.Option(
        "repo-baseline",
        "--kind",
        help=f"template kind: {' | '.join(sorted(_MUTATION_TEMPLATES))}",
    ),
    pot: str | None = typer.Option(
        None,
        "--pot",
        help="Accepted for uniform invocation; not resolved or validated (schema-only).",
    ),
) -> None:
    """Print a schema-only mutation skeleton for `graph propose`.

    Pure schema helper: emits placeholders for the harness to fill from
    sources it has actually read. It never inspects the repository or infers
    graph facts. This command is unscoped and needs no engine connection.
    An optional --pot is ignored: it is not resolved or validated.
    """
    del pot
    with _graph_command("graph.mutation-template") as ctx:
        template = _MUTATION_TEMPLATES.get(kind.strip().lower())
        if template is None:
            fail(
                code="unknown_template_kind",
                message=f"Unknown mutation template kind {kind!r}.",
                next_action=f"pick one of: {', '.join(sorted(_MUTATION_TEMPLATES))}",
            )
        rendered = json.dumps(template, indent=2)
        emit(
            graph_success_envelope(
                command=ctx.command,
                request_id=ctx.request_id,
                pot_id=ctx.pot_id,
                result={"kind": kind, "template": template},
                recommended_next_action=(
                    "Fill the placeholders from sources you have read, then "
                    "`potpie graph propose --file <mutation.json> --pot <pot> --json`; "
                    "`potpie graph describe <subgraph> --json` shows the entity "
                    "types and predicates the payload must use."
                ),
            ).to_dict(),
            human=rendered,
        )


@graph_app.command("nudge")
def graph_nudge(
    event: str = typer.Option(
        ...,
        "--event",
        help=NUDGE_EVENT_HELP,
    ),
    session: str = typer.Option(
        ..., "--session", help="harness session id (dedup key)"
    ),
    path: str = typer.Option(
        None, "--path", help="file path scope (PreToolUse Write/Edit)"
    ),
    scope: str = typer.Option(None, "--scope", help="key:value[,key:value]"),
    query: str = typer.Option(
        None, "--query", help="symptom/intent text (test_failed etc.)"
    ),
    limit: int = typer.Option(5, "--limit", help="max injected items"),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    """Event→action policy brain: inject ranked context, prompt a write, or stay silent.

    Deterministic and free — reads via the local embedder, never calls a model.
    A harness forwards its lifecycle event + path here and injects the result.
    """
    with _graph_command("graph.nudge") as ctx:
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        result = run_engine_operation(
            get_engine_client(pot).nudge(
                EngineNudgeRequest(
                    event=event,
                    session_id=session,
                    scope=_parse_scope(scope),
                    path=path,
                    query=query,
                    limit=limit,
                )
            )
        )
        _emit_graph_result(
            ctx,
            result.to_dict(),
            human=_nudge_human(result),
            recommended_next_action=(
                "A harness should read the `result` object from this workbench "
                "envelope."
            ),
        )


@graph_app.command("status")
def graph_status(pot: str = typer.Option(None, "--pot")) -> None:
    with _graph_command("graph.status") as ctx:
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        dp = run_engine_operation(
            get_engine_client(pot).data_plane_status(EngineDataPlaneStatusRequest())
        )
        versions = {"_global": int(dict(dp.counts).get("claims", 0))}
        ctx.set_subgraph_versions(versions)
        payload = _graph_status_payload(host, pot_id, dp)
        warnings = empty_pot_warnings(host, pot_id)
        recommended = None
        if not dp.backend_ready:
            recommended = (
                "Run `potpie backend doctor` to inspect graph backend readiness "
                "and capability-specific failures."
            )
        elif warnings:
            recommended = warnings[0]
        elif payload.get("health_status") not in {None, "ok"}:
            recommended = (
                payload.get("quality", {}).get("recommended_next_action")
                or "Run `potpie graph quality summary --json` to inspect graph health."
            )
        _emit_graph_result(
            ctx,
            payload,
            human=(
                f"{pot_scope_human(host, pot_id)}\n"
                f"backend={dp.backend_profile} ready={dp.backend_ready} "
                f"counts={dict(dp.counts)} health={payload.get('health_status')}"
            ),
            warnings=warnings,
            recommended_next_action=recommended,
        )


@graph_app.command("describe")
def graph_describe(
    subgraph: str = typer.Argument(None),
    view: str = typer.Option(None, "--view"),
    examples: bool = typer.Option(False, "--examples"),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    with _graph_command("graph.describe") as ctx:
        if not subgraph:
            raise ValueError("subgraph is required")
        adjustments: list[Adjustment] = []
        if view:
            selector = resolve_view_selector(subgraph, view)
            adjustments.extend(selector.adjustments)
            subgraph, view = selector.subgraph or subgraph, selector.view
        else:
            subgraph, subgraph_adjustments = resolve_subgraph_name(subgraph)
            adjustments.extend(subgraph_adjustments)
        pot_ref = None
        if pot is not None:
            # Resolve like every other graph command: refuse an unknown or
            # archived pot, and describe the host that `--host` or a
            # `managed:` ref selects. No runtime is passed, so the local graph
            # is built only when the pot is on this machine.
            pot_id = resolve_pot_id(None, pot)
            ctx.set_pot_id(pot_id)
            # Suggested commands run later without `--host`, so they name the
            # host whenever it is not the one a bare ref would reach.
            origin = current_origin()
            pot_ref = (
                qualify(origin, pot_id)
                if MANAGED in (origin, persisted_origin())
                else pot_id
            )
        payload = run_engine_operation(
            get_engine_client(pot_ref).describe(
                EngineDescribeRequest(
                    subgraph=subgraph,
                    view=view,
                    include_examples=examples,
                )
            )
        )
        payload = _scoped_describe_payload(payload, pot_id=pot_ref)
        subgraph_name = payload["subgraph"]["name"]
        if view:
            view_payload = payload["view"]
            next_read = graph_read_command(
                subgraph_name,
                str(view_payload.get("view") or view),
                pot_id=pot_ref,
                required_scope=view_payload.get("required_scope") or (),
                required_any_scope=view_payload.get("required_any_scope") or (),
                json_output=True,
            )
            recommended = (
                f"Fill the placeholders, then run `{next_read}`."
                if is_template(next_read)
                else f"Run `{next_read}`."
            )
        else:
            next_describe = append_pot(
                "potpie graph describe <subgraph> --view <view> --json", pot_ref
            )
            recommended = f"Use `{next_describe}` for one backed view."
        _emit_graph_result(
            ctx,
            payload,
            human=_describe_human(payload),
            recommended_next_action=recommended,
            adjustments=tuple(adjustments),
        )


@graph_app.command("neighborhood")
def graph_neighborhood(
    entity: list[str] = typer.Option(
        ...,
        "--entity",
        help="anchor entity key; repeat for several search hits, answered in order",
    ),
    predicate: str = typer.Option(None, "--predicate"),
    depth: int = typer.Option(2, "--depth"),
    direction: str = typer.Option("both", "--direction"),
    limit: int = typer.Option(50, "--limit", help="edges per entity"),
    total_limit: int = typer.Option(
        _NEIGHBORHOOD_TOTAL_LIMIT,
        "--total-limit",
        help=(
            "edges across all entities when --entity repeats; over it, every "
            "entity gets an equal share so one hub cannot crowd out later hits"
        ),
    ),
    detail: str = typer.Option("summary", "--detail", help="summary | full"),
    unbounded: bool = typer.Option(
        False,
        "--unbounded",
        help=(
            "Return the complete selected slice even if it exceeds the normal "
            "output budget."
        ),
    ),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    with _graph_command("graph.neighborhood") as ctx:
        normalized_direction = (direction or "both").strip().lower()
        if normalized_direction not in {"out", "in", "both"}:
            raise ValueError("--direction must be one of: out, in, both")
        if depth < 1:
            raise ValueError("--depth must be >= 1")
        if limit < 1:
            raise ValueError("--limit must be >= 1")
        entities = list(dict.fromkeys(entity))
        if len(entities) > _NEIGHBORHOOD_MAX_ENTITIES:
            raise ValueError(
                f"--entity accepts at most {_NEIGHBORHOOD_MAX_ENTITIES} entities"
            )
        if len(entities) > 1 and total_limit < len(entities):
            raise ValueError(
                "--total-limit must be at least the number of distinct --entity "
                f"values ({len(entities)})"
            )
        adjustments: list[Adjustment] = []
        detail_mode = (detail or "summary").strip().lower()
        if detail_mode == "compact":
            # The graph-read spelling of the same idea; one execution, disclosed.
            adjustments.append(
                Adjustment(
                    field="detail",
                    requested=detail,
                    effective="summary",
                    reason=REASON_CANONICAL_ALIAS,
                    message=(
                        "--detail compact is spelled summary on graph "
                        "neighborhood; returned the summary detail"
                    ),
                )
            )
            detail_mode = "summary"
        if detail_mode not in {"summary", "full"}:
            raise ValueError("--detail must be one of: summary, full")
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        predicates = _parse_predicates(predicate)
        client = get_engine_client(pot)

        def hit(key: str, hit_limit: int) -> dict[str, Any]:
            return _neighborhood_hit(
                client,
                key,
                depth=depth,
                direction=normalized_direction,
                predicates=predicates,
                limit=hit_limit,
                detail=detail_mode,
                pot_id=pot_id,
            )

        if len(entities) == 1:
            payload = hit(entities[0], limit)
            if not unbounded:
                payload = _bound_neighborhood_payload(payload, pot_id=pot_id)
            _emit_graph_result(
                ctx,
                payload,
                human=_neighborhood_human(payload),
                adjustments=tuple(adjustments),
            )
            return

        hits = [hit(key, limit) for key in entities]
        counts = [row["relation_count"] for row in hits]
        shares = _equal_shares(counts, total_limit)
        for index, share in enumerate(shares):
            if share < counts[index]:
                # Rerun at the share rather than slicing, so the hit is exactly
                # what a single call with --limit <share> returns.
                hits[index] = hit(entities[index], share)
                hits[index]["granted"] = share
                hits[index]["truncated_by"] = "total_limit"
            else:
                hits[index]["granted"] = limit
                hits[index]["truncated_by"] = (
                    "limit" if hits[index]["truncated"] else None
                )
        payload = {
            "entities": entities,
            "depth": depth,
            "direction": normalized_direction,
            "limit": limit,
            "total_limit": total_limit,
            "predicates": list(predicates),
            "detail": detail_mode,
            "hit_count": len(hits),
            "relation_count": sum(row["relation_count"] for row in hits),
            "truncated": any(row["truncated"] for row in hits),
            "hits": hits,
        }
        duplicates = len(entity) - len(entities)
        if duplicates:
            payload["duplicate_entity_count"] = duplicates
        if not unbounded:
            payload = _bound_neighborhood_batch(payload, pot_id=pot_id)
        _emit_graph_result(
            ctx,
            payload,
            human=_neighborhood_batch_human(payload),
            adjustments=tuple(adjustments),
        )


def _neighborhood_hit(
    client: Any,
    entity: str,
    *,
    depth: int,
    direction: str,
    predicates: tuple[str, ...],
    limit: int,
    detail: str,
    pot_id: str,
) -> dict[str, Any]:
    """One anchor's neighborhood body, before the output budget."""
    sl = run_engine_operation(
        client.neighborhood(
            EngineNeighborhoodRequest(
                entity_key=entity,
                depth=depth,
                direction=direction,
                predicates=predicates,
                limit=limit,
            )
        )
    )
    relations = [_neighborhood_relation(edge) for edge in sl.edges]
    anchor_present = any(node.key == entity for node in sl.nodes)
    if relations:
        identity_status = "exact"
    elif not anchor_present:
        identity_status = "missing"
    elif predicates or direction != "both":
        identity_status = "no_matching_relations"
    else:
        identity_status = "isolated"
    payload = {
        "identity_status": identity_status,
        "entity_key": entity,
        "depth": depth,
        "direction": direction,
        "limit": limit,
        "predicates": list(predicates),
        "detail": detail,
        "node_count": len(sl.nodes),
        "relation_count": len(relations),
        "relations": relations,
        "truncated": sl.truncated,
    }
    if detail == "full":
        payload["nodes"] = [
            {
                "key": n.key,
                "labels": list(n.labels),
                "properties": project_public_metadata(n.properties),
            }
            for n in sl.nodes
        ]
        payload["edges"] = [
            {
                "predicate": e.predicate,
                "from": e.from_key,
                "to": e.to_key,
                "properties": project_public_metadata(e.properties),
            }
            for e in sl.edges
        ]
    if identity_status == "missing":
        payload["recommended_next_action"] = graph_search_entities_command(
            entity, pot_id=pot_id
        )
    return payload


def _equal_shares(sizes: list[int], total: int) -> list[int]:
    """Cap each size at the largest equal share whose sum fits ``total``.

    Sizes under the share keep everything; what is left over goes one each to
    the earliest capped entries. With room for all, every size is its own share.
    """
    if sum(sizes) <= total:
        return list(sizes)
    share = 0
    while sum(min(size, share + 1) for size in sizes) <= total:
        share += 1
    shares = [min(size, share) for size in sizes]
    spare = total - sum(shares)
    for index, size in enumerate(sizes):
        if spare and size > share:
            shares[index] += 1
            spare -= 1
    return shares


#: FalkorDB's inspection walks at most this many hops; deeper asks are refused
#: rather than silently clamped.
_PATH_MAX_DEPTH = 4


@graph_app.command("path")
def graph_path(
    from_key: str = typer.Option(..., "--from", help="entity key the path starts at"),
    to_key: str = typer.Option(..., "--to", help="entity key the path ends at"),
    predicate: str = typer.Option(
        None, "--predicate", help="comma-separated predicates allowed on the path"
    ),
    max_depth: int = typer.Option(
        _PATH_MAX_DEPTH, "--max-depth", help="most hops to search, 1 to 4"
    ),
    detail: str = typer.Option("summary", "--detail", help="summary | full"),
    unbounded: bool = typer.Option(
        False,
        "--unbounded",
        help=("Return the complete path even if it exceeds the normal output budget."),
    ),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    """Shortest path between two entities, ignoring edge direction."""
    with _graph_command("graph.path") as ctx:
        if from_key == to_key:
            raise ValueError("--from and --to must name different entities")
        if not 1 <= max_depth <= _PATH_MAX_DEPTH:
            raise ValueError(f"--max-depth must be between 1 and {_PATH_MAX_DEPTH}")
        detail_mode = (detail or "summary").strip().lower()
        if detail_mode not in {"summary", "full"}:
            raise ValueError("--detail must be one of: summary, full")
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        predicates = _parse_predicates(predicate)
        sl = run_engine_operation(
            get_engine_client(pot).graph_path(
                EngineGraphPathRequest(
                    from_key=from_key,
                    to_key=to_key,
                    max_depth=max_depth,
                    predicates=predicates,
                )
            )
        )
        # Backends return path edges in walk order but nodes in any order, and
        # an edge's stored direction need not match the walk.
        path_keys = [from_key]
        for edge in sl.edges:
            here = path_keys[-1]
            path_keys.append(edge.to_key if edge.from_key == here else edge.from_key)
        payload: dict[str, Any] = {
            # A search stopped at its node cap proved nothing about absence.
            "status": "found"
            if sl.edges
            else ("incomplete" if sl.truncated else "no_path"),
            "from_key": from_key,
            "to_key": to_key,
            "max_depth": max_depth,
            "predicates": list(predicates),
            "detail": detail_mode,
            "hops": len(sl.edges),
            "path": path_keys if sl.edges else [],
            "relations": [_neighborhood_relation(edge) for edge in sl.edges],
            "truncated": sl.truncated,
        }
        if detail_mode == "full" and sl.edges:
            by_key = {node.key: node for node in sl.nodes}
            payload["nodes"] = [
                {
                    "key": key,
                    "labels": list(by_key[key].labels),
                    "properties": project_public_metadata(by_key[key].properties),
                }
                for key in path_keys
                if key in by_key
            ]
            payload["edges"] = [
                {
                    "predicate": e.predicate,
                    "from": e.from_key,
                    "to": e.to_key,
                    "properties": project_public_metadata(e.properties),
                }
                for e in sl.edges
            ]
        if not sl.edges:
            # An empty answer cannot say whether an endpoint is missing or the
            # entities are farther apart; the neighborhood read tells them apart.
            payload["recommended_next_action"] = graph_neighborhood_command(
                from_key, pot_id=_rerun_pot(pot_id), detail="summary"
            )
        elif not unbounded:
            payload = _bound_path_payload(payload, pot_id=pot_id)
        _emit_graph_result(ctx, payload, human=_path_human(payload))


def _path_human(payload: Mapping[str, Any]) -> str:
    lines = [
        f"from={payload['from_key']} to={payload['to_key']} "
        f"status={payload['status']} hops={payload['hops']} "
        f"max_depth={payload['max_depth']} detail={payload['detail']}"
    ]
    if payload["status"] != "found":
        scope = (
            f" using only {', '.join(payload['predicates'])}"
            if payload["predicates"]
            else ""
        )
        if payload["status"] == "incomplete":
            lines.append(
                f"The search stopped at the node cap before reaching --to; a path "
                f"within {payload['max_depth']} hops{scope} may still exist. Lower "
                "--max-depth or narrow --predicate."
            )
        else:
            lines.append(
                f"No path within {payload['max_depth']} hops{scope}, or an "
                "endpoint does not exist."
            )
        lines.append(f"Next: {payload['recommended_next_action']}")
        return "\n".join(lines)
    keys = payload["path"]
    for index, rel in enumerate(payload["relations"]):
        arrow = (
            f"-[{rel['predicate']}]->"
            if rel["from_key"] == keys[index]
            else f"<-[{rel['predicate']}]-"
        )
        refs = ", ".join(_string_list(rel.get("source_refs"))) or "no-source-ref"
        fact = f" {rel['fact']}" if rel.get("fact") else ""
        lines.append(f"  {keys[index]} {arrow} {keys[index + 1]} [{refs}]{fact}")
    for node in payload.get("nodes") or ():
        lines.append(
            f"  node {node['key']} [{', '.join(node['labels'])}] "
            f"properties={_bounded_neighborhood_properties(node['properties'])}"
        )
    for edge in payload.get("edges") or ():
        lines.append(
            f"  edge {edge['from']} {edge['predicate']} {edge['to']} "
            f"properties={_bounded_neighborhood_properties(edge['properties'])}"
        )
    if payload.get("omitted_field_count"):
        lines.append(
            f"  … {payload['omitted_field_count']} fields clipped by output budget."
        )
    return "\n".join(lines)


def _bound_path_payload(payload: dict[str, Any], *, pot_id: str) -> dict[str, Any]:
    """Bound a path body to the graph output budget.

    Every step of the path stays, since a partial path answers nothing. Long
    facts, citation lists, and property values are clipped first, then node
    properties other than name and summary and all edge properties are
    dropped. The reply names the exact ``--unbounded`` rerun.
    """

    def size(value: dict[str, Any]) -> int:
        return _emitted_size(value)

    if size(payload) <= _GRAPH_BODY_BUDGET_BYTES:
        return payload
    omitted = 0

    def clip(value: Any) -> Any:
        nonlocal omitted
        if isinstance(value, str) and len(value) > 2_000:
            omitted += 1
            return value[:2_000]
        if isinstance(value, (list, tuple)):
            if len(value) > 12:
                omitted += 1
            return [clip(item) for item in value[:12]]
        if isinstance(value, Mapping):
            return {key: clip(item) for key, item in value.items()}
        return value

    bounded = dict(payload)
    bounded["relations"] = [
        {**rel, "fact": clip(rel["fact"]), "source_refs": clip(rel["source_refs"])}
        for rel in payload["relations"]
    ]
    for key in ("nodes", "edges"):
        if key in payload:
            bounded[key] = [
                {**row, "properties": clip(row["properties"])} for row in payload[key]
            ]
    if size(bounded) > _GRAPH_BODY_BUDGET_BYTES:
        for node in bounded.get("nodes", ()):
            kept = {
                key: value
                for key, value in node["properties"].items()
                if key in {"name", "summary", "description"}
            }
            omitted += len(node["properties"]) - len(kept)
            node["properties"] = kept
        for edge in bounded.get("edges", ()):
            omitted += len(edge["properties"])
            edge["properties"] = {}
    # Every hop stays; only its citations and text get shorter.
    for refs_cap, text_cap in ((3, 500), (1, 200)):
        if size(bounded) <= _GRAPH_BODY_BUDGET_BYTES:
            break
        for rel in bounded["relations"]:
            refs = list(rel.get("source_refs") or ())
            if len(refs) > refs_cap:
                omitted += 1
                rel["source_refs"] = refs[:refs_cap]
            fact = rel.get("fact")
            if isinstance(fact, str) and len(fact) > text_cap:
                omitted += 1
                rel["fact"] = fact[:text_cap]
        for node in bounded.get("nodes", ()):
            for key, value in node["properties"].items():
                if isinstance(value, str) and len(value) > text_cap:
                    omitted += 1
                    node["properties"][key] = value[:text_cap]
    bounded["omitted_field_count"] = omitted
    bounded["output_budget_bytes"] = DEFAULT_OUTPUT_BUDGET_BYTES
    bounded["truncated"] = True
    tokens = [
        "potpie",
        "graph",
        "path",
        "--from",
        payload["from_key"],
        "--to",
        payload["to_key"],
        "--max-depth",
        str(payload["max_depth"]),
        "--detail",
        payload["detail"],
    ]
    if payload["predicates"]:
        tokens.extend(("--predicate", ",".join(payload["predicates"])))
    tokens.extend(("--unbounded", "--pot", _rerun_pot(pot_id)))
    bounded["recommended_next_action"] = join_command(tokens)
    return bounded


@graph_app.command("propose")
def graph_propose(
    file: str = typer.Option(
        None, "--file", help="mutation JSON path; omit to read stdin"
    ),
    ttl: str = typer.Option("1h", "--ttl", help="plan expiry such as 30m, 1h, 2d"),
    approved_by: str = typer.Option(
        None,
        "--approved-by",
        help=(
            "user-ref that pre-approves medium-risk operations; the plan then "
            "commits with `graph commit <plan_id> --verify` and no second "
            "--approved-by"
        ),
    ),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    with _graph_command("graph.propose") as ctx:
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        payload = _load_json(file)
        result = run_engine_operation(
            get_engine_client(pot).propose(
                EngineProposeRequest(
                    mutation=_context_bound_mutation(payload),
                    ttl_seconds=_parse_ttl_seconds(ttl),
                    approved_by=(approved_by or "").strip() or None,
                )
            )
        )
        _emit_graph_result(
            ctx,
            result.to_dict(),
            human=_proposal_human(result),
        )
        if not result.ok:
            raise typer.Exit(code=EXIT_VALIDATION)


@graph_app.command("commit")
def graph_commit(
    plan_id: str = typer.Argument(None),
    approved_by: str = typer.Option(
        None, "--approved-by", help="user-ref for medium-risk approval"
    ),
    verify: bool = typer.Option(
        False,
        "--verify",
        help=(
            "read back committed claim keys and run post-commit quality checks; "
            "exits 1 when a committed claim or its content does not read back or "
            "verification did not complete — a quality regression alone is "
            "reported in verification.status and as a warning"
        ),
    ),
    recover_stale: bool = typer.Option(
        True,
        "--recover-stale/--no-recover-stale",
        help="Permit recovery of stale attempts after authoritative execution lookup",
    ),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    with _graph_command("graph.commit") as ctx:
        if not plan_id:
            fail(code="validation_error", message="plan_id is required")
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        from potpie.cli.commit_recovery import commit_with_recovery

        quoted_plan = shlex.quote(plan_id)
        quoted_pot = shlex.quote(pot_id)
        result = commit_with_recovery(
            get_engine_client(pot),
            plan_id=plan_id,
            pot_id=pot_id,
            approved_by=approved_by,
            verify=verify,
            recover_stale=recover_stale,
            history_command=(
                f"potpie --json graph history --plan {quoted_plan} --pot {quoted_pot}"
            ),
            retry_command=(
                f"potpie --json graph commit {quoted_plan} --verify --pot {quoted_pot}"
            ),
            run=run_engine_outcome,
        )
        _emit_graph_result(
            ctx,
            result.to_dict(),
            human=_commit_human(result),
            warnings=_verification_warnings(result),
        )
        if not result.ok:
            raise typer.Exit(code=EXIT_VALIDATION)
        # The commit landed (`ok: true`). A quality regression alone does not
        # contradict that, so it is a warning: a script must not treat a
        # successful write as failed and retry it. Missing readback, lost
        # content, or a verification that did not complete still exit 1.
        if verify and _verification_failed(result):
            raise typer.Exit(code=EXIT_VALIDATION)


def _verification_failed(result) -> bool:
    verification = getattr(result, "verification", None)
    if verification is None or verification.ok:
        return False
    return not _only_quality_regressed(verification)


def _only_quality_regressed(verification) -> bool:
    content = verification.content_readback
    mismatches = content.get("mismatches") if isinstance(content, Mapping) else None
    return bool(
        verification.quality_regressions
        and not verification.missing_claim_keys
        and not mismatches
        and verification.status not in {"error", "unknown_completion"}
    )


def _verification_warnings(result) -> tuple[str, ...]:
    """The verification outcome as a warning, when it is not the exit code."""
    verification = getattr(result, "verification", None)
    if verification is None or verification.ok or verification.missing_claim_keys:
        return ()
    head = f"post-commit verification {verification.status}"
    return (f"{head}: {verification.detail}" if verification.detail else head,)


@bulk_app.command("apply")
def graph_bulk_apply(
    file: str = typer.Option(
        None,
        "--file",
        help="mutation JSON/NDJSON path; omit to read stdin",
    ),
    chunk_size: int = typer.Option(
        100,
        "--chunk-size",
        help="semantic operations per proposed chunk",
    ),
    start_chunk: int = typer.Option(
        1,
        "--start-chunk",
        help="1-based chunk index to start from when resuming",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="propose chunks but do not commit them",
    ),
    continue_on_error: bool = typer.Option(
        False,
        "--continue-on-error",
        help="attempt remaining chunks after a failed proposal or commit",
    ),
    verify: bool = typer.Option(
        False,
        "--verify",
        help=(
            "verify each committed chunk and include graph data-plane status "
            "after the run"
        ),
    ),
    manifest: str = typer.Option(
        None,
        "--manifest",
        help="write a JSON run manifest after each attempted chunk",
    ),
    idempotency_key: str = typer.Option(
        None,
        "--idempotency-key",
        help="base idempotency key; chunk suffixes are added when needed",
    ),
    ttl: str = typer.Option("1h", "--ttl", help="plan expiry such as 30m, 1h, 2d"),
    approved_by: str = typer.Option(
        None, "--approved-by", help="user-ref for review-required chunks"
    ),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    """Apply many semantic mutations through propose/commit chunks.

    This is an orchestration helper for agent-authored semantic mutations. It
    does not scan sources or infer facts; it keeps high-volume writes on the
    same validated workbench path as ordinary graph updates.
    """
    with _graph_command("graph.bulk.apply") as ctx:
        if chunk_size < 1:
            raise ValueError("--chunk-size must be >= 1")
        if start_chunk < 1:
            raise ValueError("--start-chunk must be >= 1")

        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        ttl_seconds = _parse_ttl_seconds(ttl)
        source_payloads = _load_bulk_mutation_payloads(file)
        chunks = _build_bulk_chunks(
            source_payloads,
            chunk_size=chunk_size,
            idempotency_key=idempotency_key,
        )
        if start_chunk > len(chunks):
            raise ValueError(
                f"--start-chunk {start_chunk} is beyond {len(chunks)} chunks"
            )

        run = _new_bulk_run_payload(
            pot_id=pot_id,
            chunks_total=len(chunks),
            operations_total=sum(len(chunk["operations"]) for chunk in chunks),
            chunk_size=chunk_size,
            dry_run=dry_run,
            start_chunk=start_chunk,
            manifest=manifest,
        )
        client = get_engine_client(pot)
        ok = True
        from potpie.cli.commit_recovery import commit_with_recovery, outcome_unknown

        # A resume script reads this file, so it exists before the first
        # engine call and is rewritten after every chunk, including one the
        # daemon failed on.
        _write_bulk_manifest(manifest, run)
        # Suggested commands run later without `--host`, so they name the host
        # whenever a bare pot ID would reach a different one.
        origin = current_origin()
        pot_ref = (
            qualify(origin, pot_id)
            if MANAGED in (origin, persisted_origin())
            else pot_id
        )
        quoted_pot = shlex.quote(pot_ref)

        for chunk in chunks:
            index = int(chunk["index"])
            if index < start_chunk:
                run["chunks"].append(_bulk_skipped_chunk(chunk))
                continue

            entry = _bulk_chunk_entry(chunk)
            run["chunks_attempted"] += 1
            run["operations_attempted"] += entry["operation_count"]
            try:
                proposal = run_engine_operation(
                    client.propose(
                        EngineProposeRequest(
                            mutation=_context_bound_mutation(chunk["payload"]),
                            ttl_seconds=ttl_seconds,
                        )
                    )
                )
            except EngineClientError as exc:
                ok = False
                _bulk_record_engine_error(run, entry, exc, status="proposal_failed")
                _write_bulk_manifest(manifest, run)
                if not continue_on_error:
                    break
                continue
            entry["proposal"] = _bulk_proposal_summary(proposal)
            entry["plan_id"] = proposal.plan_id

            if not proposal.ok:
                ok = False
                entry["ok"] = False
                entry["status"] = "proposal_failed"
                run["issues"].extend(_bulk_issues_from_proposal(proposal, index))
                run["chunks"].append(entry)
                _write_bulk_manifest(manifest, run)
                if not continue_on_error:
                    break
                continue

            if dry_run:
                entry["ok"] = True
                entry["status"] = proposal.status
                run["chunks_validated"] += 1
                run["operations_validated"] += entry["operation_count"]
                run["chunks"].append(entry)
                _write_bulk_manifest(manifest, run)
                continue

            if proposal.status == "review_required" and not approved_by:
                ok = False
                entry["ok"] = False
                entry["status"] = "review_required"
                run["issues"].append(
                    {
                        "code": "approval_required",
                        "message": (
                            f"chunk {index} requires approval; rerun with "
                            "--approved-by <user-ref> or inspect the plan"
                        ),
                        "severity": "error",
                        "chunk": index,
                    }
                )
                run["chunks"].append(entry)
                _write_bulk_manifest(manifest, run)
                if not continue_on_error:
                    break
                continue

            quoted_plan = shlex.quote(proposal.plan_id)
            history_command = (
                f"potpie --json graph history --plan {quoted_plan} --pot {quoted_pot}"
            )
            try:
                commit = commit_with_recovery(
                    client,
                    plan_id=proposal.plan_id,
                    pot_id=pot_id,
                    approved_by=approved_by,
                    verify=verify,
                    history_command=history_command,
                    retry_command=(
                        f"potpie --json graph commit {quoted_plan} --verify "
                        f"--pot {quoted_pot}"
                    ),
                    run=run_engine_outcome,
                )
            except EngineClientError as exc:
                ok = False
                if outcome_unknown(exc.error):
                    # The chunk may have landed. Say so, and name the read that
                    # settles it, so a resume does not apply it a second time.
                    _bulk_record_engine_error(
                        run, entry, exc, status="commit_outcome_unknown"
                    )
                    entry["outcome_unknown"] = True
                    entry["history_command"] = history_command
                    run["issues"][-1]["code"] = "commit_outcome_unknown"
                else:
                    _bulk_record_engine_error(run, entry, exc, status="commit_failed")
                _write_bulk_manifest(manifest, run)
                if not continue_on_error:
                    break
                continue
            entry["commit"] = _bulk_commit_summary(commit)
            verification = getattr(commit, "verification", None)
            if verification is not None and not verification.ok:
                ok = False
                run["issues"].append(
                    {
                        "code": "verification_failed",
                        "message": verification.detail or verification.status,
                        "severity": "error",
                        "chunk": index,
                    }
                )
            entry["ok"] = bool(commit.ok) and (verification is None or verification.ok)
            entry["status"] = commit.status
            if commit.ok:
                run["chunks_committed"] += 1
                run["operations_committed"] += entry["operation_count"]
                if commit.mutation_id:
                    entry["mutation_id"] = commit.mutation_id
            else:
                ok = False
                run["issues"].append(
                    {
                        "code": str(commit.status or "commit_failed"),
                        "message": commit.detail or "chunk commit failed",
                        "severity": "error",
                        "chunk": index,
                    }
                )
            run["chunks"].append(entry)
            _write_bulk_manifest(manifest, run)
            if not entry["ok"] and not continue_on_error:
                break

        if verify:
            # Committed counts are saved now, but the run stays nonterminal
            # until the status read settles, so an interrupted read cannot
            # leave a finished-and-verified manifest behind.
            run["verification"] = {"status": "pending"}
            _write_bulk_manifest(manifest, run)
            try:
                status = run_engine_operation(
                    client.data_plane_status(EngineDataPlaneStatusRequest())
                )
                run["verification"] = _data_plane_status_payload(status)
            except EngineClientError as exc:
                # The committed counts stand; the run is not verified.
                ok = False
                code = str(getattr(exc.error, "code", "context_operation_failed"))
                run["verification"] = {
                    "ok": False,
                    "status": "unavailable",
                    "error": {"code": code, "message": str(exc)},
                }
                run["issues"].append(
                    {
                        "code": "verification_unavailable",
                        "message": f"graph data-plane status failed: {exc}",
                        "severity": "error",
                    }
                )

        run["ok"] = ok
        run["status"] = _bulk_run_status(run, dry_run=dry_run, ok=ok)
        _write_bulk_manifest(manifest, run)
        _emit_graph_result(
            ctx,
            run,
            human=_bulk_human(run),
            recommended_next_action=_bulk_next_action(run, pot_ref=pot_ref),
        )
        if not ok:
            raise typer.Exit(code=EXIT_VALIDATION)


@graph_app.command("history")
def graph_history(
    entity: str = typer.Option(None, "--entity"),
    claim: str = typer.Option(None, "--claim"),
    subgraph: str = typer.Option(None, "--subgraph"),
    plan: str = typer.Option(None, "--plan"),
    mutation: str = typer.Option(None, "--mutation"),
    since: str = typer.Option(None, "--since"),
    until: str = typer.Option(None, "--until"),
    until_plan: str = typer.Option(
        None, "--until-plan", help="Continue after this plan (next_until_plan_id)."
    ),
    limit: int = typer.Option(50, "--limit"),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    with _graph_command("graph.history") as ctx:
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        bounds = _resolve_time_bounds(since=since, until=until, window=None)
        since_dt, until_dt = bounds.since, bounds.until
        result = run_engine_operation(
            get_engine_client(pot).history(
                EngineHistoryRequest(
                    entity_key=entity,
                    claim_key=claim,
                    subgraph=subgraph,
                    plan_id=plan,
                    mutation_id=mutation,
                    since=since_dt,
                    until=until_dt,
                    until_plan_id=until_plan,
                    limit=limit,
                )
            )
        )
        _emit_graph_result(
            ctx,
            result.to_dict(),
            human=_history_human(result),
        )


@inbox_app.command("add")
def graph_inbox_add(
    summary: str = typer.Option(None, "--summary"),
    details: str = typer.Option(None, "--details"),
    evidence: list[str] | None = typer.Option(None, "--evidence"),
    source_ref: list[str] | None = typer.Option(None, "--source-ref"),
    subgraph: list[str] | None = typer.Option(None, "--subgraph"),
    created_by: str = typer.Option(None, "--created-by"),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    with _graph_command("graph.inbox.add") as ctx:
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        result = run_engine_operation(
            get_engine_client(pot).inbox_add(
                EngineInboxAddRequest(
                    summary=summary,
                    details=details,
                    evidence=tuple(evidence or ()),
                    source_refs=tuple(source_ref or ()),
                    suspected_subgraphs=tuple(subgraph or ()),
                    created_by=_parse_created_by(created_by),
                )
            )
        )
        _emit_inbox_result(ctx, result)


@inbox_app.command("list")
def graph_inbox_list(
    status: list[str] | None = typer.Option(None, "--status"),
    claimed_by: str = typer.Option(None, "--claimed-by"),
    subgraph: str = typer.Option(None, "--subgraph"),
    source_ref: str = typer.Option(None, "--source-ref"),
    since: str = typer.Option(None, "--since"),
    until: str = typer.Option(None, "--until"),
    limit: int = typer.Option(50, "--limit"),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    with _graph_command("graph.inbox.list") as ctx:
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        bounds = _resolve_time_bounds(since=since, until=until, window=None)
        since_dt, until_dt = bounds.since, bounds.until
        result = run_engine_operation(
            get_engine_client(pot).inbox_list(
                EngineInboxListRequest(
                    status=tuple(status or ()),
                    claimed_by=claimed_by,
                    suspected_subgraph=subgraph,
                    source_ref=source_ref,
                    since=since_dt,
                    until=until_dt,
                    limit=limit,
                )
            )
        )
        _emit_inbox_result(ctx, result)


@inbox_app.command("show")
def graph_inbox_show(
    item_id: str = typer.Argument(None),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    with _graph_command("graph.inbox.show") as ctx:
        if not item_id:
            raise ValueError("item_id is required")
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        result = run_engine_operation(
            get_engine_client(pot).inbox_show(EngineInboxShowRequest(item_id=item_id))
        )
        _emit_inbox_result(ctx, result)


@inbox_app.command("claim")
def graph_inbox_claim(
    item_id: str = typer.Argument(None),
    claimed_by: str = typer.Option(None, "--by", "--claimed-by"),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    with _graph_command("graph.inbox.claim") as ctx:
        if not item_id:
            raise ValueError("item_id is required")
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        result = run_engine_operation(
            get_engine_client(pot).inbox_claim(
                EngineInboxClaimRequest(item_id=item_id, claimed_by=claimed_by)
            )
        )
        _emit_inbox_result(ctx, result)


@inbox_app.command("mark-applied")
def graph_inbox_mark_applied(
    item_id: str = typer.Argument(None),
    plan: str = typer.Option(None, "--plan"),
    mutation: str = typer.Option(None, "--mutation"),
    closed_by: str = typer.Option(None, "--by", "--closed-by"),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    with _graph_command("graph.inbox.mark-applied") as ctx:
        if not item_id:
            raise ValueError("item_id is required")
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        result = run_engine_operation(
            get_engine_client(pot).inbox_mark_applied(
                EngineInboxMarkAppliedRequest(
                    item_id=item_id,
                    closed_by=closed_by,
                    linked_plan_id=plan,
                    linked_mutation_id=mutation,
                )
            )
        )
        _emit_inbox_result(ctx, result)


@inbox_app.command("mark-rejected")
def graph_inbox_mark_rejected(
    item_id: str = typer.Argument(None),
    reason: str = typer.Option(None, "--reason"),
    closed_by: str = typer.Option(None, "--by", "--closed-by"),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    with _graph_command("graph.inbox.mark-rejected") as ctx:
        if not item_id:
            raise ValueError("item_id is required")
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        result = run_engine_operation(
            get_engine_client(pot).inbox_mark_rejected(
                EngineInboxMarkRejectedRequest(
                    item_id=item_id,
                    closed_by=closed_by,
                    rejection_reason=reason,
                )
            )
        )
        _emit_inbox_result(ctx, result)


@inbox_app.command("close")
def graph_inbox_close(
    item_id: str = typer.Argument(None),
    plan: str = typer.Option(None, "--plan"),
    mutation: str = typer.Option(None, "--mutation"),
    reason: str = typer.Option(None, "--reason"),
    closed_by: str = typer.Option(None, "--by", "--closed-by"),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    with _graph_command("graph.inbox.close") as ctx:
        if not item_id:
            raise ValueError("item_id is required")
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        result = run_engine_operation(
            get_engine_client(pot).inbox_close(
                EngineInboxCloseRequest(
                    item_id=item_id,
                    closed_by=closed_by,
                    linked_plan_id=plan,
                    linked_mutation_id=mutation,
                    rejection_reason=reason,
                )
            )
        )
        _emit_inbox_result(ctx, result)


@quality_app.command("summary")
def graph_quality_summary(
    pot: str = typer.Option(None, "--pot"),
) -> None:
    _run_quality_report(command="graph.quality.summary", report="summary", pot=pot)


@quality_app.command("duplicate-candidates")
def graph_quality_duplicate_candidates(
    subgraph: str = typer.Option(None, "--subgraph"),
    limit: int = typer.Option(50, "--limit"),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    _run_quality_report(
        command="graph.quality.duplicate-candidates",
        report="duplicate-candidates",
        pot=pot,
        subgraph=subgraph,
        limit=limit,
    )


@quality_app.command("stale-facts")
def graph_quality_stale_facts(
    subgraph: str = typer.Option(None, "--subgraph"),
    limit: int = typer.Option(50, "--limit"),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    _run_quality_report(
        command="graph.quality.stale-facts",
        report="stale-facts",
        pot=pot,
        subgraph=subgraph,
        limit=limit,
    )


@quality_app.command("conflicting-claims")
def graph_quality_conflicting_claims(
    subgraph: str = typer.Option(None, "--subgraph"),
    limit: int = typer.Option(50, "--limit"),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    _run_quality_report(
        command="graph.quality.conflicting-claims",
        report="conflicting-claims",
        pot=pot,
        subgraph=subgraph,
        limit=limit,
    )


@quality_app.command("orphan-entities")
def graph_quality_orphan_entities(
    subgraph: str = typer.Option(None, "--subgraph"),
    limit: int = typer.Option(50, "--limit"),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    _run_quality_report(
        command="graph.quality.orphan-entities",
        report="orphan-entities",
        pot=pot,
        subgraph=subgraph,
        limit=limit,
    )


@quality_app.command("low-confidence")
def graph_quality_low_confidence(
    subgraph: str = typer.Option(None, "--subgraph"),
    limit: int = typer.Option(50, "--limit"),
    threshold: float = typer.Option(0.5, "--threshold"),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    _run_quality_report(
        command="graph.quality.low-confidence",
        report="low-confidence",
        pot=pot,
        subgraph=subgraph,
        limit=limit,
        confidence_threshold=threshold,
    )


@quality_app.command("projection-drift")
def graph_quality_projection_drift(
    subgraph: str = typer.Option(None, "--subgraph"),
    limit: int = typer.Option(50, "--limit"),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    _run_quality_report(
        command="graph.quality.projection-drift",
        report="projection-drift",
        pot=pot,
        subgraph=subgraph,
        limit=limit,
    )


@quality_app.command("entity-label-drift")
def graph_quality_entity_label_drift(
    subgraph: str = typer.Option(None, "--subgraph"),
    limit: int = typer.Option(50, "--limit"),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    _run_quality_report(
        command="graph.quality.entity-label-drift",
        report="entity-label-drift",
        pot=pot,
        subgraph=subgraph,
        limit=limit,
    )


def _run_quality_report(
    *,
    command: str,
    report: str,
    pot: str | None,
    subgraph: str | None = None,
    limit: int = 50,
    confidence_threshold: float = 0.5,
) -> None:
    with _graph_command(command) as ctx:
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        result = run_engine_operation(
            get_engine_client(pot).quality(
                EngineQualityRequest(
                    report=report,
                    subgraph=subgraph,
                    limit=limit,
                    confidence_threshold=confidence_threshold,
                )
            )
        )
        _emit_quality_result(ctx, result)


def _split_values(values: list[str] | None) -> tuple[str, ...]:
    """Repeatable options that also accept comma-separated values."""
    out: list[str] = []
    for value in values or ():
        out.extend(part.strip() for part in value.split(",") if part.strip())
    return tuple(dict.fromkeys(out))


def _cohort_entity_keys(
    entities: list[str] | None, ids_file: str | None
) -> tuple[str, ...]:
    keys = list(_split_values(entities))
    if ids_file:
        path = local_path(ids_file)
        if not path.is_file():
            raise ValueError(f"--ids-file not found: {path}")
        listed = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        if not listed:
            # An empty selector means the whole pot, which an empty list of
            # IDs never asked for.
            raise ValueError(f"--ids-file lists no entity keys: {path}")
        keys.extend(listed)
    return tuple(dict.fromkeys(keys))


def _literal_values(values: list[str] | None) -> tuple[str, ...]:
    """Repeatable options whose values may contain commas, kept whole."""
    return tuple(dict.fromkeys(v.strip() for v in values or () if v.strip()))


@stats_app.command("connectivity")
def graph_stats_connectivity(
    entity: list[str] | None = typer.Option(
        None, "--entity", help="Cohort entity key; repeat or comma-separate."
    ),
    ids_file: str = typer.Option(
        None, "--ids-file", help="File with one cohort entity key per line."
    ),
    mutation_id: list[str] | None = typer.Option(
        None, "--mutation-id", help="Cohort: entities one plan's claims touch."
    ),
    subgraph: list[str] | None = typer.Option(None, "--subgraph"),
    label: list[str] | None = typer.Option(None, "--label"),
    source_ref: list[str] | None = typer.Option(
        None, "--source-ref", help="Repeat for several refs; commas stay literal."
    ),
    source_system: list[str] | None = typer.Option(None, "--source-system"),
    revision: int = typer.Option(
        None, "--revision", help="Must be the head revision; others are refused."
    ),
    predicate: list[str] | None = typer.Option(
        None,
        "--predicate",
        help=(
            "Predicates that count as links. Default: all but SECTION_OF and MENTIONS."
        ),
    ),
    top: int = typer.Option(5, "--top", help="Largest components to list."),
    uncovered_offset: int = typer.Option(0, "--uncovered-offset"),
    uncovered_limit: int = typer.Option(25, "--uncovered-limit"),
    by: str = typer.Option(None, "--by", help="Coverage breakdown: source-kind."),
    strongly_connected: bool = typer.Option(
        False,
        "--strongly-connected",
        "--scc",
        help="Also report strongly connected components (edge direction).",
    ),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    """Components, peer coverage, and gap reasons for a cohort."""
    with _graph_command("graph.stats.connectivity") as ctx:
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        result = run_engine_operation(
            get_engine_client(pot).stats(
                EngineStatsRequest(
                    report="connectivity",
                    entity_keys=_cohort_entity_keys(entity, ids_file),
                    mutation_ids=_split_values(mutation_id),
                    subgraphs=_split_values(subgraph),
                    labels=_split_values(label),
                    source_refs=_literal_values(source_ref),
                    source_systems=_split_values(source_system),
                    revision=revision,
                    predicates=_split_values(predicate),
                    top=top,
                    uncovered_offset=uncovered_offset,
                    uncovered_limit=uncovered_limit,
                    by=by,
                    strongly_connected=strongly_connected,
                )
            )
        )
        _emit_graph_result(
            ctx,
            _bound_stats_payload(result.to_dict()),
            human=_stats_human(result),
        )


@stats_app.command("shape")
def graph_stats_shape(
    subgraph: list[str] | None = typer.Option(None, "--subgraph"),
    source_system: list[str] | None = typer.Option(None, "--source-system"),
    label: list[str] | None = typer.Option(None, "--label"),
    mutation_id: list[str] | None = typer.Option(None, "--mutation-id"),
    source_ref: list[str] | None = typer.Option(
        None, "--source-ref", help="Repeat for several refs; commas stay literal."
    ),
    entity: list[str] | None = typer.Option(None, "--entity"),
    ids_file: str = typer.Option(None, "--ids-file"),
    revision: int = typer.Option(
        None, "--revision", help="Must be the head revision; others are refused."
    ),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    """Counts per label, predicate, subgraph, and source, and what is empty."""
    with _graph_command("graph.stats.shape") as ctx:
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        result = run_engine_operation(
            get_engine_client(pot).stats(
                EngineStatsRequest(
                    report="shape",
                    entity_keys=_cohort_entity_keys(entity, ids_file),
                    mutation_ids=_split_values(mutation_id),
                    subgraphs=_split_values(subgraph),
                    labels=_split_values(label),
                    source_refs=_literal_values(source_ref),
                    source_systems=_split_values(source_system),
                    revision=revision,
                )
            )
        )
        _emit_graph_result(
            ctx,
            _bound_stats_payload(result.to_dict()),
            human=_stats_human(result),
        )


@graph_app.command("export")
def graph_export(
    file: str = typer.Argument(...),
    pot: str = typer.Option(None, "--pot"),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Replace an existing export file or folder atomically.",
    ),
    graph_only: bool = typer.Option(
        False,
        "--graph-only",
        "--no-resources",
        help="Export graph entities and claims without document resource text.",
    ),
) -> None:
    """Write a pot's portable snapshot (folder, or one file ending in .json)."""
    with _graph_command("graph.export") as ctx:
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        # The snapshot comes back as data and this process writes it, so a
        # destination it must not replace is refused before the engine reads
        # anything.
        recover_interrupted_replace(local_path(file))
        check_export_destination(file, overwrite=overwrite)
        exported = run_engine_operation(
            get_engine_client(pot_id).export_snapshot(
                EngineExportSnapshotRequest(version=2, include_resources=not graph_only)
            )
        )
        payload = getattr(exported, "payload", None)
        if not isinstance(payload, Mapping):
            raise CapabilityNotImplemented(
                "graph.snapshot.export_data",
                detail="the engine returned no portable snapshot payload",
                recommended_next_action=(
                    "restart the daemon so it runs this Potpie version, then retry"
                ),
            )
        payload = _plain_snapshot_payload(payload)
        path = write_snapshot(file, payload, overwrite=overwrite)
        entities = len(payload.get("entities") or ())
        claims = len(payload.get("claims") or ())
        result: dict[str, Any] = {
            "path": str(path),
            # Kept from the version-1 output, which named only the location.
            "location": str(path),
            "format_version": str(payload.get("format_version") or "2"),
            "entities": entities,
            "claims": claims,
        }
        documents = _snapshot_documents(payload)
        if documents is not None:
            result["documents"] = documents
        document_human = f", {documents} documents" if documents is not None else ""
        _emit_graph_result(
            ctx,
            result,
            human=(
                f"exported {entities} entities and {claims} claims"
                f"{document_human} → {path}"
            ),
        )


@graph_app.command("import")
def graph_import(
    file: str = typer.Argument(...),
    pot: str = typer.Option(None, "--pot"),
    graph_only: bool = typer.Option(
        False,
        "--graph-only",
        "--no-resources",
        help="Import only graph entities and claims, ignoring bundled resources.",
    ),
    mutation_id: str = typer.Option(
        None,
        "--mutation-id",
        help="Fresh identity for an intentional restore; reuse only to retry that import.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Confirm the destructive snapshot import.",
    ),
) -> None:
    """Merge a snapshot folder or JSON file into a pot."""
    with _graph_command("graph.import") as ctx:
        # Read and validate the whole snapshot before resolving the pot or
        # asking for confirmation: a missing claims file must never become a
        # partial import.
        payload, path = read_snapshot(file)
        if graph_only:
            payload = {
                key: value for key, value in payload.items() if key != "resources"
            }
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        rerun_parts = [
            "potpie",
            "graph",
            "import",
            shlex.quote(str(path)),
            "--pot",
            shlex.quote(pot_id),
        ]
        if graph_only:
            rerun_parts.append("--graph-only")
        if mutation_id is not None:
            rerun_parts.extend(["--mutation-id", shlex.quote(mutation_id)])
        rerun_parts.append("--yes")
        documents_clause = " and document text" if "resources" in payload else ""
        confirmation = confirm_destructive_operation(
            confirmed_by_flag=yes,
            prompt=(
                f"Import snapshot '{path}' into context '{pot_id}'? This merges "
                f"its graph data{documents_clause} into the pot."
            ),
            rerun_command=" ".join(rerun_parts),
        )
        manifest = run_engine_operation(
            get_engine_client(pot_id).import_snapshot(
                EngineImportSnapshotRequest(
                    version=2, payload=payload, mutation_id=mutation_id
                ),
                confirmation=confirmation,
            )
        )
        entities = int(
            getattr(manifest, "entity_count", len(payload.get("entities") or ()))
        )
        claims = int(getattr(manifest, "claim_count", len(payload.get("claims") or ())))
        metadata = getattr(manifest, "metadata", None)
        metadata = metadata if isinstance(metadata, Mapping) else {}
        manifest_warnings = tuple(
            str(item) for item in metadata.get("warnings") or () if str(item).strip()
        )
        result: dict[str, Any] = {
            "path": str(path),
            # Kept from the version-1 output, which named only the location.
            "location": str(path),
            "format_version": str(payload.get("format_version") or "1"),
            "entities": entities,
            "claims": claims,
        }
        documents = metadata.get("documents")
        if documents is not None:
            result["documents"] = int(documents)
        document_human = f", {documents} documents" if documents is not None else ""
        _emit_graph_result(
            ctx,
            result,
            human=(
                f"imported {entities} entities and {claims} claims"
                f"{document_human} from {path}"
            ),
            warnings=manifest_warnings,
        )


def _plain_snapshot_payload(value: Any) -> Any:
    """A JSON-plain copy of a snapshot payload, whichever client returned it."""

    if isinstance(value, Mapping):
        return {str(key): _plain_snapshot_payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_snapshot_payload(item) for item in value]
    return value


def _snapshot_documents(payload: Mapping[str, Any]) -> int | None:
    resources = payload.get("resources")
    if not isinstance(resources, Mapping):
        return None
    files = resources.get("files")
    if not isinstance(files, Mapping):
        return 0
    return len({str(name).split("/", 1)[0] for name in files})


@graph_app.command("repair")
def graph_repair(
    semantic_index: bool = typer.Option(False, "--semantic-index"),
    entity_summaries: bool = typer.Option(False, "--entity-summaries"),
    entity_labels: bool = typer.Option(False, "--entity-labels"),
    all_: bool = typer.Option(False, "--all"),
    pot: str = typer.Option(None, "--pot"),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Confirm the destructive graph repair.",
    ),
) -> None:
    with _graph_command("graph.repair") as ctx:
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        ctx.set_pot_id(pot_id)
        targets = []
        if not all_:
            if semantic_index:
                targets.append("semantic_index")
            if entity_summaries:
                targets.append("entity_summaries")
            if entity_labels:
                targets.append("entity_labels")
        target_label = ", ".join(targets) if targets else "all repair targets"
        rerun_parts = ["potpie", "graph", "repair"]
        if semantic_index:
            rerun_parts.append("--semantic-index")
        if entity_summaries:
            rerun_parts.append("--entity-summaries")
        if entity_labels:
            rerun_parts.append("--entity-labels")
        if all_:
            rerun_parts.append("--all")
        rerun_parts.extend(("--pot", shlex.quote(pot_id)))
        rerun_parts.append("--yes")
        confirmation = confirm_destructive_operation(
            confirmed_by_flag=yes,
            prompt=(
                f"Repair {target_label} in context '{pot_id}'? "
                "This can mutate graph data."
            ),
            rerun_command=" ".join(rerun_parts),
        )
        report = run_engine_operation(
            get_engine_client(pot_id).repair(
                EngineRepairRequest(targets=tuple(targets)),
                confirmation=confirmation,
            )
        )
        result = {"targets": list(report.targets), "repaired": dict(report.repaired)}
        if report.findings:
            # Whole-pot integrity issues, which writes no longer check, land here.
            result["findings"] = [
                {
                    "target": finding.target,
                    "count": finding.count,
                    "samples": list(finding.samples),
                    "detail": finding.detail,
                    "recommended_next_action": finding.recommended_next_action,
                }
                for finding in report.findings
            ]
        _emit_graph_result(
            ctx,
            result,
            human=(report.detail or f"repaired {dict(report.repaired)}")
            + "".join(
                f"\n{finding.target}: {finding.recommended_next_action}"
                for finding in report.findings
                if finding.recommended_next_action
            ),
        )


@backend_app.command("list")
def backend_list() -> None:
    with contract():
        from potpie_context_engine.adapters.outbound.graph.backends import (
            KNOWN_PROFILES,
        )

        active = get_root_runtime().backend.profile
        emit(
            {"profiles": list(KNOWN_PROFILES), "active": active},
            human="\n".join(
                f"{'*' if p == active else ' '} {p}" for p in KNOWN_PROFILES
            ),
        )


@backend_app.command("status")
def backend_status() -> None:
    with contract():
        host = get_root_runtime()
        caps = host.backend.capabilities()
        emit(
            {"profile": host.backend.profile, "capabilities": list(caps.implemented())},
            human=f"{host.backend.profile}: {', '.join(caps.implemented())}",
        )


@backend_app.command("use")
def backend_use(profile: str) -> None:
    # TODO(stage-N): persist the selected profile to local config; the host
    # rebuilds per process from $CONTEXT_ENGINE_BACKEND today.
    with contract():
        emit(
            {"profile": profile, "persisted": False},
            human=f"(advisory) set CONTEXT_ENGINE_BACKEND={profile}; persistence is TODO",
        )


@backend_app.command("doctor")
def backend_doctor() -> None:
    with contract():
        host = get_root_runtime()
        pot = get_pot_service(host).active_pot()
        readiness = host.backend.mutation.readiness(pot.pot_id if pot else "")
        emit(
            {
                "profile": readiness.profile,
                "ready": readiness.ready,
                "capability_ready": dict(readiness.capability_ready),
                "detail": readiness.detail,
            },
            human=f"{readiness.profile} ready={readiness.ready} {dict(readiness.capability_ready)}",
        )


# --- Graph Surface Lite helpers ---------------------------------------------


def _set_optional_pot(ctx: _GraphCliCommandContext, pot: str | None) -> None:
    host = get_root_runtime()
    if pot:
        ctx.set_pot_id(resolve_pot_id(host, pot))
        return
    active = _safe(lambda: get_pot_service(host).active_pot(), None)
    if active is not None:
        ctx.set_pot_id(getattr(active, "pot_id", None))


def _graph_status_payload(host: Any, pot_id: str, dp) -> dict[str, Any]:
    caps = _safe(lambda: host.backend.capabilities(), None)
    implemented = list(caps.implemented()) if caps is not None else []
    pot_info = pot_scope_info(host, pot_id)
    quality_summary = _graph_status_quality_summary(pot_id, dp)
    health_status = str(quality_summary.get("health_status") or "unknown")
    status = GraphWorkbenchStatus(
        host={
            "kind": getattr(host, "profile", "local"),
            "liveness": "ok",
        },
        pot={
            "id": pot_id,
            "name": pot_info.get("name"),
            "source_count": pot_info.get("source_count", 0),
            "selected_backend": dp.backend_profile,
        },
        graph_service={
            "graph_contract_version": "v2",
            "data_plane_graph_contract_version": DATA_PLANE_CONTRACT_VERSION,
            "ontology_version": ONTOLOGY_VERSION,
            "supported_commands": list(GRAPH_WORKBENCH_COMMANDS),
            # Workbench-facing status speaks view vocabulary; the include
            # families backing them stay on the data-plane surface.
            "backed_views": sorted(
                INCLUDE_TO_VIEW[include]
                for include in dp.reader_backed_includes
                if include in INCLUDE_TO_VIEW
            ),
            "validator_ready": True,
            "match_mode": dp.match_mode,
        },
        backend={
            "profile": dp.backend_profile,
            "ready": dp.backend_ready,
            "detail": dp.detail,
            "readiness_command": "potpie backend doctor",
            "recommended_next_action": (
                (
                    "Run `potpie backend doctor` to inspect graph backend readiness "
                    "and capability-specific failures."
                )
                if not dp.backend_ready
                else None
            ),
            "implemented_capabilities": implemented,
            "counts": dict(dp.counts),
            "freshness": dict(dp.freshness),
        },
        ledger={"status": "not_inspected"},
        skills={"status": "not_inspected"},
        quality=quality_summary,
    )
    payload = status.to_dict()
    payload["health_status"] = health_status
    return payload


def _graph_status_quality_summary(pot_id: str, dp) -> dict[str, Any]:
    fallback = _data_plane_quality_summary(dp)
    try:
        result = run_engine_operation(
            get_engine_client(pot_id).quality(
                EngineQualityRequest(
                    report="summary",
                    subgraph=None,
                    limit=20,
                    confidence_threshold=0.5,
                )
            )
        )
    except CapabilityNotImplemented as exc:
        fallback["health_status"] = "unavailable"
        fallback["status"] = "unavailable"
        fallback["detail"] = str(exc)
        return fallback
    except Exception as exc:
        fallback["health_status"] = "unavailable"
        fallback["status"] = "unavailable"
        fallback["detail"] = f"quality summary unavailable: {exc}"
        return fallback

    body = result.to_dict()
    metrics = dict(body.get("metrics") or {})
    reports = dict(metrics.get("quality_reports") or {})
    compact_reports = {
        name: {
            "status": report.get("status"),
            "finding_count": report.get("finding_count", 0),
            "severity_counts": dict(report.get("severity_counts") or {}),
        }
        for name, report in reports.items()
        if isinstance(report, Mapping)
    }
    counts = metrics.get("counts") if isinstance(metrics.get("counts"), Mapping) else {}
    out = {
        "status": body.get("status"),
        "health_status": body.get("status"),
        "source": "quality_summary",
        "claim_count": counts.get("claims", dict(dp.counts).get("claims")),
        "quality_counts": dict(metrics.get("quality_counts") or {}),
        "total_findings": metrics.get("total_findings", body.get("finding_count", 0)),
        "reports": compact_reports,
    }
    if body.get("recommended_next_action"):
        out["recommended_next_action"] = body["recommended_next_action"]
    return out


def _data_plane_quality_summary(dp) -> dict[str, Any]:
    quality = dict(getattr(dp, "quality", {}) or {})
    status = str(quality.get("status") or "unknown")
    claim_count = quality.get(
        "claim_count", dict(getattr(dp, "counts", {}) or {}).get("claims")
    )
    return {
        **quality,
        "status": status,
        "health_status": status,
        "source": "data_plane",
        "claim_count": claim_count,
        "quality_counts": {},
        "reports": {},
        "total_findings": quality.get("open_conflicts", 0),
    }


def _describe_human(payload: Mapping[str, Any]) -> str:
    subgraph = payload.get("subgraph")
    if not isinstance(subgraph, Mapping):
        return "graph contract"
    view = payload.get("view")
    if isinstance(view, Mapping):
        filters = ", ".join(str(v) for v in view.get("supported_filters", ())) or "-"
        relations = ", ".join(str(v) for v in view.get("inline_relations", ())) or "-"
        lines = [
            f"{view.get('name')} ({view.get('result_shape')})",
            f"purpose: {view.get('purpose')}",
            f"requires: {_describe_requirements(view)}",
            f"filters: {filters}",
            f"relations: {relations}",
        ]
        lines.extend(_describe_example_lines(view.get("examples")))
        return "\n".join(lines)
    views = subgraph.get("views", ())
    view_names = ", ".join(str(v.get("name")) for v in views if isinstance(v, Mapping))
    relation_names = ", ".join(
        str(r.get("name"))
        for r in subgraph.get("relation_types", ())
        if isinstance(r, Mapping)
    )
    lines = [
        f"{subgraph.get('name')}: {subgraph.get('purpose')}",
        f"views: {view_names}",
        f"relations: {relation_names}",
    ]
    lines.extend(_describe_example_lines(subgraph.get("examples")))
    return "\n".join(lines)


def _describe_requirements(view: Mapping[str, Any]) -> str:
    required = [str(v) for v in view.get("required_scope", ()) or ()]
    required_any = [str(v) for v in view.get("required_any_scope", ()) or ()]
    parts: list[str] = []
    if required:
        parts.append("all of " + ", ".join(required))
    if required_any:
        parts.append("one of " + ", ".join(required_any))
    return "; ".join(parts) or "nothing (pot-wide)"


def _describe_example_lines(examples: Any) -> list[str]:
    """Text rendering of contract examples, so ``--examples`` changes the
    human output as well as the JSON body."""
    if not isinstance(examples, list) or not examples:
        return []
    lines = ["examples (templates: substitute your own scope/query values):"]
    for example in examples:
        if not isinstance(example, Mapping) or not example.get("command"):
            continue
        description = str(example.get("description") or "").strip()
        suffix = f"  # {description}" if description else ""
        lines.append(f"  - {example['command']}{suffix}")
    return lines


def _plain_document(value: Any) -> Any:
    """A JSON-shaped, mutable copy of a contract document."""
    if isinstance(value, Mapping):
        return {str(key): _plain_document(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_document(item) for item in value]
    return value


def _scoped_describe_payload(
    payload: Mapping[str, Any], *, pot_id: str | None
) -> dict[str, Any]:
    """The contract with the selected pot attached to its example commands.

    The examples are authored inside the ontology, so they cannot know the
    caller's pot; a copied example that omits it runs against whatever pot is
    active later. Every example is a template (its scope values are
    illustrative) and says so.
    """
    document = _plain_document(payload)

    def _rewrite(examples: Any) -> None:
        if not isinstance(examples, list):
            return
        for example in examples:
            if not isinstance(example, dict) or not example.get("command"):
                continue
            example["command"] = append_pot(str(example["command"]), pot_id)
            example["template"] = True

    view = document.get("view")
    if isinstance(view, dict):
        _rewrite(view.get("examples"))
    subgraph = document.get("subgraph")
    if isinstance(subgraph, dict):
        _rewrite(subgraph.get("examples"))
        for entry in subgraph.get("views", ()) or ():
            if isinstance(entry, dict):
                _rewrite(entry.get("examples"))
    return document


def _safe(fn, default):
    try:
        return fn()
    except Exception:  # noqa: BLE001
        return default


def _parse_scope(scope: str | None) -> dict[str, str]:
    """The shared strict parser; see ``_common.parse_scope_pairs``."""
    return parse_scope_pairs(scope)


def _parse_created_by(value: str | None) -> dict[str, Any]:
    clean = value.strip() if isinstance(value, str) else ""
    if not clean:
        return {"surface": "cli"}
    if clean.startswith("{"):
        try:
            parsed = json.loads(clean)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid --created-by JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("--created-by JSON must be an object")
        parsed.setdefault("surface", "cli")
        return parsed
    return {"surface": "cli", "actor": clean}


def _parse_predicates(predicate: str | None) -> tuple[str, ...]:
    if not predicate:
        return ()
    out: list[str] = []
    for raw in predicate.split(","):
        value = raw.strip().upper()
        if value:
            out.append(value)
    return tuple(dict.fromkeys(out))


def _load_json(file: str | None) -> dict:
    """Load a mutation payload from a file or stdin."""
    raw = _read_payload_text(file)
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in mutation payload: {exc}") from exc


def _read_payload_text(file: str | None) -> str:
    if file:
        try:
            with open(file, encoding="utf-8") as fh:
                raw = fh.read()
        except OSError as exc:
            raise ValueError(f"cannot read mutation file {file!r}: {exc}") from exc
    else:
        raw = sys.stdin.read()
    if not raw.strip():
        raise ValueError(
            "empty mutation payload (provide --file or pipe JSON on stdin)"
        )
    return raw


def _load_bulk_mutation_payloads(file: str | None) -> list[dict[str, Any]]:
    raw = _read_payload_text(file)
    stripped = raw.strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return _load_bulk_ndjson(stripped)
    return [_normalize_bulk_payload(parsed, context="mutation payload")]


def _load_bulk_ndjson(raw: str) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    pending_ops: list[Mapping[str, Any]] = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        clean = line.strip()
        if not clean or clean.startswith("#"):
            continue
        try:
            parsed = json.loads(clean)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on NDJSON line {line_no}: {exc}") from exc
        if _is_batch_payload(parsed):
            if pending_ops:
                payloads.append({"operations": list(pending_ops)})
                pending_ops = []
            payloads.append(
                _normalize_bulk_payload(parsed, context=f"NDJSON line {line_no}")
            )
            continue
        if not isinstance(parsed, Mapping):
            raise ValueError(f"NDJSON line {line_no} must be a JSON object")
        pending_ops.append(dict(parsed))
    if pending_ops:
        payloads.append({"operations": list(pending_ops)})
    if not payloads:
        raise ValueError("bulk mutation input did not contain any operations")
    return payloads


def _normalize_bulk_payload(value: Any, *, context: str) -> dict[str, Any]:
    if isinstance(value, list):
        operations = value
        metadata: dict[str, Any] = {}
    elif isinstance(value, Mapping):
        if "operations" not in value:
            operations = [dict(value)]
            metadata = {}
        else:
            raw_ops = value.get("operations")
            if not isinstance(raw_ops, list):
                raise ValueError(f"{context} field 'operations' must be a list")
            operations = raw_ops
            metadata = {str(k): v for k, v in value.items() if k != "operations"}
    else:
        raise ValueError(f"{context} must be a JSON object or array")

    if not operations:
        raise ValueError(f"{context} contains no operations")
    clean_ops: list[dict[str, Any]] = []
    for index, op in enumerate(operations, start=1):
        if not isinstance(op, Mapping):
            raise ValueError(f"{context} operation {index} must be a JSON object")
        clean_ops.append(dict(op))
    metadata["operations"] = clean_ops
    return metadata


def _is_batch_payload(value: Any) -> bool:
    return isinstance(value, Mapping) and isinstance(value.get("operations"), list)


def _build_bulk_chunks(
    payloads: list[dict[str, Any]],
    *,
    chunk_size: int,
    idempotency_key: str | None,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    chunk_index = 1
    for payload_index, payload in enumerate(payloads, start=1):
        metadata = {k: v for k, v in payload.items() if k != "operations"}
        operations = list(payload["operations"])
        chunk_count = (len(operations) + chunk_size - 1) // chunk_size
        base_idempotency = (
            idempotency_key
            or str(metadata.get("idempotency_key") or "").strip()
            or None
        )
        for offset in range(0, len(operations), chunk_size):
            ops = operations[offset : offset + chunk_size]
            chunk_payload = dict(metadata)
            if base_idempotency:
                if chunk_count > 1 or len(payloads) > 1:
                    chunk_payload["idempotency_key"] = (
                        f"{base_idempotency}:chunk-{chunk_index:04d}"
                    )
                else:
                    chunk_payload["idempotency_key"] = base_idempotency
            chunk_payload["operations"] = ops
            chunks.append(
                {
                    "index": chunk_index,
                    "source_payload_index": payload_index,
                    "operation_count": len(ops),
                    "operations": ops,
                    "idempotency_key": chunk_payload.get("idempotency_key"),
                    "payload": chunk_payload,
                }
            )
            chunk_index += 1
    if not chunks:
        raise ValueError("bulk mutation input did not contain any operations")
    return chunks


def _new_bulk_run_payload(
    *,
    pot_id: str,
    chunks_total: int,
    operations_total: int,
    chunk_size: int,
    dry_run: bool,
    start_chunk: int,
    manifest: str | None,
) -> dict[str, Any]:
    return {
        "ok": True,
        "status": "running",
        "pot_id": pot_id,
        "chunks_total": chunks_total,
        "chunks_attempted": 0,
        "chunks_validated": 0,
        "chunks_committed": 0,
        "operations_total": operations_total,
        "operations_attempted": 0,
        "operations_validated": 0,
        "operations_committed": 0,
        "chunk_size": chunk_size,
        "dry_run": dry_run,
        "start_chunk": start_chunk,
        "manifest": manifest,
        "chunks": [],
        "issues": [],
    }


def _bulk_skipped_chunk(chunk: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "index": chunk["index"],
        "source_payload_index": chunk["source_payload_index"],
        "operation_count": chunk["operation_count"],
        "idempotency_key": chunk.get("idempotency_key"),
        "ok": True,
        "status": "skipped",
    }


def _bulk_chunk_entry(chunk: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "index": chunk["index"],
        "source_payload_index": chunk["source_payload_index"],
        "operation_count": chunk["operation_count"],
        "idempotency_key": chunk.get("idempotency_key"),
        "ok": False,
        "status": "pending",
    }


def _bulk_proposal_summary(result) -> dict[str, Any]:
    out = {
        "ok": result.ok,
        "plan_id": result.plan_id,
        "status": result.status,
        "risk": result.risk,
        "auto_applicable": result.auto_applicable,
        "issues": list(result.issues),
        "rejected_operations": list(result.rejected_operations),
        "review_required_operations": list(result.review_required_operations),
        "claim_keys": list(result.claim_keys),
    }
    if result.diff:
        out["diff"] = result.diff.to_dict()
    return out


def _bulk_commit_summary(result) -> dict[str, Any]:
    out = {
        "ok": result.ok,
        "plan_id": result.plan_id,
        "status": result.status,
        "risk": result.risk,
        "mutation_id": result.mutation_id,
        "detail": result.detail,
        "claim_keys": list(result.claim_keys),
    }
    if result.diff:
        out["diff"] = result.diff.to_dict()
    verification = getattr(result, "verification", None)
    if verification is not None:
        out["verification"] = verification.to_dict()
    return out


def _bulk_issues_from_proposal(result, chunk_index: int) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for issue in result.issues or ():
        if isinstance(issue, Mapping):
            item = dict(issue)
        else:
            item = {"code": "proposal_issue", "message": str(issue)}
        item.setdefault("severity", "error")
        item["chunk"] = chunk_index
        issues.append(item)
    if not issues:
        issues.append(
            {
                "code": str(result.status or "proposal_failed"),
                "message": "chunk proposal failed",
                "severity": "error",
                "chunk": chunk_index,
            }
        )
    return issues


def _bulk_record_engine_error(
    run: dict[str, Any],
    entry: dict[str, Any],
    exc: EngineClientError,
    *,
    status: str,
) -> None:
    """Record a daemon failure against its chunk instead of aborting the run."""
    error = exc.error
    entry["ok"] = False
    entry["status"] = status
    entry["error"] = {
        "code": str(getattr(error, "code", "context_operation_failed")),
        "message": str(exc),
        "recommended_next_action": getattr(error, "recommended_next_action", None),
    }
    run["issues"].append(
        {
            "code": entry["error"]["code"],
            "message": str(exc),
            "severity": "error",
            "chunk": entry["index"],
        }
    )
    run["chunks"].append(entry)


def _bulk_run_status(
    run: Mapping[str, Any],
    *,
    dry_run: bool,
    ok: bool,
) -> str:
    if not ok:
        if run.get("chunks_committed") or run.get("chunks_validated"):
            return "partial"
        return "failed"
    return "validated" if dry_run else "committed"


def _bulk_next_action(run: Mapping[str, Any], *, pot_ref: str) -> str | None:
    if run.get("ok"):
        if run.get("dry_run"):
            return "Rerun without --dry-run to commit the proposed chunks."
        return None
    issues = [i for i in run.get("issues") or () if isinstance(i, Mapping)]
    if issues and all(i.get("code") == "verification_unavailable" for i in issues):
        # Every chunk succeeded; only the read-only status check failed.
        pot = shlex.quote(pot_ref)
        if run.get("dry_run"):
            return (
                "All chunks validated and nothing was committed. Once the daemon "
                f"is ready, check it with 'potpie --json graph status --pot {pot}', "
                "then rerun without --dry-run to commit."
            )
        return (
            "All chunks committed; do not rerun them. Once the daemon is ready, "
            f"check the graph with 'potpie --json graph status --pot {pot}'."
        )
    return _bulk_recovery_advice(run, pot_ref=pot_ref)


def _bulk_recovery_advice(run: Mapping[str, Any], *, pot_ref: str) -> str:
    """Advice built from every chunk's outcome, so nothing applied is rerun.

    With --continue-on-error, chunks after a failure can still commit, so the
    first failure alone does not say where a resume is safe.
    """
    chunks = [
        chunk
        for chunk in run.get("chunks") or ()
        if isinstance(chunk, Mapping) and chunk.get("status") != "skipped"
    ]
    pot = shlex.quote(pot_ref)
    parts: list[str] = []
    committed: list[int] = []
    not_applied: list[int] = []
    keyed = {
        int(chunk.get("index") or 0): bool(chunk.get("idempotency_key"))
        for chunk in chunks
    }
    for chunk in chunks:
        index = int(chunk.get("index") or 0)
        commit = chunk.get("commit")
        if chunk.get("outcome_unknown"):
            # It may have landed, so a resume from before it is not safe.
            committed.append(index)
            parts.append(
                f"Chunk {index} may already be applied: check with "
                f"'{chunk.get('history_command')}' before retrying it."
            )
        elif isinstance(commit, Mapping) and commit.get("ok"):
            committed.append(index)
            verification = commit.get("verification")
            if isinstance(verification, Mapping) and not verification.get("ok"):
                # Applied already; only its check can be repeated, through
                # the saved plan.
                plan = shlex.quote(str(chunk.get("plan_id") or ""))
                advice = verification.get("recommended_next_action")
                parts.append(
                    f"Chunk {index} committed but did not verify; do not rerun it."
                    + (f" {advice}" if advice and " --verify" not in advice else "")
                    + f" Recheck it with 'potpie --json graph commit {plan} "
                    f"--verify --pot {pot}'."
                )
        elif chunk.get("status") == "review_required":
            not_applied.append(index)
            parts.append(
                f"Chunk {index} needs approval: review its plan, then rerun it "
                "with --approved-by when policy allows."
            )
        else:
            not_applied.append(index)
    if not_applied:
        first = min(not_applied)
        listed = ", ".join(str(i) for i in not_applied)
        later = [i for i in committed if i > first]
        unkeyed = [i for i in later if not keyed.get(i)]
        if unkeyed:
            # Without its original key, a resumed chunk gets a new plan and
            # its operations are written a second time.
            parts.append(
                f"Do not rerun with --start-chunk {first}: chunks "
                f"{', '.join(str(i) for i in unkeyed)} committed or may have and "
                f"have no idempotency key, so they would be written again. Retry "
                f"chunks {listed} on their own instead."
            )
        elif later:
            parts.append(
                f"Chunks {listed} did not apply. Rerun with --start-chunk {first} "
                "only with the original input and flags unchanged, including "
                "--idempotency-key exactly as the first run passed or omitted it, "
                "so every chunk keeps its key and reuses its plan."
            )
        else:
            parts.append(
                f"Chunks {listed} did not apply: fix their input and rerun with "
                f"--start-chunk {first}."
            )
    else:
        last = max((int(chunk.get("index") or 0) for chunk in chunks), default=0)
        if last and last < int(run.get("chunks_total") or 0):
            parts.append(f"Resume the rest with --start-chunk {last + 1}.")
    return " ".join(parts) or (
        "Inspect the failed chunk, fix the mutation input, and rerun with "
        "--start-chunk if earlier chunks succeeded."
    )


def _bulk_human(run: Mapping[str, Any]) -> str:
    status = run.get("status")
    attempted = run.get("chunks_attempted", 0)
    total = run.get("chunks_total", 0)
    committed = run.get("chunks_committed", 0)
    validated = run.get("chunks_validated", 0)
    ops_committed = run.get("operations_committed", 0)
    ops_validated = run.get("operations_validated", 0)
    lines = [
        (
            f"{status}: chunks={attempted}/{total} committed={committed} "
            f"validated={validated} ops_committed={ops_committed} "
            f"ops_validated={ops_validated}"
        )
    ]
    for issue in list(run.get("issues") or ())[:5]:
        if isinstance(issue, Mapping):
            lines.append(
                f"  [issue chunk={issue.get('chunk')}] "
                f"{issue.get('code')}: {issue.get('message')}"
            )
    return "\n".join(lines)


def _write_bulk_manifest(path: str | None, payload: Mapping[str, Any]) -> None:
    if not path:
        return
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
    except OSError as exc:
        raise ValueError(f"cannot write bulk manifest {path!r}: {exc}") from exc


def _data_plane_status_payload(status) -> dict[str, Any]:
    return {
        "pot_id": status.pot_id,
        "backend_profile": status.backend_profile,
        "backend_ready": status.backend_ready,
        "reader_backed_includes": list(status.reader_backed_includes),
        "counts": dict(status.counts),
        "freshness": dict(status.freshness),
        "quality": dict(status.quality),
        "match_mode": status.match_mode,
        "detail": status.detail,
    }


def _neighborhood_relation(edge) -> dict[str, Any]:
    props = dict(edge.properties or {})
    source_refs = _string_list(props.get("source_refs"))
    if not source_refs and props.get("source_ref"):
        source_refs = [_str(props.get("source_ref"))]
    score = props.get("semantic_similarity")
    if score is None:
        score = props.get("score")
    return {
        "predicate": edge.predicate,
        "from": edge.from_key,
        "to": edge.to_key,
        "from_key": edge.from_key,
        "to_key": edge.to_key,
        "fact": _str(
            props.get("fact") or props.get("description") or props.get("summary")
        ),
        "source_refs": source_refs,
        "truth": _str(props.get("truth")),
        "environment": _str(props.get("environment")),
        "score": float(score) if isinstance(score, (int, float)) else None,
        "claim_key": _str(props.get("claim_key")),
        "source_system": _str(props.get("source_system")),
    }


#: Answer-bearing fields on a fix-like anchor; rendered whole (bounded) rather
#: than folded into the one-line property dump.
_NEIGHBORHOOD_ANSWER_FIELDS = (
    "root_cause",
    "fix_steps",
    "verification_status",
    "resolution_status",
    "source_status",
)


def _neighborhood_human(payload: Mapping[str, Any]) -> str:
    relations = payload.get("relations") or ()
    lines = [
        (
            f"entity={payload.get('entity_key')} "
            f"identity={payload.get('identity_status', 'unknown')} "
            f"relations={len(relations)} "
            f"nodes={payload.get('node_count')} detail={payload.get('detail')}"
        )
    ]
    if payload.get("recommended_next_action"):
        lines.append(f"Next: {payload['recommended_next_action']}")
    for rel in list(relations)[:20]:
        if not isinstance(rel, Mapping):
            continue
        refs = ", ".join(_string_list(rel.get("source_refs"))) or "no-source-ref"
        fact = rel.get("fact") or f"{rel.get('from')} -> {rel.get('to')}"
        lines.append(f"  • {rel.get('predicate')} [{refs}] {fact}")
    if len(relations) > 20:
        lines.append(
            f"  … {len(relations) - 20} relations hidden; use --json for the "
            "returned slice."
        )
    if payload.get("omitted_relation_count"):
        lines.append(
            f"  … {payload['omitted_relation_count']} relations omitted by output "
            "budget."
        )
    if payload.get("detail") == "full":
        lines.extend(_neighborhood_full_lines(payload))
    if payload.get("truncated"):
        lines.append("Bounded neighborhood; completeness is unknown beyond this slice.")
    return "\n".join(lines)


def _neighborhood_full_lines(payload: Mapping[str, Any]) -> list[str]:
    """Node and edge detail for ``--detail full``: the anchor first, with its
    root cause, fix steps, verification and source status spelled out."""
    lines: list[str] = []
    nodes = list(payload.get("nodes") or ())
    edges = list(payload.get("edges") or ())
    anchor = next(
        (node for node in nodes if node.get("key") == payload.get("entity_key")),
        None,
    )
    displayed_nodes = ([anchor] if anchor else []) + [
        node for node in nodes if node is not anchor
    ][: 4 if anchor else 5]
    for node in displayed_nodes:
        properties = dict(node["properties"])
        others = {
            key: value
            for key, value in properties.items()
            if key not in _NEIGHBORHOOD_ANSWER_FIELDS
        }
        lines.append(
            f"  node {node['key']} [{', '.join(node['labels'])}] "
            f"properties={_bounded_neighborhood_properties(others)}"
        )
        if node is anchor:
            for field in _NEIGHBORHOOD_ANSWER_FIELDS:
                if field in properties:
                    rendered, omitted = _bounded_neighborhood_answer(properties[field])
                    lines.append(f"    {field}: {rendered}")
                    if omitted:
                        lines.append(f"    {field} omitted: {omitted}")
    if len(nodes) > len(displayed_nodes):
        lines.append(
            f"  … {len(nodes) - len(displayed_nodes)} node details hidden; use "
            "--json for the returned slice."
        )
    for edge in edges[:5]:
        lines.append(
            f"  edge {edge['from']} {edge['predicate']} {edge['to']} "
            f"properties={_bounded_neighborhood_properties(edge['properties'])}"
        )
    if len(edges) > 5:
        lines.append(
            f"  … {len(edges) - 5} edge details hidden; use --json for the "
            "returned slice."
        )
    return lines


def _bounded_neighborhood_properties(properties: Mapping[str, Any]) -> str:
    rendered = json.dumps(
        dict(properties), ensure_ascii=False, default=str, separators=(",", ":")
    )
    return rendered if len(rendered) <= 320 else rendered[:317] + "…"


def _bounded_neighborhood_answer(value: Any) -> tuple[str, str | None]:
    if isinstance(value, (list, tuple)):
        selected = [str(item)[:500] for item in value[:12]]
        omitted = len(value) - len(selected)
        clipped = sum(max(0, len(str(item)) - 500) for item in value[:12])
        note = ", ".join(
            part
            for part in (
                f"{omitted} items" if omitted else "",
                f"{clipped} characters" if clipped else "",
            )
            if part
        )
        return json.dumps(selected, ensure_ascii=False), note or None
    rendered = str(value)
    if len(rendered) > 2_000:
        return rendered[:2_000], f"{len(rendered) - 2_000} characters"
    return rendered, None


def _neighborhood_batch_human(payload: Mapping[str, Any]) -> str:
    lines = [
        (
            f"hits={payload.get('hit_count')} "
            f"relations={payload.get('relation_count')} "
            f"limit={payload.get('limit')} total_limit={payload.get('total_limit')} "
            f"detail={payload.get('detail')}"
        )
    ]
    if payload.get("duplicate_entity_count"):
        lines.append(
            f"{payload['duplicate_entity_count']} repeated --entity values were "
            "answered once, at their first position."
        )
    for hit in payload.get("hits") or ():
        cut = hit.get("truncated_by")
        lines.append("")
        lines.append(
            _neighborhood_human(hit)
            + (f"\n  cut by {cut} at {hit.get('granted')} edges" if cut else "")
        )
    if payload.get("recommended_next_action"):
        lines.append("")
        lines.append(f"Next: {payload['recommended_next_action']}")
    return "\n".join(lines)


def _bound_neighborhood_batch(
    payload: dict[str, Any], *, pot_id: str
) -> dict[str, Any]:
    """Bound a batched neighborhood body to the graph output budget.

    Each hit gets an equal share of the bytes, and hits under their share keep
    everything, so the largest hits lose relations first and a hub's text
    cannot push out later hits.
    """

    def size(value: Any) -> int:
        return _emitted_size(value)

    if size(payload) <= _GRAPH_BODY_BUDGET_BYTES:
        return payload
    hits = payload["hits"]
    frame = size({**payload, "hits": []}) + len(hits)
    sizes = [size(hit) for hit in hits]
    shares = _equal_shares(sizes, max(0, _GRAPH_BODY_BUDGET_BYTES - frame))
    bounded_hits = [
        _bound_neighborhood_payload(hit, pot_id=pot_id, budget_bytes=share)
        if share < hit_size
        else hit
        for hit, hit_size, share in zip(hits, sizes, shares)
    ]
    bounded = dict(payload)
    bounded["hits"] = bounded_hits
    bounded["relation_count"] = sum(hit["relation_count"] for hit in bounded_hits)
    bounded["omitted_relation_count"] = sum(
        hit.get("omitted_relation_count", 0) for hit in bounded_hits
    )
    bounded["output_budget_bytes"] = DEFAULT_OUTPUT_BUDGET_BYTES
    bounded["truncated"] = True
    tokens = ["potpie", "graph", "neighborhood"]
    for key in payload["entities"]:
        tokens.extend(("--entity", key))
    tokens.extend(
        (
            "--depth",
            str(payload["depth"]),
            "--direction",
            payload["direction"],
            "--limit",
            str(payload["limit"]),
            "--total-limit",
            str(payload["total_limit"]),
            "--detail",
            payload["detail"],
        )
    )
    if payload.get("predicates"):
        tokens.extend(("--predicate", ",".join(payload["predicates"])))
    tokens.extend(("--unbounded", "--pot", _rerun_pot(pot_id)))
    bounded["recommended_next_action"] = join_command(tokens)
    _shrink_neighborhood_batch(bounded, size=size)
    return bounded


def _shrink_neighborhood_batch(bounded: dict[str, Any], *, size) -> None:
    """Fit the assembled batch, whose shares cannot see the batch's own fields.

    Every hit stays. Node and edge properties shrink to the name first, then
    the largest hit loses relations, one at a time.
    """
    if size(bounded) <= _GRAPH_BODY_BUDGET_BYTES:
        return
    hits = bounded["hits"] = [dict(hit) for hit in bounded["hits"]]
    for hit in hits:
        omitted = 0
        for key in ("nodes", "edges"):
            if key not in hit:
                continue
            rows = []
            for row in hit[key]:
                properties = row.get("properties") or {}
                kept = {
                    name: (value[:200] if isinstance(value, str) else value)
                    for name, value in properties.items()
                    if name == "name"
                }
                omitted += len(properties) - len(kept)
                rows.append({**row, "properties": kept})
            hit[key] = rows
        hit["omitted_field_count"] = hit.get("omitted_field_count", 0) + omitted
    shrunk: list[dict[str, Any]] = []
    while size(bounded) > _GRAPH_BODY_BUDGET_BYTES:
        candidates = [hit for hit in hits if hit["relations"]]
        if not candidates:
            break
        hit = max(candidates, key=size)
        if not any(hit is seen for seen in shrunk):
            # Totals describe the hit before any trimming, so keep the ones
            # the per-hit bounder set and record them for hits it skipped.
            shrunk.append(hit)
            hit.setdefault("total_relation_count", len(hit["relations"]))
            if "nodes" in hit:
                hit.setdefault("total_node_count", len(hit["nodes"]))
        hit["relations"] = hit["relations"][:-1]
        if hit.get("edges"):
            hit["edges"] = hit["edges"][:-1]
        if "nodes" in hit:
            needed = {hit["entity_key"]}
            for row in hit["relations"]:
                needed.update((row.get("from_key"), row.get("to_key")))
            hit["nodes"] = [n for n in hit["nodes"] if n.get("key") in needed]
        hit["omitted_relation_count"] = hit.get("omitted_relation_count", 0) + 1
        hit["relation_count"] = len(hit["relations"])
        hit["truncated"] = True
    for hit in shrunk:
        if "nodes" in hit:
            hit["node_count"] = len(hit["nodes"])
            hit["omitted_node_count"] = hit["total_node_count"] - len(hit["nodes"])
    bounded["relation_count"] = sum(hit["relation_count"] for hit in hits)
    bounded["omitted_relation_count"] = sum(
        hit.get("omitted_relation_count", 0) for hit in hits
    )


def _bound_neighborhood_payload(
    payload: dict[str, Any],
    *,
    pot_id: str,
    budget_bytes: int = _GRAPH_BODY_BUDGET_BYTES,
) -> dict[str, Any]:
    """Bound a neighborhood body to the graph output budget.

    Long facts and property values are clipped first, then trailing relations
    are dropped, then non-essential node properties. The anchor's answer
    fields survive, and the reply names the exact ``--unbounded`` rerun.
    """

    def size(value: dict[str, Any]) -> int:
        return _emitted_size(value)

    if size(payload) <= budget_bytes:
        return payload
    bounded = dict(payload)
    relations = [dict(row) for row in payload["relations"]]
    edges = [dict(row) for row in payload.get("edges", ())]
    nodes = [dict(row) for row in payload.get("nodes", ())]
    bounded["relations"] = relations
    if "edges" in payload:
        bounded["edges"] = edges
    if "nodes" in payload:
        bounded["nodes"] = nodes
    omitted_fields = 0
    for row in relations:
        if len(str(row.get("fact") or "")) > 2_000:
            omitted_fields += 1
            row["fact"] = str(row["fact"])[:2_000]
        if len(row.get("source_refs") or ()) > 12:
            omitted_fields += 1
        row["source_refs"] = list(row.get("source_refs") or ())[:12]

    def bound_value(value: Any) -> Any:
        nonlocal omitted_fields
        if isinstance(value, str):
            if len(value) > 2_000:
                omitted_fields += 1
            return value[:2_000]
        if isinstance(value, (list, tuple)):
            if len(value) > 12:
                omitted_fields += 1
            return [bound_value(item) for item in value[:12]]
        if isinstance(value, Mapping):
            return {key: bound_value(item) for key, item in value.items()}
        return value

    for row in [*nodes, *edges]:
        properties = row.get("properties")
        if isinstance(properties, Mapping):
            row["properties"] = {
                key: bound_value(value) for key, value in properties.items()
            }
    total_relations = len(relations)
    all_nodes = list(nodes)
    total_nodes = len(all_nodes)

    def keep_needed_nodes() -> None:
        # Measure each relation prefix with only the nodes it names, so
        # unrelated nodes never cost a relation.
        if all_nodes:
            needed = {payload["entity_key"]}
            for row in relations:
                needed.update((row.get("from_key"), row.get("to_key")))
            nodes[:] = [node for node in all_nodes if node.get("key") in needed]

    keep_needed_nodes()
    while size(bounded) > budget_bytes and relations:
        relations.pop()
        if edges:
            edges.pop()
        keep_needed_nodes()
    if size(bounded) > budget_bytes:
        essential = {"name", "summary", "description", *_NEIGHBORHOOD_ANSWER_FIELDS}
        for node in nodes:
            properties = node.get("properties")
            if isinstance(properties, Mapping):
                node["properties"] = {
                    key: value for key, value in properties.items() if key in essential
                }
                omitted_fields += len(properties) - len(node["properties"])
        for edge in edges:
            omitted_fields += len(edge.get("properties") or ())
            edge["properties"] = {}
    bounded["relation_count"] = len(relations)
    bounded["node_count"] = len(nodes) if "nodes" in payload else payload["node_count"]
    bounded["total_relation_count"] = total_relations
    bounded["total_node_count"] = total_nodes
    bounded["omitted_relation_count"] = total_relations - len(relations)
    bounded["omitted_node_count"] = total_nodes - len(nodes)
    bounded["omitted_field_count"] = omitted_fields
    bounded["output_budget_bytes"] = DEFAULT_OUTPUT_BUDGET_BYTES
    bounded["truncated"] = True
    tokens = [
        "potpie",
        "graph",
        "neighborhood",
        "--entity",
        payload["entity_key"],
        "--depth",
        str(payload["depth"]),
        "--direction",
        payload["direction"],
        "--limit",
        str(payload["limit"]),
        "--detail",
        payload["detail"],
    ]
    if payload.get("predicates"):
        tokens.extend(("--predicate", ",".join(payload["predicates"])))
    tokens.extend(("--unbounded", "--pot", _rerun_pot(pot_id)))
    bounded["recommended_next_action"] = join_command(tokens)
    return bounded


def _preflight_catalog_profile(profile: str) -> str:
    mode = (profile or "full").strip().lower()
    if mode not in {"full", "read"}:
        raise ValueError("--profile must be one of: full, read")
    return mode


def _preflight_catalog_format(format_: str) -> str:
    mode = (format_ or "auto").strip().lower()
    if mode not in {"auto", "table"}:
        raise ValueError("--format must be one of: auto, table, json")
    return mode


def _catalog_payload_for_profile(
    payload: Mapping[str, Any], *, profile: str, pot_id: str | None = None
) -> dict[str, Any]:
    mode = _preflight_catalog_profile(profile)
    result = dict(payload)
    result["profile"] = mode
    if mode == "full":
        return result

    read_commands = [
        command
        for command in result.get("commands", ())
        if command
        in {
            "status",
            "catalog",
            "describe",
            "search-entities",
            "read",
            "neighborhood",
            "path",
        }
    ]
    result["commands"] = read_commands
    result["views"] = [
        _compact_catalog_view(view, pot_id=pot_id) for view in result.get("views", ())
    ]
    if "task_ranking" in result:
        result["task_ranking"] = [
            _compact_catalog_ranking(entry, rank=index + 1)
            for index, entry in enumerate(result.get("task_ranking", ()))
        ]
    for key in (
        "admin_commands",
        "mutation_operations",
        "review_required_operations",
        "deferred_operations",
        "entity_types",
        "predicates",
        "transition",
    ):
        result.pop(key, None)
    return result


def _compact_catalog_view(
    view: Mapping[str, Any], *, pot_id: str | None = None
) -> dict[str, Any]:
    """The read-profile projection of one catalog view.

    The data-plane catalog entry carries ``inputs`` but not the selector rules,
    so the requirements come from the ontology contract (or the entry's own
    ``extra`` for an extension view), and the next read is templated over them
    and pinned to the selected pot.
    """
    out = {
        key: view[key]
        for key in (
            "name",
            "subgraph",
            "view",
            "backed",
            "description",
            "result_shape",
            "required_scope",
            "required_any_scope",
            "supported_filters",
        )
        if key in view
    }
    contract = ontology_contract().view(str(view.get("name") or ""))
    extra = view.get("extra") if isinstance(view.get("extra"), Mapping) else {}
    if contract is not None:
        out.setdefault("required_scope", list(contract.required_scope))
        out.setdefault("required_any_scope", list(contract.required_any_scope))
        out.setdefault("supported_filters", list(contract.supported_filters))
        if "result_shape" not in out:
            out["result_shape"] = contract.result_shape
    else:
        out.setdefault(
            "required_scope", [str(v) for v in extra.get("required_scope", ())]
        )
        out.setdefault(
            "required_any_scope",
            [str(v) for v in extra.get("required_any_scope", ())],
        )
        out.setdefault(
            "supported_filters",
            [str(v) for v in extra.get("supported_filters", view.get("inputs", ()))],
        )
    if "subgraph" in out and "view" in out:
        command = graph_read_command(
            str(out["subgraph"]),
            str(out["view"]),
            pot_id=pot_id,
            required_scope=out.get("required_scope") or (),
            required_any_scope=out.get("required_any_scope") or (),
        )
        out["next_read"] = command
        out["next_read_is_template"] = is_template(command)
    return out


def _compact_catalog_ranking(entry: Mapping[str, Any], *, rank: int) -> dict[str, Any]:
    out: dict[str, Any] = {"rank": rank}
    for key in ("view", "subgraph", "score", "matched_terms"):
        if key in entry:
            out[key] = entry[key]
    reason = entry.get("reason") or entry.get("why")
    if reason:
        out["reason"] = reason
    return out


def _emit_graph_read(
    ctx: _GraphCliCommandContext,
    result,
    *,
    format_: str,
    sort: str,
    dedupe: str,
    event_limit: int | None = None,
    human_prefix: str | None = None,
    warnings: tuple[str, ...] = (),
    adjustments: tuple[Adjustment, ...] = (),
) -> None:
    normalized_format = _effective_read_format(result, format_)
    payload = _read_payload(
        result,
        format_="raw" if normalized_format == "jsonl" else normalized_format,
        sort=sort,
        dedupe=dedupe,
        event_limit=event_limit,
    )
    if payload.get("ok", True) is False:
        if normalized_format == "jsonl" and not is_json():
            # A refused or partial stream has one structured receipt, never
            # prose or supplemental rows that could be mistaken for the answer.
            typer.echo(json.dumps(with_adjustments(payload, adjustments), default=str))
            raise typer.Exit(code=EXIT_VALIDATION)
        human = _error_message_from_result(payload)
        fallback = payload.get("fallback_context")
        if fallback:
            human += (
                "\n\n"
                + fallback["label"]
                + "\n"
                + _read_human(
                    replace(
                        result,
                        items=tuple(fallback.get("items", ())),
                        coverage=tuple(fallback.get("coverage", ())),
                        quality=fallback.get("quality", {}),
                        ok=True,
                        effective_request=fallback.get("effective_request", {}),
                        fallback_context={},
                    ),
                    format_=normalized_format,
                    sort=sort,
                    dedupe=dedupe,
                    event_limit=event_limit,
                )
            )
        if human_prefix:
            human = "\n".join((human_prefix, human))
        _emit_graph_result(
            ctx, payload, human=human, warnings=warnings, adjustments=adjustments
        )
        raise typer.Exit(code=EXIT_VALIDATION)

    if not is_json():
        _emit_read(
            result,
            format_=format_,
            sort=sort,
            dedupe=dedupe,
            event_limit=event_limit,
            human_prefix=human_prefix,
            warnings=warnings,
            adjustments=adjustments,
        )
        return

    if normalized_format == "jsonl":
        rows, omitted = _limit_events(
            _timeline_events(result, sort=sort, dedupe=dedupe), event_limit
        )
        if not rows:
            rows = _raw_item_rows(result)
        payload = _read_payload(
            result,
            format_="raw",
            sort=sort,
            dedupe=dedupe,
            event_limit=event_limit,
        )
        if payload.get("detail") != "full":
            payload.pop("items", None)
        payload["read_shape"] = "jsonl"
        payload["rows"] = rows
        payload["row_count"] = len(rows)
        payload["omitted_event_count"] = omitted
        payload["more_events_may_exist"] = engine_fetch_was_full(result)
    else:
        payload = _read_payload(
            result,
            format_=normalized_format,
            sort=sort,
            dedupe=dedupe,
            event_limit=event_limit,
        )
    _emit_graph_result(
        ctx,
        payload,
        human=_with_read_context(
            _read_human(
                result,
                format_=normalized_format,
                sort=sort,
                dedupe=dedupe,
                event_limit=event_limit,
            ),
            human_prefix=human_prefix,
            warnings=warnings,
        ),
        warnings=warnings,
        adjustments=adjustments,
    )


def _emit_read(
    result,
    *,
    format_: str,
    sort: str,
    dedupe: str,
    event_limit: int | None = None,
    human_prefix: str | None = None,
    warnings: tuple[str, ...] = (),
    adjustments: tuple[Adjustment, ...] = (),
) -> None:
    warnings = warnings + tuple(getattr(result, "warnings", ()))
    normalized_format = _effective_read_format(result, format_)
    if normalized_format == "jsonl":
        # The row stream on stdout stays rows only; notices ride stderr.
        for line in adjustment_lines(adjustments):
            typer.echo(line, err=True)
        for warning in warnings:
            typer.echo(f"! {warning}", err=True)
        rows, omitted = _limit_events(
            _timeline_events(result, sort=sort, dedupe=dedupe), event_limit
        )
        if omitted:
            typer.echo(
                f"! omitted_events={omitted}: rerun with a larger --limit for more",
                err=True,
            )
        if engine_fetch_was_full(result):
            typer.echo(
                "! more_events_may_exist: the read returned as many items as it "
                "fetched",
                err=True,
            )
        if not rows:
            rows = _raw_item_rows(result)
        for row in rows:
            typer.echo(json.dumps(row, default=str))
        return
    payload = _read_payload(
        result,
        format_=normalized_format,
        sort=sort,
        dedupe=dedupe,
        event_limit=event_limit,
    )
    emit(
        with_adjustments(payload, adjustments),
        human=_with_read_context(
            _read_human(
                result,
                format_=normalized_format,
                sort=sort,
                dedupe=dedupe,
                event_limit=event_limit,
            ),
            human_prefix=human_prefix,
            warnings=warnings,
            adjustments=adjustments,
        ),
    )


def _empty_read_warnings(host: Any, pot_id: str, result: Any) -> tuple[str, ...]:
    """Empty-pot guidance, asked for only when the read came back empty.

    A populated answer needs no guidance, and asking costs the pot's graph
    counts plus, on an empty pot, a sibling-pot lookup.
    """
    if getattr(result, "items", ()):
        return ()
    return empty_pot_warnings(host, pot_id)


def _with_read_context(
    human: str,
    *,
    human_prefix: str | None,
    warnings: tuple[str, ...],
    adjustments: tuple[Adjustment, ...] = (),
) -> str:
    lines: list[str] = []
    if human_prefix:
        lines.append(human_prefix)
    lines.append(human)
    lines.extend(adjustment_lines(adjustments))
    lines.extend(f"! {warning}" for warning in warnings)
    return "\n".join(lines)


# --- Preflight: decided locally, before any engine call --------------------

_READ_FORMATS = frozenset({"auto", "raw", "events", "table", "jsonl"})
_READ_SORTS = frozenset({"auto", "score", "occurred_at"})
_READ_DEDUPES = frozenset({"auto", "none", "source_ref", "activity"})


def _preflight_machine_format(format_: str, adjustments: list[Adjustment]) -> str:
    """``--format json`` means the machine envelope the root ``--json`` emits.

    The request preserves the caller's information contract exactly, so it is
    honoured and disclosed. ``jsonl`` is a different contract (a row stream)
    and is left alone.
    """
    value = (format_ or "auto").strip().lower()
    if value != "json":
        return value
    if not is_json():
        set_json(True)
    adjustments.append(
        Adjustment(
            field="format",
            requested=format_,
            effective="auto",
            reason=REASON_MACHINE_JSON,
            message=(
                "--format json emits the machine JSON envelope (the same "
                "output as the root --json flag); layout format left at auto"
            ),
        )
    )
    return "auto"


def _preflight_read_presentation(
    *,
    format_: str,
    detail: str,
    relations: str,
    sort: str,
    dedupe: str,
    adjustments: list[Adjustment],
) -> tuple[str, str, str, str, str]:
    """Validate and canonicalize every presentation value before the read.

    Unknown values fail here, with zero engine calls. Exact aliases with a
    canonical equivalent — ``json`` for the machine envelope, ``summary`` for
    graph read's ``compact`` detail — execute once and are disclosed. Unknown
    serialization formats are refused, never downgraded to prose.
    """
    format_ = _preflight_machine_format(format_, adjustments)
    if format_ not in _READ_FORMATS:
        raise ValueError(
            "--format must be one of: auto, raw, events, table, jsonl, json"
        )
    detail_value = (detail or "compact").strip().lower()
    if detail_value == "summary":
        adjustments.append(
            Adjustment(
                field="detail",
                requested=detail,
                effective="compact",
                reason=REASON_CANONICAL_ALIAS,
                message=(
                    "--detail summary is spelled compact on graph read; "
                    "returned the compact detail"
                ),
            )
        )
        detail_value = "compact"
    if detail_value not in {"compact", "full"}:
        raise ValueError("--detail must be one of: compact, full")
    relations_value = (relations or "summary").strip().lower()
    if relations_value not in {"summary", "full"}:
        raise ValueError("--relations must be one of: summary, full")
    sort_value = (sort or "auto").strip().lower()
    if sort_value not in _READ_SORTS:
        raise ValueError("--sort must be one of: auto, score, occurred_at")
    dedupe_value = (dedupe or "auto").strip().lower()
    if dedupe_value not in _READ_DEDUPES:
        raise ValueError("--dedupe must be one of: auto, none, source_ref, activity")
    return format_, detail_value, relations_value, sort_value, dedupe_value


def _require_positive_limit(limit: int) -> None:
    """``--limit`` is a result budget; zero and negative values are refused
    rather than reinterpreted as "everything"."""
    if limit is None or limit < 1:
        raise ValueError("--limit must be >= 1")


def _bounded_read_depth(
    *,
    subgraph: str,
    view: str,
    depth: int | None,
    adjustments: list[Adjustment],
) -> int | None:
    """Cap ``--depth`` at the view's advertised maximum, disclosed.

    ``--depth 100`` on the service neighbourhood returns the deepest supported
    slice with one notice instead of a refusal. Zero and negative depths are
    refused. Views that advertise no budget pass the value through so the
    engine can report it as an unsupported filter.
    """
    if depth is None:
        return None
    bounds = view_depth_bounds(f"{subgraph}.{view}")
    if depth < 1:
        supported = f" (this view walks 1..{bounds[1]})" if bounds else ""
        raise ValueError(f"--depth must be >= 1{supported}")
    if bounds is None:
        return depth
    _default, maximum = bounds
    if depth <= maximum:
        return depth
    adjustments.append(
        Adjustment(
            field="depth",
            requested=depth,
            effective=maximum,
            reason=REASON_MAXIMUM_SUPPORTED,
            max_supported=maximum,
            message=(
                f"Depth {depth} exceeds the supported maximum {maximum}; "
                f"returned depth-{maximum} context."
            ),
        )
    )
    return maximum


def _advertised_vocabulary(pot: str | None) -> dict[str, tuple[str, ...]]:
    """The serving engine's entity types / predicates / subgraphs, or ``{}``.

    Asked for only when a value is unknown to the in-process registry, so
    ordinary lookups keep their cost and a valid extension is still accepted.
    """
    try:
        catalog = run_engine_operation(
            get_engine_client(pot).catalog(EngineCatalogRequest())
        )
    except Exception:  # noqa: BLE001 - discovery is best-effort guidance
        return {}
    return vocabulary_from_catalog(catalog)


def _canonical_search_vocabulary(
    pot: str | None,
    *,
    type_: str | None,
    predicate: str | None,
    subgraph: str | None,
    adjustments: list[Adjustment],
) -> tuple[str | None, str | None, str | None]:
    """``--type`` / ``--predicate`` / ``--subgraph`` as the graph spells them.

    An exact case/spacing variant executes once as the canonical token and is
    disclosed. A value neither the local registry nor the engine's catalog
    advertises is refused before retrieval with a bounded list of valid
    choices: a confident zero-match answer cannot be told apart from a filter
    that was impossible. Nothing here picks a near miss.
    """
    advertised: dict[str, tuple[str, ...]] | None = None

    def _resolve(value, *, argument, field, resolver, local, catalog_key, noun):
        nonlocal advertised
        if not value:
            return None
        match = resolver(value, known=local)
        if match.canonical is None:
            if advertised is None:
                advertised = _advertised_vocabulary(pot)
            remote = advertised.get(catalog_key) or ()
            if remote:
                match = resolver(value, known=tuple(dict.fromkeys((*local, *remote))))
        if match.canonical is None:
            candidates = list(match.candidates)
            fail(
                code="unsupported_filter",
                message=(
                    f"unknown {argument} value {value!r}: the graph vocabulary "
                    f"has no such {noun}, so the filter cannot be applied."
                ),
                detail={
                    "argument": argument,
                    "requested": value,
                    "candidates": candidates,
                },
                next_action=(
                    f"use one of: {', '.join(candidates)}; "
                    "`potpie graph catalog --profile full --json` lists the "
                    "full vocabulary"
                ),
            )
        if match.canonical != value:
            adjustments.append(
                Adjustment(
                    field=field,
                    requested=value,
                    effective=match.canonical,
                    reason=REASON_CANONICAL_CASE,
                    message=f"{argument} {value!r} read as {match.canonical!r}",
                )
            )
        return match.canonical

    canonical_type = _resolve(
        type_,
        argument="--type",
        field="type",
        resolver=resolve_entity_type,
        local=local_entity_types(),
        catalog_key="entity_types",
        noun="entity type",
    )
    canonical_predicate = _resolve(
        predicate,
        argument="--predicate",
        field="predicate",
        resolver=resolve_predicate,
        local=local_predicates(),
        catalog_key="predicates",
        noun="predicate",
    )
    canonical_subgraph = _resolve(
        subgraph,
        argument="--subgraph",
        field="subgraph",
        resolver=resolve_claim_subgraph,
        local=local_claim_subgraphs(),
        catalog_key="subgraphs",
        noun="subgraph",
    )
    return canonical_type, canonical_predicate, canonical_subgraph


def _read_payload(
    result,
    *,
    format_: str = "raw",
    sort: str = "auto",
    dedupe: str = "auto",
    event_limit: int | None = None,
) -> dict:
    payload = result.to_dict()
    if format_ not in ("events", "table"):
        return payload
    if not _is_timeline_view(payload.get("view")):
        # Only the timeline view has an event projection. Outside it,
        # `--format` is a rendering choice over the same items, so they stay
        # in the machine body too.
        return payload
    events, omitted = _limit_events(
        _timeline_events(result, sort=sort, dedupe=dedupe), event_limit
    )
    if payload.get("detail") != "full":
        payload.pop("items", None)
    payload["read_shape"] = "events"
    payload["events"] = events
    payload["event_count"] = len(events)
    # Counts only what --limit cut from this fetch; a full fetch can leave
    # more behind in the graph, which more_events_may_exist reports.
    payload["omitted_event_count"] = omitted
    payload["more_events_may_exist"] = engine_fetch_was_full(result)
    payload["freshness"] = _timeline_freshness(events)
    return payload


def _context_bound_mutation(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Require mutation bodies to use the operation context for their selector."""
    if "pot_id" in payload:
        raise ValueError(
            "Select the context with --pot; mutation bodies cannot contain pot_id."
        )
    return dict(payload)


def _read_human(
    result,
    *,
    format_: str = "raw",
    sort: str = "auto",
    dedupe: str = "auto",
    event_limit: int | None = None,
) -> str:
    """The read body plus its truthful scope, bounds and output budget."""
    body = _read_human_body(
        result, format_=format_, sort=sort, dedupe=dedupe, event_limit=event_limit
    )
    effective = getattr(result, "effective_request", {})
    lines = []
    if effective:
        scope = effective.get("scope") or "selected pot"
        lines.append(f"scope={scope} limit={effective.get('limit')}")
        if effective.get("since") or effective.get("until"):
            lines.append(
                f"window={effective.get('since') or 'unbounded'} .. "
                f"{effective.get('until') or 'unbounded'}"
            )
    for report in result.coverage:
        meta = report.get("metadata", {})
        if report.get("completeness") in {"truncated", "unknown"}:
            lines.append(
                f"Bounded result: completeness={report['completeness']} "
                f"ranking_omitted={meta.get('ranking_omitted', 'unknown')} "
                f"projection_omitted={meta.get('projection_omitted', 0)}. "
                "Narrow the scope/query or increase --limit for more context; "
                "this is not a continuation."
            )
    budget = getattr(result, "output_budget", None)
    if budget:
        lines.append(
            f"Output budget {budget.get('max_bytes')} bytes; "
            f"omitted_items={budget.get('omitted_items', 0)}; "
            f"bounded_entities={len(budget.get('omitted_fields_by_entity', {}))}."
        )
        if budget.get("recommended_next_action"):
            lines.append(f"Next: {budget['recommended_next_action']}")
    return "\n".join([*lines, body])


def _read_human_body(
    result, *, format_: str, sort: str, dedupe: str, event_limit: int | None
) -> str:
    ctx = build_presentation_context(
        result,
        format_=format_,
        sort=sort,
        dedupe=dedupe,
        event_limit=event_limit,
    )
    shaped_items = prepare_items(result)
    if _is_timeline_view(ctx.view):
        events = _timeline_events(result, sort=sort, dedupe=dedupe)
        if format_ == "table":
            return render_timeline_table(result, events, shaped_items, ctx)
        if format_ == "events":
            return render_timeline_events(result, events, shaped_items, ctx)
    if format_ == "table":
        return render_items_table(shaped_items, ctx, result=result)
    return render_items_bullets(result, shaped_items, ctx)


def _raw_item_rows(result) -> list[dict[str, Any]]:
    return list(result.to_dict().get("items", []))


def _effective_read_format(result, requested: str) -> str:
    value = (requested or "auto").strip().lower()
    if value not in {"auto", "raw", "events", "table", "jsonl"}:
        raise ValueError("--format must be one of: auto, raw, events, table, jsonl")
    if value == "auto":
        return "events" if _is_timeline_view(result.to_dict().get("view")) else "raw"
    return value


def _effective_requested_format(*, subgraph: str, view: str, requested: str) -> str:
    value = (requested or "auto").strip().lower()
    if value == "auto":
        return "events" if _is_timeline_view(f"{subgraph}.{view}") else "raw"
    return value


def _service_limit_for_read(
    *, subgraph: str, view: str, format_: str, requested_limit: int
) -> int:
    if _is_timeline_view(f"{subgraph}.{view}") and format_ in {
        "events",
        "table",
        "jsonl",
    }:
        return min(max(requested_limit * 8, 40), 200)
    return requested_limit


def _is_timeline_view(view: str | None) -> bool:
    return str(view or "").strip() == "recent_changes.timeline"


def _timeline_events(
    result,
    *,
    sort: str = "auto",
    dedupe: str = "auto",
) -> list[dict[str, Any]]:
    payload = result.to_dict()
    if not _is_timeline_view(payload.get("view")):
        return []
    dedupe_mode = _normalize_dedupe(dedupe)
    by_key: dict[str, dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    items = getattr(result, "items", None)
    if items is None:
        items = payload.get("items", [])
    for item in items:
        for event in _events_from_item(item):
            key = _event_dedupe_key(event, mode=dedupe_mode)
            if key is not None and key in by_key:
                existing = by_key[key]
                if float(event.get("score") or 0.0) > float(
                    existing.get("score") or 0.0
                ):
                    existing.update(event)
                continue
            ordered.append(event)
            if key is not None:
                by_key[key] = event
    return _sort_events(ordered, sort=sort)


def _limit_events(
    events: list[dict[str, Any]], limit: int | None
) -> tuple[list[dict[str, Any]], int]:
    """The first ``limit`` events, and how many that leaves out.

    Timeline reads ask the engine for several times ``--limit`` so dedupe has
    enough to work with, so the cut here is where results go missing.
    """
    if limit is None or limit < 0:
        return events, 0
    return events[:limit], max(0, len(events) - limit)


def _events_from_item(item: Mapping[str, Any]) -> list[dict[str, Any]]:
    payload = dict(item)
    relations = payload.get("relations")
    item_score = float(payload.get("score") or 0.0)
    if isinstance(relations, list):
        return [
            _event_from_relation(rel, item_score=item_score)
            for rel in relations
            if isinstance(rel, Mapping) and _relation_has_timeline_fact(rel)
        ]
    claim = payload.get("claim") if isinstance(payload.get("claim"), Mapping) else {}
    if claim.get("source_refs") or payload.get("source_refs") or payload.get("summary"):
        flat_payload = {**claim, **payload}
        return [_event_from_flat_payload(flat_payload, item_score=item_score)]
    return []


def _relation_has_timeline_fact(rel: Mapping[str, Any]) -> bool:
    return bool(
        rel.get("fact") or rel.get("source_refs") or _activity_key_from_relation(rel)
    )


def _event_from_relation(
    rel: Mapping[str, Any], *, item_score: float
) -> dict[str, Any]:
    fact = _str(rel.get("fact"))
    source_refs = _string_list(rel.get("source_refs"))
    related_entity = (
        rel.get("related_entity")
        if isinstance(rel.get("related_entity"), Mapping)
        else {}
    )
    return {
        "activity_key": _activity_key_from_relation(rel),
        "occurred_at": _event_occurred_at(rel, fact=fact),
        "source_refs": source_refs,
        "fact": fact,
        "predicate": _str(rel.get("predicate")),
        "actor_key": _actor_key_from_relation(rel),
        "target_key": _target_key_from_relation(rel),
        "related_key": _str(rel.get("related_key")),
        "related_name": _str(related_entity.get("name")),
        "truth": _str(rel.get("truth")),
        "evidence_strength": _str(rel.get("evidence_strength")),
        "source_system": _str(rel.get("source_system")),
        "score": float(rel.get("score") or item_score or 0.0),
    }


def _event_from_flat_payload(
    payload: Mapping[str, Any], *, item_score: float
) -> dict[str, Any]:
    fact = _str(payload.get("fact") or payload.get("summary"))
    return {
        "activity_key": _str(payload.get("activity_key")),
        "occurred_at": _event_occurred_at(payload, fact=fact),
        "source_refs": _string_list(payload.get("source_refs")),
        "fact": fact,
        "predicate": _str(payload.get("predicate")),
        "actor_key": None,
        "target_key": _str(payload.get("object_key")),
        "related_key": _str(payload.get("object_key")),
        "related_name": None,
        "truth": _str(payload.get("truth")),
        "evidence_strength": _str(payload.get("evidence_strength")),
        "source_system": _str(payload.get("source_system")),
        "score": float(item_score or 0.0),
    }


def _activity_key_from_relation(rel: Mapping[str, Any]) -> str | None:
    predicate = _str(rel.get("predicate")).upper()
    from_key = _str(rel.get("from_key"))
    to_key = _str(rel.get("to_key"))
    if predicate in {"TOUCHED", "MENTIONS"}:
        return from_key
    if predicate in {"PERFORMED", "AUTHORED"}:
        return to_key
    return from_key if from_key.startswith("activity:") else to_key


def _actor_key_from_relation(rel: Mapping[str, Any]) -> str | None:
    predicate = _str(rel.get("predicate")).upper()
    if predicate in {"PERFORMED", "AUTHORED"}:
        return _str(rel.get("from_key")) or None
    return None


def _target_key_from_relation(rel: Mapping[str, Any]) -> str | None:
    predicate = _str(rel.get("predicate")).upper()
    if predicate in {"TOUCHED", "MENTIONS"}:
        return _str(rel.get("to_key")) or None
    return None


def _event_occurred_at(
    payload: Mapping[str, Any], *, fact: str | None = None
) -> str | None:
    props = (
        payload.get("properties")
        if isinstance(payload.get("properties"), Mapping)
        else {}
    )
    for value in (
        payload.get("occurred_at"),
        props.get("occurred_at"),
    ):
        if isinstance(value, str) and value.strip():
            return value.strip()
    if fact:
        m = re.search(r"\bon (\d{4}-\d{2}-\d{2})\b", fact)
        if m:
            return m.group(1)
    value = payload.get("valid_at")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _normalize_dedupe(value: str) -> str:
    mode = (value or "auto").strip().lower()
    if mode == "auto":
        return "source_ref"
    if mode not in {"none", "source_ref", "activity"}:
        raise ValueError("--dedupe must be one of: auto, none, source_ref, activity")
    return mode


def _event_dedupe_key(event: Mapping[str, Any], *, mode: str) -> str | None:
    if mode == "none":
        return None
    if mode == "activity":
        return _str(event.get("activity_key")) or None
    refs = _string_list(event.get("source_refs"))
    if refs:
        return "source_ref:" + "|".join(sorted(refs))
    return _str(event.get("activity_key")) or _str(event.get("fact")) or None


def _sort_events(events: list[dict[str, Any]], *, sort: str) -> list[dict[str, Any]]:
    mode = (sort or "auto").strip().lower()
    if mode == "auto":
        mode = "occurred_at"
    if mode not in {"score", "occurred_at"}:
        raise ValueError("--sort must be one of: auto, score, occurred_at")
    if mode == "score":
        return sorted(events, key=lambda e: float(e.get("score") or 0.0), reverse=True)
    return sorted(
        events,
        key=lambda e: (
            _parse_sort_dt(e.get("occurred_at")),
            float(e.get("score") or 0.0),
        ),
        reverse=True,
    )


def _timeline_freshness(events: list[Mapping[str, Any]]) -> dict[str, Any]:
    dates = [e.get("occurred_at") for e in events if e.get("occurred_at")]
    return {
        "latest_event_at": max(dates) if dates else None,
        "source_refs_count": len(
            {ref for e in events for ref in _string_list(e.get("source_refs"))}
        ),
        "local_worktree_included": False,
        "note": "Timeline reads recorded graph events for the whole pot/project across repo sources; uncommitted local changes are not included unless recorded.",
    }


@dataclass(frozen=True, slots=True)
class _TimeBounds:
    """Parsed ``--since`` / ``--until`` / ``--time-window`` plus disclosures."""

    since: datetime | None
    until: datetime | None
    adjustments: tuple[Adjustment, ...] = ()


def _resolve_time_bounds(
    *, since: str | None, until: str | None, window: str | None
) -> _TimeBounds:
    """Effective UTC bounds, with every deviation from the request disclosed.

    An explicit ``--since`` still wins over a relative ``--time-window``, and
    the unused window is reported as an adjustment naming the bound applied
    instead. Reversed bounds are refused before retrieval with both instants;
    the dates are never swapped, and no unfiltered read runs in their place.
    """
    adjustments: list[Adjustment] = []
    until_dt = _parse_instant(until) if until else None
    since_dt = _parse_instant(since) if since else None
    if since_dt is not None and until_dt is not None and since_dt > until_dt:
        raise ValueError(
            f"--since {since_dt.isoformat()} is after --until {until_dt.isoformat()}; "
            "the window is empty. Swap the bounds or drop one; dates were not "
            "reordered for you."
        )
    if since_dt is not None:
        if window:
            adjustments.append(
                Adjustment(
                    field="time_window",
                    requested=window,
                    effective=None,
                    reason=REASON_EXPLICIT_SINCE,
                    message=(
                        f"--time-window {window} ignored: the explicit --since "
                        f"{since_dt.isoformat()} was applied instead"
                    ),
                )
            )
        return _TimeBounds(
            since=since_dt, until=until_dt, adjustments=tuple(adjustments)
        )
    if window:
        duration, canonical = _parse_window(window)
        end = until_dt or datetime.now(timezone.utc)
        start = end - duration
        if canonical != window.strip():
            adjustments.append(
                Adjustment(
                    field="time_window",
                    requested=window,
                    effective=canonical,
                    reason=REASON_UNIT_ALIAS,
                    message=(
                        f"--time-window {window!r} read as {canonical} "
                        f"(since {start.isoformat()})"
                    ),
                )
            )
        return _TimeBounds(since=start, until=until_dt, adjustments=tuple(adjustments))
    return _TimeBounds(since=None, until=until_dt)


def _normalize_query_threshold(value: float | None) -> float | None:
    if value is None:
        return None
    threshold = float(value)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("--query-threshold must be between 0.0 and 1.0")
    return threshold


def _parse_instant(value: str) -> datetime:
    raw = value.strip()
    if not raw:
        raise ValueError("timestamp must be non-empty")
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"invalid timestamp {value!r}; expected ISO 8601") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


#: Explicit unit aliases. Each spelled-out form has exactly one canonical
#: single-letter reading, so ``7days`` is ``7d`` and nothing else; anything
#: outside this table (``7 fortnights``, ``yesterday``) stays a refusal.
_DURATION_UNITS: dict[str, str] = {
    "m": "m",
    "min": "m",
    "mins": "m",
    "minute": "m",
    "minutes": "m",
    "h": "h",
    "hr": "h",
    "hrs": "h",
    "hour": "h",
    "hours": "h",
    "d": "d",
    "day": "d",
    "days": "d",
    "w": "w",
    "wk": "w",
    "wks": "w",
    "week": "w",
    "weeks": "w",
}


def _parse_window(value: str) -> tuple[timedelta, str]:
    """``(duration, canonical spelling)`` for a relative window."""
    m = re.fullmatch(r"\s*(\d+)\s*([a-z]+)\s*", (value or "").lower())
    unit = _DURATION_UNITS.get(m.group(2)) if m else None
    if not m or unit is None:
        raise ValueError(
            "--time-window must look like 30m, 24h, 7d, or 2w "
            "(minutes/hours/days/weeks are accepted spellings)"
        )
    amount = int(m.group(1))
    canonical = f"{amount}{unit}"
    if unit == "m":
        return timedelta(minutes=amount), canonical
    if unit == "h":
        return timedelta(hours=amount), canonical
    if unit == "d":
        return timedelta(days=amount), canonical
    return timedelta(weeks=amount), canonical


def _parse_duration(value: str) -> timedelta:
    return _parse_window(value)[0]


def _parse_ttl_seconds(value: str) -> int:
    try:
        ttl = _parse_duration(value)
    except ValueError as exc:
        raise ValueError("--ttl must look like 30m, 1h, 7d, or 2w") from exc
    seconds = int(ttl.total_seconds())
    if seconds <= 0:
        raise ValueError("--ttl must be positive")
    return seconds


def _parse_sort_dt(value: Any) -> datetime:
    if isinstance(value, str) and value.strip():
        raw = value.strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
            raw = raw + "T00:00:00+00:00"
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return datetime.min.replace(tzinfo=timezone.utc)


def _resolve_repo_scope(repo: str) -> str:
    value = repo.strip()
    if not value:
        raise ValueError("--repo must be non-empty")
    if value == "current":
        remote = _current_repo_remote_for_scope()
        if remote:
            return remote
        raise ValueError("--repo current requires a git remote.origin.url")
    return _normalize_repo_for_scope(value)


def _current_repo_remote_for_scope() -> str | None:
    from potpie_context_engine.domain.git_probe import run_git_probe

    remote = run_git_probe(["config", "--get", "remote.origin.url"], timeout=1)
    if not remote:
        return None
    return _normalize_repo_for_scope(remote)


def _normalize_repo_for_scope(value: str) -> str:
    text = value.strip()
    if text.endswith(".git"):
        text = text[:-4]
    if text.startswith("git@"):
        text = text[4:].replace(":", "/", 1)
    elif "://" in text:
        from urllib.parse import urlparse

        parsed = urlparse(text)
        path = parsed.path.strip("/")
        if parsed.netloc and path:
            text = f"{parsed.netloc}/{path}"
    return text.strip("/").lower()


def _str(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple)):
        return [v for v in value if isinstance(v, str) and v]
    return []


def _nudge_human(result) -> str:
    if result.silent:
        return f"silent (event={result.event}): {result.detail or 'nothing to inject'}"
    lines = [f"event={result.event}"]
    if result.inject_context:
        lines.append(result.inject_context)
    if result.instruction:
        lines.append(f"instruction: {result.instruction}")
    if result.injected_keys:
        lines.append(f"(injected {len(result.injected_keys)} item(s))")
    return "\n".join(lines)


def _mutate_human(result) -> str:
    if result.would_apply is not None:
        head = (
            f"{result.status}: would_apply={result.would_apply} risk={result.risk} "
            f"accepted={result.operations_accepted} preview={dict(result.preview or {})}"
        )
    else:
        head = (
            f"{result.status}: risk={result.risk} "
            f"auto_committed={result.auto_committed} "
            f"applied={result.operations_applied} {dict(result.mutations_applied)}"
        )
    lines = [head]
    for issue in result.issues:
        marker = "error" if issue.is_error else "warn"
        lines.append(f"  [{marker}] {issue.code}: {issue.message}")
    return "\n".join(lines)


def _proposal_human(result) -> str:
    lines = [
        (
            f"{result.status}: plan_id={result.plan_id} risk={result.risk} "
            f"auto_applicable={result.auto_applicable}"
        )
    ]
    if result.diff:
        lines.append(f"diff: {result.diff.to_dict()}")
    for issue in getattr(result, "issues", ()):
        code = issue.get("code") if isinstance(issue, Mapping) else None
        message = issue.get("message") if isinstance(issue, Mapping) else None
        if code or message:
            lines.append(f"  [issue] {code}: {message}")
    return "\n".join(lines)


def _commit_human(result) -> str:
    head = f"{result.status}: plan_id={result.plan_id} risk={result.risk}"
    if result.mutation_id:
        head += f" mutation_id={result.mutation_id}"
    lines = [head]
    verification = getattr(result, "verification", None)
    if verification is not None:
        lines.append(
            "verification: "
            f"status={verification.status} "
            f"readback={verification.readback_count}/{len(verification.claim_keys)} "
            f"quality={verification.quality_status}"
        )
        if verification.quality_regressions:
            lines.append(
                f"quality_regressions={dict(verification.quality_regressions)}"
            )
        if verification.missing_claim_keys:
            lines.append(f"missing_claim_keys={list(verification.missing_claim_keys)}")
        if not verification.ok and verification.detail:
            lines.append(verification.detail)
    if result.detail:
        lines.append(result.detail)
    if result.recommended_next_action:
        lines.append(f"next: {result.recommended_next_action}")
    if verification is not None and verification.recommended_next_action:
        lines.append(f"next: {verification.recommended_next_action}")
    return "\n".join(lines)


def _history_human(result) -> str:
    payload = result.to_dict()
    entries = payload.get("entries", [])
    lines = [f"history: entries={len(entries)} filters={payload.get('filters', {})}"]
    detail = payload.get("detail")
    if detail:
        lines.append(str(detail))
    for entry in entries[:10]:
        when = entry.get("occurred_at") or "unknown-time"
        kind = entry.get("kind") or "entry"
        status = entry.get("status") or "-"
        summary = entry.get("summary") or entry.get("id")
        lines.append(f"  • {when} [{kind}:{status}] {summary}")
    return "\n".join(lines)


def _inbox_human(result) -> str:
    payload = result.to_dict()
    if payload.get("item"):
        item = payload["item"]
        head = (
            f"inbox {payload.get('action')}: "
            f"{item.get('item_id')} status={item.get('status')}"
        )
        detail = payload.get("detail")
        return "\n".join([head, str(detail)] if detail else [head])
    items = payload.get("items", [])
    lines = [f"inbox {payload.get('action')}: items={len(items)}"]
    detail = payload.get("detail")
    if detail:
        lines.append(str(detail))
    for item in items[:10]:
        lines.append(
            f"  {item.get('item_id')} [{item.get('status')}] {item.get('summary')}"
        )
    return "\n".join(lines)


def _quality_human(result) -> str:
    payload = result.to_dict()
    findings = payload.get("findings", [])
    lines = [
        f"quality {payload.get('report')}: status={payload.get('status')} findings={len(findings)}"
    ]
    detail = payload.get("detail")
    if detail:
        lines.append(str(detail))
    for finding in findings[:10]:
        lines.append(
            f"  {finding.get('finding_id')} [{finding.get('severity')}] "
            f"{finding.get('summary')}"
        )
    return "\n".join(lines)


def _bound_stats_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Bound a stats body to the graph output budget.

    Lists and ranked counts in the cohort and metrics are halved, the largest
    first, until the body fits; scalar totals and percentages never change.
    Each list and ranked count keeps its leading entries, which are the
    largest ones, and ``omitted_counts`` says how many each lost.
    """

    def size(value: Mapping[str, Any]) -> int:
        return _emitted_size(value)

    if size(payload) <= _GRAPH_BODY_BUDGET_BYTES:
        return payload
    bounded = json.loads(json.dumps(payload, default=str))

    def trimmable(node: Any, path: str):
        if isinstance(node, list) and node:
            yield path, node
        if isinstance(node, dict):
            if node and all(isinstance(v, int) for v in node.values()):
                yield path, node
            for key, value in node.items():
                yield from trimmable(value, f"{path}.{key}")
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    yield from trimmable(item, f"{path}[]")

    omitted: dict[str, int] = {}
    while size(bounded) > _GRAPH_BODY_BUDGET_BYTES:
        found = [
            item
            for section in ("cohort", "metrics")
            for item in trimmable(bounded.get(section), section)
        ]
        if not found:
            break
        path, container = max(found, key=lambda item: size({"v": item[1]}))
        keep = len(container) // 2
        omitted[path] = omitted.get(path, 0) + len(container) - keep
        if isinstance(container, list):
            del container[keep:]
        else:
            for key in list(container)[keep:]:
                del container[key]
    coverage = (bounded.get("metrics") or {}).get("coverage")
    if isinstance(coverage, dict) and "metrics.coverage.uncovered" in omitted:
        # The page now ends earlier, so the next page starts earlier too.
        offset = coverage["uncovered_offset"]
        next_offset = offset + len(coverage["uncovered"])
        skipped = ""
        if not coverage["uncovered"]:
            # Not even the first entry fits. Repeating this offset would
            # return the same empty page, so step past the oversized entry.
            coverage["oversized_uncovered_offsets"] = [offset]
            next_offset = offset + 1
            skipped = (
                f"The uncovered entity at offset {offset} is larger than the "
                "output budget and was left out. "
            )
        if next_offset < int(coverage.get("uncovered_count") or 0):
            coverage["next_uncovered_offset"] = next_offset
            bounded["recommended_next_action"] = (
                f"{skipped}Rerun with --uncovered-offset {next_offset} for the "
                "next page of uncovered entities."
            )
        else:
            coverage["next_uncovered_offset"] = None
            if skipped:
                bounded["recommended_next_action"] = skipped.strip()
            else:
                bounded.pop("recommended_next_action", None)
    bounded["omitted_counts"] = omitted
    bounded["output_budget_bytes"] = DEFAULT_OUTPUT_BUDGET_BYTES
    bounded["truncated"] = True
    return bounded


def _stats_human(result) -> str:
    payload = result.to_dict()
    scan = payload.get("scan", {})
    metrics = payload.get("metrics", {})
    lines = [
        f"stats {payload.get('report')}: status={payload.get('status')} "
        f"revision={payload.get('revision')} scanned={scan.get('scanned')}/"
        f"{scan.get('total')} complete={scan.get('complete')}"
    ]
    cohort = payload.get("cohort", {})
    lines.append(
        f"cohort: {cohort.get('size')} entities, "
        f"{cohort.get('missing_count', 0)} requested IDs never landed"
    )
    for label, key in (("components", "components"), ("strong", "strong_components")):
        components = metrics.get(key)
        if not components:
            continue
        lines.append(
            f"{label}: {components['count']} "
            f"(singletons {components['singleton_count']}) "
            f"sizes {components['size_histogram']}"
        )
        for group in components.get("largest", []):
            lines.append(
                f"  size {group['size']}: {', '.join(group['sample_entity_keys'])}"
            )
    coverage = metrics.get("coverage")
    if coverage:
        lines.append(
            f"peer coverage: {coverage['covered']}/{coverage['total']} "
            f"({coverage['percentage']}%)"
        )
        for kind, bucket in (coverage.get("by_source_kind") or {}).items():
            lines.append(
                f"  {kind}: {bucket['covered']}/{bucket['total']} "
                f"({bucket['percentage']}%)"
            )
        for item in coverage.get("uncovered", [])[:10]:
            lines.append(f"  uncovered {item['entity_key']} [{item['gap']}]")
    entities = metrics.get("entities")
    if isinstance(entities, Mapping):
        claims = metrics.get("claims") or {}
        empty = metrics.get("empty") or {}
        lines.append(
            f"entities: {entities.get('total')} "
            f"(without claims {entities.get('without_claims')}), "
            f"claims: {claims.get('total')}"
        )
        for title, counts in (
            ("labels", entities.get("by_label")),
            ("predicates", claims.get("by_predicate")),
            ("subgraphs", claims.get("by_subgraph")),
        ):
            if counts:
                shown = ", ".join(f"{k}={v}" for k, v in list(counts.items())[:10])
                more = f" (+{len(counts) - 10} more)" if len(counts) > 10 else ""
                lines.append(f"  {title}: {shown}{more}")
        sources = metrics.get("sources") or []
        if sources:
            shown = ", ".join(
                f"{row['source_system']}={row['claims']}" for row in sources[:10]
            )
            lines.append(f"  sources: {shown}")
        for kind in ("labels", "predicates", "subgraphs", "source_systems"):
            if empty.get(kind):
                lines.append(f"  empty {kind}: {', '.join(empty[kind][:15])}")
    attachment = metrics.get("attachment")
    if attachment:
        lines.append(
            f"attached outside cohort: {attachment['attached']}/{attachment['total']}"
        )
    return "\n".join(lines)


__all__ = ["backend_app", "graph_app", "timeline_app"]


register_commit_commands(graph_app)
