"""Query + memory commands: ``resolve`` / ``search`` / ``record``.

All three operations route through the context-bound ``EngineClient``.
These three (plus ``status``) are the four-tool agent contract; new use cases
become new ``--intent`` / ``--include`` / ``--type`` values, never new commands.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import typer
from potpie_context_engine.core.agent_context_port import (
    CONTEXT_INCLUDE_VALUES,
    CONTEXT_INTENTS,
    READER_BACKED_INCLUDES,
)
from potpie_context_engine.core.agent_envelope import bound_agent_envelope
from potpie_context_engine.core.context_records import (
    REQUIRED_DETAIL_KEYS,
    has_structured_schema,
)
from potpie_context_engine.core.ontology import PUBLIC_RECORD_TYPES
from potpie_context_engine.core.source_references import RESOLVE_MODES
from potpie_context_engine.core.vocabulary import close_candidates
from potpie_context_engine.requests import CatalogRequest as EngineCatalogRequest
from potpie_context_engine.requests import (
    RecordRequest as EngineRecordRequest,
)
from potpie_context_engine.requests import (
    ResolveRequest as EngineResolveRequest,
)
from potpie_context_engine.requests import SearchRequest as EngineSearchRequest

from potpie.cli.commands._common import (
    EXIT_VALIDATION,
    activation_command_outcome,
    contract,
    emit,
    fail,
    get_engine_client,
    is_json,
    parse_scope_pairs,
    require_text,
    run_engine_operation,
)
from potpie.cli.query_arguments import (
    canonical_choice,
    parse_detail_pairs,
    split_includes,
)
from potpie.cli.query_presenter import (
    _envelope_human,
    _profile_human,
    _record_human,
    record_payload,
)
from potpie.cli.telemetry.query_events import (
    capture_context_result as _capture_context_result,
)
from potpie.cli.telemetry.query_events import capture_record_succeeded

# Spelled out in --help because the values are not guessable: an agent with no
# list in front of it reaches for the subgraph names it saw in `graph catalog`
# and gets an unknown include back. Derived, so the help cannot drift from what
# the orchestrator actually answers.
_INCLUDE_HELP = (
    "Comma-separated include families: "
    + ", ".join(sorted(READER_BACKED_INCLUDES - {"raw_graph"}))
    + ". docs searches summaries and document text; resources searches text only."
    + " Enabled extensions may advertise additional families in graph catalog."
)
_INTENT_HELP = "One of: " + ", ".join(sorted(CONTEXT_INTENTS))
_RESOLVE_INTENT_HELP = (
    "Task intent; inferred from the task text when omitted. " + _INTENT_HELP
)
_MODE_HELP = "Retrieval depth. One of: " + ", ".join(sorted(RESOLVE_MODES))
_LIMIT_HELP = "Maximum total results across all families."
# Derived from the same table the validator is held to, so the help cannot
# promise a type that then refuses for want of a field it never named.
_REQUIRED_DETAILS_HELP = "; ".join(
    f"{record_type}: {', '.join(keys) or 'none'}"
    for record_type, keys in REQUIRED_DETAIL_KEYS.items()
)


def _record_type_groups() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(structured, free_form)`` public record types, from the catalog.

    Deriving both groups from the record-type catalog keeps the advertised set
    exactly the accepted set, so ``policy`` or ``runbook_note`` is discoverable
    from the CLI itself.
    """
    public = sorted(PUBLIC_RECORD_TYPES)
    structured = tuple(rt for rt in public if has_structured_schema(rt))
    free_form = tuple(rt for rt in public if not has_structured_schema(rt))
    return structured, free_form


_STRUCTURED_TYPES, _FREE_FORM_TYPES = _record_type_groups()
_STRUCTURED_TYPES_HELP = "; ".join(
    f"{record_type} (needs "
    f"{', '.join(REQUIRED_DETAIL_KEYS.get(record_type, ())) or 'no detail'})"
    for record_type in _STRUCTURED_TYPES
)
_TYPE_HELP = (
    "Record type. Structured, retrievable by their own reader — "
    f"{_STRUCTURED_TYPES_HELP}. Free-form notes (summary plus any --detail): "
    f"{', '.join(_FREE_FORM_TYPES)}."
)
_DETAIL_HELP = (
    "Structured field for --type, as key=value (repeatable; repeat a key to "
    f"build a list). Required per type — {_REQUIRED_DETAILS_HELP}; e.g. "
    "`--type decision --detail rationale=...`."
)


def _split(
    value: str | None, *, pot: str | None, client_for: ClientFor
) -> tuple[str, ...]:
    """Comma-separated ``--include`` families, refusing unknown names.

    Extension families are advertised by the serving engine's catalog, so the
    catalog is asked only when a value is outside the built-in vocabulary;
    ordinary queries keep their existing cost.
    """
    values = split_includes(value)
    if not values:
        return ()
    allowed = set(CONTEXT_INCLUDE_VALUES)
    if set(values) - allowed:
        catalog = run_engine_operation(client_for(pot).catalog(EngineCatalogRequest()))
        allowed.update(
            include
            for view in catalog.views
            if view.get("backed") and isinstance(include := view.get("v1_include"), str)
        )
    unknown = sorted(set(values) - allowed)
    if unknown:
        fail(
            code="validation_error",
            message=f"Unknown include families: {', '.join(unknown)}",
            detail={"argument": "--include", "allowed": sorted(allowed)},
            next_action=(
                "Use --include docs for documents, or see --help for valid families."
            ),
        )
    return values


def _require_choice(
    value: str, *, argument: str, allowed: frozenset[str], example: str
) -> str:
    """The canonical spelling of ``value``, refusing anything outside ``allowed``.

    The engine normalizes an unknown ``--mode`` to ``fast`` and an unknown
    ``--intent`` to ``unknown``; both are silent wrong answers at a keyboard (a
    shallower read reported as the deep one, or a different set of reader
    families). A typo typed at this CLI has no compatible meaning to preserve.
    """
    cleaned = canonical_choice(value, allowed)
    if cleaned is not None:
        return cleaned
    fail(
        code="validation_error",
        message=f"unknown {argument} {value!r}.",
        detail={"argument": argument, "allowed": sorted(allowed)},
        next_action=f"use one of: {', '.join(sorted(allowed))} — e.g. {example}",
    )


def _require_limit(limit: int) -> int:
    if limit < 1:
        raise ValueError("--limit must be >= 1")
    return limit


#: Gives a command the engine client for a pot. The Typer commands pass
#: ``get_engine_client``.
ClientFor = Callable[[str | None], Any]


def run_resolve(
    *,
    task: str,
    intent: str | None,
    include: str | None,
    mode: str,
    limit: int,
    pot: str | None,
    client_for: ClientFor | None = None,
) -> None:
    """The whole ``resolve`` command for already-parsed arguments."""
    client_for = client_for or get_engine_client
    with contract():
        with activation_command_outcome(
            command="resolve", result_kind="context_result"
        ):
            task = require_text(
                task,
                argument="task",
                example="potpie resolve 'add rate limiting to the API'",
            )
            # Unset stays unset: Potpie infers the intent from the task text
            # and reports ``intent_source`` in the envelope metadata.
            if intent is not None:
                intent = _require_choice(
                    intent,
                    argument="--intent",
                    allowed=CONTEXT_INTENTS,
                    example="--intent debugging",
                )
            mode = _require_choice(
                mode,
                argument="--mode",
                allowed=RESOLVE_MODES,
                example="--mode balanced",
            )
            _require_limit(limit)
            includes = _split(include, pot=pot, client_for=client_for)
            client = client_for(pot)
            env = run_engine_operation(
                client.resolve(
                    EngineResolveRequest(
                        task=task,
                        intent=intent,
                        include=includes,
                        mode=mode,
                        max_items=limit,
                    )
                )
            )
            env = bound_agent_envelope(env)
        _capture_context_result(
            command="resolve",
            item_count=len(env.items),
            confidence=env.overall_confidence,
        )
        emit(env.to_dict(), human=_envelope_human(env))


def run_search(
    *,
    query: str,
    include: str | None,
    intent: str | None,
    limit: int,
    scope: str | None,
    profile: bool,
    profile_plan: int | None,
    pot: str | None,
    client_for: ClientFor | None = None,
) -> None:
    """The whole ``search`` command for already-parsed arguments."""
    client_for = client_for or get_engine_client
    with contract():
        with activation_command_outcome(command="search", result_kind="context_result"):
            query = require_text(
                query, argument="query", example="potpie search 'rate limiter'"
            )
            # Unset stays unset (Potpie picks the intent), but a value the
            # caller did type is held to the vocabulary ``resolve`` uses.
            if intent is not None:
                intent = _require_choice(
                    intent,
                    argument="--intent",
                    allowed=CONTEXT_INTENTS,
                    example="--intent docs",
                )
            _require_limit(limit)
            if profile_plan is not None and profile_plan < 1:
                raise ValueError(
                    "--profile-plan must be a positive statement number from --profile"
                )
            includes = _split(include, pot=pot, client_for=client_for)
            search_scope = parse_scope_pairs(scope)
            if {"doc", "document"} & search_scope.keys() and set(includes) != {
                "resources"
            }:
                raise ValueError(
                    "Document scope is supported only with --include resources. "
                    "Remove the document scope to search summaries or other families."
                )
            client = client_for(pot)
            env = run_engine_operation(
                client.search(
                    EngineSearchRequest(
                        query=query,
                        include=includes,
                        intent=intent,
                        max_items=limit,
                        scope=search_scope,
                        profile=profile,
                        profile_plan=profile_plan,
                    )
                )
            )
            trace = None
            if profile or profile_plan is not None:
                metadata = dict(env.metadata)
                trace = metadata.pop("search_profile", None)
                if trace is None or (
                    profile_plan is not None and "db_plan" not in trace
                ):
                    fail(
                        code="profile_unavailable",
                        message="The serving engine did not return the requested search diagnostics.",
                        next_action="Use a host with search profiling support, or omit the profiling options.",
                    )
                env = replace(env, metadata=metadata)
            env = bound_agent_envelope(env)
        _capture_context_result(
            command="search",
            item_count=len(env.items),
            confidence=env.overall_confidence,
        )
        payload = env.to_dict()
        if trace is not None:
            payload["metadata"]["search_profile"] = trace
        emit(payload, human=_envelope_human(env))
        if trace is not None and not is_json():
            from potpie.cli.ui.format import print_human_block

            typer.echo()
            print_human_block(_profile_human(trace))


def run_record(
    *,
    type: str,
    summary: str,
    detail: list[str] | None,
    scope: str | None,
    pot: str | None,
    client_for: ClientFor | None = None,
) -> None:
    """The whole ``record`` command for already-parsed arguments."""
    client_for = client_for or get_engine_client
    with contract():
        # Refused before the pot is resolved: this command writes, and a
        # blank type or summary is a durable row nothing can retrieve.
        type = require_text(type, argument="--type", example="--type fix")
        type = _require_record_type(type)
        summary = require_text(
            summary,
            argument="--summary",
            example="--summary 'retries need a jittered backoff'",
        )
        receipt = run_engine_operation(
            client_for(pot).record(
                EngineRecordRequest(
                    record_type=type,
                    summary=summary,
                    details=parse_detail_pairs(detail),
                    scope=parse_scope_pairs(scope),
                )
            )
        )
        if receipt.accepted:
            # Gated on the receipt like the exit code: a "command succeeded"
            # event for a refused write would be a false success.
            capture_record_succeeded(item_count=receipt.mutations_applied)
        # ``accepted`` and ``detail`` say whether the write landed; without
        # them a refused record read like a stored one.
        emit(record_payload(receipt), human=_record_human(receipt))
        if not receipt.accepted:
            raise typer.Exit(code=EXIT_VALIDATION)


def register(root: typer.Typer) -> None:
    @root.command()
    def resolve(
        task: str = typer.Argument(..., help="The task to pull context for."),
        intent: str = typer.Option(None, "--intent", help=_RESOLVE_INTENT_HELP),
        include: str = typer.Option(None, "--include", help=_INCLUDE_HELP),
        mode: str = typer.Option("fast", "--mode", help=_MODE_HELP),
        limit: int = typer.Option(12, "--limit", help=_LIMIT_HELP),
        pot: str = typer.Option(None, "--pot"),
    ) -> None:
        """context_resolve — a bounded context wrap for a task."""
        run_resolve(
            task=task, intent=intent, include=include, mode=mode, limit=limit, pot=pot
        )

    @root.command()
    def search(
        query: str = typer.Argument(..., help="A known phrase or entity to look up."),
        include: str = typer.Option(None, "--include", help=_INCLUDE_HELP),
        intent: str = typer.Option(
            None,
            "--intent",
            help=(
                "Narrow the search to one intent's families; acronym questions "
                f"infer the definition intent when omitted. {_INTENT_HELP}"
            ),
        ),
        limit: int = typer.Option(12, "--limit", help=_LIMIT_HELP),
        scope: str = typer.Option(
            None,
            "--scope",
            help="Reader scope, e.g. service:checkout. Document scope requires --include resources.",
        ),
        profile: bool = typer.Option(
            False,
            "--profile",
            help="Trace readers, hops, retrieval statements, row counts and timings. --json includes query templates.",
        ),
        profile_plan: int | None = typer.Option(
            None,
            "--profile-plan",
            metavar="N",
            help="Get a DB plan for statement #N in this search (implies --profile). Replays one FalkorDB read; SQLite only explains. Local pots only.",
        ),
        pot: str = typer.Option(None, "--pot"),
    ) -> None:
        """context_search — narrow follow-up lookup."""
        run_search(
            query=query,
            include=include,
            intent=intent,
            limit=limit,
            scope=scope,
            profile=profile,
            profile_plan=profile_plan,
            pot=pot,
        )

    @root.command()
    def record(
        type: str = typer.Option(..., "--type", help=_TYPE_HELP),
        summary: str = typer.Option(..., "--summary"),
        detail: list[str] = typer.Option(None, "--detail", help=_DETAIL_HELP),
        scope: str = typer.Option(
            None, "--scope", help="key:value scope, e.g. service:inventory-svc"
        ),
        pot: str = typer.Option(None, "--pot"),
    ) -> None:
        """context_record — write a durable project learning.

        Structured types (fix, bug_pattern, decision, preference, policy,
        verification) validate their required ``--detail`` keys and surface
        through a dedicated reader; free-form types store the summary plus any
        details as a note. ``--type`` help lists every accepted value.
        """
        run_record(type=type, summary=summary, detail=detail, scope=scope, pot=pot)


def _require_record_type(value: str) -> str:
    """The canonical record type, or a refusal that shows how to fix it.

    Case is folded quietly (``Fix`` is ``fix``). Anything else is refused before
    a pot is resolved, with the closest valid types and one corrected command
    carrying the required ``--detail`` keys; nothing is written.
    """
    cleaned = canonical_choice(value, PUBLIC_RECORD_TYPES)
    if cleaned is not None:
        return cleaned
    cleaned = value.strip().lower()
    candidates = list(close_candidates(cleaned, PUBLIC_RECORD_TYPES))
    suggested = candidates[0] if candidates else "fix"
    details = " ".join(
        f"--detail {key}=<{key}>" for key in REQUIRED_DETAIL_KEYS.get(suggested, ())
    )
    template = f"potpie record --type {suggested} --summary '<summary>'"
    if details:
        template += f" {details}"
    fail(
        code="validation_error",
        message=f"unknown --type {value!r}.",
        detail={
            "argument": "--type",
            "requested": value,
            "candidates": candidates,
            "structured_types": list(_STRUCTURED_TYPES),
            "free_form_types": list(_FREE_FORM_TYPES),
            "corrected_template": template,
        },
        next_action=f"use one of: {', '.join(candidates) or 'fix'} — e.g. {template}",
    )


__all__ = ["register", "run_record", "run_resolve", "run_search"]
