"""Query + memory commands: ``resolve`` / ``search`` / ``record``.

All three operations route through the context-bound ``EngineClient``.
These three (plus ``status``) are the four-tool agent contract; new use cases
become new ``--intent`` / ``--include`` / ``--type`` values, never new commands.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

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
    EngineClientError,
    activation_command_outcome,
    contract,
    emit,
    fail,
    get_engine_client,
    is_json,
    parse_scope_pairs,
    require_text,
    run_engine_operation,
    run_engine_outcome,
)
from potpie.cli.query_arguments import (
    canonical_choice,
    code_root_candidates,
    parse_detail_pairs,
    split_includes,
)
from potpie.cli.query_presenter import (
    envelope_human,
    profile_human,
    record_human,
    record_payload,
    with_resource_rebuild_hint,
)
from potpie.cli.telemetry.query_events import (
    capture_context_result as _capture_context_result,
)
from potpie.cli.telemetry.query_events import capture_record_succeeded

if TYPE_CHECKING:
    from potpie.runtime.fast_client import RecordedExchange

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


def _emit(payload: dict[str, Any], human: Callable[[], str]) -> None:
    """Emit a result, laying out its text only when text is what is printed.

    ``--json`` output must not fail on a result the text layout cannot draw.
    """
    emit(payload, human="" if is_json() else human())


#: Gives a command the engine client for a pot. The Typer commands pass
#: ``get_engine_client``; resuming a recorded exchange passes the client that
#: replays it (see ``resume_recorded``).
ClientFor = Callable[[str | None], Any]


def run_resolve(
    *,
    task: str,
    intent: str | None,
    include: str | None,
    mode: str,
    limit: int,
    pot: str | None,
    code: bool | None = None,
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
                        code=code,
                        code_roots=code_root_candidates(),
                    )
                )
            )
            env = with_resource_rebuild_hint(bound_agent_envelope(env))
        _capture_context_result(
            command="resolve",
            item_count=len(env.items),
            confidence=env.overall_confidence,
        )
        _emit(env.to_dict(), lambda: envelope_human(env))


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
    code: bool | None = None,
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
                        code=code,
                        code_roots=code_root_candidates(),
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
            env = with_resource_rebuild_hint(bound_agent_envelope(env))
        _capture_context_result(
            command="search",
            item_count=len(env.items),
            confidence=env.overall_confidence,
        )
        payload = env.to_dict()
        if trace is not None:
            payload["metadata"]["search_profile"] = trace
        _emit(payload, lambda: envelope_human(env))
        if trace is not None and not is_json():
            from potpie.cli.ui.format import print_human_block

            typer.echo()
            print_human_block(profile_human(trace))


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
        _emit(record_payload(receipt), lambda: record_human(receipt))
        if not receipt.accepted:
            raise typer.Exit(code=EXIT_VALIDATION)


_CODE_HELP = (
    "Also search the pot's code in this checkout (--code), or never (--no-code). "
    "Unset follows the search.code setting."
)


def register(root: typer.Typer) -> None:
    # ``potpie.cli.fast_path`` parses resolve, search and record itself, with
    # its own copy of their options and defaults. Add or change an option on
    # these commands there as well; its tests compare the two on random input.
    @root.command()
    def resolve(
        task: str = typer.Argument(..., help="The task to pull context for."),
        intent: str = typer.Option(None, "--intent", help=_RESOLVE_INTENT_HELP),
        include: str = typer.Option(None, "--include", help=_INCLUDE_HELP),
        mode: str = typer.Option("fast", "--mode", help=_MODE_HELP),
        limit: int = typer.Option(12, "--limit", help=_LIMIT_HELP),
        code: bool | None = typer.Option(None, "--code/--no-code", help=_CODE_HELP),
        pot: str = typer.Option(None, "--pot"),
    ) -> None:
        """context_resolve — a bounded context wrap for a task."""
        run_resolve(
            task=task,
            intent=intent,
            include=include,
            mode=mode,
            limit=limit,
            pot=pot,
            code=code,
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
        code: bool | None = typer.Option(None, "--code/--no-code", help=_CODE_HELP),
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
            code=code,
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


def resume_recorded(
    *,
    command: str,
    json_output: bool,
    verbose: bool,
    positional: str | None,
    options: Mapping[str, Any],
    exchange: RecordedExchange,
    started_at: float,
    telemetry: tuple[Any, Any] | None,
) -> int:
    """Finish a command whose operation the fast path already sent.

    The command runs as it always does, with one difference: its engine
    client answers from ``exchange`` and has no socket. So the result or the
    failure is decoded, reported, counted and turned into an exit code by the
    same code as any other invocation, and the operation is not sent again.
    A lost connection is reported as lost, with its outcome unknown.

    Two facts come from before the operation was sent, because that is when
    an ordinary invocation settles them: ``started_at``, from which durations
    are measured, and ``telemetry``, the ``(crash report, analytics)``
    settings the user's consent allowed then. ``None`` means no sink was
    enabled, so none is enabled now.
    """
    from potpie.cli.app import prepare_invocation
    from potpie.cli.commands._common import set_command_started_at
    from potpie.cli.telemetry import settings
    from potpie.cli.telemetry.context import bind_command_telemetry_context
    from potpie.runtime.protocol import ProtocolTransportError
    from potpie.runtime.recorded_transport import (
        RECORDED_REQUEST_MISMATCH,
        recorded_engine_client,
    )

    if telemetry is None:
        telemetry = (
            replace(settings.load_sentry_settings(), enabled=False),
            replace(settings.load_product_analytics_settings(), enabled=False),
        )
    prepare_invocation(
        json_output=json_output,
        verbose=verbose,
        bind_telemetry=lambda: bind_command_telemetry_context(
            command=command, subcommand=None, json_output=json_output
        ),
        telemetry=telemetry,
    )
    set_command_started_at(started_at)
    client = recorded_engine_client(exchange)

    def client_for(_pot: str | None) -> Any:
        handshake = run_engine_outcome(client.handshake())
        if not getattr(handshake, "ok", False):
            # The recorded handshake satisfied the fast client and not this
            # one. The operation went out all the same.
            raise EngineClientError(
                ProtocolTransportError(
                    code=RECORDED_REQUEST_MISMATCH,
                    message="the daemon was asked, but its answer cannot be verified",
                    details={"dispatched": True, "outcome_unknown": True},
                    recommended_next_action="inspect operation state before retrying",
                    retry_posture="unknown",
                )
            )
        return client

    pot = options.get("--pot")
    try:
        if command == "resolve":
            run_resolve(
                task=positional or "",
                intent=options.get("--intent"),
                include=options.get("--include"),
                mode=options.get("--mode", "fast"),
                limit=int(options.get("--limit", 12)),
                pot=pot,
                client_for=client_for,
            )
        elif command == "search":
            run_search(
                query=positional or "",
                include=options.get("--include"),
                intent=options.get("--intent"),
                limit=int(options.get("--limit", 12)),
                scope=options.get("--scope"),
                profile=False,
                profile_plan=None,
                pot=pot,
                client_for=client_for,
            )
        else:
            run_record(
                type=options.get("--type", ""),
                summary=options.get("--summary", ""),
                detail=options.get("--detail"),
                scope=options.get("--scope"),
                pot=pot,
                client_for=client_for,
            )
    except typer.Exit as exc:
        return int(exc.exit_code or 0)
    finally:
        set_command_started_at(None)
    return 0


__all__ = ["register", "resume_recorded", "run_record", "run_resolve", "run_search"]
