"""The request-local ObservabilityPort for an explicitly profiled search.

Only code-owned names, query templates, counts and timings belong here. Never
record parameters, a result row, exception text, or an entire reader metadata
map. The sink lives for one engine call; it installs no global exporter or DB
hooks. Once the detail budget is full we still count every statement attempt.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import fields
from functools import wraps
from hashlib import sha256
from itertools import islice
from time import perf_counter_ns
from typing import Any
from uuid import uuid4

from potpie_context_engine.core.ports.claim_query import ClaimQueryFilter
from potpie_context_engine.domain.ports.observability import (
    NoOpObservability,
    NoOpSpan,
    SPAN_KIND_INTERNAL,
    Span,
)

_MAX_SPANS = 128
_MAX_PLAN_OPERATORS = 64
_PlanReader = Callable[[], Iterable[dict[str, Any]]]
_OFF = nullcontext(None)
_PROFILE: ContextVar[SearchProfile | None] = ContextVar("search_profile", default=None)
_PARENT: ContextVar[_ProfileSpan | None] = ContextVar(
    "search_profile_parent", default=None
)


class _ProfileSpan(NoOpSpan):
    def __init__(self, row: dict[str, Any]) -> None:
        self.row = row

    def set_attribute(self, key: str, value: Any) -> None:
        self.row[key] = value

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        self.row.update(attributes)

    def set_error(self, message: str | None = None) -> None:
        self.row["error"] = True


class SearchProfile(NoOpObservability):
    def __init__(self, plan_statement: int | None) -> None:
        if plan_statement is not None and (
            type(plan_statement) is not int or plan_statement < 1
        ):
            raise ValueError("profile_plan must be a positive statement number")
        self.plan_statement = plan_statement
        self.plan_reader: tuple[str, _PlanReader] | None = None
        self.trace_id = uuid4().hex
        self.spans: list[dict[str, Any]] = []
        self.templates: dict[str, str] = {}
        self.statement_count = self.dropped = 0
        self.start = perf_counter_ns()

    @contextmanager
    def span(
        self,
        name: str,
        *,
        kind: str = SPAN_KIND_INTERNAL,
        attributes: Mapping[str, Any] | None = None,
        links: Sequence[str] | None = None,
    ) -> Iterator[Span]:
        if name == "statement":
            self.statement_count += 1
        parent = _PARENT.get()
        if len(self.spans) >= _MAX_SPANS:
            self.dropped += 1
            token = _PARENT.set(None)
            try:
                yield NoOpSpan()
            finally:
                _PARENT.reset(token)
            return
        start = perf_counter_ns()
        row = dict(
            id=len(self.spans) + 1,
            parent_id=parent.row["id"] if parent else None,
            name=name,
            start_ms=round((start - self.start) / 1e6, 3),
            **(attributes or {}),
        )
        if name == "statement":
            row["statement_number"] = self.statement_count
        self.spans.append(row)
        span = _ProfileSpan(row)
        token = _PARENT.set(span)
        try:
            yield span
        except BaseException:
            span.set_error()
            raise
        finally:
            row["duration_ms"] = round((perf_counter_ns() - start) / 1e6, 3)
            _PARENT.reset(token)

    def finish(self, backend: str) -> dict[str, Any]:
        report = dict(
            version=1,
            trace_id=self.trace_id,
            backend=backend,
            duration_ms=round((perf_counter_ns() - self.start) / 1e6, 3),
            statement_count=self.statement_count,
            dropped_spans=self.dropped,
            spans=self.spans,
            templates=self.templates,
        )
        # Freeze search time and counts before touching the DB again. The
        # reader closes over this invocation's live bindings, never the trace.
        if self.plan_statement is not None:
            report["db_plan"] = self._collect_plan(self.plan_statement)
        return report

    def _collect_plan(self, number: int) -> dict[str, Any]:
        plan: dict[str, Any] = {"statement_number": number}
        row = next((s for s in self.spans if s.get("statement_number") == number), None)
        if row is None:
            status = "not_retained" if number <= self.statement_count else "not_found"
            return {**plan, "status": status}
        plan.update(span_id=row["id"], system=row["system"], operation=row["operation"])
        if row.get("error"):
            return {**plan, "status": "statement_failed"}
        if self.plan_reader is None:
            return {**plan, "status": "unsupported"}
        plan["kind"], collect = self.plan_reader
        self.plan_reader = None
        start = perf_counter_ns()
        try:
            operators = list(islice(collect(), _MAX_PLAN_OPERATORS + 1))
            if operators:
                plan.update(
                    status="ok",
                    operators=operators[:_MAX_PLAN_OPERATORS],
                    truncated=len(operators) > _MAX_PLAN_OPERATORS,
                )
            else:
                plan["status"] = "unavailable"
        except Exception:
            # A driver error can echo the entire bound statement. Neither it
            # nor a missing native capability should cost the caller the answer.
            plan["status"] = "unavailable"
        plan["duration_ms"] = round((perf_counter_ns() - start) / 1e6, 3)
        return plan


@contextmanager
def capture_search(plan_statement: int | None = None) -> Iterator[SearchProfile]:
    profile = SearchProfile(plan_statement)
    token = _PROFILE.set(profile)
    parent = _PARENT.set(None)
    try:
        yield profile
    finally:
        _PARENT.reset(parent)
        _PROFILE.reset(token)


def search_span(name: str, **attributes: Any):
    profile = _PROFILE.get()
    return profile.span(name, attributes=attributes) if profile else _OFF


def annotate(**attributes: Any) -> None:
    if span := _PARENT.get():
        span.set_attributes(attributes)


def defer_plan(kind: str, collect: _PlanReader) -> None:
    """Offer a native plan from inside a successful, code-owned read only."""
    profile = _PROFILE.get()
    if profile is not None and profile.plan_statement is not None:
        span = _PARENT.get()
        if span and span.row.get("statement_number") == profile.plan_statement:
            profile.plan_reader = kind, collect


def statement(
    system: str,
    operation: str,
    template: str,
    *,
    bindings: Mapping[str, Any] | None = None,
    **attributes: Any,
):
    """Time one retrieval call, including fetch. Named bindings are for Cypher."""
    profile = _PROFILE.get()
    if profile is None:
        return _OFF
    if len(profile.spans) < _MAX_SPANS:
        template = template.strip()
        fingerprint = sha256(template.encode()).hexdigest()[:16]
        profile.templates[fingerprint] = template
        attributes["template_id"] = fingerprint
        if bindings is not None:
            # Adapters can pass a shared parameter map with Python-side filters.
            referenced = set(re.findall(r"\$(\w+)", template))
            attributes["bindings"] = {
                key: len(value) if isinstance(value, (list, tuple)) else True
                for key, value in bindings.items()
                if key in referenced and value is not None
            }
    return profile.span(
        "statement",
        kind="client",
        attributes={
            "system": system,
            "operation": operation,
            **attributes,
        },
    )


def _active_shape(values: Mapping[str, Any]) -> dict[str, bool | int]:
    """Code-owned names only; an active scalar is present, a list has a size."""
    return {
        key: len(value) if isinstance(value, (list, tuple)) else True
        for key, value in values.items()
        if value
    }


def profile_claim_lookup(method):
    """Link the adapter's filtered output to all its physical reads/fallbacks."""

    @wraps(method)
    def lookup(self, filter_: ClaimQueryFilter):
        profile = _PROFILE.get()
        if profile is None:
            return method(self, filter_)
        shape = _active_shape(
            {
                f.name: getattr(filter_, f.name)
                for f in fields(filter_)
                if f.name not in {"pot_id", "limit"}
            }
        )
        with profile.span(
            "claim_lookup", attributes={"filters": shape, "limit": filter_.limit}
        ) as span:
            rows = method(self, filter_)
            span.set_attribute("rows_kept", len(rows))
            return rows

    return lookup
