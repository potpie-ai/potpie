"""Text an agent reads for ``resolve``, ``search`` and ``record`` results.

Kept apart from the command module so a process that only prints a result
loads none of the command framework.
"""

from __future__ import annotations

import json
from collections.abc import Mapping


def record_payload(receipt) -> dict[str, object]:
    """What ``record --json`` prints for a receipt."""
    return {
        "accepted": receipt.accepted,
        "status": receipt.status,
        "record_id": receipt.record_id,
        "mutations_applied": receipt.mutations_applied,
        "detail": receipt.detail,
    }


def record_human(receipt) -> str:
    line = (
        f"{receipt.status}: {receipt.record_id} ({receipt.mutations_applied} mutations)"
    )
    return f"{line}\n  ! {receipt.detail}" if receipt.detail else line


# Both read commands emit ``AgentEnvelope.to_dict()`` rather than a payload
# assembled here: a hand-rolled copy dropped ``candidate_key`` (what an agent
# dedupes on), ``coverage_status``, ``breakdown``, ``candidate_pool``, ``as_of``
# and ``metadata``. Serialisation belongs to the shape, once.

# Human lines shown before the ``+N more`` footer takes over.
_HUMAN_ITEM_LIMIT = 10


def profile_human(trace: Mapping) -> str:
    lines = [
        f"Search profile ({trace['backend']}): {trace['duration_ms']:.2f} ms engine wall, "
        f"{trace['statement_count']} retrieval statements"
    ]
    depths = {None: 0}
    metrics = {
        "frontier": "frontier",
        "next_frontier": "next",
        "new_edges": "new",
        "duplicates": "duplicates",
        "rows_returned": "rows",
        "rows_after_filter": "eligible",
        "rows_kept": "kept",
        "candidates": "candidates",
        "returned": "returned",
    }
    for span in trace["spans"]:
        depth = depths[span["id"]] = depths[span["parent_id"]] + 1
        name = span["name"]
        label = span.get("family", name)
        if name == "hop":
            label = f"hop {span['hop']} ({span['direction']})"
        elif name == "statement":
            label = f"{span['system']}.{span['operation']}"
            if "statement_number" in span:
                label = f"#{span['statement_number']} {label}"
        elif name == "claim_lookup":
            filters = span["filters"]
            if "subject_key_in" in filters:
                label = "outgoing lookup"
            elif "object_key_in" in filters:
                label = "incoming lookup"
            elif "claim_key_in" in filters and "fact_query" in filters:
                label = "rescore claims"
            else:
                label = "claim lookup"
        detail = [span["match_mode"]] if "match_mode" in span else []
        detail.extend(
            f"{short}={span[key]:,}" for key, short in metrics.items() if key in span
        )
        if "db_ms" in span:
            detail.append(f"db={span['db_ms']:.3f} ms")
        if "fallback_reason" in span:
            detail.append(f"fallback={span['fallback_reason']}")
        if span.get("error"):
            detail.append("error")
        lines.append(
            f"{'  ' * depth}{label}  {span['duration_ms']:.2f} ms  {' '.join(detail)}".rstrip()
        )
    if trace["dropped_spans"]:
        lines.append(
            f"  … {trace['dropped_spans']} spans omitted; statement count includes them"
        )
    lines.append(
        "  Times are nested. Use --json for parameterized statements and filter shapes."
    )
    plan = trace.get("db_plan")
    if plan:
        title = f"  DB plan for #{plan['statement_number']}"
        if "system" in plan:
            title += f" {plan['system']}.{plan['operation']}"
        if plan["status"] == "ok":
            source = (
                "actual replay"
                if plan["kind"] == "replayed_actual"
                else "estimated, no replay"
            )
            lines.append(
                f"{title}: {source} ({plan['duration_ms']:.2f} ms outside search)"
            )
            for op in plan["operators"]:
                counts = (
                    f"  rows={op['rows']:,}  db={op['db_ms']:.3f} ms"
                    if "rows" in op
                    else ""
                )
                lines.append(f"    {'  ' * op['depth']}{op['operator']}{counts}")
            if plan["truncated"]:
                lines.append("    … remaining operators omitted")
        else:
            reasons = {
                "not_found": "this search did not issue that statement",
                "not_retained": "statement detail was truncated; no plan requested",
                "unsupported": "this read has no supported native plan",
                "statement_failed": "the original read failed; no plan requested",
                "unavailable": "the database did not return a usable plan",
            }
            lines.append(f"{title}: {reasons.get(plan['status'], plan['status'])}")
    elif any("statement_number" in s for s in trace["spans"]):
        lines.append(
            "  Use --profile-plan N to inspect one numbered statement on a local pot."
        )
    return "\n".join(lines)


def with_resource_rebuild_hint(env):
    """Add the command that resyncs a resource index that served stale hits.

    The engine says only that a rebuild is needed: the command must name the
    host this invocation reached, which only the CLI knows.
    """
    readers = dict((env.metadata or {}).get("readers") or {})
    reader = dict(readers.get("resources") or {})
    if not reader.get("stale_hits_dropped"):
        return env
    from dataclasses import replace

    from potpie.config.host_registry import suggested_ref

    reader["warnings"] = [
        *reader.get("warnings", ()),
        "Run 'potpie resource index rebuild --confirm --pot "
        f"{suggested_ref(env.pot_id)}' to resync.",
    ]
    readers["resources"] = reader
    return replace(env, metadata={**env.metadata, "readers": readers})


def envelope_human(env) -> str:
    """The envelope as lines an agent can act on without ``--json``.

    Each claim line carries the triple — ``subject PREDICATE object`` — and then
    the fact, because ``payload.fact`` alone is often only the evidence note.
    The cut is announced (``+N more``), and a claim that two families found is
    one line naming both.
    """
    # Loaded here: a JSON answer and a record receipt never need it.
    from potpie_context_engine.core.source_references import evidence_review_warnings

    metadata = dict(env.metadata or {})
    intent = env.intent
    if metadata.get("intent_source") == "inferred":
        intent = f"{intent} (inferred)"
    lines = [
        f"pot={env.pot_id} intent={intent} confidence={env.overall_confidence} "
        f"items={len(env.items)}"
    ]
    searched = metadata.get("searched_families") or ()
    if searched:
        lines.append(
            f"searched={', '.join(searched)} "
            f"match={metadata.get('match_status', 'unknown')}"
        )
    omitted = metadata.get("omitted_by_total_budget") or {}
    if any(omitted.values()):
        detail = ", ".join(
            f"{family} {count}" for family, count in omitted.items() if count
        )
        lines.append(
            f"  … total limit {metadata.get('total_result_budget')} omitted "
            f"{sum(omitted.values())} results ({detail})"
        )
    byte_omitted = metadata.get("omitted_by_output_budget") or {}
    if any(byte_omitted.values()) or metadata.get("omitted_fields_by_candidate"):
        lines.append(
            f"  … output budget {metadata.get('output_budget_bytes')} bytes; "
            f"omitted results={sum(byte_omitted.values())}; "
            f"bounded fields={len(metadata.get('omitted_fields_by_candidate') or {})}"
        )
    if metadata.get("more_results_available"):
        lines.append(
            "  … more results available; raise --limit or narrow the query or family"
        )
    if metadata.get("match_status") == "ambiguous_exact_match":
        repos = metadata.get("matching_repositories") or ()
        lines.append(
            f"  ! exact ID exists in multiple repositories: {', '.join(repos)}"
        )
    elif metadata.get("match_status") == "no_exact_match":
        exact = metadata.get("exact_identifier") or {}
        lines.append(
            f"  ! no exact match for {exact.get('display', 'the requested ID')}"
        )
    for family, reader in (metadata.get("readers") or {}).items():
        lines.extend(
            f"  ! [{family}] {warning}" for warning in reader.get("warnings", ())
        )
    shown = 0
    hidden = 0
    for includes, item in _dedupe_items(env.items):
        body = _item_body(item)
        if body is None:
            continue
        if shown >= _HUMAN_ITEM_LIMIT:
            hidden += 1
            continue
        lines.append(f"  • [{', '.join(includes)}] {body}")
        lines.extend(_resource_chunk_lines(item.payload))
        lines.extend(_human_detail_lines(item.payload))
        lines.extend(
            f"    ! {warning}" for warning in evidence_review_warnings(item.payload)
        )
        shown += 1
    if hidden:
        lines.append(f"  … +{hidden} more (use --json)")
    for unsup in env.unsupported_includes:
        lines.append(f"  ! {unsup.name}: {unsup.reason}")
    return "\n".join(lines)


def _resource_chunk_lines(payload) -> list[str]:
    """A resource hit's passage text and the one command that returns it whole."""
    if payload.get("kind") != "resource_chunk":
        return []
    lines: list[str] = []
    snippet = payload.get("snippet")
    if isinstance(snippet, str) and snippet.strip():
        lines.append(f"    {snippet.strip()}")
    if payload.get("fetch"):
        lines.append(f"    {payload['fetch']}")
    return lines


def _human_detail_lines(payload) -> list[str]:
    """Render the same bounded answer fields the JSON envelope carries."""
    details = payload.get("details")
    if not isinstance(details, Mapping):
        return []
    lines: list[str] = []
    for key, value in details.items():
        if value is None or value == "" or value == []:
            continue
        rendered = (
            json.dumps(value, ensure_ascii=False, sort_keys=True)
            if isinstance(value, (Mapping, list, tuple))
            else str(value)
        )
        lines.append(f"    {key}: {rendered}")
    if details.get("omitted"):
        lines.append(
            "    fetch_more: use the item's source refs or an exact graph "
            "neighborhood read for complete stored details"
        )
    follow_ups = payload.get("follow_up_commands")
    if isinstance(follow_ups, Mapping):
        for name, command in follow_ups.items():
            if command:
                lines.append(f"    {name}: {command}")
    return lines


def _dedupe_items(items) -> list[tuple[list[str], object]]:
    """Items in envelope order, one entry per claim, with every include that
    reached it. Keyed on ``claim_key`` (falling back to ``candidate_key``),
    which is what an agent dedupes on across calls too."""
    seen: dict[str, int] = {}
    out: list[tuple[list[str], object]] = []
    for item in items:
        payload = dict(item.payload)
        key = str(payload.get("claim_key") or item.candidate_key or "")
        if key and key in seen:
            includes = out[seen[key]][0]
            if item.include not in includes:
                includes.append(item.include)
            continue
        if key:
            seen[key] = len(out)
        out.append(([item.include], item))
    return out


def _item_body(item) -> str | None:
    """One line of substance for an item, or ``None`` when it has none."""
    payload = dict(item.payload)
    score = f"{float(item.score):.2f}"
    if payload.get("kind") == "code_match":
        where = payload.get("path") or ""
        if payload.get("line"):
            where += f":{payload['line']}"
            if payload.get("end_line"):
                where += f"-{payload['end_line']}"
        symbol = payload.get("symbol")
        snippet = _collapse_repeats(payload.get("snippet")) or ""
        label = f"{symbol}  {snippet}" if symbol else snippet
        return f"{where}  {label.strip()} ({score})".replace("  (", " (")
    if payload.get("kind") == "resource_chunk":
        where = "/".join(p for p in (payload.get("doc"), payload.get("section")) if p)
        label = payload.get("label") or payload.get("section_title") or ""
        head = " ".join(p for p in (where, payload.get("resource_id")) if p)
        if not head and not label:
            return None
        return f"{head} — {label} ({score})" if label else f"{head} ({score})"
    triple = _triple(payload)
    fact = _collapse_repeats(
        payload.get("fact") or payload.get("description") or payload.get("summary")
    )
    if not triple and not fact:
        return None
    truth = payload.get("truth")
    tail = f"({truth}, {score})" if truth else f"({score})"
    if triple and fact:
        return f"{triple} · {fact} {tail}"
    return f"{triple or fact} {tail}"


def _triple(payload: dict) -> str | None:
    subject = payload.get("subject_key")
    predicate = payload.get("predicate")
    obj = payload.get("object_key")
    if not (subject and predicate and obj):
        return None
    return f"{subject} {predicate} {obj}"


def _collapse_repeats(text) -> str | None:
    """``"X • X"`` → ``"X"``. A bug pattern recorded with the same text for its
    summary and symptom used to print the sentence twice."""
    if not isinstance(text, str) or not text.strip():
        return None
    parts = [p.strip() for p in text.split(" • ")]
    kept: list[str] = []
    for part in parts:
        if part and part not in kept:
            kept.append(part)
    return " • ".join(kept)


__all__ = [
    "envelope_human",
    "profile_human",
    "record_human",
    "record_payload",
]
