"""Atomic FalkorDB mutation batches using one guarded GRAPH.QUERY."""

from __future__ import annotations

import json
import re
import threading
import weakref
from copy import deepcopy
from datetime import datetime, timezone

from falkordb import QueryResult
from potpie_context_engine.core.definition import DEFAULT_GRAPH_DEFINITION
from potpie_context_engine.core.errors import (
    GraphMutationVersionConflict,
    GraphWriteContention,
)
from potpie_context_engine.core.mutation_execution import (
    MutationPersistenceError,
    batch_has_work,
)
from potpie_context_engine.core.ports.graph.mutation import (
    MutationExecutionLookup,
    MutationExecutionState,
)
from potpie_context_engine.core.reconciliation import MutationResult, MutationSummary
from potpie_context_engine.core.reconciliation_validation import (
    validate_mutation_batch,
)
from redis.exceptions import ResponseError, WatchError

from potpie_context_engine.adapters.outbound.graph._mutation_execution import (
    _mutation_result_to_dict,
    complete_execution,
    mutation_batch_fingerprint,
    validate_execution_replay,
    validate_new_preparation,
    validate_prepared_execution,
)
from potpie_context_engine.adapters.outbound.graph.apply_plan import _build_provenance
from potpie_context_engine.adapters.outbound.graph.cypher import (
    _LABEL_RE,
    _clean_entity_text,
    _coerce_props,
    coherent_entity_labels,
    compact_entity_summary,
)

from .falkordb_connection import (
    WATCH_ATTEMPTS,
    WatchedReads,
    transaction_client,
    watch_attempts,
    watch_backoff,
    watch_contention,
)
from .falkordb_receipts import RECEIPT_COLUMNS, decode_receipt
from .falkordb_revision import read_revision, revision_request

_STATE = "PotpieRevision"
_RECEIPT = "PotpieMutationReceipt"
_PARAMETER = re.compile(r"\$(\w+)")


class _PotLock:
    __slots__ = ("lock", "__weakref__")

    def __init__(self) -> None:
        self.lock = threading.Lock()


# Writers to one pot in this process take turns: racing would only make all
# but one of them lose its WATCH and start over. Other processes still race.
_POT_LOCKS: weakref.WeakValueDictionary[tuple[str, str], _PotLock] = (
    weakref.WeakValueDictionary()
)
_POT_LOCKS_GUARD = threading.Lock()


def _pot_lock(graph, pot_id: str) -> _PotLock:
    with _POT_LOCKS_GUARD:
        key = (graph.name, pot_id)
        held = _POT_LOCKS.get(key)
        if held is None:
            held = _POT_LOCKS[key] = _PotLock()
        return held


def _rows(graph, response):
    return QueryResult(graph, response).result_set


def current_version(graph, pot_id: str) -> int:
    version = read_revision(graph, pot_id).version
    return version if version is not None else 0


def _ensure_state(graph, pot_id: str) -> None:
    # FalkorDB's MERGE lookup can run before the write lock is acquired.
    # Guard even bootstrap; otherwise two fresh-pot writers can create two
    # revision nodes before either begins its mutation transaction.
    for _ in watch_attempts("revision bootstrap"):
        with transaction_client(graph).pipeline() as pipe:
            try:
                pipe.watch(graph.name)
                if read_revision(graph, pot_id, pipe).version is not None:
                    return
                pipe.multi()
                pipe.execute_command(
                    "GRAPH.QUERY",
                    graph.name,
                    graph._build_params_header({"pot": pot_id})
                    + f"CREATE (v:{_STATE} {{pot_id:$pot,version:0}})",
                    "--compact",
                )
                pipe.execute()
                return
            except WatchError:
                continue


def reset_pot(graph, pot_id: str, *, mutation_id: str | None = None) -> dict:
    """Internal writer compatibility entry into the canonical mutation boundary."""
    import uuid
    from potpie_context_engine.core.graph_mutations import ProvenanceContext
    from potpie_context_engine.core.reconciliation import MutationBatch

    result = apply_atomic(
        graph,
        MutationBatch(reset_pot=True),
        expected_pot_id=pot_id,
        expected_version=None,
        provenance_context=ProvenanceContext(
            mutation_id=mutation_id or uuid.uuid4().hex
        ),
    )
    if result.execution is None:
        # A replay of a reset stored before execution metadata existed.
        raise MutationPersistenceError("reset receipt has no execution metadata")
    return {
        "ok": result.ok,
        **result.administrative_summary,
        "version": result.execution.version_after,
        "mutation_id": result.mutation_id,
        "execution": result.execution.to_dict(),
    }


def lookup_execution(graph, plan, *, expected_pot_id, mutation_id):
    fingerprint = mutation_batch_fingerprint(plan)
    applied = read_revision(graph, expected_pot_id, mutation_id=mutation_id).execution(
        mutation_id, fingerprint
    )
    return MutationExecutionLookup(
        MutationExecutionState.completed.value
        if applied is not None
        else MutationExecutionState.absent.value,
        mutation_id,
        fingerprint,
        result=applied,
    )


def _entity_groups(plan, *, pot_id, provenance, definition):
    """One parameter row per entity upsert, and the rows each statement writes.

    Upserts that set the same labels share one ``UNWIND`` statement. A batch
    that names a key twice keeps its statements in the batch's own order, so
    the later upsert still wins.
    """
    prov = provenance.to_properties()
    rows, groups = [], []
    keys = [item.entity_key for item in plan.entity_upserts]
    ordered = len(keys) != len(set(keys))
    by_shape: dict = {}
    for item in plan.entity_upserts:
        # SET e+=props must never move the node it matched by (pot, key).
        identity = {"group_id": pot_id, "entity_key": item.entity_key}
        if item.preserve_labels:
            shape = None
            row = {
                "key": item.entity_key,
                "props": _coerce_props({**item.properties, **prov, **identity}),
            }
        else:
            labels = coherent_entity_labels(
                item.entity_key,
                item.labels,
                entity_types=definition.entity_types,
            )
            if not all(_LABEL_RE.fullmatch(label) for label in labels):
                raise MutationPersistenceError(f"unsafe entity label in {labels!r}")
            label_text = ":".join(sorted(set(labels)))
            stale = sorted(set(definition.entity_types) - set(labels))
            shape = (label_text, f"REMOVE e:{':'.join(stale)} " if stale else "")
            raw = dict(item.properties)
            authored_name = _clean_entity_text(raw.pop("name", None))
            raw.update(prov)
            raw.update(identity)
            raw["provenance_source_event"] = provenance.source_event_id
            summary = compact_entity_summary(
                raw.pop("summary", None),
                raw.get("description"),
                raw.get("title"),
                authored_name,
            )
            description = _clean_entity_text(raw.pop("description", None)) or summary
            row = {
                "key": item.entity_key,
                "props": _coerce_props(raw),
                "name": authored_name,
                "summary": summary,
                "description": description,
            }
        rows.append(row)
        if ordered and groups and groups[-1][0] == shape:
            groups[-1][1].append(row)
        elif ordered or shape not in by_shape:
            groups.append((shape, [row]))
            by_shape[shape] = groups[-1][1]
        else:
            by_shape[shape].append(row)
    return rows, groups


def _authored(prop: str) -> str:
    return (
        f"e.{prop}=CASE WHEN row.{prop}<>'' THEN row.{prop} "
        f"WHEN coalesce(e.{prop},'')='' THEN key ELSE e.{prop} END"
    )


def _compile(
    plan,
    *,
    pot_id,
    expected,
    mutation_id,
    fingerprint,
    provenance,
    provenance_context,
    receipt_batch,
    definition,
    embedder=None,
):
    params = {
        "pot": pot_id,
        "expected": expected,
        "mid": mutation_id,
        "fingerprint": fingerprint,
        "now": datetime.now(timezone.utc).isoformat(),
    }
    clauses = [
        f"MATCH (v:{_STATE} {{pot_id:$pot}}) "
        f"OPTIONAL MATCH (prior:{_RECEIPT} {{pot_id:$pot,mutation_id:$mid}}) "
        "WITH v,prior WHERE v.version=$expected AND prior IS NULL"
    ]
    # Journal capture reads the rows by upsert position; the query reads them
    # grouped into one statement per label set.
    params["entity_rows"], groups = _entity_groups(
        plan, pot_id=pot_id, provenance=provenance, definition=definition
    )
    for i, (shape, rows) in enumerate(groups):
        params[f"eg{i}"] = rows
        if shape is None:
            clauses.append(
                f"CALL {{ WITH v UNWIND $eg{i} AS row WITH row, row.key AS key "
                "MATCH (e:Entity {group_id:$pot,entity_key:key}) "
                f"SET e+=row.props RETURN count(e) AS ec{i} }}"
            )
            continue
        label_text, remove_text = shape
        clauses.append(
            f"CALL {{ WITH v UNWIND $eg{i} AS row WITH row, row.key AS key "
            "MERGE (e:Entity {group_id:$pot,entity_key:key}) "
            "ON CREATE SET e.created_at=timestamp() SET e+=row.props "
            f"SET {_authored('name')}, {_authored('summary')}, "
            f"{_authored('description')} "
            f"{remove_text}"
            f"SET e:{label_text} RETURN count(e) AS ec{i} }}"
        )
    from .falkordb_claims import publication_clauses

    clauses.extend(publication_clauses())
    result = complete_execution(
        MutationResult(
            True,
            mutation_id,
            MutationSummary(
                len(plan.entity_upserts),
                len(plan.edge_upserts),
                len(plan.edge_deletes),
                len(plan.invalidations),
            ),
            downgrades=list(plan.ontology_downgrades),
        ),
        receipt_batch,
        pot_id=pot_id,
        version_before=expected,
        provenance=provenance_context,
        applied_at=datetime.fromisoformat(params["now"]),
    )
    params["payload"] = json.dumps(_mutation_result_to_dict(result), sort_keys=True)
    params["advance"] = int(batch_has_work(receipt_batch))
    entity_expr = "+".join(f"ec{i}" for i in range(len(groups))) or "0"
    edge_expr = "$claim_edges"
    delete_expr = "$claim_deletes"
    invalid_expr = "$claim_invalidations"
    record_expr = "$claim_affected"
    clauses += [
        "SET v.version=v.version+$advance",
        (
            f"CREATE (receipt:{_RECEIPT} {{pot_id:$pot,mutation_id:$mid,fingerprint:$fingerprint,payload:$payload,"
            f"entities:{entity_expr},edges:{edge_expr},deletes:{delete_expr},invalidations:{invalid_expr},"
            f"affected_claim_record_ids:{record_expr}}})"
        ),
        f"RETURN v.version,{RECEIPT_COLUMNS.replace('r.', 'receipt.')}",
    ]
    return (
        " ".join(clauses),
        params,
        result,
    )


def _queue_is_full(exc: ResponseError) -> bool:
    """FalkorDB refused a query, without running it, because its queue is full."""
    return "max pending queries" in str(exc).lower()


def apply_atomic(
    graph,
    plan,
    *,
    expected_pot_id,
    expected_version,
    provenance_context,
    definition=DEFAULT_GRAPH_DEFINITION,
    reconciliation_config=None,
    embedder=None,
):
    """Apply ``plan`` to the pot at ``expected_version``, or at whichever
    revision the pot is at when ``expected_version`` is None."""
    validate_prepared_execution(
        plan,
        pot_id=expected_pot_id,
        mutation_id=provenance_context.mutation_id,
        provenance=provenance_context,
    )
    # Claim vectors by card, so an attempt that lost its WATCH is not embedded
    # again.
    embeddings: dict = {}
    held = _pot_lock(graph, expected_pot_id)
    with held.lock:
        queue_full: ResponseError | None = None
        for attempt in range(WATCH_ATTEMPTS):
            queue_full = None
            try:
                return _apply_watched(
                    graph,
                    plan,
                    expected_pot_id=expected_pot_id,
                    expected_version=expected_version,
                    provenance_context=provenance_context,
                    definition=definition,
                    reconciliation_config=reconciliation_config,
                    embedder=embedder,
                    embeddings=embeddings,
                )
            except WatchError:
                # Re-read authoritative receipt before deciding whether this
                # writer lost a revision race or is replaying the concurrent
                # winner.
                pass
            except ResponseError as exc:
                if not _queue_is_full(exc):
                    raise
                queue_full = exc
            # Writers in other processes back off for a random, growing time
            # so they stop colliding with each other.
            watch_backoff(attempt)
    if queue_full is not None:
        # The server was too busy every time; no other writer won.
        raise queue_full
    # A moved revision fails inside the bracket, so every attempt lost a race.
    raise watch_contention("graph mutation")


def _plan_reads(plan, pot_id):
    """The reads an ordinary batch makes before it has read anything."""
    if plan.reset_pot or plan.snapshot_import is not None:
        return []
    from .falkordb_claim_candidates import candidate_requests
    from .falkordb_claims import endpoint_request
    from .falkordb_inventory import touched_entities_request, unlabeled_key_requests

    return [
        touched_entities_request(plan, pot_id=pot_id),
        *unlabeled_key_requests(plan),
        *candidate_requests(plan, pot_id),
        endpoint_request(plan, pot_id),
    ]


def _apply_watched(
    graph,
    plan,
    *,
    expected_pot_id,
    expected_version,
    provenance_context,
    definition,
    reconciliation_config,
    embedder,
    embeddings,
):
    fingerprint = mutation_batch_fingerprint(plan)
    receipt_batch = plan
    plan = deepcopy(plan)
    from .falkordb_admin import validate_administration

    mutation_id = provenance_context.mutation_id
    pipe = transaction_client(graph).pipeline()
    reads = WatchedReads(graph)
    try:
        pipe.watch(graph.name)
        # The batch's first reads travel with the revision read.
        from .falkordb_text_tokens import text_tokens_request, text_tokens_state

        reads.prefetch(
            [
                revision_request(expected_pot_id, mutation_id=mutation_id),
                text_tokens_request(expected_pot_id),
                *_plan_reads(plan, expected_pot_id),
            ]
        )
        revision = read_revision(graph, expected_pot_id, reads, mutation_id=mutation_id)
        current = revision.version if revision.version is not None else 0
        result = revision.execution(mutation_id, fingerprint)
        if result is not None:
            validate_execution_replay(result, provenance=provenance_context)
            return result
        validate_new_preparation(provenance_context)
        prepared = provenance_context.prepared
        if prepared is not None and prepared.expected_version != current:
            raise GraphMutationVersionConflict(
                expected=prepared.expected_version, current=current
            )
        if expected_version is None:
            expected_version = int(current)
        elif int(current) != expected_version:
            raise GraphMutationVersionConflict(
                expected=expected_version, current=int(current)
            )
        graph_updated_at = datetime.now(timezone.utc)
        validate_mutation_batch(
            plan,
            expected_pot_id,
            definition=definition,
            config=reconciliation_config,
            anchor=prepared.prepared_at if prepared else graph_updated_at,
            provenance=provenance_context,
        )
        validate_administration(plan)
        if revision.version is None:
            _ensure_state(graph, expected_pot_id)
            # Bootstrap itself changed the watched key. Start a fresh bracket
            # before resolving candidates or publishing the first receipt.
            raise WatchError("native revision bootstrapped")
        from potpie_context_engine.core.graph_journal import decode_journal

        from .falkordb_journal import FalkorJournal, touched_record_requests

        state = (
            decode_journal(json.loads(revision.journal)) if revision.journal else None
        )
        # Read inside the WATCH: a write that saw the switch off cannot
        # publish after it was turned on.
        text_tokens = text_tokens_state(graph, expected_pot_id, reads) is not None
        if plan.reset_pot or plan.snapshot_import is not None:
            from potpie_context_engine.core.graph_journal import JournalError
            from .falkordb_admin import compile_administration

            if text_tokens:
                raise MutationPersistenceError(
                    "reset/snapshot import is unsupported while the pot's "
                    "exact-text token index is enabled"
                )
            if state is not None:
                raise JournalError(
                    "reset/snapshot import is unsupported while journal capture is active"
                )
            query, params, result = compile_administration(
                graph,
                reads,
                plan,
                pot_id=expected_pot_id,
                expected=expected_version,
                provenance_context=provenance_context,
            )
        else:
            from .falkordb_inventory import prepare_entities, validate_final_aliases

            # Validation can rewrite keys; this sends only reads that changed.
            reads.prefetch(_plan_reads(plan, expected_pot_id))
            inventory = prepare_entities(
                graph, reads, plan, pot_id=expected_pot_id, mutation_id=mutation_id
            )
            provenance = _build_provenance(
                plan,
                pot_id=expected_pot_id,
                mutation_id=mutation_id,
                context=provenance_context,
                graph_updated_at=graph_updated_at,
            )
            from .falkordb_claim_candidates import prepare_native_claims

            original_claims, final_rows = prepare_native_claims(
                graph,
                reads,
                plan,
                pot_id=expected_pot_id,
                mutation_id=mutation_id,
                provenance=provenance,
                definition=definition,
            )
            query, params, result = _compile(
                plan,
                pot_id=expected_pot_id,
                expected=expected_version,
                mutation_id=mutation_id,
                fingerprint=fingerprint,
                provenance=provenance,
                provenance_context=provenance_context,
                receipt_batch=receipt_batch,
                definition=definition,
                embedder=embedder,
            )
            from .falkordb_claims import encode_native_claims

            encode_native_claims(
                graph,
                reads,
                plan,
                params,
                provenance,
                embedder,
                original_claims,
                final_rows,
                embeddings=embeddings,
                # Journal capture reads these records next.
                more_reads=(
                    lambda writes: touched_record_requests(
                        expected_pot_id, plan, writes
                    )
                )
                if state is not None
                else None,
                # Journal publication derives them from its own after-state.
                text_tokens=text_tokens and state is None,
            )
            from .falkordb_inventory import touched_claims

            validate_final_aliases(
                [
                    *inventory,
                    *touched_claims(original_claims, pot_id=expected_pot_id),
                ],
                plan,
                params["claim_writes"],
                pot_id=expected_pot_id,
            )
            params["journal_generated_event"] = (
                plan.event_ref is None and provenance_context.source_event_id is None
            )
            params["journal_generated_valid_from"] = (
                provenance_context.event_occurred_at is None
            )
            if state is not None:
                return FalkorJournal(lambda _pot: graph, definition).apply(
                    plan,
                    pipe=pipe,
                    reads=reads,
                    state=state,
                    params=params,
                    fingerprint=fingerprint,
                    actor=provenance_context.actor_user_id or "system",
                    provenance_context=provenance_context,
                    receipt_batch=receipt_batch,
                    text_tokens=text_tokens,
                )
            # Journal capture read more of ``params`` than the query binds.
            used = set(_PARAMETER.findall(query))
            params = {name: value for name, value in params.items() if name in used}
        pipe.multi()
        pipe.execute_command(
            "GRAPH.QUERY",
            graph.name,
            graph._build_params_header(params) + query,
            "--compact",
        )
        try:
            responses = pipe.execute()
        except ResponseError as exc:
            from .falkordb_claims import CLAIM_COUNT_MISMATCH

            if CLAIM_COUNT_MISMATCH not in str(exc):
                raise
            raise MutationPersistenceError(
                "native claim writes did not match the planned claims"
            ) from exc
        rows = _rows(graph, responses[0])
        if len(rows) != 1:
            raise MutationPersistenceError(
                "native execution guard did not publish exactly once"
            )
        return decode_receipt(
            rows[0][1:],
            pot_id=expected_pot_id,
            mutation_id=mutation_id,
            fingerprint=fingerprint,
        )
    except GraphWriteContention:
        # Bootstrap spent its own retry budget; another bracket would only
        # start a fresh one.
        raise
    except Exception:
        if pipe.watching:
            # A policy failure can precede EXEC after a concurrent writer
            # changed the reads. Surface it only for a still-current bracket;
            # otherwise EXEC raises WatchError and the caller resolves again.
            pipe.multi()
            pipe.ping()
            pipe.execute()
        raise
    finally:
        pipe.reset()
