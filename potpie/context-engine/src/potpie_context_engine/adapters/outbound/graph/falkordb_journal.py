"""Guarded reads plus deterministic exact publication for FalkorDB.

All generated identities/timestamps and normalization are resolved before the
write while WATCH protects the graph key. The exact record changes, next HEAD,
and immutable receipt are published in ONE GRAPH.QUERY. No after-write capture.
"""

from __future__ import annotations

import json
import uuid
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone

from potpie_context_engine.core.graph_journal import (
    JournalCapability,
    JournalError,
    JournalLimits,
    JournalRecord,
    JournalState,
    ResourceGuard,
    decode_journal,
    journal_hash,
    journal_json,
)
from potpie_context_engine.core.journal_context import current_journal_context
from potpie_context_engine.core.journal_inverse import (
    plan_inverse,
    protocols_enabled_for,
    validate_state,
)
from potpie_context_engine.core.reconciliation import MutationResult, MutationSummary
from redis.exceptions import ResponseError, WatchError

from ._mutation_execution import (
    MutationExecutionReuseError,
    complete_execution,
)
from .claim_text_tokens import TEXT_TOKENS
from .falkordb_connection import transaction_client
from .falkordb_journal_publication import publish_query as _publish_query
from .falkordb_receipts import unpack_text

_STATE = "PotpieRevision"
_RECEIPT = "PotpieMutationReceipt"


def _read(graph, pipe, query, params, *, none_without_graph=False):
    from .falkordb_atomic import _rows

    # A graph key that does not exist yet answers every read with "empty key",
    # whether the read goes straight to the graph or through a watched pipeline.
    try:
        if pipe is None:
            return graph.ro_query(query, params=params).result_set
        return _rows(
            graph,
            pipe.execute_command(
                "GRAPH.RO_QUERY",
                graph.name,
                graph._build_params_header(params) + query,
                "--compact",
            ),
        )
    except ResponseError as exc:
        if "empty key" in str(exc).lower():
            return None if none_without_graph else []
        raise


def _state(graph, pot_id, pipe=None):
    rows = _read(
        graph,
        pipe,
        f"MATCH (v:{_STATE} {{pot_id:$pot}}) RETURN v.journal",
        {"pot": pot_id},
    )
    return decode_journal(json.loads(rows[0][0])) if rows and rows[0][0] else None


_ENTITY_RECORDS = (
    "MATCH (e:Entity {group_id:$pot}) WHERE e.entity_key IN $keys "
    "RETURN e.entity_key,labels(e),properties(e)"
)
# By physical identity, which the range indexes serve. The endpoints carry no
# label here: FalkorDB then plans one index scan per labeled node.
# One branch per alias, because FalkorDB 6 scans when a filter ORs them.
_CLAIM_RECORDS = " UNION ALL ".join(
    "MATCH (a)-[r:RELATES_TO {group_id:$pot}]->(b) "
    f"WHERE r.{name} IN $ids "
    "RETURN id(r) AS locator,a.entity_key AS source,b.entity_key AS target,"
    "properties(r) AS props,a.group_id=$pot AND b.group_id=$pot AND "
    "'Entity' IN labels(a) AND 'Entity' IN labels(b) AS in_pot"
    for name in ("record_id", "uuid")
)
# The whole pot, one window of node ids at a time, so no read outgrows
# FalkorDB's RESULTSET_SIZE however large the pot is.
_ENTITY_WINDOW = (
    "MATCH (e:Entity {group_id:$pot}) WHERE id(e)>=$first AND id(e)<$end "
    "RETURN e.entity_key,labels(e),properties(e)"
)
_CLAIM_WINDOW = (
    "MATCH (a:Entity {group_id:$pot})-[r:RELATES_TO {group_id:$pot}]->(b:Entity {group_id:$pot}) "
    "WHERE id(a)>=$first AND id(a)<$end "
    "RETURN a.entity_key,b.entity_key,properties(r)"
)
_WINDOW = 2000
_DEFAULT_RESULTSET_SIZE = 10_000


def _resultset_size(graph):
    """How many rows FalkorDB returns before truncating; None for no limit."""
    try:
        value = transaction_client(graph).execute_command(
            "GRAPH.CONFIG", "GET", "RESULTSET_SIZE"
        )[1]
    except Exception:  # noqa: BLE001 - an unreadable setting is the default
        return _DEFAULT_RESULTSET_SIZE
    return int(value) if int(value) > 0 else None


def result_limit(graph):
    """FalkorDB's RESULTSET_SIZE, None for no limit; raises when unreadable.

    A caller that must see every row cannot tell a whole read from a
    truncated one without it.
    """
    from potpie_context_engine.core.mutation_execution import (
        MutationPersistenceError,
    )

    try:
        value = int(
            transaction_client(graph).execute_command(
                "GRAPH.CONFIG", "GET", "RESULTSET_SIZE"
            )[1]
        )
    except Exception as exc:  # noqa: BLE001 - any failure is unknown
        raise MutationPersistenceError(
            f"FalkorDB's RESULTSET_SIZE could not be read ({exc}), so a whole "
            "read cannot be told from a truncated one"
        ) from exc
    return value if value > 0 else None


def read_whole(graph, pipe, query, params):
    """Rows of a ``query`` whose every UNION ALL branch returns one row.

    Each branch collects its rows into one list (``RETURN collect([...])``),
    and an aggregate answers with one row even when nothing matched, so a
    whole reply has one row per branch. ``RESULTSET_SIZE`` cuts rows, never a
    list inside one, so a reply with fewer rows was cut short; a write planned
    on it could miss a claim it must see, and is refused. The check reads the
    reply itself, so a limit changed while the write runs cannot fool it.
    """
    from potpie_context_engine.core.mutation_execution import (
        MutationPersistenceError,
    )

    rows = _read(graph, pipe, query, params, none_without_graph=True)
    if rows is None:  # the pot has no graph yet
        return []
    if len(rows) != query.count(" UNION ALL ") + 1:
        raise MutationPersistenceError(
            "FalkorDB's RESULTSET_SIZE cut a write's read short; raise "
            "RESULTSET_SIZE, then retry"
        )
    return [tuple(item) for row in rows for item in row[0]]


def _windows(graph, pipe, query, pot_id, *, last, limit):
    """Rows of ``query`` over node ids 0..``last``, in windows FalkorDB returns whole."""
    first, size = 0, _WINDOW
    while first <= last:
        rows = _read(
            graph, pipe, query, {"pot": pot_id, "first": first, "end": first + size}
        )
        if limit is not None and len(rows) >= limit:
            if size == 1:
                raise JournalError(
                    "one entity has more claims than FalkorDB's RESULTSET_SIZE returns"
                )
            size = max(1, size // 2)
            continue
        yield from rows
        first += size


def _records(graph, pot_id, pipe=None):
    """Every entity and claim record of the pot, for restores."""
    last = _read(graph, pipe, "MATCH (e:Entity) RETURN max(id(e))", {})
    last = last[0][0] if last and last[0][0] is not None else -1
    limit = _resultset_size(graph)
    return _decode_records(
        pot_id,
        list(_windows(graph, pipe, _ENTITY_WINDOW, pot_id, last=last, limit=limit)),
        list(_windows(graph, pipe, _CLAIM_WINDOW, pot_id, last=last, limit=limit)),
    )


def _touched_keys(plan, claim_writes):
    """Entity keys and claim identities whose records a batch can change."""
    keys = {item.entity_key for item in plan.entity_upserts}
    for write in claim_writes:
        keys.update((write["source"], write["target"]))
    return sorted(keys), sorted({write["record_id"] for write in claim_writes})


def touched_record_requests(pot_id, plan, claim_writes):
    """The reads :func:`touched_records` starts with."""
    keys, ids = _touched_keys(plan, claim_writes)
    return [
        (_ENTITY_RECORDS, {"pot": pot_id, "keys": keys}) if keys else None,
        (_CLAIM_RECORDS, {"pot": pot_id, "ids": ids}) if ids else None,
    ]


def touched_records(graph, pot_id, pipe, plan, claim_writes):
    """Before-images of the records a batch writes, and their endpoints.

    A batch changes only the entities it upserts and the claims its final
    writes name, so those are all the journal captures. Other claims of the
    same entities are untouched and are not read.
    """
    keys, ids = _touched_keys(plan, claim_writes)
    entity_request, claim_request = touched_record_requests(pot_id, plan, claim_writes)
    node_rows = _read(graph, pipe, *entity_request) if entity_request else []
    found = {}
    if claim_request:
        wanted = set(ids)
        for locator, source, target, props, in_pot in _read(
            graph, pipe, *claim_request
        ):
            identity = props.get("record_id")
            if identity is None:
                identity = props.get("uuid")
            if in_pot and identity in wanted:
                found[locator] = (source, target, props)
    edge_rows = list(found.values())
    missing = sorted({key for row in edge_rows for key in row[:2]} - set(keys))
    if missing:
        # A stored claim whose endpoints differ from the write's.
        node_rows = node_rows + _read(
            graph, pipe, _ENTITY_RECORDS, {"pot": pot_id, "keys": missing}
        )
    return _decode_records(pot_id, node_rows, edge_rows)


def _decode_records(pot_id, node_rows, edge_rows):
    records, entity_ids = {}, {}
    for key, labels, props in node_rows:
        record_id = props.get("record_id")
        if (
            not isinstance(record_id, str)
            or not record_id
            or record_id in records
            or key in entity_ids
        ):
            raise JournalError("missing or ambiguous entity record identity")
        entity_ids[key] = record_id
        records[record_id] = JournalRecord(
            record_id,
            pot_id,
            key,
            "entity",
            {
                "active": not props.get("retired", False),
                "labels": tuple(sorted(labels)),
                "properties": {k: v for k, v in props.items() if k != "retired"},
            },
        )
    for source, target, props in edge_rows:
        record_id = props.get("record_id")
        if not isinstance(record_id, str) or not record_id or record_id in records:
            raise JournalError("missing or ambiguous claim record identity")
        key = (
            props.get("claim_key")
            or f"{source}:{props.get('name')}:{target}:{props.get('source_ref')}"
        )
        records[record_id] = JournalRecord(
            record_id,
            pot_id,
            key,
            "claim",
            {
                "active": not props.get("retired", False),
                "predicate": props["name"],
                "subject_key": source,
                "object_key": target,
                "subject_record_id": entity_ids[source],
                "object_record_id": entity_ids[target],
                # Exact-text tokens are derived at publication, never history.
                "properties": {
                    k: v for k, v in props.items() if k not in ("retired", TEXT_TOKENS)
                },
            },
        )
    return records


def _props(record):
    return deepcopy(dict(record.fields["properties"]))


def _replace_props(record, props, **fields):
    return replace(record, fields={**record.fields, "properties": props, **fields})


def _effect_plan(before, plan, params, definition):
    """Evaluate the existing compiler's normalized parameters exactly once."""
    # Records are replaced, never edited, so unchanged ones are shared.
    after = dict(before)
    entities = {r.logical_key: r for r in after.values() if r.kind == "entity"}
    counts = MutationSummary()
    for item, row in zip(plan.entity_upserts, params["entity_rows"], strict=True):
        old = entities.get(item.entity_key)
        if item.preserve_labels and old is None:
            raise JournalError("entity projection target is missing or ambiguous")
        props = (
            _props(old)
            if old
            else {
                "uuid": uuid.uuid4().hex,
                "created_at": int(datetime.now(timezone.utc).timestamp() * 1000),
            }
        )
        record_id = old.record_id if old else row["props"]["record_id"]
        raw = dict(row["props"])
        active = old.fields.get("active", True) if old else True
        if "retired" in raw:
            retired = raw["retired"]
            active = retired is None or retired is False
        if params.get("journal_generated_event"):
            raw["execution_source_event_id"] = raw.pop("prov_source_event_id", None)
            raw.pop("provenance_source_event", None)
        if params.get("journal_generated_valid_from"):
            raw["execution_valid_from"] = raw.pop("prov_valid_from", None)
        for key, value in raw.items():
            if value is None:
                props.pop(key, None)
            else:
                props[key] = value
        for prop in ("name", "summary", "description"):
            if item.preserve_labels:
                continue
            value = row[prop]
            if value:
                props[prop] = value
            elif not props.get(prop):
                props[prop] = item.entity_key
        props.update(
            entity_key=item.entity_key, group_id=params["pot"], record_id=record_id
        )
        props.pop("retired", None)
        labels = set(old.fields["labels"] if old else ("Entity",))
        from .cypher import coherent_entity_labels

        if not item.preserve_labels:
            labels.difference_update(definition.entity_types)
            labels.update(
                coherent_entity_labels(
                    item.entity_key, item.labels, entity_types=definition.entity_types
                )
            )
        record = JournalRecord(
            record_id,
            params["pot"],
            item.entity_key,
            "entity",
            {"active": active, "labels": tuple(sorted(labels)), "properties": props},
        )
        after[record_id] = entities[item.entity_key] = record
        counts.entity_upserts_applied += 1

    # The watched native resolution is also the journal's exact after-state.
    # No semantic selectors or lifecycle choices are repeated during capture.
    for write in params["claim_writes"]:
        props = dict(write["props"])
        record_id = write["record_id"]
        source, target = write["source"], write["target"]
        a, b = entities[source], entities[target]
        after[record_id] = JournalRecord(
            record_id,
            params["pot"],
            props.get("claim_key")
            or f"{source}:{props['name']}:{target}:{props.get('source_ref')}",
            "claim",
            {
                "active": not props.get("retired", False),
                "predicate": props["name"],
                "subject_key": source,
                "object_key": target,
                "subject_record_id": a.record_id,
                "object_record_id": b.record_id,
                "properties": {
                    key: value
                    for key, value in props.items()
                    if value is not None and key != "retired"
                },
            },
        )
    counts.edge_upserts_applied = params["claim_edges"]
    counts.edge_deletes_applied = params["claim_deletes"]
    counts.invalidations_applied = params["claim_invalidations"]
    return after, counts


class FalkorJournal:
    def __init__(self, graphs, definition, *, profile="falkordb", resource_exists=None):
        """``graphs`` returns the graph that holds a pot."""
        self._graphs, self.definition, self.profile = graphs, definition, profile
        self.resource_exists = resource_exists

    def journal_state(self, pot_id):
        return _state(self._graphs(pot_id), pot_id)

    def journal_capability(self, pot_id):
        state = self.journal_state(pot_id)
        supported = self.profile == "falkordb"
        return JournalCapability(
            supported,
            bool(supported and state and state.rollback_enabled),
            supported,
            None if supported else "FalkorDBLite awaits its independent live gate",
        )

    def _execute(self, pipe, query, params, *, revision_checked=False):
        from .falkordb_atomic import _rows
        from .falkordb_revision import read_revision

        graph = self._graphs(params["pot"])
        # A batch has read and checked its revision earlier in the same
        # bracket. Other publications read it here: a restore only its own
        # receipt; rare administrative ones (activation, rollback toggles)
        # every receipt in the pot.
        revision = (
            None
            if revision_checked
            else read_revision(
                graph,
                params["pot"],
                pipe,
                mutation_id=params.get("mid"),
                complete="mid" not in params,
            )
        )
        if revision is not None and "mid" in params and "expected" not in params:
            from potpie_context_engine.core.mutation_execution import ExecutionMetadata
            from potpie_context_engine.core.reconciliation import (
                MutationResult,
                MutationSummary,
            )
            from ._mutation_execution import _mutation_result_to_dict

            before_version = revision.version or 0
            execution = ExecutionMetadata(
                params["pot"],
                datetime.now(timezone.utc),
                before_version,
                before_version + params["advance"],
                params["fingerprint"],
            )
            params["payload"] = json.dumps(
                _mutation_result_to_dict(
                    MutationResult(
                        ok=True,
                        mutation_id=params["mid"],
                        mutation_summary=MutationSummary(),
                        execution=execution,
                    )
                )
            )
        pipe.multi()
        pipe.execute_command(
            "GRAPH.QUERY",
            graph.name,
            graph._build_params_header(params) + query,
            "--compact",
        )
        try:
            rows = _rows(graph, pipe.execute()[0])
        except WatchError as exc:
            raise JournalError(
                "native journal publication guard changed", code="preview_stale"
            ) from exc
        except ResponseError as exc:
            from .falkordb_claims import CLAIM_COUNT_MISMATCH

            if CLAIM_COUNT_MISMATCH not in str(exc):
                raise
            raise JournalError(
                "native journal records did not match the planned records",
                code="record_count_mismatch",
            ) from exc
        if not rows:
            raise JournalError("native journal publication guard changed")

    def activate(self, *, pot_id, rollback_enabled=False, limits=None):
        if self.profile != "falkordb":
            raise JournalError(
                "this backend's journal capability has not passed its live gate"
            )
        from .falkordb_atomic import _ensure_state

        graph = self._graphs(pot_id)
        _ensure_state(graph, pot_id)
        with transaction_client(graph).pipeline() as pipe:
            pipe.watch(graph.name)
            existing = _state(graph, pot_id, pipe)
            if existing:
                return existing
            state = JournalState(
                pot_id,
                uuid.uuid4().hex,
                rollback_enabled=rollback_enabled,
                limits=limits or JournalLimits(),
            )
            from .falkordb_inventory import raw_inventory
            from potpie_context_engine.core.record_identity import (
                validate_alias_ownership,
            )
            from potpie_context_engine.core.record_identity import (
                validate_current_record,
            )

            records, _ = raw_inventory(graph, pot_id, pipe)
            try:
                validate_alias_ownership(records)
                keys = [record.key for record in records if record.kind == "entity"]
                if len(keys) != len(set(keys)):
                    raise ValueError("ambiguous entity logical identity")
                for record in records:
                    if not isinstance(
                        record.value("record_id"), str
                    ) or not record.value("record_id"):
                        raise ValueError("missing persistent record_id")
                    validate_current_record(record)
            except ValueError as exc:
                raise JournalError(f"invalid current native inventory: {exc}") from exc
            query = (
                f"MATCH (v:{_STATE} {{pot_id:$pot}}) WHERE v.journal IS NULL "
                "SET v.journal=$journal RETURN v.version"
            )
            self._execute(pipe, query, {"pot": pot_id, "journal": journal_json(state)})
            return state

    def set_rollback_enabled(self, *, pot_id, enabled):
        graph = self._graphs(pot_id)
        with transaction_client(graph).pipeline() as pipe:
            pipe.watch(graph.name)
            state = _state(graph, pot_id, pipe)
            if state is None:
                raise JournalError("journal is not active")
            updated = replace(state, rollback_enabled=enabled)
            self._execute(
                pipe,
                f"MATCH (v:{_STATE} {{pot_id:$pot}}) WHERE v.journal=$old "
                "SET v.journal=$next RETURN v.version",
                {
                    "pot": pot_id,
                    "old": journal_json(state),
                    "next": journal_json(updated),
                },
            )
            return updated

    def get_receipt(self, *, pot_id, commit_id):
        rows = _read(
            self._graphs(pot_id),
            None,
            f"MATCH (r:{_RECEIPT} {{pot_id:$pot,mutation_id:$mid}}) RETURN r.journal",
            {"pot": pot_id, "mid": commit_id},
        )
        if len(rows) > 1:
            raise JournalError("ambiguous native receipt")
        if not rows or not rows[0][0]:
            return None
        return decode_journal(json.loads(unpack_text(rows[0][0])))

    def read_receipts(self, *, pot_id, generation, after_sequence, limit=100):
        if not 1 <= limit <= 200:
            raise JournalError("receipt page size must be between 1 and 200")
        rows = _read(
            self._graphs(pot_id),
            None,
            f"MATCH (r:{_RECEIPT} {{pot_id:$pot,journal_generation:$generation}}) "
            "WHERE r.sequence>$after RETURN r.journal ORDER BY r.sequence LIMIT $limit",
            {
                "pot": pot_id,
                "generation": generation,
                "after": after_sequence,
                "limit": limit,
            },
        )
        return tuple(decode_journal(json.loads(unpack_text(row[0]))) for row in rows)

    def _target_receipts(self, state, target_id, mode):
        target = self.get_receipt(pot_id=state.pot_id, commit_id=target_id)
        if target is None:
            return ()
        if mode == "revert":
            return (target,)
        receipts, sequence = [target], target.sequence
        while sequence < state.sequence:
            page = self.read_receipts(
                pot_id=state.pot_id,
                generation=state.generation,
                after_sequence=sequence,
                limit=200,
            )
            if not page:
                break
            receipts.extend(page)
            sequence = page[-1].sequence
        return receipts

    def _receipt(self, state, before, after, **kwargs):
        # One shared capture policy across native profiles.
        from potpie_context_engine.core.journal_capture import capture_receipt

        return capture_receipt(state, before, after, **kwargs)

    def _require_write_guard(self, state):
        context = current_journal_context()
        if context.resource_operation_id and state.resource_guard is None:
            raise JournalError("resource operation no longer owns an active guard")
        if state.resource_guard and (
            context.resource_operation_id,
            context.resource_owner,
        ) != (state.resource_guard.operation_id, state.resource_guard.owner):
            raise JournalError("resource operation owns the pot write guard")

    def apply(
        self,
        plan,
        *,
        pipe,
        reads,
        state,
        params,
        fingerprint,
        actor,
        provenance_context,
        receipt_batch,
        text_tokens=False,
    ):
        """Publish a batch on ``pipe``, whose WATCH also covers ``reads``."""
        from potpie_context_engine.core.journal_capture import (
            capture_encoded_receipt,
        )

        self._require_write_guard(state)
        before = touched_records(
            self._graphs(state.pot_id),
            state.pot_id,
            reads,
            plan,
            params["claim_writes"],
        )
        after, summary = _effect_plan(before, plan, params, self.definition)
        receipt, encoded = capture_encoded_receipt(
            state,
            before,
            after,
            commit_id=params["mid"],
            fingerprint=fingerprint,
            actor=actor,
            message=plan.summary,
        )
        result = complete_execution(
            MutationResult(
                True, receipt.commit_id, summary, downgrades=plan.ontology_downgrades
            ),
            receipt_batch,
            pot_id=state.pot_id,
            version_before=params["expected"],
            provenance=provenance_context,
            applied_at=datetime.fromisoformat(params["now"]),
            record_ids=(
                key
                for key, value in after.items()
                if value.kind == "claim" and before.get(key) != value
            ),
        )
        query, values = _publish_query(
            before,
            after,
            state=state,
            receipt=receipt,
            result=summary,
            execution=result,
            journal=encoded,
            text_tokens=text_tokens,
        )
        try:
            self._execute(pipe, query, values, revision_checked=True)
        except JournalError as exc:
            # The batch executor re-reads its durable receipt after contention.
            # Public restore/resource operations retain their stale-preview error.
            if isinstance(exc.__cause__, WatchError):
                raise exc.__cause__
            if exc.code == "record_count_mismatch":
                from potpie_context_engine.core.mutation_execution import (
                    MutationPersistenceError,
                )

                raise MutationPersistenceError(
                    "native claim writes did not match the planned claims"
                ) from exc
            raise
        return result

    def plan_restore(self, *, pot_id, target_commit_id, expected_head, mode="revert"):
        graph = self._graphs(pot_id)
        with transaction_client(graph).pipeline() as pipe:
            pipe.watch(graph.name)
            state = _state(graph, pot_id, pipe)
            if state is None:
                raise JournalError("journal is not active")
            return self._plan(
                state,
                _records(graph, pot_id, pipe),
                target_commit_id,
                expected_head,
                mode,
            )

    def _plan(self, state, records, target, head, mode):
        return plan_inverse(
            state=state,
            current=records,
            receipts=self._target_receipts(state, target, mode),
            target_commit_id=target,
            expected_head=head,
            mode=mode,
            validator=lambda body: validate_state(
                body,
                pot_id=state.pot_id,
                definition=self.definition,
                protocols_enabled=protocols_enabled_for(self.definition),
                resource_exists=(lambda ref: self.resource_exists(state.pot_id, ref))
                if self.resource_exists
                else None,
            ),
        )

    def apply_restore(self, plan, *, mutation_id, actor):
        fingerprint = journal_hash(
            {
                "inverse": plan.inverse_hash,
                "actor": actor,
                "generation": plan.journal_generation,
                "head": plan.expected_head,
                "mode": plan.mode,
                "target": plan.target_commit_id,
                "access": plan.required_access,
                "resource_generation": plan.resource_generation,
            }
        )
        graph = self._graphs(plan.pot_id)
        with transaction_client(graph).pipeline() as pipe:
            pipe.watch(graph.name)
            prior = self.get_receipt(pot_id=plan.pot_id, commit_id=mutation_id)
            if prior:
                if prior.fingerprint != fingerprint:
                    raise MutationExecutionReuseError(
                        "commit ID reused with different restore"
                    )
                return prior
            legacy = _read(
                graph,
                pipe,
                f"MATCH (r:{_RECEIPT} {{pot_id:$pot,mutation_id:$mid}}) RETURN r.fingerprint",
                {"pot": plan.pot_id, "mid": mutation_id},
            )
            if legacy:
                raise JournalError("legacy mutation ID was reused for a restore")
            state = _state(graph, plan.pot_id, pipe)
            if state is None:
                raise JournalError("journal is not active")
            before = _records(graph, plan.pot_id, pipe)
            if (
                self._plan(
                    state, before, plan.target_commit_id, plan.expected_head, plan.mode
                )
                != plan
            ):
                raise JournalError("restore plan or resource generation changed")
            after = dict(before)
            for patch in plan.records:
                from potpie_context_engine.core.journal_fields import clear_derived

                restored = clear_derived(patch.after)
                props = _props(restored)
                props.update(
                    mutation_id=mutation_id,
                    prov_mutation_id=mutation_id,
                    prov_graph_updated_at=datetime.now(timezone.utc).isoformat(),
                )
                after[patch.after.record_id] = _replace_props(restored, props)
            receipt = self._receipt(
                state,
                before,
                after,
                commit_id=mutation_id,
                fingerprint=fingerprint,
                actor=actor,
                message=f"{plan.mode} {plan.target_commit_id}",
                origin=plan.mode,
                required_access=plan.required_access,
                reverts_commit_id=plan.target_commit_id
                if plan.mode == "revert"
                else None,
                rollback_target_commit_id=plan.target_commit_id
                if plan.mode == "rollback"
                else None,
            )
            from .falkordb_text_tokens import text_tokens_state

            query, params = _publish_query(
                before,
                after,
                state=state,
                receipt=receipt,
                text_tokens=text_tokens_state(graph, plan.pot_id, pipe) is not None,
            )
            self._execute(pipe, query, params)
            return receipt

    def begin_resource(self, *, pot_id, operation_id, owner):
        graph = self._graphs(pot_id)
        with transaction_client(graph).pipeline() as pipe:
            pipe.watch(graph.name)
            state = _state(graph, pot_id, pipe)
            if state is None or state.resource_guard:
                raise JournalError(
                    "journal is absent or resource operation is already incomplete"
                )
            if not operation_id or not owner:
                raise JournalError("resource operation identity is required")
            if _read(
                graph,
                pipe,
                f"MATCH (r:{_RECEIPT} {{pot_id:$pot,mutation_id:$mid}}) RETURN r.fingerprint",
                {"pot": pot_id, "mid": f"resource-complete:{operation_id}"},
            ):
                raise JournalError("resource operation ID was reused")
            next_state = replace(
                state,
                resource_generation=state.resource_generation + 1,
                resource_guard=ResourceGuard(
                    operation_id, owner, state.resource_generation + 1
                ),
            )
            query, params = _publish_query({}, {}, state=state, receipt=None)
            params["next_state"] = journal_json(next_state)
            self._execute(pipe, query, params)
            return next_state

    def complete_resource(self, *, pot_id, operation_id, owner):
        graph = self._graphs(pot_id)
        with transaction_client(graph).pipeline() as pipe:
            pipe.watch(graph.name)
            existing = self.get_receipt(
                pot_id=pot_id, commit_id=f"resource-complete:{operation_id}"
            )
            if existing is not None:
                if existing.fingerprint != journal_hash((operation_id, owner)):
                    raise JournalError("resource completion identity was reused")
                return existing
            state = _state(graph, pot_id, pipe)
            if (
                state is None
                or state.resource_guard is None
                or (state.resource_guard.operation_id, state.resource_guard.owner)
                != (operation_id, owner)
            ):
                raise JournalError("resource guard ownership mismatch")
            receipt = self._receipt(
                state,
                {},
                {},
                commit_id=f"resource-complete:{operation_id}",
                fingerprint=journal_hash((operation_id, owner)),
                actor=owner,
                message="Resource operation completed",
                origin="resource",
                unsupported_reason="resource content/index restoration is excluded",
            )
            query, params = _publish_query({}, {}, state=state, receipt=receipt)
            next_state = replace(
                state,
                head=receipt.commit_id,
                sequence=receipt.sequence,
                resource_guard=None,
                resource_generation=state.resource_generation + 1,
            )
            params["next_state"] = journal_json(next_state)
            self._execute(pipe, query, params)
            return receipt

    def recover_resource_guard(
        self, *, pot_id, operation_id, expected_owner, new_owner, verify_worker_stopped
    ):
        if (
            not new_owner
            or new_owner == expected_owner
            or verify_worker_stopped(expected_owner) is not True
        ):
            raise JournalError(
                "recovery requires a stopped/fenced original worker and a new owner"
            )
        graph = self._graphs(pot_id)
        with transaction_client(graph).pipeline() as pipe:
            pipe.watch(graph.name)
            state = _state(graph, pot_id, pipe)
            if (
                state is None
                or state.resource_guard is None
                or (state.resource_guard.operation_id, state.resource_guard.owner)
                != (operation_id, expected_owner)
            ):
                raise JournalError("resource recovery guard changed")
            next_state = replace(
                state,
                resource_generation=state.resource_generation + 1,
                resource_guard=replace(state.resource_guard, owner=new_owner),
            )
            query, params = _publish_query({}, {}, state=state, receipt=None)
            params["next_state"] = journal_json(next_state)
            self._execute(pipe, query, params)
            return next_state
