"""Compile exact journal effects, state and receipt into one native command."""

from __future__ import annotations

from dataclasses import replace
import json
import re

from potpie_context_engine.core.graph_journal import JournalError, journal_json

from ._mutation_execution import _mutation_result_to_dict
from .claim_text_tokens import TEXT_TOKENS, claim_text_tokens
from .falkordb_receipts import pack_text

_STATE = "PotpieRevision"
_RECEIPT = "PotpieMutationReceipt"
_LABEL = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def publish_query(
    before,
    after,
    *,
    state,
    receipt,
    result=None,
    execution=None,
    journal=None,
    text_tokens=False,
):
    """One command that writes the changed records, the next HEAD and receipt.

    ``journal`` is the receipt's journal JSON when the caller already has it.
    ``text_tokens`` stores each written claim's exact-text tokens with it.
    """
    params = {
        "pot": state.pot_id,
        "state": journal_json(state),
        "generation": state.generation,
        "old_head": receipt.parent_commit_id if receipt else state.head,
    }
    clauses = [f"MATCH (v:{_STATE} {{pot_id:$pot}}) WHERE v.journal=$state"]
    # Records that change the same way share one UNWIND statement: entities by
    # the labels they gain and lose, claims by whether they carry a vector.
    # Each row's identities are bound by a WITH before they are matched on:
    # FalkorDB 6 rejects some commands that match on ``row.rid`` directly.
    entities: dict[tuple, list] = {}
    claims: dict[bool, list] = {}
    for key, record in after.items():
        old = before.get(key)
        if old is record or old == record:
            continue
        props = dict(record.fields["properties"])
        props["retired"] = not record.fields.get("active", True)
        props["record_id"] = record.record_id
        if record.kind == "entity":
            labels = record.fields["labels"]
            old_labels = old.fields["labels"] if old is not None else ()
            if any(not _LABEL.fullmatch(label) for label in (*labels, *old_labels)):
                raise JournalError("invalid native label")
            shape = (
                tuple(sorted(set(old_labels) - set(labels))),
                tuple(sorted(set(labels) - set(old_labels))),
            )
            entities.setdefault(shape, []).append(
                {"rid": record.record_id, "props": props}
            )
        else:
            vector = props.pop("fact_embedding", None)
            if text_tokens:
                props[TEXT_TOKENS] = claim_text_tokens(props)
            row = {
                "rid": record.record_id,
                "src": record.fields["subject_record_id"],
                "dst": record.fields["object_record_id"],
                "props": props,
            }
            if vector is not None:
                row["vector"] = vector
            claims.setdefault(vector is not None, []).append(row)
    count = 0
    for (remove, add), rows in entities.items():
        params[f"records{count}"] = rows
        clauses.append(
            f"CALL {{ WITH v UNWIND $records{count} AS row WITH row, row.rid AS rid "
            "MERGE (e:Entity {group_id:$pot,record_id:rid}) SET e=row.props "
            + (f"REMOVE e:{':'.join(remove)} " if remove else "")
            + (f"SET e:{':'.join(add)} " if add else "")
            + f"RETURN count(e) AS count{count} }}"
        )
        count += 1
    for has_vector, rows in claims.items():
        params[f"records{count}"] = rows
        clauses.append(
            f"CALL {{ WITH v UNWIND $records{count} AS row "
            "WITH row, row.src AS src, row.dst AS dst, row.rid AS rid "
            "MATCH (a:Entity {group_id:$pot,record_id:src}), "
            "(b:Entity {group_id:$pot,record_id:dst}) "
            "MERGE (a)-[r:RELATES_TO {group_id:$pot,record_id:rid}]->(b) "
            "SET r=row.props "
            + ("SET r.fact_embedding=vecf32(row.vector) " if has_vector else "")
            + f"RETURN count(r) AS count{count} }}"
        )
        count += 1
    if count:
        # A claim whose endpoint record is gone matches nothing. Like the
        # direct write's guard, a runtime error here rolls back every record,
        # the revision bump and the receipt; a WHERE filter would keep them.
        names = [f"count{i}" for i in range(count)]
        written = " AND ".join(f"count{i}=size($records{i})" for i in range(count))
        clauses.append(
            f"CALL {{ WITH {', '.join(names)} RETURN 1/CASE WHEN {written} "
            "THEN 1 ELSE 0 END AS record_count_guard }"
        )
    next_state = state
    if receipt:
        clauses[0] += (
            f" OPTIONAL MATCH (prior:{_RECEIPT} {{pot_id:$pot,mutation_id:$mid}}) "
            "WITH v,prior WHERE prior IS NULL"
        )
        next_state = replace(state, sequence=receipt.sequence, head=receipt.commit_id)
        params.update(
            mid=receipt.commit_id,
            fingerprint=receipt.fingerprint,
            journal=pack_text(journal or journal_json(receipt)),
            payload=json.dumps(
                {
                    "mutation_summary": {
                        "entity_upserts_applied": result.entity_upserts_applied
                        if result
                        else 0,
                        "edge_upserts_applied": result.edge_upserts_applied
                        if result
                        else 0,
                        "edge_deletes_applied": result.edge_deletes_applied
                        if result
                        else 0,
                        "invalidations_applied": result.invalidations_applied
                        if result
                        else 0,
                        "stamp_counts": {},
                    }
                }
            ),
            entities=result.entity_upserts_applied if result else 0,
            edges=result.edge_upserts_applied if result else 0,
            deletes=result.edge_deletes_applied if result else 0,
            invalidations=result.invalidations_applied if result else 0,
            sequence=receipt.sequence,
        )
        if execution is not None:
            params["payload"] = json.dumps(
                _mutation_result_to_dict(execution), sort_keys=True
            )
            params["affected"] = list(execution.execution.affected_claim_record_ids)
            params["expected"] = execution.execution.version_before
            params["advance"] = (
                execution.execution.version_after - execution.execution.version_before
            )
            clauses[0] += " AND v.version=$expected"
        else:
            params["affected"], params["advance"] = [], 1
        clauses.append(
            f"CREATE (receipt:{_RECEIPT} {{pot_id:$pot,mutation_id:$mid,fingerprint:$fingerprint,"
            "payload:$payload,journal:$journal,journal_generation:$generation,sequence:$sequence,"
            "entities:$entities,edges:$edges,deletes:$deletes,invalidations:$invalidations,"
            "affected_claim_record_ids:$affected" + "})"
        )
        clauses.append("SET v.version=v.version+$advance")
    params["next_state"] = journal_json(next_state)
    clauses.append("SET v.journal=$next_state RETURN v.version")
    return " ".join(clauses), params
