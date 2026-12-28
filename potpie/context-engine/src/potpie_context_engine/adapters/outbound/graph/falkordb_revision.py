"""Read and validate native revision state against durable execution receipts."""

from __future__ import annotations

from dataclasses import dataclass

from falkordb import QueryResult
from redis.exceptions import ResponseError

from potpie_context_engine.core.mutation_execution import MutationPersistenceError
from potpie_context_engine.core.reconciliation import MutationResult

from ._mutation_execution import MutationExecutionReuseError
from .falkordb_receipts import RECEIPT_COLUMNS, decode_receipt

_REVISION = (
    "OPTIONAL MATCH (v:PotpieRevision {pot_id:$pot}) "
    "WITH count(v) AS revision_count,collect(v.version) AS versions,"
    "collect(v.journal) AS journals "
)
_RECEIPTS = (
    "RETURN revision_count,versions,collect(CASE WHEN r IS NULL THEN null "
    f"ELSE [r.mutation_id,{RECEIPT_COLUMNS}] END),journals"
)
#: Every receipt in the pot, for whole-pot integrity checks.
_SNAPSHOT = (
    _REVISION + "OPTIONAL MATCH (r:PotpieMutationReceipt {pot_id:$pot}) " + _RECEIPTS
)
#: Only the receipt of one mutation, for the write path.
_ONE_RECEIPT = (
    _REVISION
    + "OPTIONAL MATCH (r:PotpieMutationReceipt {pot_id:$pot,mutation_id:$mid}) "
    + _RECEIPTS
)
_NO_RECEIPTS = _REVISION + "RETURN revision_count,versions,[],journals"
# Whether the pot has any receipt, read from one index entry. A pot with
# receipts and no revision node would otherwise restart its versions at 0.
_ANY_RECEIPT = (
    "OPTIONAL MATCH (v:PotpieRevision {pot_id:$pot}) "
    "WITH count(v) AS revision_count "
    "OPTIONAL MATCH (x:PotpieMutationReceipt {pot_id:$pot}) "
    "WITH revision_count,x LIMIT 1 "
    "RETURN revision_count=0 AND x IS NOT NULL"
)


@dataclass(frozen=True, slots=True)
class NativeRevision:
    version: int | None
    receipts: dict[str, tuple[str, MutationResult]]
    #: The pot's stored journal state, read with the revision; None when off.
    journal: str | None = None

    def execution(self, mutation_id: str, fingerprint: str) -> MutationResult | None:
        receipt = self.receipts.get(mutation_id)
        if receipt is None:
            return None
        stored, result = receipt
        if stored != fingerprint:
            raise MutationExecutionReuseError(
                "mutation ID was already used with a different batch"
            )
        return result


def revision_request(
    pot_id: str, *, mutation_id: str | None = None, complete: bool = False
):
    """The query and parameters :func:`read_revision` reads with."""
    if complete:
        return _SNAPSHOT, {"pot": pot_id}
    if mutation_id is not None:
        return _ONE_RECEIPT, {"pot": pot_id, "mid": mutation_id}
    return _NO_RECEIPTS, {"pot": pot_id}


def read_revision(
    graph,
    pot_id: str,
    pipe=None,
    *,
    mutation_id: str | None = None,
    complete: bool = False,
) -> NativeRevision:
    """One native query prevents mixing receipt and revision generations.

    Writes read the pot's revision and at most the receipt of their own
    mutation, so the floor check covers that receipt only. ``complete`` reads
    and checks every receipt in the pot, for doctor, repair and snapshots.
    """
    query, params = revision_request(pot_id, mutation_id=mutation_id, complete=complete)
    try:
        if pipe is None:
            rows = graph.ro_query(query, params=params).result_set
        else:
            response = pipe.execute_command(
                "GRAPH.RO_QUERY",
                graph.name,
                graph._build_params_header(params) + query,
                "--compact",
            )
            rows = QueryResult(graph, response).result_set
    except ResponseError as exc:
        if "empty key" not in str(exc).lower():
            raise
        return NativeRevision(None, {})
    if len(rows) != 1:
        raise MutationPersistenceError("incomplete native revision snapshot")
    if not complete and rows[0][0] == 0 and _run(graph, pipe, _ANY_RECEIPT, params):
        raise MutationPersistenceError(
            "native pot revision is missing below its durable execution receipts"
        )
    count, versions, stored, journals = rows[0]
    if count > 1:
        raise MutationPersistenceError("duplicate native pot revision")
    if len(versions) != count or any(
        type(value) is not int or value < 0 for value in versions
    ):
        raise MutationPersistenceError("invalid native pot revision")
    version = versions[0] if count else None
    receipts, floor, advanced = {}, None, {}
    for mutation_id, *row in stored:
        fingerprint = row[0]
        if (
            not isinstance(mutation_id, str)
            or not mutation_id
            or not isinstance(fingerprint, str)
            or not fingerprint
        ):
            raise MutationPersistenceError("incomplete native receipt identity")
        if mutation_id in receipts:
            raise MutationPersistenceError("duplicate native execution receipt")
        result = decode_receipt(
            row, pot_id=pot_id, mutation_id=mutation_id, fingerprint=fingerprint
        )
        receipts[mutation_id] = (fingerprint, result)
        if result.execution is not None:
            after = result.execution.version_after
            floor = after if floor is None else max(floor, after)
            if after > result.execution.version_before:
                # Writes check only their own receipt, so a regressed revision
                # lets new writes reuse versions. That survives the revision
                # catching up again, unlike the floor check below.
                if after in advanced:
                    raise MutationPersistenceError(
                        f"native revision {after} was produced by more than one "
                        "execution receipt"
                    )
                advanced[after] = mutation_id
    if floor is not None and (version is None or version < floor):
        raise MutationPersistenceError(
            f"native pot revision is missing or regressed below durable execution floor {floor}"
        )
    return NativeRevision(version, receipts, journals[0] if journals else None)


def _run(graph, pipe, query, params):
    """The single value of a one-row read, inside the caller's bracket."""
    if pipe is None:
        return graph.ro_query(query, params=params).result_set[0][0]
    response = pipe.execute_command(
        "GRAPH.RO_QUERY",
        graph.name,
        graph._build_params_header(params) + query,
        "--compact",
    )
    return QueryResult(graph, response).result_set[0][0]
