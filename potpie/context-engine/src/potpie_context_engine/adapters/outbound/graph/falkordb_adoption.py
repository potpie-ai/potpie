"""Copy a pot out of the graph that used to hold every pot.

Before pots had their own graphs, one graph (named by
``falkordb_graph_name``) held all of them, told apart by ``group_id``. The
first time a pot without its own graph is opened, its records are copied from
that shared graph into a staging graph, which is then renamed into place in
one transaction. The shared graph is never changed, so the copy can be
repeated or abandoned; delete it once every pot has been opened.

Engines older than this one keep writing to the shared graph. A pot must have
no such writer left when it is first opened here, or their later writes stay
behind in the shared graph.
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any
from urllib.parse import quote

from redis.exceptions import ResponseError, WatchError

from potpie_context_engine.core.errors import GraphSubstrateUnavailable

from .falkordb_connection import transaction_client
from .falkordb_pots import (
    VECTOR_INDEX_MIN_FACTS,
    claim_count,
    create_index,
    ensure_pot_indexes,
    vector_index_statement,
)

logger = logging.getLogger(__name__)

_LABEL = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_RECORD_PAGE = 2000
# Receipts carry whole journal entries, so fewer travel per page.
_RECEIPT_PAGE = 100
_ATTEMPTS = 5
# Pots listed per read of the shared graph.
_POT_PAGE = 1000


def adopted_key(base: str) -> str:
    """The Redis set naming the pots already copied out of the shared graph."""
    return f"{base}.adopted"


def shared_graph_exists(database: Any, base: str) -> bool:
    return bool(transaction_client(database.select_graph(base)).exists(base))


def shared_pot_ids(database: Any, base: str) -> list[str]:
    """Every pot the shared graph holds records or a revision for."""
    shared = database.select_graph(base)
    page = _page_size(shared, _POT_PAGE)
    found: set[str] = set()
    for label, attribute in (("Entity", "group_id"), ("PotpieRevision", "pot_id")):
        after = ""
        while True:
            # Only an empty page ends the listing: RESULTSET_SIZE can be
            # lowered after the page size was chosen, cutting a page short.
            rows = _rows(
                shared,
                f"MATCH (x:{label}) WHERE x.{attribute} > $after "
                f"WITH DISTINCT x.{attribute} AS pot ORDER BY pot LIMIT $page "
                "RETURN pot",
                {"after": after, "page": page},
            )
            found.update(row[0] for row in rows if isinstance(row[0], str))
            if not rows:
                break
            after = rows[-1][0]
    return sorted(found)


def _page_size(graph: Any, wanted: int) -> int:
    """``wanted``, or less, so FalkorDB never truncates a page."""
    from .falkordb_journal import result_limit

    limit = result_limit(graph)
    if limit is None:
        return wanted
    if limit < 2:
        raise GraphSubstrateUnavailable(
            f"FalkorDB's RESULTSET_SIZE of {limit} is too small to copy pots",
            recommended_next_action="raise RESULTSET_SIZE, then retry",
        )
    return min(wanted, limit - 1)


def adopt_shared_pot(
    database: Any,
    base: str,
    graph: Any,
    pot_id: str,
    *,
    vector_min_facts: int = VECTOR_INDEX_MIN_FACTS,
) -> bool:
    """Give ``pot_id`` its own graph from the shared one. True when copied."""
    client = transaction_client(graph)
    shared = database.select_graph(base)
    for _ in range(_ATTEMPTS):
        pipe = client.pipeline()
        staging = database.select_graph(
            f"{base}.adopting:{quote(pot_id, safe='')}:{uuid.uuid4().hex}"
        )
        try:
            # Any write to the shared graph during the copy aborts the rename.
            pipe.watch(base, graph.name)
            if pipe.exists(graph.name) or pipe.sismember(adopted_key(base), pot_id):
                return False
            if not _holds_pot(shared, pot_id):
                return False
            counts = _copy_pot(shared, staging, pot_id, vector_min_facts)
            pipe.multi()
            pipe.renamenx(staging.name, graph.name)
            pipe.sadd(adopted_key(base), pot_id)
            pipe.execute()
            logger.info(
                "falkordb: pot %s now has its own graph (%s)",
                pot_id,
                ", ".join(f"{count} {name}" for name, count in counts.items()),
            )
            return True
        except WatchError:
            continue
        finally:
            pipe.reset()
            client.delete(staging.name)
    raise GraphSubstrateUnavailable(
        f"pot {pot_id} could not be copied out of the shared graph {base!r} "
        "because that graph kept changing during the copy",
        recommended_next_action=(
            "stop every writer that still uses an older engine version, then retry"
        ),
    )


def _rows(graph: Any, query: str, params: dict[str, Any]) -> list[Any]:
    try:
        return graph.ro_query(query, params=params).result_set
    except ResponseError as exc:
        if "empty key" not in str(exc).lower():
            raise
        return []


def _holds_pot(shared: Any, pot_id: str) -> bool:
    rows = _rows(
        shared,
        "OPTIONAL MATCH (v:PotpieRevision {pot_id:$pot}) "
        "WITH count(v) AS revisions "
        "OPTIONAL MATCH (e:Entity {group_id:$pot}) WITH revisions,e LIMIT 1 "
        "RETURN revisions>0 OR e IS NOT NULL",
        {"pot": pot_id},
    )
    return bool(rows and rows[0][0])


def _pages(graph: Any, query: str, pot_id: str, size: int):
    """Rows of ``query`` in id order, never more than one result page at once."""
    # The bound is inclusive and starts at 0: FalkorDB 4.16 answers a label
    # scan bounded by ``id(x) > -1`` with no rows at all.
    size = _page_size(graph, size)
    first = 0
    while True:
        rows = _rows(graph, query, {"pot": pot_id, "first": first, "page": size})
        if not rows:
            return
        yield rows
        first = rows[-1][0] + 1


def _labels(values: Any) -> str:
    labels = sorted(set(values))
    if any(not _LABEL.fullmatch(label) for label in labels):
        raise GraphSubstrateUnavailable(
            f"the shared graph holds a record with an unusable label: {labels!r}"
        )
    return "".join(f":{label}" for label in labels)


def _copy_pot(
    shared: Any, staging: Any, pot_id: str, vector_min_facts: int
) -> dict[str, int]:
    counts = {"entities": 0, "claims": 0, "receipts": 0}
    # The old node id, kept on copied entities only while their claims are
    # linked, under a name no stored property can have.
    mark = f"__potpie_adopting_{uuid.uuid4().hex}"
    dimensions = None
    # Indexes first: they travel with the rename, and the claim copy below
    # finds its endpoints through one.
    ensure_pot_indexes(staging)
    staging.query(f"CREATE INDEX FOR (x:Entity) ON (x.{mark})")
    for rows in _pages(
        shared,
        "MATCH (e:Entity {group_id:$pot}) WHERE id(e)>=$first "
        "RETURN id(e),labels(e),properties(e) ORDER BY id(e) LIMIT $page",
        pot_id,
        _RECORD_PAGE,
    ):
        groups: dict[str, list[dict[str, Any]]] = {}
        for old_id, labels, props in rows:
            groups.setdefault(_labels(labels), []).append(
                {"props": {**props, mark: old_id}}
            )
        for labels, items in groups.items():
            staging.query(
                f"UNWIND $rows AS row CREATE (e{labels}) SET e=row.props",
                params={"rows": items},
            )
        counts["entities"] += len(rows)
    for rows in _pages(
        shared,
        "MATCH (a:Entity {group_id:$pot})-[r]->(b:Entity {group_id:$pot}) "
        "WHERE id(r)>=$first "
        "RETURN id(r),id(a),id(b),type(r),properties(r) ORDER BY id(r) LIMIT $page",
        pot_id,
        _RECORD_PAGE,
    ):
        edges: dict[tuple[str, bool], list[dict[str, Any]]] = {}
        for _, source, target, kind, props in rows:
            props = dict(props)
            vector = props.pop("fact_embedding", None)
            if vector is not None and dimensions is None:
                dimensions = len(vector)
            edges.setdefault((_labels([kind]), vector is not None), []).append(
                {"src": source, "dst": target, "props": props, "vector": vector}
            )
        for (kind, has_vector), items in edges.items():
            staging.query(
                "UNWIND $rows AS row "
                f"MATCH (a:Entity {{{mark}:row.src}}) "
                f"MATCH (b:Entity {{{mark}:row.dst}}) "
                f"CREATE (a)-[r{kind}]->(b) SET r=row.props "
                + ("SET r.fact_embedding=vecf32(row.vector)" if has_vector else ""),
                params={"rows": items},
            )
        counts["claims"] += len(rows)
    if dimensions is not None and claim_count(staging) >= vector_min_facts:
        # A pot this large is searched through its vector index.
        create_index(staging, vector_index_statement(dimensions))
    staging.query(f"DROP INDEX FOR (x:Entity) ON (x.{mark})")
    staging.query(f"MATCH (e:Entity) SET e.{mark}=NULL")
    for (props,) in _rows(
        shared,
        "MATCH (v:PotpieRevision {pot_id:$pot}) RETURN properties(v)",
        {"pot": pot_id},
    ):
        staging.query("CREATE (v:PotpieRevision) SET v=$props", params={"props": props})
    for rows in _pages(
        shared,
        "MATCH (r:PotpieMutationReceipt {pot_id:$pot}) WHERE id(r)>=$first "
        "RETURN id(r),properties(r) ORDER BY id(r) LIMIT $page",
        pot_id,
        _RECEIPT_PAGE,
    ):
        staging.query(
            "UNWIND $rows AS row CREATE (r:PotpieMutationReceipt) SET r=row",
            params={"rows": [props for _, props in rows]},
        )
        counts["receipts"] += len(rows)
    return counts


__all__ = ["adopt_shared_pot", "adopted_key", "shared_graph_exists", "shared_pot_ids"]
