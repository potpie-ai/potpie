"""A pot's exact-text token index: its switch, backfill and readiness.

Prototype. Nothing in the engine enables it; a benchmark or a test calls
:func:`enable_text_tokens`.

A named-record read may answer from the index only when every claim of the pot
carries the tokens of its current properties. The pot's ``PotpieRevision``
node says so, in its ``exact_text_tokens`` property:

* absent: writes store no tokens and reads look at each claim's text;
* ``building``: every atomic write stores tokens with the claims it writes,
  while the claims written before are backfilled; reads still look at text;
* ``ready``: reads lead with the index.

An atomic write reads the switch inside its WATCH, and turning the switch on
changes the graph key, so a write that read it off does not publish. What the
atomic writer cannot keep complete is refused on a pot whose switch is on: the
direct writer, a reset and a snapshot import.
"""

from __future__ import annotations

import time
from typing import Any

from .claim_text_tokens import TEXT_TOKENS, claim_text_tokens
from .falkordb_pots import create_index

BUILDING = "building"
READY = "ready"

_STATE = f"MATCH (v:PotpieRevision {{pot_id:$pot}}) RETURN v.{TEXT_TOKENS}"
# One command: the switch goes on, and whatever a claim carried under the
# tokens' name before (an earlier build's leftovers, a caller's own property)
# goes. After it, only writes that read the switch on store tokens. It changes
# nothing on a pot whose switch is already on.
_TURN_ON = (
    f"MATCH (v:PotpieRevision {{pot_id:$pot}}) WHERE v.{TEXT_TOKENS} IS NULL "
    f"SET v.{TEXT_TOKENS}=$state WITH v "
    f"OPTIONAL MATCH ()-[r:RELATES_TO]->() WHERE r.{TEXT_TOKENS} IS NOT NULL "
    f"SET r.{TEXT_TOKENS}=NULL RETURN count(r)"
)
# The backfill finds a claim by its record_id, the one indexed identity, so
# two claims sharing one would both get the first one's tokens.
_SHARED_IDENTITIES = (
    "MATCH ()-[r:RELATES_TO]->() WHERE r.record_id IS NOT NULL "
    "WITH r.record_id AS rid, count(r) AS claims WHERE claims > 1 RETURN count(rid)"
)
# Paged by claim id, so a page never depends on what the page before changed.
_UNTOKENIZED = (
    "MATCH ()-[r:RELATES_TO]->() "
    f"WHERE id(r) >= $first AND r.{TEXT_TOKENS} IS NULL "
    "RETURN id(r), r{.*, fact_embedding: NULL} ORDER BY id(r) LIMIT $page"
)
# Only where still absent: a write since the page was read stored the tokens
# of newer properties.
_BACKFILL = (
    "UNWIND $rows AS row WITH row, row.rid AS rid "
    "MATCH ()-[r:RELATES_TO]->() "
    f"WHERE r.record_id = rid AND r.{TEXT_TOKENS} IS NULL "
    f"SET r.{TEXT_TOKENS} = row.tokens"
)
_INDEX = f"CREATE INDEX FOR ()-[r:RELATES_TO]-() ON (r.{TEXT_TOKENS})"
# One command, so no claim without tokens can appear between the count and
# the switch.
_TURN_READY = (
    f"OPTIONAL MATCH ()-[r:RELATES_TO]->() WHERE r.{TEXT_TOKENS} IS NULL "
    "WITH count(r) AS missing "
    "MATCH (v:PotpieRevision {pot_id:$pot}) WHERE missing = 0 "
    f"SET v.{TEXT_TOKENS}=$state RETURN missing"
)


def text_tokens_request(pot_id: str) -> tuple[str, dict[str, Any]]:
    """The read :func:`text_tokens_state` makes."""
    return _STATE, {"pot": pot_id}


def text_tokens_state(graph: Any, pot_id: str, pipe: Any | None = None) -> str | None:
    """The pot's switch: None, ``building`` or ``ready``."""
    from .falkordb_journal import _read

    rows = _read(graph, pipe, *text_tokens_request(pot_id))
    return rows[0][0] if rows else None


def enable_text_tokens(
    graph: Any, pot_id: str, *, page: int = 5000, timeout_s: float = 1800.0
) -> dict[str, Any]:
    """Turn the pot's switch on, backfill its claims, index them, mark it ready.

    Safe to run again after a failure: it continues where the claims still
    lack tokens. Raises when a claim cannot be given tokens of its own, such
    as one of two that share a record_id, and leaves the switch at
    ``building``, where reads do not use the index.
    """
    started = time.monotonic()
    graph.query(_TURN_ON, params={"pot": pot_id, "state": BUILDING})
    state = graph.ro_query(_STATE, params={"pot": pot_id}).result_set
    if not state:
        raise ValueError(f"pot {pot_id!r} has no revision; write to it first")
    report: dict[str, Any] = {"claims": 0, "tokens": 0, "claims_with_tokens": 0}
    if state[0][0] == READY:
        return report
    if graph.ro_query(_SHARED_IDENTITIES).result_set[0][0]:
        raise ValueError(
            f"pot {pot_id!r} has claims that share a record_id, which the "
            "exact-text token index cannot tell apart; its reads keep looking "
            "at claim text"
        )
    first = 0
    while True:
        claims = graph.ro_query(
            _UNTOKENIZED, params={"first": first, "page": page}
        ).result_set
        if not claims:
            break
        first = claims[-1][0] + 1
        items = []
        for _, props in claims:
            tokens = claim_text_tokens(props)
            report["claims"] += 1
            report["tokens"] += len(tokens)
            report["claims_with_tokens"] += bool(tokens)
            # A claim with no record_id is not reachable by index; it stays
            # without tokens and the pot is not marked ready.
            if isinstance(props.get("record_id"), str):
                items.append({"rid": props["record_id"], "tokens": tokens})
        graph.query(_BACKFILL, params={"rows": items})
    report["backfill_s"] = round(time.monotonic() - started, 2)
    indexing = time.monotonic()
    if not create_index(graph, _INDEX):
        raise RuntimeError("the exact-text token index was not created")
    _wait_operational(graph, started + timeout_s)
    report["index_s"] = round(time.monotonic() - indexing, 2)
    if not graph.query(_TURN_READY, params={"pot": pot_id, "state": READY}).result_set:
        raise RuntimeError(
            f"pot {pot_id!r} still has claims without exact-text tokens; "
            "its reads keep looking at claim text"
        )
    return report


def _wait_operational(graph: Any, deadline: float) -> None:
    while time.monotonic() < deadline:
        rows = graph.ro_query("CALL db.indexes() YIELD label, status").result_set
        if all(status == "OPERATIONAL" for _, status in rows):
            return
        time.sleep(0.2)
    raise TimeoutError(f"indexes of {graph.name} did not finish building")


__all__ = [
    "BUILDING",
    "READY",
    "enable_text_tokens",
    "text_tokens_request",
    "text_tokens_state",
]
