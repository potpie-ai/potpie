"""Build the claim-read Cypher FalkorDB can plan well.

``FIND_CLAIMS_CYPHER`` guards every filter with ``$x IS NULL OR ...``. FalkorDB
cannot use an index behind such a guard, so each read walked every claim of
the pot and the result limit was applied after the rows reached Python. The
builder writes only the filters a read sets, leads with the most selective
index it has, and puts the limit in the query:

* subject or object keys: an ``Entity.entity_key`` index scan, then that
  node's claims;
* predicates: a ``RELATES_TO.name`` index scan;
* neither: every claim of the pot.

The query text comes only from the fragments below; every value a caller
supplies is a bound parameter.

A graph that holds one pot needs no pot filter: the graph is the scope. A
reader handed one graph for several pots (``per_pot=False``) also scopes every
pattern by ``group_id``.

Exact text is looked for inside the query too, when ``text_prefilter`` can say
which claims might hold it. The reader still checks every returned row, so the
query only has to keep each claim the reader would: a named-record lookup then
returns its few candidates instead of every claim of the scan.

A pot whose claims carry indexed exact-text tokens (``text_index``) is not
scanned for such a lookup at all: the read starts from the token index.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from potpie_context_engine.core.ports.claim_query import ClaimQueryFilter

from .canonical_claim_query import allowed_params, visible_cypher
from .claim_text_tokens import TEXT_TOKENS, indexed_needles
from .falkordb_pots import FalkorDBGraphProvider

# Neither the vector nor the exact-text tokens are read from a returned claim.
_PROPS = f"r{{.*, fact_embedding: NULL, {TEXT_TOKENS}: NULL}} AS props"

# Nearest first, ties in ``claim_tie_key`` order, so a LIMIT inside the query
# keeps the claim the reader's own tie-break would.
_NEAREST_FIRST = (
    "score ASC, coalesce(r.claim_key, '') ASC, r.name ASC, r.subject_key ASC, "
    "r.object_key ASC, coalesce(r.record_id, r.uuid, '') ASC"
)

#: A read naming predicates and at most this many claim keys starts from the
#: ``claim_key`` index instead of the predicate index. Measured on a pot of
#: 200,000 claims: 152 keys are found 4 times faster than through a predicate
#: 4,000 claims carry and 30 times faster than through predicates 40,000
#: claims carry, and 1,024 keys 1.6 and 9 times faster. FalkorDB checks each
#: claim it scans against the whole key list, so a read naming every claim of
#: its predicates gains nothing from the key index, and with 4,000 keys takes
#: 200 ms against 140 ms.
_CLAIM_KEY_LEAD_MAX = 1024

#: A claim as lowercase JSON text. Exact text is read from most of a claim's
#: properties, and naming the others here does not make the scan cheaper. Its
#: exact-text tokens only repeat text the other properties hold.
_TEXT = f"toLower(toJSON(r{{.*, fact_embedding: NULL, {TEXT_TOKENS}: NULL}}))"

_NEEDLE = re.compile(r"[a-z0-9#/-][a-z0-9 #:/-]*")
_NUMBER_TEXT = re.compile(r"[0-9.e+-]+")
_HEX = re.compile(r"[0-9a-f]+")
#: How Python prints these values. JSON text spells them otherwise: ``-inf``
#: is decoded from ``-1e999`` as well as from ``-Infinity``.
_WORD_VALUES = ("true", "false", "none", "nan", "inf", "-inf")
#: The letters of ``\t``, ``\n`` and ``\r``, as Python prints those characters.
_CONTROL_ESCAPES = "tnr"
#: How every ``\uXXXX`` that spells an ASCII character begins, U+0000 to U+007F.
_ASCII_ESCAPES = tuple(f"\\u00{digit}" for digit in "01234567")
_MAX_NEEDLES = 16


@dataclass(frozen=True, slots=True)
class ClaimsQuery:
    cypher: str
    params: dict[str, Any]


def text_prefilter(needles: tuple[str, ...]) -> tuple[str, ...] | None:
    r"""Lowercase texts one of which the JSON of every claim holding a needle has.

    None when the query cannot tell, and the read fetches every claim of its
    scan as before. ``claim_matches_post_filter`` looks for the needles in the
    lowercase text of a hydrated row. That text differs from the stored JSON
    in a few ways, and each one adds a text that lets such a claim through:

    * Python joins the claim's fields with a space, so a needle with a space
      also matches where one field ends and the next begins. The first of the
      two then ends with the needle's text before that space.
    * A property stored as JSON text is decoded first, which undoes ``\/``
      and ``\uXXXX``. A claim holding ``\/``, or a ``\uXXXX`` that spells an
      ASCII character, is let through. No other escape can hide a needle,
      which is ASCII: the character it spells is either in no needle, or is
      one of the two below, or is printed by Python as an escape.
    * Python prints a character it cannot show as an escape such as ``\xa0``,
      so a needle that starts with hexadecimal digits also matches where such
      a character comes before the rest of it. The rest is let through.
    * Python prints a tab, a line feed and a carriage return inside a property
      as ``\t``, ``\n`` and ``\r``. FalkorDB 4.16 writes the character itself
      into the JSON, so the rest of a needle that starts with one of those
      letters is let through.
    * U+212A, the Kelvin sign, lowercases to ``k``, and U+0130 to an ``i``
      with a combining dot: the only two characters outside ASCII whose
      lowercase holds an ASCII one. A FalkorDB that lowercases ASCII only
      leaves both in the text, and JSON text may spell them ``\u212a`` and
      ``\u0130``.

    FalkorDB 4.16 writes a string's backslashes into the JSON as they are and
    later releases double them. The texts for ``\/`` and ``\uXXXX`` hold one
    backslash, which both forms contain.

    A needle is refused when it could match the text Python prints for a
    number or a boolean, which JSON may spell differently, when it could lie
    wholly inside one of Python's escapes, or when it holds a character JSON
    escapes or that changes under lowercasing.
    """
    wanted = tuple(dict.fromkeys(needle.lower() for needle in needles))
    if not wanted or len(wanted) > _MAX_NEEDLES:
        return None
    texts: list[str] = []
    for needle in wanted:
        if _NEEDLE.fullmatch(needle) is None or needle.endswith(" "):
            return None
        if _is_scalar_text(needle) or _is_escape_start(needle):
            return None
        texts.append(needle)
        for index, char in enumerate(needle):
            if char != " ":
                continue
            # A key the engine did not write may be a number or a boolean,
            # which JSON does not close with a quote.
            if _is_scalar_text(needle[:index], tail=True):
                return None
            texts.append(needle[:index] + '"')
        for length in _escape_tail_lengths(needle):
            if length == len(needle):
                return None
            texts.append(needle[length:])
        if needle[0] in _CONTROL_ESCAPES:
            if len(needle) == 1:
                return None
            texts.append(needle[1:])
        if needle.endswith("i"):
            texts += ("\u0130", "\\u0130")
    joined = "".join(wanted)
    texts += _ASCII_ESCAPES
    if "/" in joined:
        texts.append("\\/")
    if "k" in joined:
        texts += ("\u212a", "\\u212a")
    return tuple(dict.fromkeys(texts))


def _escape_tail_lengths(needle: str) -> list[int]:
    r"""How much of ``needle``'s start can be the end of one of Python's
    ``\xNN``, ``\uNNNN`` or ``\UNNNNNNNN`` escapes, lowercased as the
    haystack is: up to eight hexadecimal digits, or a whole escape."""
    lengths = [
        length
        for length in range(1, min(len(needle), 8) + 1)
        if _HEX.fullmatch(needle[:length])
    ]
    for letter, digits in (("x", 2), ("u", 4), ("u", 8)):
        body = needle[1 : 1 + digits]
        if needle[:1] == letter and len(body) == digits and _HEX.fullmatch(body):
            lengths.append(1 + digits)
    return lengths


def _is_escape_start(needle: str) -> bool:
    r"""Whether ``needle`` can lie wholly inside one of Python's ``\xNN``,
    ``\uNNNN`` or ``\UNNNNNNNN`` escapes, from its letter on: ``x8`` is in the
    ``\x80`` printed for a character the stored JSON holds as itself."""
    return any(
        needle[0] == letter
        and len(needle) <= 1 + digits
        and _HEX.fullmatch(needle[1:] or "0") is not None
        for letter, digits in (("x", 2), ("u", 8))
    )


def _is_scalar_text(text: str, *, tail: bool = False) -> bool:
    """Whether ``text`` can lie inside what Python prints for a number, a
    boolean or None; with ``tail``, whether such a value can end with it."""
    if _NUMBER_TEXT.fullmatch(text):
        return True
    if tail:
        return any(word.endswith(text) for word in _WORD_VALUES)
    return any(text in word for word in _WORD_VALUES)


def _text_stage(filter_: ClaimQueryFilter, params: dict[str, Any], carried: str) -> str:
    """A stage that keeps the claims whose text may hold an exact needle."""
    texts = text_prefilter(filter_.exact_text_in)
    if texts is None:
        return ""
    # An OR of CONTAINS over bound texts: FalkorDBLite 4.18.3 corrupts memory
    # when it concatenates claim fields inside ANY.
    clauses = []
    for index, text in enumerate(texts):
        params[f"text{index}"] = text
        clauses.append(f"text CONTAINS $text{index}")
    return f" WITH {carried}, {_TEXT} AS text WHERE {' OR '.join(clauses)}"


def _token_clause(tokens: tuple[str, ...], params: dict[str, Any]) -> str:
    """Claims that hold one of ``tokens``: one index lookup for each."""
    clauses = []
    for index, token in enumerate(tokens):
        params[f"token{index}"] = token
        clauses.append(f"$token{index} IN r.{TEXT_TOKENS}")
    return f"({' OR '.join(clauses)})"


def build_claims_query(
    filter_: ClaimQueryFilter,
    *,
    per_pot: bool,
    limit: int | None = None,
    embedding: list[float] | None = None,
    text_index: bool = False,
) -> ClaimsQuery:
    """The query for ``filter_``'s structural filters.

    Validity, environment and truth are left to the caller, which checks them
    on hydrated rows, as it does exact text: the query only leaves out claims
    that cannot hold it. ``limit`` is therefore how many rows to fetch, not
    how many the read returns. With ``embedding`` the rows come nearest first
    with their cosine distance as ``score``. ``text_index`` says every claim
    of the pot's own graph carries its indexed exact-text tokens.
    """
    params: dict[str, Any] = {}
    subjects = list(filter_.subject_key_in)
    objects = list(filter_.object_key_in)
    predicates = list(filter_.predicate_in)
    where: list[str] = []
    edge = _edge_filters(filter_, params)
    tokens = indexed_needles(filter_.exact_text_in) if text_index and per_pot else None
    by_text = tokens is not None or text_prefilter(filter_.exact_text_in) is not None

    def narrowed(carried: str) -> str:
        """A stage that leaves out claims that cannot hold the exact text."""
        if tokens is not None:
            return f" WITH {carried} WHERE {_token_clause(tokens, params)}"
        return _text_stage(filter_, params, carried)

    def scoped(alias: str) -> str:
        if per_pot:
            return ""
        params["gid"] = filter_.pot_id
        return f"{alias}.group_id = $gid AND "

    if subjects or objects:
        # Lead with the endpoint index. When both ends are named, the other
        # end and the predicates filter the handful of claims that remain.
        anchor = "a" if subjects else "b"
        params["subjects" if subjects else "objects"] = subjects or objects
        match = (
            "MATCH (a:Entity)-[r:RELATES_TO]->(b:Entity) "
            f"WHERE {scoped(anchor)}{anchor}.entity_key IN "
            f"${'subjects' if subjects else 'objects'}"
            + narrowed("a, r, b")
            + " WITH a, r, b"
        )
        if subjects and objects:
            params["objects"] = objects
            where.append("b.entity_key IN $objects")
        if not per_pot:
            where.append(f"{'b' if anchor == 'a' else 'a'}.group_id = $gid")
        if predicates:
            params["preds"] = predicates
            where.append("r.name IN $preds")
    elif predicates or not per_pot or filter_.claim_key_in or by_text:
        index = []
        if not per_pot:
            params["gid"] = filter_.pot_id
            index.append("r.group_id = $gid")
        # A pot's own graph has a ``claim_key`` index. Claims named by key
        # lead with it, unless predicates are named too and the key list is
        # long: the predicate index is then as good a start.
        by_claim_key = (
            per_pot
            and bool(filter_.claim_key_in)
            and (not predicates or len(filter_.claim_key_in) <= _CLAIM_KEY_LEAD_MAX)
        )
        # Exact-text tokens lead when no claim keys do: a named record is in
        # far fewer claims than any predicate.
        by_tokens = tokens is not None and not by_claim_key
        if predicates:
            params["preds"] = predicates
            (where if by_claim_key or by_tokens else index).append("r.name IN $preds")
        if by_claim_key:
            lead = "r.claim_key IN $claim_keys"
            index.append(lead)
            edge.remove(lead)
        if by_tokens:
            index.append(_token_clause(tokens, params))
        # Anonymous endpoints: naming them here makes FalkorDB run the edge
        # index scan once per node of the graph.
        match = (
            "MATCH ()-[r:RELATES_TO]->()"
            + (f" WHERE {' AND '.join(index)}" if index else "")
            + ("" if by_tokens else narrowed("r"))
            + " WITH r, startNode(r) AS a, endNode(r) AS b"
        )
        where.append("'Entity' IN labels(a) AND 'Entity' IN labels(b)")
        if not per_pot:
            where.append("a.group_id = $gid AND b.group_id = $gid")
    else:
        match = "MATCH (a:Entity)-[r:RELATES_TO]->(b:Entity) WITH a, r, b"

    if not filter_.include_retired:
        where.append(
            "coalesce(r.retired,false)=false AND coalesce(a.retired,false)=false "
            "AND coalesce(b.retired,false)=false"
        )
    where.extend(edge)
    for name, value, clause in (
        (
            "endpoint_label",
            filter_.endpoint_label,
            "($endpoint_label IN labels(a) OR $endpoint_label IN labels(b))",
        ),
        ("subject_label", filter_.subject_label, "$subject_label IN labels(a)"),
        ("object_label", filter_.object_label, "$object_label IN labels(b)"),
    ):
        if value is not None:
            params[name] = value
            where.append(clause)
    if filter_.allowed is not None:
        params.update(allowed_params(filter_.allowed))
        where.append(visible_cypher("r"))
    if embedding is not None:
        # A claim written without a vector, or with a legacy list, has no
        # distance; the lexical scorer still reaches it.
        where.append("typeOf(r.fact_embedding) = 'Vectorf32'")

    cypher = match + (" WHERE " + " AND ".join(where) if where else "")
    if limit is not None:
        params["limit"] = int(limit)
    if embedding is not None:
        params["embedding"] = embedding
        cypher += (
            " WITH r, vec.cosineDistance(r.fact_embedding, vecf32($embedding)) "
            f"AS score ORDER BY {_NEAREST_FIRST}"
            + (" LIMIT $limit" if limit is not None else "")
            + f" RETURN {_PROPS}, score"
        )
    else:
        cypher += f" RETURN {_PROPS}" + (" LIMIT $limit" if limit is not None else "")
    return ClaimsQuery(cypher, params)


def _edge_filters(filter_: ClaimQueryFilter, params: dict[str, Any]) -> list[str]:
    """The set filters that read claim properties only, binding their values."""
    where = []
    for name, values, clause in (
        ("claim_keys", filter_.claim_key_in, "r.claim_key IN $claim_keys"),
        (
            "record_ids",
            filter_.record_id_in,
            "coalesce(r.record_id, r.uuid) IN $record_ids",
        ),
        ("subgraphs", filter_.subgraph_in, "r.subgraph IN $subgraphs"),
        (
            "excluded_subgraphs",
            filter_.subgraph_not_in,
            "NOT (r.subgraph IN $excluded_subgraphs)",
        ),
        ("mutation_ids", filter_.mutation_id_in, "r.mutation_id IN $mutation_ids"),
        (
            "source_refs",
            # Matched ignoring case and surrounding whitespace on both sides.
            [ref.strip().lower() for ref in filter_.source_ref_in if ref.strip()],
            # Concatenating with [] wraps a legacy scalar source_refs as one
            # element before any().
            "(toLower(trim(r.source_ref)) IN $source_refs OR any(ref IN [] + "
            "coalesce(r.source_refs, []) WHERE toLower(trim(ref)) IN $source_refs))",
        ),
        ("sources", filter_.source_system_in, "r.source_system IN $sources"),
    ):
        if values:
            params[name] = list(values)
            where.append(clause)
    return where


def build_vector_query(
    filter_: ClaimQueryFilter,
    *,
    per_pot: bool,
    k: int,
    embedding: list[float],
    limit: int | None = None,
) -> ClaimsQuery:
    """The nearest ``k`` claims by the vector index, then ``filter_``.

    Endpoint-free on purpose, twice over: re-matching each hit through a
    ``(a)-[rel]->(b) WHERE id(rel) = id(r)`` pattern costs one full edge scan
    per hit, and falkordb_lite drops endpoint-resolving plans for yielded
    relationships after an RDB reload. Every filter reads claim properties
    only; the caller checks labels with one batched entity lookup.
    """
    params: dict[str, Any] = {"k": int(k), "embedding": embedding}
    where = []
    if not per_pot:
        params["gid"] = filter_.pot_id
        where.append("r.group_id = $gid")
    if not filter_.include_retired:
        where.append("coalesce(r.retired,false)=false")
    for name, values, clause in (
        ("preds", filter_.predicate_in, "r.name IN $preds"),
        ("subjects", filter_.subject_key_in, "r.subject_key IN $subjects"),
        ("objects", filter_.object_key_in, "r.object_key IN $objects"),
    ):
        if values:
            params[name] = list(values)
            where.append(clause)
    where.extend(_edge_filters(filter_, params))
    if filter_.allowed is not None:
        params.update(allowed_params(filter_.allowed))
        where.append(visible_cypher("r"))
    cypher = (
        "CALL db.idx.vector.queryRelationships('RELATES_TO', 'fact_embedding', "
        "$k, vecf32($embedding)) YIELD relationship AS r, score"
        + (" WHERE " + " AND ".join(where) if where else "")
        + f" WITH r, score ORDER BY {_NEAREST_FIRST}"
    )
    if limit is not None:
        params["limit"] = int(limit)
        cypher += " LIMIT $limit"
    return ClaimsQuery(cypher + f" RETURN {_PROPS}, score", params)


#: How many claims of a pot's own graph carry each predicate. One pass over
#: the graph's claims, whichever indexes it has.
PREDICATE_COUNTS_CYPHER = (
    "MATCH ()-[r:RELATES_TO]->() RETURN r.name AS name, count(r) AS n"
)


def one_pot_per_graph(graph: Any | None, graph_provider: Any | None) -> bool:
    """Whether each graph a reader opens holds exactly one pot.

    The engine's provider opens one graph per pot, so its reads need no pot
    filter. An injected graph, or a plain callable that may hand out one graph
    for several pots, keeps the filter.
    """
    return graph is None and (
        graph_provider is None or isinstance(graph_provider, FalkorDBGraphProvider)
    )


def scoped_entity_cypher(cypher: str, *, per_pot: bool) -> str:
    """An entity lookup template, without its pot filter when the graph is the pot."""
    if not per_pot:
        return cypher
    for scoped in ("(e:Entity {group_id: $gid})", "(e:Entity {group_id:$gid})"):
        cypher = cypher.replace(scoped, "(e:Entity)")
    return cypher


__all__ = [
    "ClaimsQuery",
    "build_claims_query",
    "build_vector_query",
    "one_pot_per_graph",
    "PREDICATE_COUNTS_CYPHER",
    "scoped_entity_cypher",
    "text_prefilter",
]
