"""``sqlite_fts`` — the stdlib-only lexical profile, and the schema every
profile shares.

SQLite rather than a server-backed engine for one deployment reason: the hosted
service image is single-process by design so uvicorn receives ``SIGTERM``
directly, and Qdrant/Weaviate/Elastic would each need a second container or a
supervisor. FTS5 ships with CPython's ``sqlite3``; the vector arm
(``qdrant_hybrid``) is one loadable extension on top of *this* schema, not a
different one — which is why the table definitions live here and the hybrid
profile subclasses rather than forks.

Three decisions worth reading before changing anything:

**The index is derived, never a source of truth.** Files are the truth. Every
row here is recomputable, so there is no backup, no export, and no
schema-version negotiation: a corrupt or stale index is fixed by
``potpie resource index rebuild --confirm``.

**Pending work is a row state.** A window lands with ``embedding IS NULL`` and
a single writer drains it. That makes "what is outstanding" a ``SELECT``, a
crash a no-op, and the whole background story free of a broker or a scheduler.
``sqlite_fts`` declares no semantic capability, so for it there is never
anything pending — the machinery is here because it belongs to the schema.

**FTS5 ``MATCH`` syntax is not user input.** A query containing ``:``, ``"`` or
``NEAR`` is a syntax error, not zero results, so :func:`fts_match_expression`
tokenizes and quotes before the query ever reaches SQLite. ``unicode61`` is
configured with ``tokenchars '_'`` so ``ERR_QUOTA_EXCEEDED`` and ``get_user_id``
stay single tokens — the identifiers that are the strongest lexical signal and
the weakest embedding one.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import sqlite3
import threading
import time
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from potpie_context_engine.core.ports.resource_index import (
    DEFAULT_DRAIN_BUDGET,
    EMBED_WINDOW_CHARS,
    EMBED_WINDOW_OVERLAP_CHARS,
    MATCH_MODE_DISABLED,
    MATCH_MODE_LEXICAL,
    RRF_K,
    SNIPPET_TARGET_CHARS,
    ChunkHit,
    DrainReport,
    IndexCapabilities,
    IndexReport,
    IndexSearchResult,
    ResourceIndexStatus,
)
from potpie_context_engine.core.ports.resource_store import (
    Chunk,
    DocumentManifest,
    require_resource_slug,
)
from potpie_context_engine.core.resource_to_semantic import document_key, section_key
from potpie_context_engine.core.search_profile import annotate, defer_plan, statement
from potpie_context_engine.adapters.outbound.local_paths import default_home
from potpie_context_engine.adapters.outbound.resources.index._unimplemented import (
    UnimplementedSemanticArm,
)

logger = logging.getLogger(__name__)

#: One database for every pot and every document. Pot scoping is a column, the
#: way it is everywhere else in the system, rather than a file per pot: a search
#: is always ``WHERE pot_id = ?`` and never opens a second handle, so the
#: hardest invariant is enforced in one place instead of by filesystem layout.
INDEX_FILENAME = "resources.sqlite3"


def _plan_operator(detail: str) -> str:
    """Keep known access paths, never arbitrary schema names or FTS details."""
    for label in (
        "USE TEMP B-TREE FOR ORDER BY",
        "SCAN CONSTANT ROW",
        "SCALAR SUBQUERY",
    ):
        if detail.startswith(label):
            return label
    match = re.match(r"^(SCAN|SEARCH) (?:TABLE )?(\w+)", detail)
    if not match:
        return "Other"
    label, table = match.groups()
    if table in {
        "chunks",
        "chunks_fts",
        "qdrant_points",
        "qdrant_deletes",
        "c",
        "p",
        "w",
    }:
        label += " " + table
    for path in (
        "VIRTUAL TABLE INDEX",
        "USING INTEGER PRIMARY KEY",
        "USING COVERING INDEX",
        "USING INDEX",
        "USING AUTOMATIC COVERING INDEX",
    ):
        if path in detail:
            label += " " + path
            index = detail.partition(path)[2].strip().split(" ", 1)[0]
            if index in {
                "chunks_doc",
                "chunks_resource",
                "qdrant_pending",
                "windows_doc",
                "windows_chunk",
            }:
                label += " " + index
            break
    return label


# External content: the postings reference ``chunks`` by rowid rather than
# keeping a second copy of every chunk body. That is ~200MB saved on a
# 50k-chunk corpus, at the cost of deletes having to hand FTS5 the original
# column values — which ``_delete_document_rows`` does, from the rows themselves.
#
# This is the shared table, for the pots without a postings table of their own
# (see ``MAX_POT_POSTINGS_TABLES``). ``pot_id`` is indexed so a search can AND
# the pot into the MATCH expression. Without it FTS5 walks every pot's matches
# and the pot filter runs once per match against ``chunks``.
_FTS_TABLE = """
    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
        text,
        label,
        section_title,
        pot_id,
        content='chunks',
        content_rowid='id',
        tokenize="unicode61 tokenchars '_'"
    )
    """

#: How many pots get a postings table of their own; the rest share
#: ``chunks_fts``.
#:
#: In a shared table a search pays for every pot. FTS5 merges the postings of
#: each prefix term across the whole table, and ``bm25()`` walks each term's
#: full posting list to count the rows containing it, before either is
#: narrowed to the pot. At 200,000 chunks that is 32 ms for a pot of 192 chunks,
#: against 0.5 ms in a table holding only that pot. A pot's own table also
#: ranks with the pot's own statistics: how rare a term is among the documents
#: being searched, not among every tenant's.
#:
#: The number is capped because SQLite reads every table's definition when a
#: connection opens or sees a schema change, and that cost grows with the
#: square of the number of FTS5 tables: 4 ms at 256, 37 ms at 1,000, 1.3 s at
#: 4,000. An empty table is 17 KB.
MAX_POT_POSTINGS_TABLES = 256

#: The value of ``meta.postings`` once postings are split by pot.
_POSTINGS_LAYOUT = "per-pot-1"

_POT_FTS_TABLE = """
    CREATE VIRTUAL TABLE {table} USING fts5(
        text,
        label,
        section_title,
        content='chunks',
        content_rowid='id',
        tokenize="unicode61 tokenchars '_'"
    )
    """


@dataclass(frozen=True, slots=True)
class _Postings:
    """The FTS5 table holding a pot's postings."""

    table: str
    dedicated: bool
    """Whether the table holds this pot alone, so its rows need no pot filter."""

    @property
    def columns(self) -> str:
        shared = "" if self.dedicated else ", pot_id"
        return f"rowid, text, label, section_title{shared}"

    @property
    def weights(self) -> tuple[float, ...]:
        if self.dedicated:
            return BM25_COLUMN_WEIGHTS
        return (*BM25_COLUMN_WEIGHTS, _POT_COLUMN_WEIGHT)


_SHARED_POSTINGS = _Postings("chunks_fts", dedicated=False)


def _pot_postings(key: int) -> _Postings:
    return _Postings(f"chunks_fts_p{int(key)}", dedicated=True)


#: Windows of a chunk (embedded in slices) versus a section's agent-authored
#: summary (embedded whole). Sections give paraphrase recall at ~25x fewer
#: vectors; chunk windows give passage precision. Both resolve to a chunk id.
WINDOW_KIND_CHUNK = "chunk"
WINDOW_KIND_SECTION = "section"

#: How many candidates each retrieval arm returns before fusion. Wider than the
#: caller's ``limit`` because reciprocal-rank fusion can only reorder what it is
#: given: a chunk ranked 30th lexically and 2nd semantically is exactly the hit
#: hybrid retrieval exists to surface, and a pool cut at ``limit`` never sees it.
ARM_CANDIDATE_MULTIPLIER = 5
ARM_CANDIDATE_MINIMUM = 50

#: BM25 weights for ``chunks_fts``'s columns, in declaration order:
#: ``(text, label, section_title)``. Unweighted, all three score at 1.0, so a
#: query term landing in a 30-character section title counted exactly as much as
#: one buried in a 4,000-character body — and the title is the more deliberate
#: signal, since a human named the section that. BM25's length normalization
#: already favours short fields; this says the field also *means* more.
BM25_COLUMN_WEIGHTS: tuple[float, float, float] = (1.0, 2.0, 3.0)

#: The ``pot_id`` column selects rows and must never rank them.
_POT_COLUMN_WEIGHT = 0.0

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS meta(
        key   TEXT PRIMARY KEY,
        value TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS documents(
        pot_id      TEXT    NOT NULL,
        doc         TEXT    NOT NULL,
        revision    INTEGER NOT NULL,
        source_ref  TEXT,
        source_kind TEXT,
        sections    INTEGER NOT NULL DEFAULT 0,
        indexed_at  REAL    NOT NULL,
        PRIMARY KEY (pot_id, doc)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS chunks(
        id            INTEGER PRIMARY KEY,
        pot_id        TEXT    NOT NULL,
        doc           TEXT    NOT NULL,
        section       TEXT    NOT NULL,
        seq           INTEGER NOT NULL,
        resource_id   TEXT    NOT NULL,
        section_title TEXT    NOT NULL DEFAULT '',
        label         TEXT    NOT NULL DEFAULT '',
        text          TEXT    NOT NULL,
        chars         INTEGER NOT NULL,
        revision      INTEGER NOT NULL,
        source_ref    TEXT
    )
    """,
    "CREATE UNIQUE INDEX IF NOT EXISTS chunks_resource ON chunks(pot_id, resource_id)",
    "CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(pot_id, doc)",
    _FTS_TABLE,
    # The pots with a postings table of their own, ``chunks_fts_p<key>``.
    """
    CREATE TABLE IF NOT EXISTS fts_pots(
        key    INTEGER PRIMARY KEY,
        pot_id TEXT    NOT NULL UNIQUE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS windows(
        id         INTEGER PRIMARY KEY,
        pot_id     TEXT    NOT NULL,
        doc        TEXT    NOT NULL,
        section    TEXT    NOT NULL,
        chunk_id   INTEGER NOT NULL,
        kind       TEXT    NOT NULL,
        ordinal    INTEGER NOT NULL,
        start      INTEGER NOT NULL DEFAULT 0,
        length     INTEGER NOT NULL DEFAULT 0,
        text       TEXT,
        embedding  BLOB,
        embedder   TEXT,
        dimensions INTEGER
    )
    """,
    "CREATE INDEX IF NOT EXISTS windows_chunk ON windows(chunk_id)",
    "CREATE INDEX IF NOT EXISTS windows_doc ON windows(pot_id, doc)",
    # Partial index on exactly the drain's predicate: pending work is a
    # ``SELECT``, and this is what keeps that ``SELECT`` from scanning every
    # window in the corpus once the backlog is empty.
    "CREATE INDEX IF NOT EXISTS windows_pending ON windows(pot_id) WHERE embedding IS NULL",
    # The drain takes pending windows in id order. Ordered by the primary key
    # alone, each batch walks every window already embedded before it reaches
    # the first pending one, so a large import slows down as it proceeds.
    "CREATE INDEX IF NOT EXISTS windows_pending_id ON windows(id) WHERE embedding IS NULL",
)

# The combining marks ``unicode61`` drops as diacritics. Every other combining
# mark separates tokens, as it does for ``\w``. Measured against SQLite 3.34 and
# 3.51 for every BMP letter and mark; the two agree.
_DIACRITICS = (
    "\u0300-\u0304\u0306-\u030c\u030f\u0311\u031b\u0323-\u0328\u032d\u032e\u0330\u0331"
)
_DIACRITIC_RE = re.compile(f"[{_DIACRITICS}]")

# Lowercase letters ``unicode61`` folds onto another letter, as ``casefold()``
# does. ``casefold()`` itself would go further than the index (``ß`` to ``ss``).
_LETTER_FOLDS = str.maketrans(
    {
        "\u00b5": "\u03bc",  # µ to μ
        "\u017f": "s",  # ſ
        "\u03c2": "\u03c3",  # ς to σ
        "\u03d0": "\u03b2",  # ϐ to β
        "\u03d1": "\u03b8",  # ϑ to θ
        "\u03d5": "\u03c6",  # ϕ to φ
        "\u03d6": "\u03c0",  # ϖ to π
        "\u03f0": "\u03ba",  # ϰ to κ
        "\u03f1": "\u03c1",  # ϱ to ρ
        "\u03f5": "\u03b5",  # ϵ to ε
        "\u1e9b": "s",  # ẛ
        "\u1fbe": "\u03b9",  # ι to ι
    }
)

# Capitals ``str.lower()`` lowercases but ``unicode61`` keeps, because its case
# table predates them: Cherokee, Georgian Mtavruli and some Greek, Cyrillic and
# Latin additions. Measured the same way as ``_DIACRITICS``.
_UNCASED_RE = re.compile(
    "[\u037f\u0528\u052a\u052c\u052e\u13a0-\u13f5\u1c90-\u1cba\u1cbd-\u1cbf"
    "\ua698\ua69a\ua796\ua798\ua79a\ua79c\ua79e\ua7ab-\ua7ae\ua7b0-\ua7b4"
    "\ua7b6\ua7b8\ua7ba\ua7bc\ua7be\ua7c2\ua7c4-\ua7c7\ua7c9\ua7f5]"
)

# ``\w`` rather than ``[A-Za-z0-9_]``: ``unicode61`` keeps letters and digits of
# every script inside one token, so an ASCII-only split would turn ``Zürich``
# into ``Z`` and ``rich`` and search for words the index never stored. The
# diacritics are included so a decomposed ``Zu\u0308rich`` stays one word too;
# ``\w`` alone does not match a combining mark.
_TOKEN_RE = re.compile(f"[\\w{_DIACRITICS}]+")
# ``_TOKEN_RE`` and its characters for ASCII text, as bytes.
_ASCII_TOKEN_RE = re.compile(rb"[A-Za-z0-9_]+")
_ASCII_TOKEN_BYTES = frozenset(
    b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
)

#: Idle read connections kept for reuse. More concurrent searches than this
#: still run; their connections are closed instead of pooled.
_MAX_IDLE_READERS = 8

# Function words, dropped from the lexical arm's MATCH expression.
#
# Not an optimization — a correctness fix, measured. Because tokens are OR-ed,
# one "how" or "we" in the query matches nearly every chunk in the corpus, so a
# natural-language question retrieves the whole document set and BM25 then ranks
# noise against noise. On the 19-question answer key that cost more than half of
# top-1: "why did we reject CRDTs" returned the incident postmortem because
# "why/did/we" hit everything, while the one chunk containing "CRDTs" ranked
# fifth.
#
# Kept deliberately small and closed-class: articles, pronouns, prepositions,
# auxiliaries, and the question words. Nothing here can be the answer to
# anything. Domain words a user might plausibly search for ("no", "not", "off",
# "all") are NOT here — an operator searching "not cumulative" means it.
_STOPWORDS = frozenset(
    """
    a an the this that these those
    i we you he she it they them us me my our your its their
    is am are was were be been being do does did doing done
    have has had having will would shall should can could may might must
    of in on at to from by for with without into onto over under about as
    and or but if then than so because while during before after
    what when where which who whom whose why how
    there here any some each every
    """.split()
)


@dataclass(frozen=True, slots=True)
class ArmMatch:
    """One arm's verdict on one chunk: what to quote, and how sure it is.

    ``similarity`` is populated only by an arm that actually measured the query
    against the text. BM25 does not produce one — it is an unbounded log-odds,
    not a [0,1] confidence — so the lexical arm leaves it ``None``. What the
    lexical arm contributes instead is its rank plus
    :func:`term_coverage`, which the reader combines into the relevance it
    votes with.
    """

    snippet: str
    similarity: float | None = None
    window: int | None = None
    """The window a semantic match came from, so its snippet can be cut later."""


_NO_MATCH = ArmMatch(snippet="")

#: ``(embedding, embedder, dimensions)`` of a window the drain has yet to embed.
_NO_VECTOR: tuple[None, None, None] = (None, None, None)


# --- query preparation ------------------------------------------------------


def query_terms(query: str) -> tuple[str, ...]:
    """The query's content terms: what the lexical arm searches *for*.

    One function so the MATCH expression and :func:`term_coverage` can never
    disagree about what counts as a term — a coverage denominator that included
    words the expression never searched would score every hit short.
    """
    tokens = [token for token in _TOKEN_RE.findall(query or "") if _fold(token)]
    content = [token for token in tokens if token.lower() not in _STOPWORDS]
    return tuple(content or tokens)


#: Shortest term allowed to match on a prefix rather than whole-token. Below
#: this, a prefix is mostly noise — "up" would cover "upstream", "id" would
#: cover "identity". At four the shortest real casualties are words like "fail",
#: which is exactly the case prefixes exist to catch.
_PREFIX_MIN_CHARS = 4

#: The same floor for Chinese, Japanese and Korean terms. ``unicode61`` keeps an
#: unspaced run such as ``日本語の文書です`` as one token, and a two or three
#: character term is often a whole word, so it has to reach the run as a prefix.
_CJK_PREFIX_MIN_CHARS = 2

_CJK_SCRIPTS = ("CJK", "HIRAGANA", "KATAKANA", "HANGUL")


def _prefix_min_chars(term: str) -> int:
    if term and unicodedata.name(term[0], "").startswith(_CJK_SCRIPTS):
        return _CJK_PREFIX_MIN_CHARS
    return _PREFIX_MIN_CHARS


def term_coverage(text: str, terms: Sequence[str]) -> float | None:
    """Fraction of ``terms`` present in ``text``, tokenized the same way.

    Whole-token first, so ``cat`` is never "covered" by ``catastrophic``. But
    strict token equality alone was measurably too brittle for prose: "when is
    it unsafe to fail over the database" scores the runbook's own failover
    section at 1/3, because the text writes ``failover`` as one word and
    ``fail`` does not equal it. That single miss dropped a correct top-1 answer
    out of the result set entirely.

    So a term of at least :data:`_PREFIX_MIN_CHARS` also counts when it is a
    prefix of a chunk token or vice versa — ``fail``/``failover``,
    ``credit``/``credits``, ``deploy``/``deployment``.

    Deliberately not stemming: no dictionary, no language assumption, nothing
    that can surprise an operator reading the number back. The price is stated
    plainly because it is real — a prefix cannot cross a spelling change, so
    ``retry``/``retries`` and ``terminate``/``termination`` do **not** count,
    and the semantic arm is what carries those pairs. Coverage is a discount on
    over-confidence, not a recall mechanism, so under-counting costs a hit some
    score and never its place in the result set.
    """
    if not terms:
        return None
    folded = [_fold(term) for term in terms]
    if (text or "").isascii():
        data = (text or "").lower().encode("ascii")
        return sum(_covers_ascii(data, term) for term in folded) / len(folded)
    present = {_fold(token) for token in _TOKEN_RE.findall(text or "")}
    return sum(_covers(present, term) for term in folded) / len(folded)


def _fold(token: str) -> str:
    """Lowercase ``token`` and drop the diacritics ``unicode61`` drops.

    The index folds ``fiancé`` to ``fiance``, so a query for either retrieves
    the chunk. Coverage has to fold the same way, or it scores a hit that MATCH
    found as missing every term. ``remove_diacritics`` only folds a precomposed
    letter that is an ASCII letter plus one diacritic, so ``άλφα`` and ``ǖ``
    keep their accents. A diacritic stored as a separate mark is always dropped,
    which turns a decomposed ``ά`` into ``α``. Case follows ``unicode61`` too, so
    ``κοσμος`` and ``κοσμοσ`` fold alike.
    """
    lowered = "".join(ch if _UNCASED_RE.match(ch) else ch.lower() for ch in token)
    folded = []
    for ch in _DIACRITIC_RE.sub("", lowered.translate(_LETTER_FOLDS)):
        decomposed = unicodedata.normalize("NFD", ch)
        if (
            len(decomposed) == 2
            and decomposed[0].isascii()
            and _DIACRITIC_RE.fullmatch(decomposed[1])
        ):
            ch = decomposed[0]
        folded.append(ch)
    return "".join(folded)


def _covers(present: frozenset[str] | set[str], term: str) -> bool:
    if term in present:
        return True
    if len(term) < _prefix_min_chars(term):
        return False
    return any(
        token.startswith(term)
        or (len(token) >= _prefix_min_chars(token) and term.startswith(token))
        for token in present
    )


def _covers_ascii(data: bytes, term: str) -> bool:
    """The same as :func:`_covers` for lowercased ASCII text.

    Looks only at the tokens that start like the term. Tokenizing the whole
    chunk for every hit was a fifth of a search of a small pot.
    """
    prefixes = len(term) >= _PREFIX_MIN_CHARS
    wanted = term.encode("utf-8", "surrogatepass")
    start = term[:_PREFIX_MIN_CHARS].encode("utf-8", "surrogatepass")
    position = data.find(start) if start else -1
    while position >= 0:
        if not (position and data[position - 1] in _ASCII_TOKEN_BYTES):
            token = _ASCII_TOKEN_RE.match(data, position)
            found = token.group() if token else b""
            if found == wanted:
                return True
            if prefixes and found.startswith(wanted):
                return True
            if len(found) >= _PREFIX_MIN_CHARS and wanted.startswith(found):
                return True
        position = data.find(start, position + 1)
    return False


def fts_match_expression(query: str) -> str | None:
    """Turn free text into a legal FTS5 ``MATCH`` expression, or ``None``.

    Every token is quoted, which does two jobs at once: it neutralizes the
    operators a user phrase contains by accident (``:``, ``*``, ``NEAR``,
    ``AND``) and it stops a stray quote from turning a search into a syntax
    error the caller sees as a crash rather than as zero results.

    Tokens are ``OR``-ed rather than ``AND``-ed, which buys the recall ``AND``
    throws away the moment one word of a five-word question is absent from an
    otherwise perfect passage. The price is that every OR-ed term widens the
    candidate set, so :data:`_STOPWORDS` comes out first — see there for the
    measurement that made it non-optional.

    A query made *entirely* of stopwords keeps them. "how do I" retrieving
    loosely is a poor answer; retrieving nothing is a wrong one, and the
    semantic arm is the better judge of that query anyway.

    A token of at least :data:`_PREFIX_MIN_CHARS` also gets FTS5's prefix
    operator. Until it did, no prefix reached SQLite at all: quoting made every
    token an exact phrase, so :func:`term_coverage` would credit ``fail`` for a
    chunk saying ``failover`` that the arm had no way to *retrieve* — scoring
    knew about a match retrieval could not find. The floor stops it degenerating
    into a wildcard scan: three characters or fewer stay exact, because ``"of"*``
    matches most of the corpus and buys nothing.
    """
    tokens = list(query_terms(query))
    if not tokens:
        return None
    # Bound the expression: a pasted paragraph is a legal query and a
    # thousand-term OR is a pathological one.
    return " OR ".join(
        f'"{token}"*' if len(_fold(token)) >= _prefix_min_chars(token) else f'"{token}"'
        for token in tokens[:64]
    )


def _pot_match_expression(pot_id: str, query: str) -> str | None:
    """:func:`fts_match_expression`, restricted to one pot's rows.

    FTS5 tokenizes the quoted pot id itself, so the phrase always agrees with
    what was indexed. It narrows the scan and is not the isolation check: a
    phrase also matches a longer pot id that starts with the same tokens, so
    every statement that returns chunk ids still tests ``chunks.pot_id``.

    The query terms are confined to the content columns. Unqualified, a term
    also matches the indexed pot id, so ``alpha`` in pot ``alpha-team`` would
    return every chunk of the pot.
    """
    expression = fts_match_expression(query)
    if expression is None:
        return None
    content = f"{{text label section_title}} : ({expression})"
    # FTS5 cannot quote a NUL; ``chunks.pot_id`` still isolates the pot.
    if _TOKEN_RE.search(pot_id) is None or "\x00" in pot_id:
        return content
    quoted = pot_id.replace('"', '""')
    return f'pot_id : "{quoted}" AND ({content})'


def embed_windows(text: str) -> tuple[tuple[int, int], ...]:
    """Slice a chunk into ``(start, length)`` sub-windows for embedding.

    Whole-chunk embedding is not an option: MiniLM-L6-v2 truncates at 256
    tokens and a 4,000-char chunk is ~792, so embedding the chunk would index
    its first third and silently discard the rest. Windows overlap so a fact
    straddling a boundary is whole in at least one of them.
    """
    body = text or ""
    if not body.strip():
        return ()
    if len(body) <= EMBED_WINDOW_CHARS:
        return ((0, len(body)),)
    stride = max(EMBED_WINDOW_CHARS - EMBED_WINDOW_OVERLAP_CHARS, 1)
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(body):
        spans.append((start, min(EMBED_WINDOW_CHARS, len(body) - start)))
        if start + EMBED_WINDOW_CHARS >= len(body):
            break
        start += stride
    return tuple(spans)


def reciprocal_rank_fusion(
    *arms: Sequence[int], k: int = RRF_K
) -> dict[int, tuple[float, dict[int, int]]]:
    """Fuse ranked id lists into ``id -> (score, {arm_index: rank})``.

    Rank-based rather than score-based on purpose: BM25 is an unbounded
    negative log-odds and cosine similarity is a bounded [0,1], so no
    normalization of the two is defensible across corpora. Their *orderings*
    are comparable, which is the whole argument for RRF.
    """
    fused: dict[int, tuple[float, dict[int, int]]] = {}
    for arm_index, ids in enumerate(arms):
        for position, row_id in enumerate(ids):
            rank = position + 1
            score, ranks = fused.get(row_id, (0.0, {}))
            ranks[arm_index] = rank
            fused[row_id] = (score + 1.0 / (k + rank), ranks)
    return fused


# --- the index --------------------------------------------------------------


@dataclass(slots=True)
class SqliteFtsResourceIndex:
    """Lexical retrieval over stored chunks, plus the shared schema.

    One write connection, opened lazily and guarded by a lock. Lazily because
    :meth:`status` must answer on a machine where the database cannot be
    created at all, and constructing the object is not the moment to find that
    out. Guarded because the drain runs on its own thread while RPC handlers
    write on another, and SQLite's own thread check would reject the second one.

    Searches do not use it. Each takes a read-only connection from a small pool
    and holds no lock, so under WAL a search neither waits for an import or the
    drain nor makes them wait, and concurrent searches do not queue.
    """

    home: Path = field(default_factory=default_home)
    profile: str = "sqlite_fts"
    embedder: Any = None
    """Unused by this profile; accepted so both profiles share one factory."""

    shared_store: bool = False
    """Set when the *file* store underneath is a shared volume.

    The index is process-local, so on a shared store a document imported
    through one replica is invisible to another until that replica rebuilds.
    Nothing here can fix that; the flag exists so ``status`` can say it rather
    than let it surface as a document that is findable half the time."""

    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _conn: sqlite3.Connection | None = field(default=None, repr=False)
    _open_error: str | None = field(default=None, repr=False)
    _readers: list[sqlite3.Connection] = field(default_factory=list, repr=False)
    _readers_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _generation: int = field(default=0, repr=False)

    # --- capabilities -------------------------------------------------------

    def capabilities(self) -> IndexCapabilities:
        return IndexCapabilities(
            profile=self.profile,
            lexical=True,
            snippets=True,
            incremental=True,
        )

    @property
    def semantic_arm(self) -> Any:
        """The vector half — fail-closed here, real in ``qdrant_hybrid``."""
        return UnimplementedSemanticArm(self.profile)

    # --- connection ---------------------------------------------------------

    @property
    def path(self) -> Path:
        return self.home / "index" / INDEX_FILENAME

    def _connect(self) -> sqlite3.Connection:
        """Open (and migrate) the database, or raise the reason it cannot be."""
        # Checked before the lock: a search only needs to know the schema
        # exists, and must not queue behind a writer to learn it.
        conn = self._conn
        if conn is not None:
            return conn
        with self._lock:
            if self._conn is not None:
                return self._conn
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                self.path,
                # The drain thread and the request thread share this handle;
                # every use is already inside ``self._lock``.
                check_same_thread=False,
                timeout=30.0,
            )
            conn.row_factory = sqlite3.Row
            # WAL so a reader is never blocked by the drain's writes — the
            # single behavioural reason the drain can be a plain thread rather
            # than something that has to coordinate with request handling.
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            try:
                for statement in _SCHEMA:
                    conn.execute(statement)
                conn.commit()
                _partition_postings(conn)
            except sqlite3.OperationalError:
                conn.close()
                raise
            try:
                self._reconcile_embedder(conn)
            except BaseException:
                # Hybrid adapters also initialize their projection schema here.
                # A transient failure must leave the next open free to retry
                # initialization, rather than reuse a partially initialized DB.
                conn.close()
                raise
            self._conn = conn
            self._open_error = None
            return conn

    def _try_connect(self) -> sqlite3.Connection | None:
        """Connect, remembering the failure instead of raising.

        Used by the paths that must degrade rather than fail: ``status`` is a
        diagnostic and ``search`` has an envelope to fill, so neither may turn a
        missing FTS5 build or an unwritable home into an exception."""
        try:
            return self._connect()
        except (sqlite3.Error, OSError) as exc:
            self._open_error = str(exc)
            logger.debug("resource index unavailable at %s: %s", self.path, exc)
            return None

    def _reconcile_embedder(self, conn: sqlite3.Connection) -> None:
        """Invalidate vectors when the embedder or its dimensions changed.

        Marking stale rows pending is the *entire* migration story (a non-goal
        spells this out): vectors from two models do not share a space, so the
        only honest options are re-embed or refuse to answer, and the drain
        already knows how to re-embed. ``sqlite_fts`` has no embedder, so this
        is a no-op for it — but the reconciliation lives here because the rows
        it guards are part of this schema.
        """
        name, dimensions = self._embedder_identity()
        if name is None:
            return
        stored_name = self._meta_get(conn, "embedder")
        stored_dims = self._meta_get(conn, "dimensions")
        if stored_name == name and stored_dims == str(dimensions):
            return
        if stored_name is not None:
            logger.info(
                "resource index embedder changed (%s/%s -> %s/%s); "
                "marking every vector pending",
                stored_name,
                stored_dims,
                name,
                dimensions,
            )
            conn.execute(
                "UPDATE windows SET embedding=NULL, embedder=NULL, dimensions=NULL"
            )
        self._meta_set(conn, "embedder", name)
        self._meta_set(conn, "dimensions", str(dimensions))
        conn.commit()

    def _embedder_identity(self) -> tuple[str | None, int | None]:
        if self.embedder is None:
            return (None, None)
        try:
            return (str(self.embedder.name), int(self.embedder.dimensions))
        except Exception:  # noqa: BLE001 - a broken embedder must not break open()
            logger.warning("resource index embedder did not report its identity")
            return (None, None)

    @staticmethod
    def _meta_get(conn: sqlite3.Connection, key: str) -> str | None:
        row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return None if row is None else row["value"]

    @staticmethod
    def _meta_set(conn: sqlite3.Connection, key: str, value: str) -> None:
        conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
        with self._readers_lock:
            # A search still running keeps its connection and closes it itself.
            self._generation += 1
            idle, self._readers = self._readers, []
        for reader in idle:
            reader.close()

    def _checkout_reader(self) -> tuple[sqlite3.Connection, int]:
        """An idle pooled reader, or a new one; raises if it cannot be opened."""
        with self._readers_lock:
            generation = self._generation
            conn = self._readers.pop() if self._readers else None
        if conn is None:
            conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30.0)
            try:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA query_only=ON")
            except BaseException:
                conn.close()
                raise
        return conn, generation

    @contextmanager
    def _read_snapshot(
        self, checkout: tuple[sqlite3.Connection, int] | None = None
    ) -> Iterator[sqlite3.Connection]:
        """A read-only connection inside one read transaction.

        The deferred transaction keeps ranking and citation lookup on the same
        revision while other connections replace documents. The caller must
        have opened the index first, so the schema exists.
        """
        conn, generation = checkout or self._checkout_reader()
        try:
            conn.execute("BEGIN")
            try:
                yield conn
            finally:
                conn.rollback()
        except BaseException:
            conn.close()
            raise
        with self._readers_lock:
            if (
                generation == self._generation
                and len(self._readers) < _MAX_IDLE_READERS
            ):
                self._readers.append(conn)
                return
        conn.close()

    # --- writes -------------------------------------------------------------

    def ensure_document(
        self, *, pot_id: str, manifest: DocumentManifest, chunks: tuple[Chunk, ...]
    ) -> IndexReport:
        """Index a stored revision if the index has not already published it."""
        return self.index_document(
            pot_id=pot_id, manifest=manifest, chunks=chunks, force=False
        )

    def sync_document(
        self,
        *,
        pot_id: str,
        manifest: DocumentManifest,
        chunks: tuple[Chunk, ...],
        current_revision: Callable[[], int | None],
        rebuild: bool = False,
    ) -> IndexReport:
        """Project a store-owned revision, allowing an explicit rebuild to repair drift."""
        return self.index_document(
            pot_id=pot_id,
            manifest=manifest,
            chunks=chunks,
            force=rebuild,
            current_revision=current_revision,
        )

    def index_document(
        self,
        *,
        pot_id: str,
        manifest: DocumentManifest,
        chunks: tuple[Chunk, ...],
        force: bool = True,
        current_revision: Callable[[], int | None] | None = None,
    ) -> IndexReport:
        """Replace one document's rows with this revision's.

        Replace rather than merge: a revision can drop a section, renumber a
        chunk, or rewrite a body under an unchanged id, and a merge would leave
        the index answering with text the store no longer holds. The whole
        document is one transaction, so a failure leaves the prior revision
        searchable instead of a half-updated one.
        """
        doc = require_resource_slug(manifest.doc, kind="document")
        conn = self._connect()
        titles = {row.slug: row.title for row in manifest.sections}
        labels = {
            (row.slug, ref.seq): ref.label
            for row in manifest.sections
            for ref in row.chunks
        }
        with self._lock:
            try:
                conn.execute("BEGIN IMMEDIATE")
                # Validate after taking the writer lock, so a delayed rebuild
                # or import cannot undo a projection already written by a peer.
                if (
                    current_revision is not None
                    and current_revision() != manifest.revision
                ):
                    conn.commit()
                    return IndexReport(
                        doc=doc,
                        profile=self.profile,
                        detail="stored revision changed before indexing",
                    )
                current = conn.execute(
                    "SELECT revision FROM documents WHERE pot_id=? AND doc=?",
                    (pot_id, doc),
                ).fetchone()
                if current is not None:
                    indexed_revision = int(current["revision"])
                    if indexed_revision > manifest.revision and not (
                        force and current_revision is not None
                    ):
                        conn.commit()
                        return IndexReport(
                            doc=doc,
                            profile=self.profile,
                            detail=f"newer revision {indexed_revision} is already indexed",
                        )
                    if not force and indexed_revision == manifest.revision:
                        pending = self._pending_document_windows(conn, pot_id, doc)
                        conn.commit()
                        return IndexReport(
                            doc=doc,
                            profile=self.profile,
                            sections=len(manifest.sections),
                            chunks=len(chunks),
                            pending_embeddings=pending,
                        )
                # A changed revision keeps the vectors of the text it did not
                # change. An explicit rebuild computes everything again.
                vectors = (
                    self._reusable_vectors(conn, pot_id=pot_id, doc=doc)
                    if current is not None and not force
                    else {}
                )
                # Chosen before the old rows go: a pot keeps the table its
                # rows are already in.
                postings = _postings_for_write(conn, pot_id)
                removed = self._delete_document_rows(conn, pot_id=pot_id, doc=doc)
                first_window = 0
                if vectors:
                    first_window = 1 + int(
                        conn.execute(
                            "SELECT COALESCE(MAX(id),0) FROM windows"
                        ).fetchone()[0]
                    )
                # A few statements for the whole document, not three per
                # chunk: see ``write_rows``.
                write_rows(
                    conn,
                    "INSERT INTO chunks(pot_id, doc, section, seq, resource_id, "
                    "section_title, label, text, chars, revision, source_ref) "
                    "VALUES {rows}",
                    [
                        (
                            pot_id,
                            doc,
                            chunk.section,
                            chunk.seq,
                            chunk.resource_id,
                            titles.get(chunk.section, ""),
                            labels.get((chunk.section, chunk.seq), ""),
                            chunk.text,
                            chunk.chars,
                            chunk.revision,
                            chunk.source_ref,
                        )
                        for chunk in chunks
                    ],
                )
                # ``chunks_resource`` makes a resource id name one chunk of
                # the pot, so the ids need no assumption about their order.
                chunk_ids = {
                    str(row["resource_id"]): int(row["id"])
                    for row in read_rows(
                        conn,
                        "SELECT id, resource_id FROM chunks WHERE pot_id=? AND doc=?",
                        (pot_id, doc),
                        ("id", "resource_id"),
                    )
                }
                scope = () if postings.dedicated else (pot_id,)
                write_rows(
                    conn,
                    f"INSERT INTO {postings.table}({postings.columns}) VALUES {{rows}}",
                    [
                        (
                            chunk_ids[chunk.resource_id],
                            chunk.text,
                            labels.get((chunk.section, chunk.seq), ""),
                            titles.get(chunk.section, ""),
                            *scope,
                        )
                        for chunk in chunks
                    ],
                )
                first_chunk_of_section: dict[str, int] = {}
                windows: list[tuple[Any, ...]] = []
                for chunk in chunks:
                    chunk_id = chunk_ids[chunk.resource_id]
                    first_chunk_of_section.setdefault(chunk.section, chunk_id)
                    windows += self._chunk_windows(
                        pot_id=pot_id,
                        doc=doc,
                        section=chunk.section,
                        chunk_id=chunk_id,
                        text=chunk.text,
                        vectors=vectors,
                    )
                windows += self._section_windows(
                    pot_id=pot_id,
                    doc=doc,
                    manifest=manifest,
                    anchors=first_chunk_of_section,
                    vectors=vectors,
                )
                windows_written = write_rows(
                    conn,
                    "INSERT INTO windows(pot_id, doc, section, chunk_id, kind, "
                    "ordinal, start, length, text, embedding, embedder, dimensions) "
                    "VALUES {rows}",
                    windows,
                )
                if vectors:
                    self._vectors_added(first_window)
                conn.execute(
                    "INSERT INTO documents(pot_id, doc, revision, source_ref, "
                    "source_kind, sections, indexed_at) VALUES(?,?,?,?,?,?,?) "
                    "ON CONFLICT(pot_id, doc) DO UPDATE SET "
                    "revision=excluded.revision, source_ref=excluded.source_ref, "
                    "source_kind=excluded.source_kind, sections=excluded.sections, "
                    "indexed_at=excluded.indexed_at",
                    (
                        pot_id,
                        doc,
                        manifest.revision,
                        manifest.source_ref,
                        manifest.source_kind,
                        len(manifest.sections),
                        time.time(),
                    ),
                )
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        return IndexReport(
            doc=doc,
            profile=self.profile,
            sections=len(manifest.sections),
            chunks=len(chunks),
            windows=windows_written,
            # Only a profile that embeds leaves work behind. Reporting the
            # window count here would tell a lexical-only caller to wait for a
            # drain that will never run.
            pending_embeddings=windows_written if self.capabilities().semantic else 0,
            removed_chunks=removed,
        )

    def _pending_document_windows(
        self, conn: sqlite3.Connection, pot_id: str, doc: str
    ) -> int:
        if self.embedder is None:
            return 0
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM windows "
                "WHERE pot_id=? AND doc=? AND embedding IS NULL",
                (pot_id, doc),
            ).fetchone()[0]
        )

    def _chunk_windows(
        self,
        *,
        pot_id: str,
        doc: str,
        section: str,
        chunk_id: int,
        text: str,
        vectors: Mapping[str, tuple[Any, ...]],
    ) -> list[tuple[Any, ...]]:
        """A chunk's window rows: offsets into its text, never a copy of it."""
        return [
            (
                pot_id,
                doc,
                section,
                chunk_id,
                WINDOW_KIND_CHUNK,
                ordinal,
                start,
                length,
                None,
                *vectors.get(text[start : start + length], _NO_VECTOR),
            )
            for ordinal, (start, length) in enumerate(embed_windows(text))
        ]

    def _reusable_vectors(
        self, conn: sqlite3.Connection, *, pot_id: str, doc: str
    ) -> dict[str, tuple[Any, ...]]:
        """The document's current vectors, keyed by the exact text they embed.

        A vector depends only on its text and the model, so a window of the
        next revision with the same text takes it as is. Without this, editing
        one section sent every window of the document back through the model.
        """
        identity = self._embedder_identity()
        if identity[0] is None:
            return {}
        cached = (
            "FROM windows w WHERE w.pot_id=? AND w.doc=? "
            "AND w.embedding IS NOT NULL AND w.embedder=? AND w.dimensions=?"
        )
        rows = conn.execute(
            "SELECT w.chunk_id,w.kind,w.start,w.length,w.text,w.embedding " + cached,
            (pot_id, doc, *identity),
        ).fetchall()
        # Each body once: a chunk has a dozen windows, and joining the body
        # per window allocated it a dozen times.
        bodies = {
            int(chunk_id): str(text)
            for chunk_id, text in conn.execute(
                "SELECT id,text FROM chunks WHERE id IN "
                "(SELECT DISTINCT w.chunk_id " + cached + ")",
                (pot_id, doc, *identity),
            )
        }
        texts = iter_window_texts(rows, bodies=bodies)
        return {
            text: (row["embedding"], *identity)
            for row, text in zip(rows, texts, strict=True)
        }

    def _vectors_added(self, first_window_id: int) -> None:
        """Windows from ``first_window_id`` up were written with vectors."""
        del first_window_id

    def _section_windows(
        self,
        *,
        pot_id: str,
        doc: str,
        manifest: DocumentManifest,
        anchors: Mapping[str, int],
        vectors: Mapping[str, tuple[Any, ...]],
    ) -> list[tuple[Any, ...]]:
        """Embed each section's summary, anchored to its first chunk.

        The summaries already exist and there are ~25x fewer of them than
        chunk windows, so they are the cheapest recall available: sections
        answer a paraphrase, chunk windows answer a phrase. A section hit
        resolves to the section's first chunk because search lands on a section
        and the agent then picks a chunk by label — that is the documented flow,
        and it keeps the promise that every hit is addressable by one id.
        """
        return [
            (
                pot_id,
                doc,
                row.slug,
                anchors[row.slug],
                WINDOW_KIND_SECTION,
                0,
                0,
                0,
                text,
                *vectors.get(text, _NO_VECTOR),
            )
            for row in manifest.sections
            if row.slug in anchors and (text := f"{row.title}\n{row.summary}".strip())
        ]

    def _delete_document_rows(
        self, conn: sqlite3.Connection, *, pot_id: str, doc: str
    ) -> int:
        """Drop a document's chunks, windows, and postings. Returns chunks removed.

        The FTS5 ``'delete'`` command needs the *original* column values, not
        just the rowid — external content means the postings cannot look them
        up once the row is gone. So the postings are retired from the rows
        themselves before the base table is touched.
        """
        of = (pot_id, doc)
        removed = int(
            conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE pot_id=? AND doc=?", of
            ).fetchone()[0]
        )
        if removed:
            # One statement each, however many chunks: see ``write_rows``.
            postings = _postings_of(conn, pot_id)
            values = postings.columns.replace("rowid", "id")
            conn.execute(
                f"INSERT INTO {postings.table}({postings.table}, {postings.columns}) "
                f"SELECT 'delete', {values} FROM chunks WHERE pot_id=? AND doc=?",
                of,
            )
            conn.execute(
                "DELETE FROM windows WHERE chunk_id IN "
                "(SELECT id FROM chunks WHERE pot_id=? AND doc=?)",
                of,
            )
            conn.execute("DELETE FROM chunks WHERE pot_id=? AND doc=?", of)
        conn.execute("DELETE FROM documents WHERE pot_id=? AND doc=?", of)
        return removed

    def drop_document(self, *, pot_id: str, slug: str) -> bool:
        doc = require_resource_slug(slug, kind="document")
        conn = self._try_connect()
        if conn is None:
            return False
        with self._lock:
            try:
                conn.execute("BEGIN IMMEDIATE")
                removed = self._delete_document_rows(conn, pot_id=pot_id, doc=doc)
                _release_postings_if_empty(conn, pot_id)
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        return removed > 0

    def purge_pot(self, pot_id: str) -> bool:
        conn = self._try_connect()
        if conn is None:
            return False
        with self._lock:
            try:
                # Read inside the write transaction: a document another process
                # commits between the reads and the purge would otherwise keep
                # its rows and lose its postings with the pot's table.
                conn.execute("BEGIN IMMEDIATE")
                docs = [
                    row["doc"]
                    for row in conn.execute(
                        "SELECT doc FROM documents WHERE pot_id=?", (pot_id,)
                    ).fetchall()
                ]
                # Orphan chunks (a document row lost to a partial write) would
                # survive a documents-driven purge, and pot isolation is the
                # one invariant that cannot be left to tidiness.
                orphans = [
                    row["doc"]
                    for row in conn.execute(
                        "SELECT DISTINCT doc FROM chunks WHERE pot_id=?", (pot_id,)
                    ).fetchall()
                ]
                removed = 0
                for doc in dict.fromkeys([*docs, *orphans]):
                    removed += self._delete_document_rows(conn, pot_id=pot_id, doc=doc)
                _release_postings_if_empty(conn, pot_id)
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        return bool(docs or orphans)

    # --- reads --------------------------------------------------------------

    def _search_rows(
        self,
        conn: sqlite3.Connection,
        operation: str,
        sql: str,
        params: Sequence[Any],
        *,
        template: str | None = None,
        columns: Sequence[str] = (),
    ) -> list[Any]:
        """Run a search statement; each row reads by column name.

        A statement that returns many rows names its ``columns`` and gets them
        back as dicts, fetched as one row. ``sqlite3`` releases the GIL for
        every row it steps to, and takes it back from whichever thread got it
        meanwhile, so eight callers fetching a few hundred rows each finished
        fewer searches a second than one caller did: 92 against 175 on 10,000
        documents. Packed, the same eight finish 285.
        """
        packed = bool(columns) and _packs_rows()
        if packed:
            # The rows come back in no promised order.
            sql = _packed(sql, len(columns))
        with statement(
            "sqlite", operation, template or sql, bind_count=len(params)
        ) as span:
            rows: list[Any] = conn.execute(sql, params).fetchall()
            if packed:
                rows = json.loads(rows[0][0])
            if columns:
                rows = [dict(zip(columns, row, strict=True)) for row in rows]
            if span:
                span.set_attribute("rows_returned", len(rows))
                defer_plan("estimated", lambda: self._explain(conn, sql, params))
            return rows

    def _explain(self, conn, sql, params):
        # The search's transaction has ended and its connection is back in the
        # pool, so plan on the write connection. Explain the actual SQL
        # (including IN placeholders), not its display template, without
        # fetching data again.
        del conn
        with self._lock:
            rows = self._connect().execute("EXPLAIN QUERY PLAN " + sql, params)
            rows = rows.fetchall()
        depths: dict[int, int] = {}
        for node, parent, _, detail in rows:
            depth = depths[node] = depths.get(parent, -1) + 1
            yield {"depth": depth, "operator": _plan_operator(detail)}

    def search(
        self,
        *,
        pot_id: str,
        query: str,
        limit: int = 12,
        doc: str | None = None,
    ) -> IndexSearchResult:
        """Run every declared arm, fuse by reciprocal rank, return one item per chunk."""
        caps = self.capabilities()
        conn = self._try_connect()
        if conn is None:
            return IndexSearchResult(
                profile=self.profile,
                match_mode=MATCH_MODE_DISABLED,
                detail=self._open_error or "resource index is unavailable",
            )
        try:
            checkout = self._checkout_reader()
        except sqlite3.Error as exc:
            # For example, out of file descriptors: the writer is open, a new
            # reader is not.
            return IndexSearchResult(
                profile=self.profile,
                match_mode=MATCH_MODE_DISABLED,
                detail=f"resource index reader unavailable: {exc}",
            )
        with self._read_snapshot(checkout) as reader:
            return self._search_snapshot(
                reader, caps, pot_id=pot_id, query=query, limit=limit, doc=doc
            )

    def _search_snapshot(
        self,
        conn: sqlite3.Connection,
        caps: IndexCapabilities,
        *,
        pot_id: str,
        query: str,
        limit: int,
        doc: str | None,
    ) -> IndexSearchResult:
        pool = max(limit * ARM_CANDIDATE_MULTIPLIER, ARM_CANDIDATE_MINIMUM)
        postings = self._postings(conn, pot_id)
        lexical = self._lexical_arm(
            conn, pot_id=pot_id, query=query, limit=pool, doc=doc, postings=postings
        )
        semantic = (
            self._semantic_arm(conn, pot_id=pot_id, query=query, limit=pool, doc=doc)
            if caps.semantic
            else {}
        )
        if not lexical and not semantic:
            return IndexSearchResult(
                profile=self.profile,
                match_mode=self._answered_mode(caps, lexical, semantic),
                lexical_candidates=0,
                semantic_candidates=0,
            )
        fused = reciprocal_rank_fusion(list(lexical), list(semantic))
        ordered = sorted(
            fused.items(),
            # Fused score first; the chunk id breaks ties so two runs over the
            # same corpus return the same order.
            key=lambda item: (-item[1][0], item[0]),
        )[:limit]
        # Snippets cost a tokenizer pass over the chunk, so they are cut for the
        # hits that are returned, not for every candidate the arm ranked.
        lexical = {
            **lexical,
            **self._lexical_snippets(
                conn,
                pot_id,
                query,
                [row_id for row_id, _ in ordered if row_id in lexical],
                postings,
            ),
        }
        semantic = {
            **semantic,
            **self._semantic_snippets(
                conn,
                {
                    row_id: semantic[row_id]
                    for row_id, _ in ordered
                    if row_id in semantic and not lexical.get(row_id, _NO_MATCH).snippet
                },
            ),
        }
        hits = self._hydrate(
            conn,
            ordered=ordered,
            lexical=lexical,
            semantic=semantic,
            caps=caps,
            terms=query_terms(query),
        )
        return IndexSearchResult(
            profile=self.profile,
            match_mode=self._answered_mode(caps, lexical, semantic),
            hits=hits,
            lexical_candidates=len(lexical),
            semantic_candidates=len(semantic),
            similarity_calibrated=self.similarity_calibrated(),
        )

    def similarity_calibrated(self) -> bool:
        """Whether this index's similarity numbers measure meaning.

        An embedder that has not declared itself is read as uncalibrated: the
        reader's conservative branch is the one that was shipping before the
        flag existed, so an unknown third-party embedder degrades to the old
        behaviour rather than to an untested one.
        """
        return bool(getattr(self.embedder, "calibrated", False))

    @staticmethod
    def _answered_mode(
        caps: IndexCapabilities,
        lexical: Mapping[int, ArmMatch],
        semantic: Mapping[int, ArmMatch],
    ) -> str:
        """Name the arms that actually answered, not the ones declared.

        A hybrid profile whose vectors are still draining answers lexically,
        and saying ``"hybrid"`` there would misreport the retrieval an agent is
        about to trust. Declared capability is what ``status`` reports; this is
        what *this* search did.
        """
        if lexical and semantic:
            return caps.match_mode()
        if semantic:
            return "semantic"
        if lexical:
            return MATCH_MODE_LEXICAL
        return caps.match_mode()

    def _postings(self, conn: sqlite3.Connection, pot_id: str) -> _Postings:
        """Which table holds the pot's postings, as this snapshot sees it."""
        rows = self._search_rows(
            conn, "postings", "SELECT key FROM fts_pots WHERE pot_id = ?", (pot_id,)
        )
        return _pot_postings(rows[0]["key"]) if rows else _SHARED_POSTINGS

    def _lexical_arm(
        self,
        conn: sqlite3.Connection,
        *,
        pot_id: str,
        query: str,
        limit: int,
        doc: str | None,
        postings: _Postings,
    ) -> dict[int, ArmMatch]:
        """BM25 over chunk text, in rank order. Insertion order *is* the rank.

        Snippets are left empty here; :meth:`_lexical_snippets` fills them for
        the hits that survive fusion.
        """
        expression = _match_expression(postings, pot_id, query)
        if expression is None:
            return {}
        table = postings.table
        score = f"bm25({table}, {', '.join('?' * len(postings.weights))})"
        # Every row is tested against ``chunks.pot_id`` before the LIMIT. In
        # the shared table the pot phrase also matches a longer pot id that
        # starts with the same tokens, and those rows must not use up the limit.
        checked = (
            f"SELECT c.id AS id, {score} AS relevance "
            f"FROM {table} JOIN chunks c ON c.id = {table}.rowid "
            f"WHERE {table} MATCH ? AND c.pot_id = ?"
        )
        # Parameters bind in the order they appear in the statement text, so the
        # column weights lead and the ordering runs off the alias.
        params: list[Any] = [*postings.weights, expression, pot_id]
        if doc:
            checked += " AND c.doc = ?"
            params.append(doc)
        # The chunk id breaks ties, so equal scores rank the same on every run.
        checked = _RANKED.format(rows=checked + " ORDER BY relevance, c.id LIMIT ?")
        params.append(limit)
        try:
            if postings.dedicated and not doc:
                ranked = self._ranked_then_checked(
                    conn, postings, score, expression, pot_id, limit
                )
                if ranked is not None:
                    return ranked
            rows = self._search_rows(
                conn,
                "bm25",
                checked,
                params,
                template=_template(checked, postings),
                columns=("id", "position"),
            )
        except sqlite3.OperationalError as exc:
            # A malformed MATCH is a defect in :func:`fts_match_expression`,
            # not the caller's problem, and a search that raises would fail
            # a whole envelope. Log it and answer with the other arm.
            annotate(fallback_reason="fts_error")
            logger.warning("resource index lexical arm failed: %s", exc)
            return {}
        return _in_rank_order(rows)

    def _ranked_then_checked(
        self,
        conn: sqlite3.Connection,
        postings: _Postings,
        score: str,
        expression: str,
        pot_id: str,
        limit: int,
    ) -> dict[int, ArmMatch] | None:
        """Rank a pot's own table, then test only the ranked rows' pot.

        A table of one pot holds no other pot's rows, so the pot test almost
        never rejects, and running it per matching row cost 17 of 44 ms in a
        pot of 34,000 chunks. It still runs on what is returned: it is the
        isolation check, and a posting left behind by a failed delete could
        name a chunk id another pot has since reused. ``None`` when a ranked
        row fails it, so the caller ranks again with the test on every row.
        """
        table = postings.table
        sql = (
            "SELECT r.id AS id, r.position AS position, c.pot_id AS pot_id FROM ("
            + _RANKED.format(
                rows=f"SELECT rowid AS id, {score} AS relevance FROM {table} "
                f"WHERE {table} MATCH ? ORDER BY relevance, rowid LIMIT ?"
            )
            + ") r LEFT JOIN chunks c ON c.id = r.id"
        )
        rows = self._search_rows(
            conn,
            "bm25",
            sql,
            [*postings.weights, expression, limit],
            template=_template(sql, postings),
            columns=("id", "position", "pot_id"),
        )
        if any(row["pot_id"] != pot_id for row in rows):
            annotate(fallback_reason="stale_postings")
            return None
        return _in_rank_order(rows)

    def _lexical_snippets(
        self,
        conn: sqlite3.Connection,
        pot_id: str,
        query: str,
        ids: Sequence[int],
        postings: _Postings,
    ) -> dict[int, ArmMatch]:
        """The passage around the query's terms, for each of ``ids``."""
        expression = _match_expression(postings, pot_id, query)
        if expression is None or not ids:
            return {}
        table = postings.table
        # The unary plus matters: a bare ``rowid IN`` makes FTS5 restart the
        # whole MATCH once per id, 18 ms for 14 hits against 1.7 ms for one
        # pass over the pot's matches.
        template = (
            f"SELECT rowid AS id, snippet({table}, 0, '', '', '…', 16) AS snip "
            f"FROM {table} WHERE {table} MATCH ? AND +rowid IN ({{ids}})"
        )
        try:
            rows = self._search_rows(
                conn,
                "snippets",
                template.format(ids=",".join("?" * len(ids))),
                [expression, *ids],
                template=_template(template, postings),
                columns=("id", "snip"),
            )
        except sqlite3.OperationalError as exc:
            logger.warning("resource index snippets failed: %s", exc)
            return {}
        return {
            int(row["id"]): ArmMatch(snippet=str(row["snip"] or "")) for row in rows
        }

    def _semantic_arm(
        self,
        conn: sqlite3.Connection,
        *,
        pot_id: str,
        query: str,
        limit: int,
        doc: str | None,
    ) -> dict[int, ArmMatch]:
        """Vector arm — empty here; ``qdrant_hybrid`` overrides it."""
        del conn, pot_id, query, limit, doc
        return {}

    def _semantic_snippets(
        self, conn: sqlite3.Connection, matches: Mapping[int, ArmMatch]
    ) -> dict[int, ArmMatch]:
        """Fill the snippets of returned semantic matches; none in this profile."""
        del conn, matches
        return {}

    def _hydrate(
        self,
        conn: sqlite3.Connection,
        *,
        ordered: Sequence[tuple[int, tuple[float, dict[int, int]]]],
        lexical: Mapping[int, ArmMatch],
        semantic: Mapping[int, ArmMatch],
        caps: IndexCapabilities,
        terms: Sequence[str] = (),
    ) -> tuple[ChunkHit, ...]:
        """Turn fused chunk ids into hits, in one query rather than one per hit."""
        if not ordered:
            return ()
        ids = [row_id for row_id, _ in ordered]
        placeholders = ",".join("?" * len(ids))
        columns = (
            "id",
            "doc",
            "section",
            "seq",
            "resource_id",
            "section_title",
            "label",
            "text",
            "chars",
            "revision",
            "source_ref",
        )
        template = f"SELECT {', '.join(columns)} FROM chunks WHERE id IN ({{ids}})"
        rows = {
            int(row["id"]): row
            for row in self._search_rows(
                conn,
                "hydrate_chunks",
                template.format(ids=placeholders),
                ids,
                template=template,
                columns=columns,
            )
        }
        hits: list[ChunkHit] = []
        for rank, (row_id, (score, arm_ranks)) in enumerate(ordered, start=1):
            row = rows.get(row_id)
            if row is None:
                continue
            lexical_match = lexical.get(row_id)
            semantic_match = semantic.get(row_id)
            # The lexical snippet wins when both arms matched: it is centred on
            # the query's own terms, where the semantic one is centred on a
            # window boundary and may not contain them at all.
            quoted = (
                (lexical_match.snippet if lexical_match else "")
                or (semantic_match.snippet if semantic_match else "")
                or str(row["text"] or "")
            )
            hits.append(
                ChunkHit(
                    resource_id=str(row["resource_id"]),
                    doc=str(row["doc"]),
                    section=str(row["section"]),
                    seq=int(row["seq"]),
                    # Pure string manipulation over slugs that cannot contain
                    # ``:`` or ``/`` — which is what makes the graph tie free.
                    document_key=document_key(str(row["doc"])),
                    section_key=section_key(str(row["doc"]), str(row["section"])),
                    section_title=str(row["section_title"] or ""),
                    label=str(row["label"] or ""),
                    snippet=_clean_snippet(quoted),
                    chars=int(row["chars"]),
                    revision=int(row["revision"]),
                    score=round(score, 6),
                    rank=rank,
                    match_mode=_hit_mode(arm_ranks, caps),
                    source_ref=row["source_ref"],
                    lexical_rank=arm_ranks.get(0),
                    semantic_rank=arm_ranks.get(1),
                    similarity=semantic_match.similarity if semantic_match else None,
                    # Measured against the whole chunk, not the snippet: the
                    # snippet is one window chosen around the best match, so
                    # scoring coverage on it would report every hit as perfect.
                    term_coverage=term_coverage(str(row["text"] or ""), terms),
                )
            )
        return tuple(hits)

    # --- drain --------------------------------------------------------------

    def drain(
        self, *, pot_id: str | None = None, budget: int = DEFAULT_DRAIN_BUDGET
    ) -> DrainReport:
        """No-op for a profile with no vectors: nothing is ever pending."""
        del pot_id, budget
        return DrainReport(profile=self.profile)

    def pending_count(self, *, pot_id: str | None = None) -> int:
        conn = self._try_connect()
        if conn is None or not self.capabilities().semantic:
            return 0
        sql = "SELECT COUNT(*) AS n FROM windows WHERE embedding IS NULL"
        params: tuple[Any, ...] = ()
        if pot_id:
            sql += " AND pot_id = ?"
            params = (pot_id,)
        with self._lock:
            return int(conn.execute(sql, params).fetchone()["n"])

    # --- diagnostics --------------------------------------------------------

    def status(self, *, pot_id: str | None = None) -> ResourceIndexStatus:
        """Report readiness and counts. Never raises — see the port docstring."""
        caps = self.capabilities()
        name, dimensions = self._embedder_identity()
        base = ResourceIndexStatus(
            profile=self.profile,
            ready=False,
            capabilities=caps.implemented(),
            match_mode=caps.match_mode(),
            embedder=name,
            dimensions=dimensions,
            location=str(self.path),
            replica=replica_identity(),
            shared_store=self.shared_store,
        )
        conn = self._try_connect()
        if conn is None:
            return _with(base, detail=self._open_error or "index database unavailable")
        scope = "WHERE pot_id = ?" if pot_id else ""
        params: tuple[Any, ...] = (pot_id,) if pot_id else ()
        try:
            with self._lock:
                documents = int(
                    conn.execute(
                        f"SELECT COUNT(*) AS n FROM documents {scope}", params
                    ).fetchone()["n"]
                )
                chunks = int(
                    conn.execute(
                        f"SELECT COUNT(*) AS n FROM chunks {scope}", params
                    ).fetchone()["n"]
                )
                windows = int(
                    conn.execute(
                        f"SELECT COUNT(*) AS n FROM windows {scope}", params
                    ).fetchone()["n"]
                )
        except sqlite3.Error as exc:
            return _with(base, detail=str(exc))
        return _with(
            base,
            ready=True,
            documents=documents,
            chunks=chunks,
            windows=windows,
            pending_embeddings=self.pending_count(pot_id=pot_id),
            detail=_staleness_detail(self.shared_store),
        )

    def rebuild_postings(self) -> None:
        """Rebuild the FTS index from ``chunks``.

        The repair for the one way external content can drift: a ``'delete'``
        whose column values did not match the originals leaves postings behind.
        Cheap, and the reason ``resource index rebuild`` can promise identical
        results rather than merely fresh ones. Every pot stays in the table it
        is in."""
        conn = self._connect()
        with self._lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                _fill_postings(conn)
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    def documents(self, *, pot_id: str) -> tuple[str, ...]:
        """Which documents this index holds for a pot, for ``rebuild``."""
        conn = self._try_connect()
        if conn is None:
            return ()
        with self._lock:
            return tuple(
                str(row["doc"])
                for row in conn.execute(
                    "SELECT doc FROM documents WHERE pot_id=? ORDER BY doc", (pot_id,)
                ).fetchall()
            )


# --- helpers ----------------------------------------------------------------

#: Values one statement binds: under 999, the limit of SQLite before 3.32.
_BOUND_VALUES = 900


def write_rows(
    conn: sqlite3.Connection, sql: str, rows: Sequence[Sequence[Any]]
) -> int:
    """Write ``rows`` in one step per few hundred; returns the rows changed.

    ``sql`` has ``{rows}`` where its ``VALUES`` list goes. ``executemany``
    steps once per row, and ``sqlite3`` gives up the GIL for every step and
    takes it back from whichever thread got it meanwhile. Beside eight
    searching threads that hand-off costs a writer 0.6 ms a step against
    0.06 ms alone, all of it while holding the index lock, so an import and
    the drain each queue behind the other's steps.
    """
    if not rows:
        return 0
    width = len(rows[0])
    one = f"({','.join('?' * width)})"
    size = max(1, _BOUND_VALUES // width)
    changed = 0
    for start in range(0, len(rows), size):
        part = rows[start : start + size]
        count = conn.execute(
            sql.replace("{rows}", ",".join([one] * len(part))),
            [value for row in part for value in row],
        ).rowcount
        if count < 0:
            # ``sqlite3`` counts only for a statement that starts with its
            # verb, which one that names its rows in a WITH clause does not.
            count = conn.execute("SELECT changes()").fetchone()[0]
        changed += count
    return changed


def read_rows(
    conn: sqlite3.Connection, sql: str, params: Sequence[Any], columns: Sequence[str]
) -> list[dict[str, Any]]:
    """A statement's rows by column name, fetched in one step where SQLite can.

    The rows come back in no promised order, and a BLOB column cannot cross
    JSON: select ``hex()`` of it. See ``write_rows`` for what a step costs.
    """
    packed = _packs_rows()
    rows: list[Any] = conn.execute(
        _packed(sql, len(columns)) if packed else sql, params
    ).fetchall()
    if packed:
        rows = json.loads(rows[0][0])
    return [dict(zip(columns, row, strict=True)) for row in rows]


def _packed(sql: str, columns: int) -> str:
    """``sql`` rewritten to return its rows as one JSON row."""
    names = ",".join(f"c{number}" for number in range(columns))
    # Materialized, so an FTS5 function such as snippet() runs on its own
    # table's rows and not inside the aggregate, where it fails.
    return (
        f"WITH packed({names}) AS MATERIALIZED ({sql}) "
        f"SELECT json_group_array(json_array({names})) FROM packed"
    )


@functools.cache
def _packs_rows() -> bool:
    """Whether this SQLite can return a statement's rows as one JSON row.

    It needs the JSON functions, built in since 3.38, and ``MATERIALIZED``,
    from 3.35. Without them rows are fetched one at a time.
    """
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(
            "WITH packed(c0) AS MATERIALIZED (SELECT 1) "
            "SELECT json_group_array(json_array(c0)) FROM packed"
        ).fetchall()
    except sqlite3.Error:
        return False
    finally:
        conn.close()
    return True


def _postings_of(conn: sqlite3.Connection, pot_id: str) -> _Postings:
    row = conn.execute("SELECT key FROM fts_pots WHERE pot_id=?", (pot_id,)).fetchone()
    return _SHARED_POSTINGS if row is None else _pot_postings(row[0])


def _release_postings_if_empty(conn: sqlite3.Connection, pot_id: str) -> None:
    """Give an emptied pot's table back. Call inside the write transaction.

    Pots that come and go then do not use up the tables, and the next new pot
    gets the slot. A pot that still has rows never changes tables.
    """
    postings = _postings_of(conn, pot_id)
    if (
        not postings.dedicated
        or conn.execute(
            "SELECT EXISTS(SELECT 1 FROM chunks WHERE pot_id=?)", (pot_id,)
        ).fetchone()[0]
    ):
        return
    conn.execute(f"DROP TABLE {postings.table}")
    conn.execute("DELETE FROM fts_pots WHERE pot_id=?", (pot_id,))


def _postings_for_write(conn: sqlite3.Connection, pot_id: str) -> _Postings:
    """The table a pot's new postings go to, giving a new pot its own.

    Call inside the write transaction. A pot that already has rows in the
    shared table stays there: moving it would mean two tables to delete from.
    """
    postings = _postings_of(conn, pot_id)
    if postings.dedicated:
        return postings
    if conn.execute(
        "SELECT EXISTS(SELECT 1 FROM chunks WHERE pot_id=?)", (pot_id,)
    ).fetchone()[0]:
        return postings
    return _dedicate_postings(conn, pot_id) or postings


def _dedicate_postings(conn: sqlite3.Connection, pot_id: str) -> _Postings | None:
    """Give a pot an empty postings table of its own, unless none are left."""
    taken = conn.execute("SELECT COUNT(*) FROM fts_pots").fetchone()[0]
    if taken >= MAX_POT_POSTINGS_TABLES:
        return None
    key = conn.execute("INSERT INTO fts_pots(pot_id) VALUES(?)", (pot_id,)).lastrowid
    postings = _pot_postings(int(key or 0))
    conn.execute(_POT_FTS_TABLE.format(table=postings.table))
    return postings


def _fill_postings(conn: sqlite3.Connection) -> None:
    """Rewrite every postings table from ``chunks``, each with its own pots.

    Not FTS5's ``'rebuild'``: that reads the whole content table, so it would
    put every pot's chunks into every table.
    """
    select = "SELECT id, text, label, section_title{pot} FROM chunks WHERE pot_id "
    tables = [
        (_pot_postings(key), "=?", (pot_id,))
        for key, pot_id in conn.execute("SELECT key, pot_id FROM fts_pots").fetchall()
    ]
    tables.append((_SHARED_POSTINGS, "NOT IN (SELECT pot_id FROM fts_pots)", ()))
    for postings, pots, params in tables:
        table = postings.table
        conn.execute(f"INSERT INTO {table}({table}) VALUES('delete-all')")
        conn.execute(
            # In id order: FTS5 flushes its pending postings to disk whenever
            # a row arrives with a lower rowid than the one before it.
            f"INSERT INTO {table}({postings.columns}) "
            + select.format(pot="" if postings.dedicated else ", pot_id")
            + pots
            + " ORDER BY id",
            params,
        )


def _partition_postings(conn: sqlite3.Connection) -> None:
    """Split postings written by an earlier version into one table per pot.

    The index is derived, so there is nothing to migrate: the shared table is
    dropped and every table is filled again from ``chunks``. The largest pots
    get the tables, because each one that leaves the shared table also makes
    every search of the pots left in it cheaper.
    """

    def split() -> bool:
        # The marker alone survives a downgrade whose rebuild recreated the
        # shared table without the pot column; the column shows it.
        marker = conn.execute("SELECT value FROM meta WHERE key='postings'")
        columns = conn.execute("PRAGMA table_info(chunks_fts)")
        return (marker.fetchone() or (None,))[0] == _POSTINGS_LAYOUT and any(
            row[1] == "pot_id" for row in columns
        )

    if split():
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        # Another process may have done this while we waited for the lock.
        if not split():
            # Tables left from before a downgrade missed its writes.
            for (key,) in conn.execute("SELECT key FROM fts_pots").fetchall():
                conn.execute(f"DROP TABLE IF EXISTS {_pot_postings(key).table}")
            conn.execute("DELETE FROM fts_pots")
            pots = conn.execute(
                "SELECT pot_id FROM chunks GROUP BY pot_id "
                "ORDER BY COUNT(*) DESC, pot_id LIMIT ?",
                (MAX_POT_POSTINGS_TABLES,),
            ).fetchall()
            if pots:
                logger.info("resource index: rebuilding postings, one table per pot")
            # Also for an index with no chunks yet: its shared table may lack
            # the pot column.
            conn.execute("DROP TABLE chunks_fts")
            conn.execute(_FTS_TABLE)
            for (pot_id,) in pots:
                _dedicate_postings(conn, pot_id)
            _fill_postings(conn)
            conn.execute(
                "INSERT INTO meta(key, value) VALUES('postings', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (_POSTINGS_LAYOUT,),
            )
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


#: Numbers the rows of ``{rows}``, which must be sorted by ``relevance, id``
#: and select both. A search reads its rows packed into one, and SQLite
#: promises no order for those, so each ranked row carries its position.
_RANKED = (
    "SELECT id, row_number() OVER (ORDER BY relevance, id) AS position FROM ({rows})"
)


def _in_rank_order(rows: list[Any]) -> dict[int, ArmMatch]:
    """The lexical arm's result for ranked rows: insertion order is the rank."""
    rows.sort(key=lambda row: row["position"])
    return {int(row["id"]): ArmMatch(snippet="") for row in rows}


def _match_expression(postings: _Postings, pot_id: str, query: str) -> str | None:
    """The MATCH expression for a pot's postings table."""
    if postings.dedicated:
        return fts_match_expression(query)
    return _pot_match_expression(pot_id, query)


def _template(sql: str, postings: _Postings) -> str:
    """``sql`` as a search profile shows it: no pot's table name."""
    if postings.dedicated:
        return sql.replace(postings.table, "chunks_fts_p{pot}")
    return sql


def replica_identity() -> str:
    """Which process answered, for the shared-store honesty note in ``status``."""
    import socket

    return f"{socket.gethostname()}:{os.getpid()}"


def _staleness_detail(shared_store: bool) -> str | None:
    if not shared_store:
        return None
    return (
        "the document store is shared but this index is process-local: a document "
        "imported through another replica is invisible here until "
        "'potpie resource index rebuild --confirm' runs on this one. Run a single "
        "replica, or rebuild on deploy."
    )


def _hit_mode(arm_ranks: Mapping[int, int], caps: IndexCapabilities) -> str:
    """How *this* hit was found, which is not always how the profile can search."""
    lexical = 0 in arm_ranks
    semantic = 1 in arm_ranks
    if lexical and semantic:
        return caps.match_mode()
    if semantic:
        return "semantic"
    if lexical:
        return MATCH_MODE_LEXICAL
    return MATCH_MODE_DISABLED


def _clean_snippet(text: str) -> str:
    """Collapse a matched window into one line of at most ~240 chars.

    Never a chunk body: twelve 4,000-char chunks is ~48k chars of envelope,
    which is exactly the budget the two-call search→``get`` path exists to
    protect."""
    collapsed = " ".join((text or "").split())
    if len(collapsed) <= SNIPPET_TARGET_CHARS:
        return collapsed
    return collapsed[: SNIPPET_TARGET_CHARS - 1].rstrip() + "…"


def _with(status: ResourceIndexStatus, **changes: Any) -> ResourceIndexStatus:
    import dataclasses

    return dataclasses.replace(status, **changes)


def iter_window_texts(
    rows: Iterable[sqlite3.Row], *, bodies: Mapping[int, str]
) -> list[str]:
    """Materialize each pending window's text for the embedder.

    Chunk windows are stored as offsets into ``chunks.text`` rather than as
    copies — a 50k-chunk corpus would otherwise carry a third full copy of
    every body — so the slice happens here, at the one moment the text is
    actually needed.
    """
    texts: list[str] = []
    for row in rows:
        if row["kind"] == WINDOW_KIND_SECTION:
            texts.append(str(row["text"] or ""))
            continue
        body = bodies.get(int(row["chunk_id"]), "")
        start = int(row["start"])
        texts.append(body[start : start + int(row["length"])])
    return texts


__all__ = [
    "ARM_CANDIDATE_MINIMUM",
    "ARM_CANDIDATE_MULTIPLIER",
    "INDEX_FILENAME",
    "ArmMatch",
    "WINDOW_KIND_CHUNK",
    "WINDOW_KIND_SECTION",
    "SqliteFtsResourceIndex",
    "embed_windows",
    "fts_match_expression",
    "iter_window_texts",
    "read_rows",
    "reciprocal_rank_fusion",
    "replica_identity",
    "write_rows",
]
