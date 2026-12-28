"""ResourcesReader — document *payloads*, reached through the index.

Every other P9 reader queries the claim store. This one does not, and the
difference is the point: ``docs`` returns what an agent *wrote about* a
document (one summary per section, the only index that existed before), while
``resources`` returns the document's own text. A fact no summary mentions is
unreachable through ``docs`` and reachable here — which is the failure the
resource-search design ranks first.

The two families are complementary, not redundant, so both stay: ``docs`` for
"which document covers this, and what did we say about it", ``resources`` for
"which passage actually says it". A hit carries ``document_key`` and
``section_key``, computed from the resource id by pure string manipulation, so
crossing back to the graph costs no second retrieval call.

A hit is a ~240-char snippet plus the chunk id, never a chunk body: twelve
4,000-char chunks would be ~48k chars in one envelope, and the two-call
``search`` → ``resource get`` path exists precisely so an agent spends that
budget only on the chunk it chose.

Degradation is labeled, never silent. An index that is switched off or cannot
load answers ``match_mode == "disabled"`` with zero hits, and this reader
reports that in ``meta`` rather than raising — the read has other include
families to answer, and an unindexed deployment is a configuration fact, not an
error.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Sequence

from potpie_context_engine.core.agent_envelope import relevance_confidence
from potpie_context_engine.core.cli_commands import resource_get_command
from potpie_context_engine.core.ports.resource_store import (
    RESOURCE_NOT_FOUND,
    ResourceStoreError,
)
from potpie_context_engine.core.ports.resource_index import (
    LEXICAL_RANK_DECAY,
    MATCH_MODE_DISABLED,
    RESOURCE_INDEX_QUERY_INVALID,
    SIMILARITY_BLEND,
    ChunkHit,
    IndexSearchResult,
    ResourceIndexError,
    ResourceIndexPort,
    indexed_text_digest,
)
from potpie_context_engine.application.readers._common import (
    RELEVANCE_FLOOR_FRACTION,
    RELEVANCE_FLOOR_MINIMUM,
    ReadRequest,
    ReadResponse,
    coverage_status_from_count,
    rank_candidates,
)
from potpie_context_engine.core.resource_projection import project_chunk
from potpie_context_engine.core.search_profile import annotate
from potpie_context_engine.domain.ranking import Candidate, RankingService
from potpie_context_engine.domain.definition_retrieval import rank_definitions


@dataclass(slots=True)
class ResourcesReader:
    """Answers ``--include resources`` from a :class:`ResourceIndexPort`."""

    index: ResourceIndexPort
    ranker: RankingService
    claim_query: Any = None
    """Accepted and unused, so the orchestrator builds every reader alike."""

    resource_store: Any = None
    """The document store hits are checked against; ``None`` trusts the index."""

    family: str = "resources"

    def read(self, req: ReadRequest) -> ReadResponse:
        query = (req.query or "").strip()
        threshold = req.query_threshold
        if threshold is not None and (not 0.0 <= threshold <= 1.0 or not query):
            raise ResourceIndexError(
                RESOURCE_INDEX_QUERY_INVALID,
                "Passage query threshold must be between 0.0 and 1.0 and requires a query.",
            )
        if not query:
            # A resource corpus has no standing order — no recency, no
            # strength, nothing that makes one passage the answer to no
            # question. Returning the first N chunks of whatever happens to be
            # imported would be filler occupying slots a scoped family could
            # have used.
            return ReadResponse(
                family=self.family,
                items=(),
                coverage_status="empty",
                meta={
                    "match_mode": MATCH_MODE_DISABLED,
                    "candidate_pool": 0,
                    "detail": "resources needs a query; none was given",
                },
            )

        result = self.index.search(
            pot_id=req.pot_id,
            query=query,
            # Over-fetch so the floor below has a tail to cut and still leaves
            # a full page behind.
            limit=(
                max(req.max_items * 8, 64)
                if req.intent == "definition"
                else max(req.max_items * 2, req.max_items)
            ),
            doc=_requested_doc(req),
        )
        result, stale = _current_hits(result, self.resource_store, pot_id=req.pot_id)
        stale_warnings = _stale_warnings(stale)
        annotate(
            match_mode=result.match_mode,
            lexical_candidates=result.lexical_candidates,
            semantic_candidates=result.semantic_candidates,
        )
        if threshold is not None:
            if not result.similarity_calibrated:
                raise ResourceIndexError(
                    RESOURCE_INDEX_QUERY_INVALID,
                    "This resource index cannot apply a calibrated semantic similarity threshold.",
                    detail=f"profile={result.profile}, match_mode={result.match_mode}",
                    recommended_next_action=(
                        "Omit --query-threshold to use default passage filtering, "
                        "or configure a resource index with calibrated semantic similarity."
                    ),
                )
            hits = [
                hit
                for hit in result.hits
                if hit.similarity is not None and hit.similarity >= threshold
            ]
        else:
            hits = _hits_clearing_relevance_floor(result.hits)
        ranked = rank_candidates(
            service=self.ranker,
            candidates=[_candidate(hit, result, pot_id=req.pot_id) for hit in hits],
            req=replace(req, max_items=0) if req.intent == "definition" else req,
        )
        if req.intent == "definition":
            ranked = rank_definitions(ranked, req.query)
            if req.max_items > 0:
                ranked = ranked[: req.max_items]
        returned_ids = {item.candidate.candidate_key for item in ranked}
        returned_hits = [hit for hit in hits if hit.resource_id in returned_ids]
        return ReadResponse(
            family=self.family,
            items=tuple(ranked),
            coverage_status=coverage_status_from_count(
                found=len(ranked), requested=req.max_items
            ),
            meta={
                # The retrieval that actually ran, so a caller can tell "no
                # matches" from "no index" without a second call.
                "match_mode": result.match_mode,
                "profile": result.profile,
                "candidate_pool": len(result.hits),
                "candidate_pool_unit": "passages",
                "ranking_omitted": max(0, len(hits) - len(ranked)),
                "lexical_candidates": result.lexical_candidates,
                "semantic_candidates": result.semantic_candidates,
                "detail": result.detail,
                # How good the best hit actually is, on an absolute scale — the
                # question `coverage_status` cannot answer, since a full page of
                # k-NN rows is "complete" whether or not one of them answers.
                # The *raw* cosine, deliberately, not the ranker's blended
                # `_relevance`: that one is part-ordinal by design, and an
                # ordinal score cannot tell "nothing beat this" from "this is
                # the answer". Only meaningful when the index says its
                # similarities are calibrated.
                "best_relevance": _best_calibrated_relevance(result),
                "query_threshold": threshold,
                "threshold_mode": "absolute" if threshold is not None else "relative",
                "similarity_calibrated": result.similarity_calibrated,
                "stale_hits_dropped": stale,
                "warnings": [
                    *_passage_warnings(result, returned_hits, threshold),
                    *stale_warnings,
                ],
            },
        )


def _current_hits(
    result: IndexSearchResult, store: Any, *, pot_id: str
) -> tuple[IndexSearchResult, int]:
    """Drop hits whose document was deleted or replaced after it was indexed.

    The index is derived and can miss a delete or a re-import, while ``resource
    get`` reads the store. A hit the store no longer holds at that revision
    and content would fail to open or show other text, so the store decides.
    The content fingerprint, read in the same snapshot as the hit, catches text
    restored under a revision number the index already holds. A version
    indexed or stored before fingerprints existed has none to compare, so its
    hits' own text is compared with the store's chunks instead. One manifest
    read per document in the result. A document the store cannot read keeps
    its hits: a diagnostic failure must not empty the read.
    """
    if store is None or not result.hits:
        return result, 0
    stale: set[str] = set()
    for doc in dict.fromkeys(hit.doc for hit in result.hits):
        try:
            current, fingerprint = _current_version(store, pot_id=pot_id, doc=doc)
        except ResourceStoreError as exc:
            if exc.code == RESOURCE_NOT_FOUND:
                stale.add(doc)
            continue
        except Exception:  # noqa: BLE001 - see the docstring
            continue
        found = [hit for hit in result.hits if hit.doc == doc]
        if any(hit.revision != current.revision for hit in found):
            stale.add(doc)
        elif fingerprint is not None and all(
            hit.fingerprint is not None for hit in found
        ):
            if any(hit.fingerprint != fingerprint for hit in found):
                stale.add(doc)
        elif not _same_text(found, store, pot_id=pot_id):
            stale.add(doc)
    hits = tuple(hit for hit in result.hits if hit.doc not in stale)
    return replace(result, hits=hits), len(result.hits) - len(hits)


def _current_version(store: Any, *, pot_id: str, doc: str) -> tuple[Any, str | None]:
    """The stored manifest and its content fingerprint, if the store keeps one."""
    version = getattr(store, "current_version", None)
    if callable(version):
        return version(pot_id=pot_id, slug=doc)
    return store.current_manifest(pot_id=pot_id, slug=doc), None


def _same_text(hits: Sequence[ChunkHit], store: Any, *, pot_id: str) -> bool:
    """Whether the store holds exactly the text these hits were indexed with."""
    if any(hit.text_digest is None for hit in hits):
        return True  # This index cannot say; keep the hits as before.
    try:
        chunks = store.get_many(
            pot_id=pot_id, resource_ids=tuple(hit.resource_id for hit in hits)
        )
    except ResourceStoreError as exc:
        return exc.code != RESOURCE_NOT_FOUND
    except Exception:  # noqa: BLE001 - a diagnostic failure keeps the hits
        return True
    return all(
        hit.text_digest == indexed_text_digest(project_chunk(chunk).text)
        for hit, chunk in zip(hits, chunks, strict=True)
    )


def _stale_warnings(stale: int) -> list[str]:
    # The rebuild command is the CLI's to write: only it knows which host
    # the caller reached, and a later command must name it.
    if not stale:
        return []
    return [
        f"Skipped {stale} indexed passage(s) from documents deleted or changed since "
        "they were indexed. Rebuild this pot's resource index to resync."
    ]


def _passage_warnings(
    result: IndexSearchResult, hits: Sequence[ChunkHit], threshold: float | None
) -> list[str]:
    if not hits:
        if threshold is not None and result.hits:
            return [
                f"No passages meet the requested semantic similarity threshold ({threshold:g}); "
                "hits without measured similarity are excluded."
            ]
        return []
    if not result.similarity_calibrated:
        return [
            "Passage similarity is uncalibrated; ranked matches do not establish "
            "that the query is answered."
        ]
    measured = [hit.similarity for hit in hits if hit.similarity is not None]
    if not measured:
        return [
            "Passages have no measured semantic similarity; relevance is based on lexical matches."
        ]
    best = max(measured)
    if relevance_confidence(best) == "low":
        return [
            f"Weak passage matches: best returned semantic similarity is {best:.3f}. "
            "These passages may not answer the query."
        ]
    return []


def _best_calibrated_relevance(result: IndexSearchResult) -> float | None:
    """The best absolute similarity in the pool, when that number means something.

    Measured over the whole pool rather than the surviving page: the floor and
    the ranker decide *ordering*, and a query the corpus cannot answer should
    read as weak evidence even when its tail happens to rank cleanly.

    ``None`` when the index is uncalibrated — the bundled hashing embedder
    produces cosines whose magnitudes are not comparable to a sentence
    encoder's, so a threshold tuned on one would silently mislabel the other.
    A lexical-only hit has no measured similarity and contributes nothing here;
    if nothing in the pool was scored semantically the answer is ``None``, not
    zero, because unknown is not the same claim as bad.
    """
    if not result.similarity_calibrated:
        return None
    measured = [hit.similarity for hit in result.hits if hit.similarity is not None]
    return max(measured) if measured else None


def _requested_doc(req: ReadRequest) -> str | None:
    """A single-document filter, when the caller scoped to one.

    ``doc`` is the only scope key this family understands. Service and repo
    scopes are claim-graph concepts and a chunk carries no edges, so honouring
    them here would mean silently returning everything.

    Reachable through ``SearchRequest.scope`` or ``potpie search --scope doc:<slug>``."""
    value = req.scope.get("doc") or req.scope.get("document")
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            if isinstance(item, str) and item.strip():
                return item.strip()
    return None


def _hits_clearing_relevance_floor(hits: Sequence[ChunkHit]) -> list[ChunkHit]:
    """Drop the semantic tail the query gives no reason to return.

    A k-NN returns *k* rows whether or not any of them is an answer, so without
    a floor a twelve-item envelope is padded to twelve with whatever the corpus
    happens to hold — the failure that put a cost spreadsheet in front of a
    database-incident question.

    Two rules, the same two ``docs`` applies and for the same reasons:

    - A hit the **lexical** arm found survives regardless. An exact identifier
      is the strongest relevance signal there is and the weakest embedding one:
      ``ERR_QUOTA_EXCEEDED`` is one token to FTS5 and noise to MiniLM.
    - A **semantic-only** hit is judged against a floor derived from the pool's
      own best similarity, not an absolute threshold. Similarity here is
      ``1 - cosine distance``, which is not a calibrated probability and whose
      usable range moves with the embedder and the corpus; what is stable is
      that a real answer sits clear of the tail behind it.
    """
    if not hits:
        return []
    best = max((hit.similarity or 0.0) for hit in hits)
    floor = max(best * RELEVANCE_FLOOR_FRACTION, RELEVANCE_FLOOR_MINIMUM)
    return [
        hit
        for hit in hits
        if hit.lexical_rank is not None or (hit.similarity or 0.0) >= floor
    ]


def _candidate(hit: ChunkHit, result: IndexSearchResult, *, pot_id: str) -> Candidate:
    return Candidate(
        # The chunk id is already globally unique and is what ``resource get``
        # takes, so it doubles as the candidate key with nothing invented.
        candidate_key=hit.resource_id,
        payload=_payload(hit, result, pot_id=pot_id),
        # Verbatim source text, quoted rather than paraphrased: the strongest
        # evidence class the ranker knows. Cross-family crowding is handled
        # once, by the envelope builder's rank demotion, rather than by
        # understating what a chunk is here.
        strength="attested",
        semantic_similarity=_relevance(hit, calibrated=result.similarity_calibrated),
    )


def _relevance(hit: ChunkHit, *, calibrated: bool = False) -> float | None:
    """The relevance the ranker should order this hit by.

    ``semantic_similarity`` is the ranker's only relevance channel, so whatever
    goes here *is* the index's vote. Handing it ``hit.similarity`` — the raw
    cosine — looked natural and was wrong: it forwards one **input** of the
    fusion instead of its result, and silently overrules the arm that is right
    far more often.

    The failure it caused is worth stating exactly, because it inverts the
    obvious intuition. ``CRDTs`` appears in exactly one chunk of the corpus.
    The lexical arm ranked that chunk first; its embedding cosine was 0.11,
    lower than three chunks that merely drift near the query in vector space,
    so the ranker demoted the only real answer to fourth. A hit matched by
    *both* arms scored worse than a hit matched by one — and worse still than a
    lexical-only hit, which returns ``None`` here and collects the ranker's
    neutral 0.5 default.

    So a hit the lexical arm found is scored by its **lexical rank**. That is
    the same judgement :func:`_hits_clearing_relevance_floor` already makes one
    step earlier when it exempts lexical hits from the similarity floor — "an
    exact identifier is the strongest relevance signal there is and the weakest
    embedding one". This makes scoring agree with filtering instead of
    contradicting it. Semantic-only hits are untouched: their measured cosine
    is the honest number and stays.

    What the paragraph above got *half* right is that the cosine is an input to
    be weighed rather than a verdict to be obeyed. Forwarding it whole inverts
    the ranking; discarding it leaves the score purely ordinal, and an ordinal
    score cannot tell "nothing beat this" from "this answers the question" —
    measured, that is a corpus where unanswerable queries top out *above* the
    weakest correct answer. So when both arms scored a chunk, the two are
    blended at :data:`SIMILARITY_BLEND`, which is measured rather than assumed
    and is deliberately short of 1.0 for exactly the reason the ``CRDTs``
    failure gives.

    A chunk **only** the lexical arm found keeps the pure rank-and-coverage
    score: no cosine was measured for it, and substituting a neutral stand-in
    would be inventing a signal, the same mistake as treating unknown coverage
    as zero. The asymmetry is real but small in practice — measured over 190
    questions, 189 of the top hits were scored by both arms — and it grows only
    as a corpus outgrows the candidate pool.

    ``calibrated`` is what keeps this honest across deployments. The blend is an
    improvement only where the cosine means something: with a real sentence
    encoder it moves top-1 from 0.700 to 0.721, and with the bundled hashing
    embedder — potpie's OSS default, which ships without a model download — it
    moves top-1 from 0.705 *down* to 0.658. So an uncalibrated index keeps the
    ordinal score, and the tuning that helps a hosted deployment cannot quietly
    degrade the default one.
    """
    if hit.lexical_rank is None:
        return hit.similarity
    rank_score = LEXICAL_RANK_DECAY / (LEXICAL_RANK_DECAY - 1.0 + hit.lexical_rank)
    # Rank alone says only that nothing beat this chunk, and on a query the
    # corpus cannot answer *somebody* still ranks first — which is how every
    # unanswerable query came back at one identical, confident score. Coverage
    # is the second half of the signal: how much of what was asked for is
    # actually here. Unknown coverage means unmeasured, so it does not discount.
    coverage = 1.0 if hit.term_coverage is None else hit.term_coverage
    ordinal = rank_score * coverage
    if hit.similarity is None or not calibrated:
        return ordinal
    return (1.0 - SIMILARITY_BLEND) * ordinal + SIMILARITY_BLEND * hit.similarity


def _payload(
    hit: ChunkHit, result: IndexSearchResult, *, pot_id: str
) -> dict[str, Any]:
    return {
        "kind": "resource_chunk",
        "resource_id": hit.resource_id,
        "doc": hit.doc,
        "section": hit.section,
        "seq": hit.seq,
        # Derivable from the id, and handed over anyway: an agent that has to
        # know the key grammar to cross into the graph is an agent that will
        # spend a call finding out.
        "document_key": hit.document_key,
        "section_key": hit.section_key,
        "section_title": hit.section_title,
        "label": hit.label,
        "snippet": hit.snippet,
        "chars": hit.chars,
        "revision": hit.revision,
        "source_ref": hit.source_ref,
        "retrieval": {
            "profile": result.profile,
            "match_mode": hit.match_mode,
            "rank": hit.rank,
            "lexical_rank": hit.lexical_rank,
            "semantic_rank": hit.semantic_rank,
            "similarity": hit.similarity,
            # Both halves of the lexical judgement are published, because
            # "ranked first" and "contains one of your five words" are very
            # different answers and only the pair distinguishes them.
            "term_coverage": hit.term_coverage,
        },
        # The next command, spelled out. ``snippet`` is a window; this is how
        # the agent gets the passage. It carries the pot the hit came from:
        # replayed from another checkout, or after ``potpie use`` moved the
        # active pot, the bare form fetched from the wrong project.
        "fetch": resource_get_command(hit.resource_id, pot_id=pot_id),
    }


__all__ = ["ResourcesReader"]
