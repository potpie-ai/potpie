"""Uniform ranker (rebuild plan P7).

Every retrieval scores candidate claims/entities as a weighted mean of
strength (scaled by confidence and age), scope overlap, corroboration and
semantic similarity, with a coverage-quality downweight that flows from F5. The same ranker
serves every reader — readers extract the per-factor inputs (since the
factors are use-case specific), the ranker applies a uniform formula
over them.

This module is intentionally I/O-free: callers build :class:`Candidate`
objects from graph reads, hand them to :class:`RankingService`, and get
back :class:`RankedItem` objects with the score breakdown attached.
Breaking down the score lets readers explain rankings to the agent
(plan exit criterion: "higher-strength wins, every time, deterministically").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import math
from typing import Any, Iterable, Mapping, Sequence


# Default weights. Semantic similarity is the **primary recall signal** (R1/R3):
# it carries the highest weight because, with embed-on-write + ANN, it is the
# factor that actually separates a paraphrased match from noise. The rest
# re-rank. ``scope_overlap`` is high too (UC1 hinges on it).
#
# Combination rule (R3 — the single, documented rule): a **weighted arithmetic
# mean** of the per-factor scores (each in [0, 1]). This deliberately replaces
# the old weighted *geometric* mean, whose ``1e-6`` floor let a single zero (a
# low lexical-overlap score) veto an otherwise strong, recent, scope-matched
# claim. Under a weighted sum a weak factor only re-ranks; it can never collapse
# a candidate. Hard filters (pot / predicate / validity window / scope
# membership) belong in the query, not here — see the readers.
#
# Recency has no weight of its own: it scales ``strength`` (see
# ``_RECENCY_STRENGTH_FLOOR``). Strength is the evidence tier times the
# writer's confidence, then age: confidence can move a claim across tiers (a
# doubtful deterministic claim is weaker evidence than a sure attested one),
# while age takes at most 15% off that discounted strength. Among candidates
# equal on every other factor, age therefore only reorders claims whose
# discounted strength lies within 15% of each other, and at full confidence
# every tier stays above the one beneath. Strength is one factor of a weighted
# mean: relevance, scope and corroboration can still outweigh it.
# A caller who asks for fresh results (``freshness_preference="fresh"``) gets
# recency back as a factor; see ``_FRESH_RECENCY_WEIGHT``.
_DEFAULT_WEIGHTS: Mapping[str, float] = {
    "semantic_similarity": 1.3,
    "strength": 1.2,
    "scope_overlap": 1.1,
    "corroboration": 0.8,
    "coverage_quality": 0.5,
}


# Weights for a **query-driven** read (``TaskContext.query`` set). Browsing a
# scope and answering a phrase are different tasks: the first wants the best
# claims about a thing, the second wants the claims that answer *this*, and
# only relevance can tell those apart. Under the default weights relevance is
# 1.3 of 4.9 ≈ 27% of the score, so the gap between an exact hit and an
# unrelated row shrinks by ~4x on its way through ``_combine``, small enough
# for strength and scope to overturn. Relevance leads here and the
# task-independent factor, corroboration, steps back to a tie-breaker.
#
# Still a weighted mean over the same factors, so R3's rule holds: no single
# weak signal can veto a candidate, it can only re-rank it.
_QUERY_WEIGHTS: Mapping[str, float] = {
    "semantic_similarity": 2.5,
    "scope_overlap": 1.1,
    "strength": 0.6,
    "coverage_quality": 0.5,
    "corroboration": 0.3,
}


# Recency's own weight when the caller asks for fresh results, per profile.
# Only then may a newer claim outrank a stronger one.
_FRESH_RECENCY_WEIGHT = 1.0
_FRESH_QUERY_RECENCY_WEIGHT = 0.3


_STRENGTH_TO_SCORE: dict[str, float] = {
    "deterministic": 1.00,
    "attested": 0.80,
    "stated": 0.60,
    "inferred": 0.45,
    "speculative": 0.20,
}


_DEFAULT_RECENCY_HALF_LIFE = timedelta(days=30)

# The share of a claim's strength that age cannot take away. Age removes at
# most 1 - 0.85 = 15%, less than the 20% between the closest adjacent strength
# tiers (attested / deterministic), so at equal confidence the oldest claim of
# a tier still outscores the newest of the tier beneath.
_RECENCY_STRENGTH_FLOOR = 0.85

# A claim that has been invalidated (shown because the caller asked for
# history) keeps this share of its score, so it sorts below current claims.
_INVALIDATED_SCORE_FACTOR = 0.5

# ``valid_at`` this far past ``now`` is treated as clock skew, not a future
# claim. Anything later is undated for recency purposes.
_FUTURE_SKEW = timedelta(minutes=5)


@dataclass(frozen=True, slots=True)
class TaskContext:
    """Caller-supplied task framing the ranker compares candidates against."""

    pot_id: str
    scope: Mapping[str, Any] = field(default_factory=dict)
    intent: str | None = None
    freshness_preference: str = "balanced"  # 'fresh' | 'balanced' | 'historical'
    now: datetime | None = None
    query: str | None = None
    """The read's query text, when it had one.

    Selects the weight profile: a read carrying a query is scored for
    relevance, one without it for standing (see ``_QUERY_WEIGHTS``). Kept on
    the context rather than passed to ``rank`` so the ranker stays a pure
    function of ``(candidates, context)``.
    """


@dataclass(frozen=True, slots=True)
class Candidate:
    """One claim/entity the ranker scores.

    Each per-factor input is optional. When absent, the ranker uses a
    neutral midpoint (0.5) so a missing signal neither helps nor hurts, with
    one exception: a missing ``semantic_similarity`` in a pool where other
    candidates were measured takes the weakest measured value (at most 0.5),
    since an unmeasured row has shown no relevance at all. Readers are expected to
    populate the factors they can compute deterministically and leave the
    rest unset.
    """

    candidate_key: str
    payload: Mapping[str, Any]  # whatever the reader wants to surface
    strength: str | None = None
    valid_at: datetime | None = None
    corroboration_count: int = 1
    scope_overlap: float | None = None  # [0, 1]
    semantic_similarity: float | None = None  # [0, 1]
    coverage_status: str | None = None  # 'complete' | 'partial' | 'sparse' | 'empty'
    extra: Mapping[str, Any] = field(default_factory=dict)
    confidence: float | None = None  # [0, 1]; the writer's own discount
    invalid_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class RankedItem:
    """A scored candidate with its per-factor breakdown attached."""

    candidate: Candidate
    score: float
    breakdown: Mapping[str, float]


@dataclass(slots=True)
class RankingService:
    """Stateless ranker. Inject custom weights via the constructor for tuning."""

    weights: Mapping[str, float] = field(default_factory=lambda: dict(_DEFAULT_WEIGHTS))
    strength_scores: Mapping[str, float] = field(
        default_factory=lambda: dict(_STRENGTH_TO_SCORE)
    )
    recency_half_life: timedelta = _DEFAULT_RECENCY_HALF_LIFE
    query_weights: Mapping[str, float] = field(
        default_factory=lambda: dict(_QUERY_WEIGHTS)
    )
    """Weights used when the context carries a query. Injectable alongside
    ``weights`` so a tuned ranker keeps both profiles under its own control."""

    def rank(
        self,
        candidates: Iterable[Candidate],
        context: TaskContext,
    ) -> list[RankedItem]:
        """Return ``candidates`` ordered by descending score.

        Each candidate's score is recorded in the returned item's
        ``breakdown`` so readers can surface "why this ranked high" if
        the agent asks.
        """
        now = _aware(context.now or datetime.now(tz=timezone.utc))
        weights = self.weights_for(context)
        pool = list(candidates)
        measured = [
            float(c.semantic_similarity)
            for c in pool
            if c.semantic_similarity is not None
            and math.isfinite(c.semantic_similarity)
        ]
        # Rows a reader fetched as neighbours of a match carry no similarity.
        # They get the weakest measured score, so they never outrank a weak
        # match, capped at the 0.5 midpoint so a pool of strong matches does
        # not lend them a strong score either.
        unscored_similarity = max(0.0, min(min(measured), 0.5)) if measured else 0.5
        ranked: list[RankedItem] = []
        for cand in pool:
            breakdown = self._score_one(
                cand,
                now=now,
                context=context,
                unscored_similarity=unscored_similarity,
            )
            score = self._combine(breakdown, weights=weights)
            if cand.invalid_at is not None and _aware(cand.invalid_at) <= now:
                score *= _INVALIDATED_SCORE_FACTOR
                breakdown["invalidated"] = 1.0
            ranked.append(RankedItem(candidate=cand, score=score, breakdown=breakdown))
        # Ties break on the key, not on the backend's scan order.
        ranked.sort(key=lambda r: (-r.score, r.candidate.candidate_key))
        return ranked

    def weights_for(self, context: TaskContext) -> Mapping[str, float]:
        """The weight profile this task calls for."""
        querying = bool(context.query and context.query.strip())
        weights = self.query_weights if querying else self.weights
        if context.freshness_preference == "fresh" and "recency" not in weights:
            recency = _FRESH_QUERY_RECENCY_WEIGHT if querying else _FRESH_RECENCY_WEIGHT
            weights = {**weights, "recency": recency}
        return weights

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _score_one(
        self,
        cand: Candidate,
        *,
        now: datetime,
        context: TaskContext,
        unscored_similarity: float,
    ) -> dict[str, float]:
        recency = _recency_score(
            cand.valid_at,
            now=now,
            half_life=self.recency_half_life,
            preference=context.freshness_preference,
        )
        strength = (
            _strength_score(cand.strength, self.strength_scores)
            * _clamp(cand.confidence, default=1.0)
            * (_RECENCY_STRENGTH_FLOOR + (1 - _RECENCY_STRENGTH_FLOOR) * recency)
        )
        return {
            "strength": strength,
            "recency": recency,
            "scope_overlap": _clamp(cand.scope_overlap, default=0.5),
            "corroboration": _corroboration_score(cand.corroboration_count),
            "semantic_similarity": _clamp(
                cand.semantic_similarity, default=unscored_similarity
            ),
            "coverage_quality": _coverage_quality_score(cand.coverage_status),
        }

    def _combine(
        self, breakdown: Mapping[str, float], *, weights: Mapping[str, float]
    ) -> float:
        """Weighted arithmetic mean of the per-factor scores (R3).

        No single soft signal can veto a candidate: a zero factor contributes
        zero to the sum rather than collapsing the product. Stays in [0, 1] and
        is stable across reader output sizes.
        """
        weighted = 0.0
        weight_sum = 0.0
        for factor, value in breakdown.items():
            weight = weights.get(factor, 0.0)
            if weight <= 0:
                continue
            weighted += weight * max(0.0, min(1.0, value))
            weight_sum += weight
        if weight_sum == 0:
            return 0.0
        return weighted / weight_sum


# ---------------------------------------------------------------------------
# Per-factor scoring (module-private helpers)
# ---------------------------------------------------------------------------


def _clamp(value: float | None, *, default: float) -> float:
    if value is None:
        return default
    value = float(value)
    if not math.isfinite(value):
        return default
    return max(0.0, min(1.0, value))


def _aware(value: datetime) -> datetime:
    """Treat a naive timestamp as UTC so it compares with aware ones."""
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _strength_score(strength: str | None, mapping: Mapping[str, float]) -> float:
    if strength is None:
        return 0.5
    return mapping.get(strength, 0.5)


def _recency_score(
    valid_at: datetime | None,
    *,
    now: datetime,
    half_life: timedelta,
    preference: str = "balanced",
) -> float:
    """Exponential decay; freshness preference shifts the half-life."""
    if valid_at is None:
        return 0.5
    valid_at = _aware(valid_at)
    if valid_at - now > _FUTURE_SKEW:
        # Not yet in effect: no evidence of freshness either way.
        return 0.5
    age = max(now - valid_at, timedelta(0))

    effective_half_life = half_life
    if preference == "fresh":
        effective_half_life = max(half_life / 2, timedelta(days=1))
    elif preference == "historical":
        effective_half_life = half_life * 4

    half_life_seconds = effective_half_life.total_seconds()
    if half_life_seconds <= 0:
        return 0.5
    decay = 0.5 ** (age.total_seconds() / half_life_seconds)
    return max(0.0, min(1.0, decay))


def _corroboration_score(count: int) -> float:
    """Diminishing returns: one source → 0.5, two → 0.71, three → 0.79, …"""
    if count is None or count <= 0:
        return 0.0
    if count == 1:
        return 0.5
    return min(1.0, 1 - (1 / (count + 1)))


def _coverage_quality_score(status: str | None) -> float:
    if status is None:
        return 0.75
    return {
        "complete": 1.0,
        "partial": 0.65,
        "sparse": 0.4,
        "empty": 0.1,
    }.get(status, 0.5)


# ---------------------------------------------------------------------------
# Public convenience helpers — readers use these to build Candidates from
# the canonical edge property bag without re-implementing the mapping.
# ---------------------------------------------------------------------------


def candidate_from_edge_record(
    *,
    candidate_key: str,
    edge_properties: Mapping[str, Any],
    payload: Mapping[str, Any] | None = None,
    scope_overlap: float | None = None,
    semantic_similarity: float | None = None,
    coverage_status: str | None = None,
    corroboration_count: int | None = None,
    confidence: float | None = None,
    invalid_at: datetime | None = None,
) -> Candidate:
    """Translate one Position-B edge property bag into a :class:`Candidate`.

    The reader pulls the edge record from a Cypher query and hands the
    full property dict; this helper extracts the canonical fields
    (``evidence_strength``, ``valid_at``) without the reader needing to
    know about the column-name conventions.
    """
    strength = edge_properties.get("evidence_strength")
    if not isinstance(strength, str):
        strength = None

    valid_at_raw = edge_properties.get("valid_at")
    if isinstance(valid_at_raw, datetime):
        valid_at = valid_at_raw
    elif isinstance(valid_at_raw, str):
        try:
            valid_at = datetime.fromisoformat(valid_at_raw)
        except ValueError:
            valid_at = None
    else:
        valid_at = None

    return Candidate(
        candidate_key=candidate_key,
        payload=dict(payload or {}),
        strength=strength,
        valid_at=valid_at,
        corroboration_count=int(corroboration_count) if corroboration_count else 1,
        scope_overlap=scope_overlap,
        semantic_similarity=semantic_similarity,
        coverage_status=coverage_status,
        confidence=confidence,
        invalid_at=invalid_at,
    )


def truncate(items: Sequence[RankedItem], *, max_items: int) -> list[RankedItem]:
    """Convenience: keep the top ``max_items`` after ranking."""
    if max_items <= 0:
        return []
    return list(items[:max_items])


__all__ = [
    "Candidate",
    "RankedItem",
    "RankingService",
    "TaskContext",
    "candidate_from_edge_record",
    "truncate",
]
