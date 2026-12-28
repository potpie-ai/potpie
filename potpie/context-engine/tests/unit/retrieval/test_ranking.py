"""Uniform ranker (rebuild plan P7)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


from potpie_context_engine.domain.ranking import (
    Candidate,
    RankingService,
    TaskContext,
    candidate_from_edge_record,
    truncate,
)


_NOW = datetime(2026, 5, 20, tzinfo=timezone.utc)


def _ctx(**overrides) -> TaskContext:
    return TaskContext(
        pot_id="pot-1",
        scope=overrides.pop("scope", {}),
        intent=overrides.pop("intent", None),
        freshness_preference=overrides.pop("freshness_preference", "balanced"),
        now=_NOW,
        **overrides,
    )


def _make_candidate(
    *,
    key: str,
    strength: str = "attested",
    valid_at: datetime | None = None,
    corroboration: int = 1,
    scope_overlap: float | None = None,
    semantic_similarity: float | None = None,
    coverage_status: str | None = None,
) -> Candidate:
    return Candidate(
        candidate_key=key,
        payload={"key": key},
        strength=strength,
        valid_at=valid_at,
        corroboration_count=corroboration,
        scope_overlap=scope_overlap,
        semantic_similarity=semantic_similarity,
        coverage_status=coverage_status,
    )


def test_strength_dominant_when_all_else_equal_deterministic_beats_attested_beats_stated() -> (
    None
):
    service = RankingService()
    ranked = service.rank(
        [
            _make_candidate(key="a", strength="stated"),
            _make_candidate(key="b", strength="attested"),
            _make_candidate(key="c", strength="deterministic"),
        ],
        _ctx(),
    )
    order = [r.candidate.candidate_key for r in ranked]
    assert order == ["c", "b", "a"]


def test_recency_matters_more_recent_wins_when_strength_equal() -> None:
    service = RankingService()
    ranked = service.rank(
        [
            _make_candidate(
                key="old",
                valid_at=_NOW - timedelta(days=200),
            ),
            _make_candidate(
                key="new",
                valid_at=_NOW - timedelta(days=2),
            ),
        ],
        _ctx(),
    )
    assert ranked[0].candidate.candidate_key == "new"


def test_recency_matters_freshness_preference_shifts_halflife() -> None:
    service = RankingService()
    cand_recent = _make_candidate(key="recent", valid_at=_NOW - timedelta(days=5))
    cand_old = _make_candidate(key="old", valid_at=_NOW - timedelta(days=60))

    balanced = service.rank([cand_recent, cand_old], _ctx())
    fresh = service.rank([cand_recent, cand_old], _ctx(freshness_preference="fresh"))
    # In 'fresh' mode the gap should *widen* — recent's recency
    # score stays high while old's drops faster.
    balanced_gap = balanced[0].breakdown["recency"] - balanced[1].breakdown["recency"]
    fresh_gap = fresh[0].breakdown["recency"] - fresh[1].breakdown["recency"]
    assert fresh_gap >= balanced_gap


def test_scope_overlap_scope_overlap_dominates_when_only_factor_differs() -> None:
    service = RankingService()
    ranked = service.rank(
        [
            _make_candidate(key="loose", scope_overlap=0.1),
            _make_candidate(key="tight", scope_overlap=0.95),
        ],
        _ctx(),
    )
    assert ranked[0].candidate.candidate_key == "tight"


def test_corroboration_boost_more_corroboration_outranks_single_source() -> None:
    service = RankingService()
    ranked = service.rank(
        [
            _make_candidate(key="single", corroboration=1),
            _make_candidate(key="triple", corroboration=3),
        ],
        _ctx(),
    )
    assert ranked[0].candidate.candidate_key == "triple"


def test_coverage_quality_downweight_empty_coverage_downweights() -> None:
    service = RankingService()
    ranked = service.rank(
        [
            _make_candidate(key="full", coverage_status="complete"),
            _make_candidate(key="empty", coverage_status="empty"),
        ],
        _ctx(),
    )
    assert ranked[0].candidate.candidate_key == "full"
    # Score gap should be material. Under the R3 weighted-sum rule a single
    # factor's contribution is its weight share, so the gap is smaller than
    # under the old geometric mean but still clearly separates the two.
    assert ranked[0].score - ranked[1].score >= 0.05


def test_semantic_similarity_high_similarity_outranks_low() -> None:
    service = RankingService()
    ranked = service.rank(
        [
            _make_candidate(key="far", semantic_similarity=0.2),
            _make_candidate(key="near", semantic_similarity=0.9),
        ],
        _ctx(),
    )
    assert ranked[0].candidate.candidate_key == "near"


"""A read carrying a query is scored for relevance, not for standing."""


def _query_weight_profile_stale_match_vs_fresh_miss() -> list[Candidate]:
    return [
        _make_candidate(
            key="stale_answer",
            strength="stated",
            valid_at=_NOW - timedelta(days=400),
            semantic_similarity=0.6,
        ),
        _make_candidate(
            key="fresh_filler",
            strength="deterministic",
            valid_at=_NOW - timedelta(hours=1),
            corroboration=4,
            semantic_similarity=0.0,
        ),
    ]


def test_query_weight_profile_query_context_puts_the_answer_first() -> None:
    ranked = RankingService().rank(
        _query_weight_profile_stale_match_vs_fresh_miss(), _ctx(query="liability cap")
    )
    assert ranked[0].candidate.candidate_key == "stale_answer"


def test_query_weight_profile_without_a_query_standing_still_wins() -> None:
    """The control: same candidates, no query, default profile.

    Browsing a scope should surface the strong, fresh, corroborated claim.
    Only a query makes "answers *this*" the question being asked.
    """
    ranked = RankingService().rank(
        _query_weight_profile_stale_match_vs_fresh_miss(), _ctx()
    )
    assert ranked[0].candidate.candidate_key == "fresh_filler"


def test_query_weight_profile_query_profile_widens_the_gap_relevance_opens() -> None:
    """Relevance is 22% of the default score and ~47% of the query score.

    The measured symptom this addresses: 12 hits spanning 0.02 of final
    score, where a 0.0022 margin decided which document answered.
    """
    candidates = [
        _make_candidate(key="match", semantic_similarity=0.6),
        _make_candidate(key="miss", semantic_similarity=0.0),
    ]
    service = RankingService()

    browsing = service.rank(candidates, _ctx())
    querying = service.rank(candidates, _ctx(query="liability cap"))

    browse_gap = browsing[0].score - browsing[1].score
    query_gap = querying[0].score - querying[1].score
    assert query_gap > browse_gap * 1.5


def test_query_weight_profile_injected_query_weights_are_honoured() -> None:
    """A tuned ranker owns both profiles, not just the default one."""
    service = RankingService(query_weights={"recency": 1.0, "semantic_similarity": 0.0})
    ranked = service.rank(
        _query_weight_profile_stale_match_vs_fresh_miss(), _ctx(query="liability cap")
    )
    assert ranked[0].candidate.candidate_key == "fresh_filler"


def test_no_veto_zero_soft_signal_does_not_collapse_strong_candidate() -> None:
    """R3: a zero semantic score must re-rank, never veto.

    A strong, recent, scope-matched, well-corroborated claim with a zero
    semantic-overlap score must still outrank a weak claim that merely has a
    neutral semantic score — the old geometric mean buried the strong one.
    """
    service = RankingService()
    ranked = service.rank(
        [
            _make_candidate(
                key="strong_zero_semantic",
                strength="deterministic",
                scope_overlap=1.0,
                corroboration=3,
                semantic_similarity=0.0,
            ),
            _make_candidate(
                key="weak_neutral",
                strength="speculative",
                scope_overlap=0.1,
                corroboration=1,
                semantic_similarity=0.5,
            ),
        ],
        _ctx(),
    )
    assert ranked[0].candidate.candidate_key == "strong_zero_semantic"
    # And it is not collapsed to ~0 by the zero factor.
    assert ranked[0].score > 0.4


def test_deterministic_ordering_same_inputs_same_order() -> None:
    service = RankingService()
    cands = [
        _make_candidate(key="a", strength="attested"),
        _make_candidate(key="b", strength="stated"),
        _make_candidate(key="c", strength="deterministic"),
    ]
    a = [r.candidate.candidate_key for r in service.rank(cands, _ctx())]
    b = [r.candidate.candidate_key for r in service.rank(cands, _ctx())]
    assert a == b


def test_candidate_from_edge_record_extracts_strength_and_valid_at() -> None:
    cand = candidate_from_edge_record(
        candidate_key="claim-1",
        edge_properties={
            "evidence_strength": "deterministic",
            "valid_at": "2026-05-15T00:00:00+00:00",
        },
        payload={"a": 1},
        scope_overlap=0.9,
        semantic_similarity=0.5,
        coverage_status="complete",
        corroboration_count=2,
    )
    assert cand.strength == "deterministic"
    assert cand.valid_at == datetime(2026, 5, 15, tzinfo=timezone.utc)
    assert cand.corroboration_count == 2
    assert cand.scope_overlap == 0.9


def test_candidate_from_edge_record_unparseable_valid_at_becomes_none() -> None:
    cand = candidate_from_edge_record(
        candidate_key="x",
        edge_properties={"evidence_strength": "stated", "valid_at": "garbage"},
    )
    assert cand.valid_at is None


def test_truncate_truncate_keeps_top_n() -> None:
    service = RankingService()
    ranked = service.rank(
        [
            _make_candidate(
                key=str(i), strength="deterministic" if i == 0 else "stated"
            )
            for i in range(5)
        ],
        _ctx(),
    )
    keep = truncate(ranked, max_items=2)
    assert len(keep) == 2


def test_truncate_truncate_zero_returns_empty() -> None:
    service = RankingService()
    ranked = service.rank([_make_candidate(key="a")], _ctx())
    assert truncate(ranked, max_items=0) == []


def test_stronger_evidence_beats_newer_weaker_evidence_at_any_age() -> None:
    """A 90-day-old authoritative fact outranks a day-old agent claim or finding."""
    for query in (None, "liability cap"):
        ranked = RankingService().rank(
            [
                _make_candidate(
                    key="agent_claim",
                    strength="stated",
                    valid_at=_NOW - timedelta(days=1),
                ),
                _make_candidate(
                    key="finding",
                    strength="inferred",
                    valid_at=_NOW - timedelta(days=1),
                ),
                _make_candidate(
                    key="fact",
                    strength="deterministic",
                    valid_at=_NOW - timedelta(days=90),
                ),
            ],
            _ctx(query=query),
        )
        assert [r.candidate.candidate_key for r in ranked] == [
            "fact",
            "agent_claim",
            "finding",
        ]


def test_fresh_preference_lets_a_newer_claim_outrank_a_stronger_one() -> None:
    candidates = [
        _make_candidate(
            key="old_attested", strength="attested", valid_at=_NOW - timedelta(days=90)
        ),
        _make_candidate(
            key="new_stated", strength="stated", valid_at=_NOW - timedelta(hours=1)
        ),
    ]
    service = RankingService()
    assert service.rank(candidates, _ctx())[0].candidate.candidate_key == "old_attested"
    fresh = service.rank(candidates, _ctx(freshness_preference="fresh"))
    assert fresh[0].candidate.candidate_key == "new_stated"


def test_unscored_rows_do_not_outrank_measured_matches() -> None:
    """A neighbour fetched without a query score is no better than the weakest match."""
    ranked = RankingService().rank(
        [
            _make_candidate(key="neighbour"),
            _make_candidate(key="weak_match", semantic_similarity=0.35),
            _make_candidate(key="best_match", semantic_similarity=0.6),
        ],
        _ctx(query="retry budget"),
    )
    scores = {r.candidate.candidate_key: r.score for r in ranked}
    assert ranked[0].candidate.candidate_key == "best_match"
    assert scores["neighbour"] <= scores["weak_match"]


def test_unscored_neighbour_does_not_borrow_a_strong_match_score() -> None:
    """A neighbour that wins on every other factor still sorts below a 0.9 hit."""
    ranked = RankingService().rank(
        [
            _make_candidate(
                key="neighbour", strength="deterministic", scope_overlap=1.0
            ),
            _make_candidate(
                key="strong_match", strength="stated", semantic_similarity=0.9
            ),
        ],
        _ctx(query="retry budget"),
    )
    assert ranked[0].candidate.candidate_key == "strong_match"


def test_low_confidence_claim_ranks_below_an_unqualified_one() -> None:
    ranked = RankingService().rank(
        [
            Candidate(candidate_key="a_doubtful", payload={}, confidence=0.3),
            Candidate(candidate_key="b_plain", payload={}),
        ],
        _ctx(),
    )
    assert ranked[0].candidate.candidate_key == "b_plain"


def test_invalidated_claim_ranks_below_a_current_weaker_one() -> None:
    ranked = RankingService().rank(
        [
            Candidate(
                candidate_key="a_superseded",
                payload={},
                strength="deterministic",
                invalid_at=_NOW - timedelta(days=1),
            ),
            Candidate(candidate_key="b_current", payload={}, strength="stated"),
            Candidate(
                candidate_key="c_expires_later",
                payload={},
                strength="stated",
                invalid_at=_NOW + timedelta(days=1),
            ),
        ],
        _ctx(),
    )
    assert ranked[-1].candidate.candidate_key == "a_superseded"


def test_equal_scores_order_by_key_not_input_order() -> None:
    cands = [_make_candidate(key=key) for key in ("b", "c", "a")]
    service = RankingService()
    forward = [r.candidate.candidate_key for r in service.rank(cands, _ctx())]
    backward = [r.candidate.candidate_key for r in service.rank(cands[::-1], _ctx())]
    assert forward == backward == ["a", "b", "c"]


def test_future_valid_at_is_not_scored_as_perfectly_fresh() -> None:
    ranked = RankingService().rank(
        [_make_candidate(key="future", valid_at=_NOW + timedelta(days=365))], _ctx()
    )
    assert ranked[0].breakdown["recency"] == 0.5


def test_naive_now_is_treated_as_utc() -> None:
    ranked = RankingService().rank(
        [_make_candidate(key="a", valid_at=_NOW - timedelta(days=30))],
        TaskContext(pot_id="pot-1", now=_NOW.replace(tzinfo=None)),
    )
    assert abs(ranked[0].breakdown["recency"] - 0.5) < 1e-9


def test_unscored_neighbour_never_scores_below_zero_similarity() -> None:
    ranked = RankingService().rank(
        [
            _make_candidate(key="neighbour"),
            _make_candidate(key="opposite", semantic_similarity=-0.2),
        ],
        _ctx(query="retry budget"),
    )
    assert all(r.breakdown["semantic_similarity"] >= 0.0 for r in ranked)


def test_candidate_from_edge_record_forwards_confidence_and_invalid_at() -> None:
    ended = _NOW - timedelta(days=1)
    cand = candidate_from_edge_record(
        candidate_key="x",
        edge_properties={"evidence_strength": "stated"},
        confidence=0.4,
        invalid_at=ended,
    )
    assert (cand.confidence, cand.invalid_at) == (0.4, ended)
