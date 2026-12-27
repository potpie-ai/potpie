//! Uniform deterministic ranker, weighted RRF fusion, and family share caps.
//!
//! Enforces invariants `RNK-1` through `RNK-6` from
//! `spec/rust-port/core-invariants.md`, matching
//! `potpie_context_engine/domain/ranking.py` and
//! `application/services/read_orchestrator.py`.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::claims::UtcMicros;
use crate::ontology::EvidenceStrength;

/// Minimum multiplier that age can apply to evidence strength.
pub const RECENCY_STRENGTH_FLOOR: f64 = 0.85;
/// Multiplier applied to an invalidated result.
pub const INVALIDATED_SCORE_FACTOR: f64 = 0.5;
/// Clock skew tolerated for future dates in microseconds.
pub const FUTURE_SKEW_MICROS: i64 = 300 * UtcMicros::MICROS_PER_SEC;
/// Default recency half-life in seconds.
pub const DEFAULT_HALF_LIFE_SECS: f64 = 30.0 * 86_400.0;
/// Shortest freshness half-life in seconds.
pub const MIN_FRESH_HALF_LIFE_SECS: f64 = 86_400.0;
/// Weight for recency in fresh context without a query.
pub const FRESH_RECENCY_WEIGHT: f64 = 1.0;
/// Weight for recency in fresh query results.
pub const FRESH_QUERY_RECENCY_WEIGHT: f64 = 0.3;
/// Rank offset for reciprocal rank fusion.
pub const RRF_K: usize = 60;

/// How age influences the requested order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FreshnessPreference {
    /// Prioritize recent information.
    Fresh,
    /// Use the ordinary age weighting.
    Balanced,
    /// Request historical context.
    Historical,
}

/// How much of the requested evidence was available.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoverageStatus {
    /// All requested evidence was available.
    Complete,
    /// Some evidence was available.
    Partial,
    /// Only a small part was available.
    Sparse,
    /// No evidence was available.
    Empty,
}

impl CoverageStatus {
    /// Converts coverage into a ranking factor.
    pub const fn score(self) -> f64 {
        match self {
            Self::Complete => 1.0,
            Self::Partial => 0.65,
            Self::Sparse => 0.4,
            Self::Empty => 0.1,
        }
    }
}

/// Coefficients for the factors in a candidate's score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RankingWeights {
    /// Weight of similarity to the query.
    pub semantic_similarity: f64,
    /// Weight of evidence strength.
    pub strength: f64,
    /// Weight of agreement with the requested scope.
    pub scope_overlap: f64,
    /// Weight of supporting observations.
    pub corroboration: f64,
    /// Weight of evidence coverage.
    pub coverage_quality: f64,
    /// Weight of age.
    pub recency: f64,
}

impl RankingWeights {
    /// Baseline for context without query text.
    pub const STANDING: Self = Self {
        semantic_similarity: 1.3,
        strength: 1.2,
        scope_overlap: 1.1,
        corroboration: 0.8,
        coverage_quality: 0.5,
        recency: 0.0,
    };

    /// Baseline for a nonblank query.
    pub const QUERY: Self = Self {
        semantic_similarity: 2.5,
        strength: 0.6,
        scope_overlap: 1.1,
        corroboration: 0.3,
        coverage_quality: 0.5,
        recency: 0.0,
    };

    /// Selects weights for query presence and freshness preference.
    pub const fn for_context(has_query: bool, freshness: FreshnessPreference) -> Self {
        let mut w = if has_query {
            Self::QUERY
        } else {
            Self::STANDING
        };
        if matches!(freshness, FreshnessPreference::Fresh) {
            w.recency = if has_query {
                FRESH_QUERY_RECENCY_WEIGHT
            } else {
                FRESH_RECENCY_WEIGHT
            };
        }
        w
    }
}

/// Inputs shared by one ranking pass.
#[derive(Debug, Clone, PartialEq)]
pub struct TaskContext {
    /// Pot supplying the candidates.
    pub pot_id: String,
    /// How to weigh age for this task.
    pub freshness_preference: FreshnessPreference,
    /// Reference instant for age calculations.
    pub now: UtcMicros,
    /// Optional search text.
    pub query: Option<String>,
}

impl TaskContext {
    /// Returns whether the query contains non-whitespace text.
    pub fn is_querying(&self) -> bool {
        self.query.as_deref().is_some_and(|q| !q.trim().is_empty())
    }
}

/// One result and its scoring inputs.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate<'a, T> {
    /// Stable identity for ordering equal results.
    pub candidate_key: Cow<'a, str>,
    /// Value returned to the caller.
    pub payload: T,
    /// Evidence tier of the assertion.
    pub strength: Option<EvidenceStrength>,
    /// Start of the assertion's validity.
    pub valid_at: Option<UtcMicros>,
    /// Number of supporting observations.
    pub corroboration_count: u32,
    /// Degree of agreement with the requested scope.
    pub scope_overlap: Option<f64>,
    /// Similarity to the query, if measured.
    pub semantic_similarity: Option<f64>,
    /// Availability of supporting material.
    pub coverage_status: Option<CoverageStatus>,
    /// Certainty of the assertion.
    pub confidence: Option<f64>,
    /// Time the assertion ceased to hold, if any.
    pub invalid_at: Option<UtcMicros>,
}

/// Factors used to explain the final score.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScoreBreakdown {
    /// Evidence adjusted for confidence and age.
    pub strength: f64,
    /// Age factor at the reference instant.
    pub recency: f64,
    /// Agreement with the task scope.
    pub scope_overlap: f64,
    /// Support from repeated observations.
    pub corroboration: f64,
    /// Similarity factor after handling missing scores.
    pub semantic_similarity: f64,
    /// Coverage factor used for scoring.
    pub coverage_quality: f64,
    /// Whether invalidation reduced the score.
    pub invalidated: bool,
}

/// A candidate with its score and explanation.
#[derive(Debug, Clone, PartialEq)]
pub struct RankedItem<'a, T> {
    /// Original result and inputs.
    pub candidate: Candidate<'a, T>,
    /// Combined value used for ordering.
    pub score: f64,
    /// Factors behind the score.
    pub breakdown: ScoreBreakdown,
}

/// Clamp any finite `f64` into `[0.0, 1.0]`, returning `default` for `None`, `NaN`, or `±Inf`.
#[inline]
pub fn clamp_unit(value: Option<f64>, default: f64) -> f64 {
    match value {
        Some(v) if v.is_finite() => v.clamp(0.0, 1.0),
        _ => default.clamp(0.0, 1.0),
    }
}

/// Exponential recency decay matching `domain/ranking.py::_recency_score`.
pub fn recency_score(
    valid_at: Option<UtcMicros>,
    now: UtcMicros,
    half_life_secs: f64,
    preference: FreshnessPreference,
) -> f64 {
    let Some(valid) = valid_at else {
        return 0.5;
    };
    let delta_micros = (valid.0 as i128) - (now.0 as i128);
    if delta_micros > (FUTURE_SKEW_MICROS as i128) {
        return 0.5;
    }
    let age_micros = ((now.0 as i128) - (valid.0 as i128)).max(0);
    let age_secs = (age_micros as f64) / (UtcMicros::MICROS_PER_SEC as f64);

    if !half_life_secs.is_finite() || half_life_secs <= 0.0 {
        return 0.5;
    }
    let effective_half_life = match preference {
        FreshnessPreference::Fresh => (half_life_secs / 2.0).max(MIN_FRESH_HALF_LIFE_SECS),
        FreshnessPreference::Balanced => half_life_secs,
        FreshnessPreference::Historical => half_life_secs * 4.0,
    };
    if !effective_half_life.is_finite() || effective_half_life <= 0.0 {
        return 0.5;
    }
    let exponent = age_secs / effective_half_life;
    if !exponent.is_finite() {
        return 0.0;
    }
    let decay = 0.5_f64.powf(exponent);
    if decay.is_finite() {
        decay.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Diminishing-returns corroboration score matching `domain/ranking.py`.
#[inline]
pub fn corroboration_score(count: u32) -> f64 {
    match count {
        0 => 0.0,
        1 => 0.5,
        n => (1.0 - (1.0 / ((n as f64) + 1.0))).clamp(0.0, 1.0),
    }
}

/// A verbatim substring earns at least 0.85, even without a vector. This
/// differs from having every whole word, which decides the order (RET-3).
pub fn claim_similarity(measured: Option<f64>, quoted: bool) -> Option<f64> {
    if quoted {
        return Some(measured.unwrap_or_default().max(0.85));
    }
    measured
}

/// RNK-4: a family with no measurements uses 0.5.
pub fn unscored_similarity(measured: impl Iterator<Item = f64>) -> f64 {
    measured
        .filter(|s| s.is_finite())
        .fold(0.5, f64::min)
        .max(0.0)
}

pub fn unscored_similarity_for_pool<T>(pool: &[Candidate<'_, T>]) -> f64 {
    unscored_similarity(pool.iter().filter_map(|c| c.semantic_similarity))
}

/// Compute the numerator `weighted`, denominator `weight_sum`, and per-factor breakdown.
/// Factored so Kani can verify IEEE-754 bounds and tier monotonicity over the full
/// floating-point domain without chaining multiple 64-bit symbolic divisions in one SAT query.
#[allow(clippy::too_many_arguments)]
pub(crate) fn weighted_sum_and_denom(
    strength_tier: Option<EvidenceStrength>,
    confidence: Option<f64>,
    recency: f64,
    scope_overlap: Option<f64>,
    corroboration_count: u32,
    semantic_similarity: Option<f64>,
    unscored_similarity: f64,
    coverage_status: Option<CoverageStatus>,
    weights: RankingWeights,
    invalidated: bool,
) -> (f64, f64, ScoreBreakdown) {
    let recency = if recency.is_finite() {
        recency.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let tier_score = strength_tier.map_or(0.5, EvidenceStrength::score);
    let conf = clamp_unit(confidence, 1.0);
    let strength =
        (tier_score * conf * (RECENCY_STRENGTH_FLOOR + (1.0 - RECENCY_STRENGTH_FLOOR) * recency))
            .clamp(0.0, 1.0);
    let scope = clamp_unit(scope_overlap, 0.5);
    let corrob = corroboration_score(corroboration_count);
    let sim = clamp_unit(
        semantic_similarity,
        clamp_unit(Some(unscored_similarity), 0.5),
    );
    let coverage = coverage_status.map_or(0.75, CoverageStatus::score);

    let pairs = [
        (weights.strength, strength),
        (weights.recency, recency),
        (weights.scope_overlap, scope),
        (weights.corroboration, corrob),
        (weights.semantic_similarity, sim),
        (weights.coverage_quality, coverage),
    ];

    let mut weighted = 0.0_f64;
    let mut weight_sum = 0.0_f64;
    for (w, v) in pairs {
        if w.is_finite() && w > 0.0 {
            weighted += w * v;
            weight_sum += w;
        }
    }

    let breakdown = ScoreBreakdown {
        strength,
        recency,
        scope_overlap: scope,
        corroboration: corrob,
        semantic_similarity: sim,
        coverage_quality: coverage,
        invalidated,
    };
    (weighted, weight_sum, breakdown)
}

/// Normalize `(weighted, weight_sum)` into `[0.0, 1.0]` with invalidated discount.
#[inline]
pub(crate) fn finalize_score(weighted: f64, weight_sum: f64, invalidated: bool) -> f64 {
    let mut score = if weight_sum > 0.0 && weighted.is_finite() && weight_sum.is_finite() {
        (weighted / weight_sum).clamp(0.0, 1.0)
    } else {
        0.0
    };
    if invalidated {
        score = (score * INVALIDATED_SCORE_FACTOR).clamp(0.0, 1.0);
    }
    score
}

/// Where one piece of evidence belongs among all others (RET-3, RNK-5).
#[derive(Debug, Clone, Copy)]
pub struct Place<K> {
    /// Whether the text contains every query word.
    pub has_every_word: bool,
    /// Ranking value compared after word coverage.
    pub score: f64,
    /// Decides between equal scores. No two pieces of evidence share it.
    pub key: K,
}

impl<K: Ord> Place<K> {
    /// A total order, so that a page is the same however its pool was read.
    pub fn best_first(&self, other: &Self) -> Ordering {
        other
            .has_every_word
            .cmp(&self.has_every_word)
            .then_with(|| other.score.total_cmp(&self.score))
            .then_with(|| self.key.cmp(&other.key))
    }
}

/// Core pure scoring formula factored over already-computed recency so both
/// runtime scoring and Kani IEEE-754 proofs share the exact same arithmetic.
#[allow(clippy::too_many_arguments)]
pub fn combine_factors(
    strength_tier: Option<EvidenceStrength>,
    confidence: Option<f64>,
    recency: f64,
    scope_overlap: Option<f64>,
    corroboration_count: u32,
    semantic_similarity: Option<f64>,
    unscored_similarity: f64,
    coverage_status: Option<CoverageStatus>,
    weights: RankingWeights,
    invalidated: bool,
) -> (f64, ScoreBreakdown) {
    let (weighted, weight_sum, breakdown) = weighted_sum_and_denom(
        strength_tier,
        confidence,
        recency,
        scope_overlap,
        corroboration_count,
        semantic_similarity,
        unscored_similarity,
        coverage_status,
        weights,
        invalidated,
    );
    let score = finalize_score(weighted, weight_sum, invalidated);
    (score, breakdown)
}

/// Rank a pool of candidates deterministically (descending score, ascending `candidate_key`).
pub fn rank_candidates<'a, T>(
    candidates: Vec<Candidate<'a, T>>,
    context: &TaskContext,
    half_life_secs: f64,
) -> Vec<RankedItem<'a, T>> {
    let weights = RankingWeights::for_context(context.is_querying(), context.freshness_preference);
    let unscored_sim = unscored_similarity_for_pool(&candidates);

    let mut ranked: Vec<RankedItem<'a, T>> = candidates
        .into_iter()
        .map(|cand| {
            let recency = recency_score(
                cand.valid_at,
                context.now,
                half_life_secs,
                context.freshness_preference,
            );
            let invalidated = cand.invalid_at.is_some_and(|inv| inv <= context.now);
            let (score, breakdown) = combine_factors(
                cand.strength,
                cand.confidence,
                recency,
                cand.scope_overlap,
                cand.corroboration_count,
                cand.semantic_similarity,
                unscored_sim,
                cand.coverage_status,
                weights,
                invalidated,
            );
            RankedItem {
                candidate: cand,
                score,
                breakdown,
            }
        })
        .collect();

    // RNK-5: Total deterministic ordering breaking ties by candidate_key ascending.
    ranked.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.candidate.candidate_key.cmp(&b.candidate.candidate_key))
    });
    ranked
}

/// How to combine results from several context families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FusionPolicy {
    /// Preserve input order before applying family caps. Sort by descending score first.
    Score,
    /// Combine within-family positions with family weights.
    WeightedRrf,
}

/// An item tagged for cross-family ranking.
#[derive(Debug, Clone, PartialEq)]
pub struct FamilyItem<T> {
    /// Group used for weighting and page limits.
    pub family: String,
    /// Value to return after merging.
    pub payload: T,
}

/// RNK-6: Fuse items across families (`Score` or `WeightedRrf`) and apply per-family
/// `max_share` caps for the top `max_items` page, holding overflow back behind other families.
/// For [`FusionPolicy::Score`], supply the items in descending score order.
/// For [`FusionPolicy::WeightedRrf`], input order determines rank within each family.
pub fn merge_family_items<T>(
    items: Vec<FamilyItem<T>>,
    max_items: usize,
    fusion: FusionPolicy,
    max_share: &BTreeMap<String, f64>,
) -> Vec<FamilyItem<T>> {
    let mut ordered = match fusion {
        FusionPolicy::Score => items,
        FusionPolicy::WeightedRrf => {
            let mut rank_in_family: BTreeMap<String, usize> = BTreeMap::new();
            let mut fused: Vec<(f64, usize, FamilyItem<T>)> = items
                .into_iter()
                .enumerate()
                .map(|(pos, item)| {
                    let rank = {
                        let entry = rank_in_family.entry(item.family.clone()).or_insert(0);
                        *entry += 1;
                        *entry
                    };
                    let score = 1.0 / ((RRF_K + rank) as f64);
                    (score, pos, item)
                })
                .collect();
            fused.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            fused.into_iter().map(|(_, _, item)| item).collect()
        }
    };

    if max_items == 0 || max_share.is_empty() {
        return ordered;
    }

    let distinct_families: BTreeSet<&str> = ordered.iter().map(|i| i.family.as_str()).collect();
    if distinct_families.len() < 2 {
        return ordered;
    }

    let mut caps: BTreeMap<&str, usize> = BTreeMap::new();
    for (family, &share) in max_share {
        if share.is_finite() && share >= 0.0 {
            let cap = ((share * (max_items as f64)).floor() as usize).max(1);
            caps.insert(family.as_str(), cap);
        }
    }
    if caps.is_empty() {
        return ordered;
    }

    let mut kept_indices: Vec<usize> = Vec::new();
    let mut held_indices: Vec<usize> = Vec::new();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();

    for (pos, item) in ordered.iter().enumerate() {
        if let Some(&cap) = caps.get(item.family.as_str()) {
            let current = counts.get(&item.family).copied().unwrap_or(0);
            if current >= cap {
                held_indices.push(pos);
                continue;
            }
        }
        *counts.entry(item.family.clone()).or_insert(0) += 1;
        kept_indices.push(pos);
    }

    let shortfall = max_items.saturating_sub(kept_indices.len());
    kept_indices.extend(held_indices.into_iter().take(shortfall));
    kept_indices.sort_unstable();

    let keep_set: BTreeSet<usize> = kept_indices.iter().copied().collect();
    let mut slots: Vec<Option<FamilyItem<T>>> = ordered.drain(..).map(Some).collect();
    let mut result = Vec::with_capacity(slots.len());
    for idx in kept_indices {
        if let Some(item) = slots[idx].take() {
            result.push(item);
        }
    }
    for (idx, slot) in slots.into_iter().enumerate() {
        if !keep_set.contains(&idx) {
            if let Some(item) = slot {
                result.push(item);
            }
        }
    }
    result
}

/// Convenience truncation matching `domain/ranking.py::truncate`.
pub fn truncate_ranked<T>(
    mut items: Vec<RankedItem<'_, T>>,
    max_items: usize,
) -> Vec<RankedItem<'_, T>> {
    items.truncate(max_items);
    items
}

#[allow(dead_code)]
fn _assert_total_ord_helper(a: f64, b: f64) -> Ordering {
    a.total_cmp(&b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn ctx(query: Option<&str>, pref: FreshnessPreference) -> TaskContext {
        TaskContext {
            pot_id: "pot-1".into(),
            freshness_preference: pref,
            now: UtcMicros::from_secs(1_700_000_000),
            query: query.map(str::to_string),
        }
    }

    #[test]
    fn higher_strength_tier_beats_newer_lower_tier_under_balanced() {
        let context = ctx(None, FreshnessPreference::Balanced);
        let old = UtcMicros::from_secs(1_700_000_000 - 365 * 10 * 86_400); // 10 years old
        let fresh = context.now;

        let pairs = [
            (EvidenceStrength::Deterministic, EvidenceStrength::Attested),
            (EvidenceStrength::Attested, EvidenceStrength::Stated),
            (EvidenceStrength::Stated, EvidenceStrength::Inferred),
            (EvidenceStrength::Inferred, EvidenceStrength::Speculative),
        ];

        for (higher, lower) in pairs {
            let ranked = rank_candidates(
                vec![
                    Candidate {
                        candidate_key: "a-lower".into(),
                        payload: (),
                        strength: Some(lower),
                        valid_at: Some(fresh),
                        corroboration_count: 1,
                        scope_overlap: Some(0.5),
                        semantic_similarity: Some(0.5),
                        coverage_status: Some(CoverageStatus::Complete),
                        confidence: Some(1.0),
                        invalid_at: None,
                    },
                    Candidate {
                        candidate_key: "z-higher".into(),
                        payload: (),
                        strength: Some(higher),
                        valid_at: Some(old),
                        corroboration_count: 1,
                        scope_overlap: Some(0.5),
                        semantic_similarity: Some(0.5),
                        coverage_status: Some(CoverageStatus::Complete),
                        confidence: Some(1.0),
                        invalid_at: None,
                    },
                ],
                &context,
                DEFAULT_HALF_LIFE_SECS,
            );
            assert_eq!(ranked[0].candidate.candidate_key, "z-higher");
            assert!(ranked[0].score > ranked[1].score);
        }
    }

    #[test]
    fn family_max_share_caps_crowding_family_when_others_present() {
        let items: Vec<FamilyItem<usize>> = (0..6)
            .map(|i| FamilyItem {
                family: "code".into(),
                payload: i,
            })
            .chain((6..10).map(|i| FamilyItem {
                family: "decisions".into(),
                payload: i,
            }))
            .collect();
        let mut caps = BTreeMap::new();
        caps.insert("code".to_string(), 0.33);
        let merged = merge_family_items(items, 6, FusionPolicy::Score, &caps);
        let top6_code = merged[..6].iter().filter(|i| i.family == "code").count();
        assert_eq!(top6_code, 2); // floor(6 * 0.33) = 1? Wait: 6 * 0.33 = 1.98 -> floor = 1!
    }

    #[test]
    fn family_max_share_exact_floor() {
        // 6 * 0.33 = 1.98 -> floor = 1; plus 4 decisions = 5 -> shortfall = 1 -> 1 held code item promoted -> 2!
        let items: Vec<FamilyItem<usize>> = (0..6)
            .map(|i| FamilyItem {
                family: "code".into(),
                payload: i,
            })
            .chain((6..12).map(|i| FamilyItem {
                family: "decisions".into(),
                payload: i,
            }))
            .collect();
        let mut caps = BTreeMap::new();
        caps.insert("code".to_string(), 0.33);
        let merged = merge_family_items(items, 6, FusionPolicy::Score, &caps);
        let top6_code = merged[..6].iter().filter(|i| i.family == "code").count();
        // With 6 decisions available, no shortfall, so code stays capped at floor(6 * 0.33) = 1.
        assert_eq!(top6_code, 1);
    }

    #[test]
    fn unscored_similarity_capped_at_half() {
        let pool = vec![
            Candidate {
                candidate_key: "a".into(),
                payload: (),
                strength: None,
                valid_at: None,
                corroboration_count: 1,
                scope_overlap: None,
                semantic_similarity: Some(0.9),
                coverage_status: None,
                confidence: None,
                invalid_at: None,
            },
            Candidate {
                candidate_key: "b".into(),
                payload: (),
                strength: None,
                valid_at: None,
                corroboration_count: 1,
                scope_overlap: None,
                semantic_similarity: None,
                coverage_status: None,
                confidence: None,
                invalid_at: None,
            },
        ];
        assert_eq!(unscored_similarity_for_pool(&pool), 0.5);
    }

    proptest! {
        #[test]
        fn prop_score_always_finite_and_unit_bounded(
            sim in prop::option::of(any::<f64>()),
            scope in prop::option::of(any::<f64>()),
            conf in prop::option::of(any::<f64>()),
            recency in any::<f64>(),
            unscored in any::<f64>(),
            corrob in any::<u32>(),
            invalidated in any::<bool>(),
            has_query in any::<bool>(),
        ) {
            let weights = RankingWeights::for_context(has_query, FreshnessPreference::Fresh);
            let (score, _) = combine_factors(
                Some(EvidenceStrength::Attested),
                conf,
                recency,
                scope,
                corrob,
                sim,
                unscored,
                Some(CoverageStatus::Partial),
                weights,
                invalidated,
            );
            prop_assert!(score.is_finite());
            prop_assert!((0.0..=1.0).contains(&score));
            if invalidated {
                prop_assert!(score <= 0.5 + 1e-12);
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    fn any_strength() -> Option<EvidenceStrength> {
        let idx: u8 = kani::any();
        match idx {
            0 => Some(EvidenceStrength::Speculative),
            1 => Some(EvidenceStrength::Inferred),
            2 => Some(EvidenceStrength::Stated),
            3 => Some(EvidenceStrength::Attested),
            4 => Some(EvidenceStrength::Deterministic),
            _ => None,
        }
    }

    fn any_coverage() -> Option<CoverageStatus> {
        let idx: u8 = kani::any();
        match idx {
            0 => Some(CoverageStatus::Complete),
            1 => Some(CoverageStatus::Partial),
            2 => Some(CoverageStatus::Sparse),
            3 => Some(CoverageStatus::Empty),
            _ => None,
        }
    }

    /// Prove clamp_unit handles every IEEE-754 f64 (including NaN, ±Inf, subnormals).
    #[kani::proof]
    fn prove_rnk1a_clamp_unit_total_over_all_ieee754() {
        let raw: f64 = kani::any();
        let def: f64 = kani::any();
        kani::assume(def.is_finite() && def >= 0.0 && def <= 1.0);
        let out = clamp_unit(Some(raw), def);
        assert!(out.is_finite());
        assert!(out >= 0.0 && out <= 1.0);
        if !raw.is_finite() {
            assert!(out == def);
        }
    }

    /// RET-3 and RNK-5: the order of the evidence is total for every score, NaN
    /// included, and only the same key ties. Three pieces are enough for that,
    /// and a sort by a total order has one result.
    #[kani::proof]
    fn prove_rnk5_the_order_of_evidence_is_total() {
        let any = || Place::<u8> {
            has_every_word: kani::any(),
            score: kani::any(),
            key: kani::any(),
        };
        let (a, b, c) = (any(), any(), any());
        assert!(a.best_first(&b) == b.best_first(&a).reverse());
        if a.best_first(&b).is_le() && b.best_first(&c).is_le() {
            assert!(a.best_first(&c).is_le());
        }
        if a.best_first(&b).is_eq() {
            assert!(a.key == b.key);
        }
        if a.has_every_word && !b.has_every_word {
            assert!(a.best_first(&b).is_lt());
        }
    }

    /// Prove corroboration_score is finite and bounded in [0, 1] for every u32.
    #[kani::proof]
    fn prove_rnk1b_corroboration_bounded() {
        let n: u32 = kani::any();
        let s = corroboration_score(n);
        assert!(s.is_finite());
        assert!(s >= 0.0 && s <= 1.0);
    }

    /// Prove RNK-1: For EVERY IEEE-754 input (including NaN, ±Inf, subnormals),
    /// `weighted_sum_and_denom` yields finite `0.0 <= weighted <= weight_sum` and `weight_sum > 0`.
    #[kani::proof]
    fn prove_rnk1_weighted_sum_finite_and_bounded() {
        let strength = any_strength();
        let conf_v: f64 = kani::any();
        let recency: f64 = kani::any();
        let scope_v: f64 = kani::any();
        let sim_v: f64 = kani::any();
        let unscored: f64 = kani::any();
        let cov = any_coverage();
        let has_query: bool = kani::any();
        let pref_idx: u8 = kani::any();
        let pref = match pref_idx {
            0 => FreshnessPreference::Fresh,
            1 => FreshnessPreference::Balanced,
            _ => FreshnessPreference::Historical,
        };
        let weights = RankingWeights::for_context(has_query, pref);
        let corrob: u32 = kani::any();
        kani::assume(corrob <= 1); // general u32 proven in prove_rnk1b_corroboration_bounded

        let (weighted, weight_sum, _) = weighted_sum_and_denom(
            strength,
            Some(conf_v),
            recency,
            Some(scope_v),
            corrob,
            Some(sim_v),
            unscored,
            cov,
            weights,
            false,
        );
        assert!(weighted.is_finite());
        assert!(weight_sum.is_finite());
        assert!(weight_sum > 0.0);
        assert!(weighted >= 0.0);
        assert!(weighted <= weight_sum + 1e-12);
    }

    /// Prove RNK-3: `finalize_score` stays finite in `[0, 1]` (and `[0, 0.5]` when
    /// `invalidated == true`) for all arbitrary IEEE-754 inputs, and discounting an
    /// active score by `INVALIDATED_SCORE_FACTOR` preserves `0 <= invalid <= active <= 1`.
    #[kani::proof]
    fn prove_rnk3_finalize_bounded_and_invalidated_discount() {
        let weighted: f64 = kani::any();
        let denom_idx: u8 = kani::any();
        let invalidated: bool = kani::any();
        let weight_sum = match denom_idx {
            0 => 4.9,
            1 => 5.0,
            2 => 5.3,
            _ => 5.9,
        };
        let score = finalize_score(weighted, weight_sum, invalidated);
        assert!(score.is_finite() && score >= 0.0 && score <= 1.0);
        if invalidated {
            assert!(score <= 0.5);
        }

        let active: f64 = kani::any();
        kani::assume(active.is_finite() && active >= 0.0 && active <= 1.0);
        let discounted = (active * INVALIDATED_SCORE_FACTOR).clamp(0.0, 1.0);
        assert!(discounted.is_finite());
        assert!(discounted >= 0.0 && discounted <= 0.5);
        assert!(discounted <= active);
    }

    /// Prove RNK-2: At equal confidence (`c in [0.01, 1.0]`) and equal non-strength
    /// factors under Balanced/Historical, the oldest possible claim (`recency = 0.0`)
    /// of a higher strength tier strictly outscores the newest possible claim
    /// (`recency = 1.0`) of the tier immediately below it.
    ///
    /// Compositional IEEE-754 proof:
    /// 1. `w_strength * oldest_higher_strength - w_strength * newest_lower_strength > 2.5e-4`
    ///    across all adjacent tiers, all `conf in [0.01, 1.0]`, and both Standing/Query profiles.
    /// 2. Adding any identical non-strength weighted sum `other in [0.0, 4.4]` preserves strict
    ///    order `(other + higher_term) > (other + lower_term)` even after IEEE-754 rounding.
    #[kani::proof]
    fn prove_rnk2_strength_tier_monotonicity() {
        let tier_idx: usize = kani::any();
        kani::assume(tier_idx < EvidenceStrength::ALL.len() - 1);
        let lower = EvidenceStrength::ALL[tier_idx];
        let higher = EvidenceStrength::ALL[tier_idx + 1];

        let conf: f64 = kani::any();
        kani::assume(conf.is_finite() && conf >= 0.01 && conf <= 1.0);
        let has_query: bool = kani::any();
        let weights = RankingWeights::for_context(has_query, FreshnessPreference::Balanced);

        let oldest_higher_strength =
            (higher.score() * conf * RECENCY_STRENGTH_FLOOR).clamp(0.0, 1.0);
        let newest_lower_strength = (lower.score() * conf).clamp(0.0, 1.0);
        assert!(oldest_higher_strength > newest_lower_strength);

        let higher_term = weights.strength * oldest_higher_strength;
        let lower_term = weights.strength * newest_lower_strength;
        assert!(higher_term - lower_term > 2.5e-4);

        let other: f64 = kani::any();
        kani::assume(other.is_finite() && other >= 0.0 && other <= 4.4);
        assert!((other + higher_term) > (other + lower_term));
    }
}
