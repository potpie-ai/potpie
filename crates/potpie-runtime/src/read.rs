//! The `search` and `resolve` operations: ranked context, read by family.
//!
//! The families, their coverage and the shared budget are `INC-1` to `INC-3`
//! in `spec/rust-port/core-invariants.md`. The answer has the shape that
//! `ReadOrchestrator` gives it.

use std::collections::BTreeMap;

use potpie_core::claims::{ClaimRow, UtcMicros};
use potpie_core::include::{confidence, coverage, Include, Intent, Reads};
use potpie_core::ontology::EvidenceStrength;
use potpie_core::ranking::{
    rank_candidates, Candidate, CoverageStatus, FreshnessPreference, RankedItem, TaskContext,
    DEFAULT_HALF_LIFE_SECS,
};
use potpie_core::redaction::redact;
use potpie_protocol::requests::{ResolveRequest, SearchRequest};
use potpie_protocol::results::{AgentEnvelope, CoverageReport, EvidenceItem, UnsupportedInclude};
use potpie_protocol::{BoundaryError, JsonMap, Timestamp};
use potpie_store_api::{ClaimQueryFilter, PotId, ResourceHit};
use serde_json::{json, Value};

use crate::service::now_utc_micros;

const KNOWLEDGE_SUBGRAPH: &str = "knowledge";
/// How slowly the score of a passage falls with its place among the hits.
const RANK_DECAY: f64 = 10.0;

/// One question about a pot.
pub(crate) struct Question {
    intent: Intent,
    pub query: String,
    families: Vec<Include>,
    unknown: Vec<String>,
    /// Only claims about one of these entities, unless there are none.
    anchors: Vec<String>,
    as_of: Option<Timestamp>,
    since: Option<UtcMicros>,
    until: Option<UtcMicros>,
    pub max_items: usize,
    include_invalidated: bool,
    freshness: FreshnessPreference,
    metadata: JsonMap,
}

impl Question {
    pub fn search(request: SearchRequest) -> Result<Self, BoundaryError> {
        if request.query.trim().is_empty() {
            let message = "query is required";
            return Err(BoundaryError::domain("validation_error", message));
        }
        let intent = Intent::from_name(request.intent.as_deref());
        let (families, unknown) = Include::requested(intent, &request.include, &[]);
        let mut metadata = JsonMap::new();
        metadata.insert("mode".to_owned(), json!(request.mode));
        metadata.insert("search".to_owned(), json!(true));
        metadata.extend(request.metadata);
        Ok(Self {
            intent,
            query: request.query,
            families,
            unknown,
            anchors: anchors(&request.scope),
            as_of: None,
            since: None,
            until: None,
            max_items: request.max_items.max(0) as usize,
            include_invalidated: false,
            freshness: FreshnessPreference::Balanced,
            metadata,
        })
    }

    pub fn resolve(request: ResolveRequest) -> Self {
        let intent = Intent::from_name(request.intent.as_deref());
        let (families, unknown) = Include::requested(intent, &request.include, &request.exclude);
        let mut metadata = JsonMap::new();
        metadata.insert("mode".to_owned(), json!(request.mode));
        metadata.insert("source_policy".to_owned(), json!(request.source_policy));
        metadata.extend(request.metadata);
        let micros = |time: Timestamp| UtcMicros(time.utc_micros());
        Self {
            intent,
            query: request.task.unwrap_or_default(),
            families,
            unknown,
            anchors: anchors(&request.scope),
            as_of: request.as_of,
            since: request.since.map(micros),
            until: request.until.map(micros),
            max_items: request.max_items.max(0) as usize,
            include_invalidated: request.include_invalidated,
            freshness: match request.freshness_preference.as_str() {
                "fresh" => FreshnessPreference::Fresh,
                "historical" => FreshnessPreference::Historical,
                _ => FreshnessPreference::Balanced,
            },
            metadata,
        }
    }

    pub fn reads_documents(&self) -> bool {
        self.families.contains(&Include::Resources) && !self.query.trim().is_empty()
    }

    /// Selects every claim that one of the families reads, or nothing.
    pub fn claims(&self, pot_id: &PotId) -> Option<ClaimQueryFilter> {
        let mut predicates = Vec::new();
        let mut all = false;
        for family in &self.families {
            match family.reads() {
                Reads::Claims(names) => predicates.extend(names.iter().map(|&n| n.to_owned())),
                Reads::AllClaims => all = true,
                Reads::Documents | Reads::Code => {}
            }
        }
        if all {
            predicates.clear();
        } else if predicates.is_empty() {
            return None;
        }
        predicates.sort_unstable();
        predicates.dedup();
        Some(ClaimQueryFilter {
            pot_id: pot_id.as_str().to_owned(),
            predicates,
            active_at: self.as_of.map(|time| UtcMicros(time.utc_micros())),
            include_invalidated: self.include_invalidated,
            ..Default::default()
        })
    }

    fn reads_claim(&self, family: Include, claim: &ClaimRow) -> bool {
        let reads = match family.reads() {
            Reads::AllClaims => return true,
            Reads::Claims(predicates) => predicates.contains(&claim.predicate.as_str()),
            Reads::Documents | Reads::Code => false,
        };
        let about_documents = claim
            .subgraph
            .as_deref()
            .is_some_and(|name| name.trim().eq_ignore_ascii_case(KNOWLEDGE_SUBGRAPH));
        let start = claim.interval.valid_at;
        let in_window = family != Include::Timeline
            || (self.since.is_none_or(|since| start >= Some(since))
                && self
                    .until
                    .is_none_or(|until| start.is_some_and(|at| at <= until)));
        let anchored = self.anchors.is_empty()
            || self
                .anchors
                .iter()
                .any(|key| *key == claim.subject_key || *key == claim.object_key);
        reads && in_window && anchored && (!about_documents || family == Include::Docs)
    }
}

/// One evidence item before it competes with those of other families.
struct Found {
    key: String,
    score: f64,
    breakdown: BTreeMap<String, f64>,
    payload: JsonMap,
}

/// Ranks what each family found and fills one page with the best (INC-3).
///
/// `similarity` is how well a claim fits the query, where that is known.
pub(crate) fn answer(
    pot_id: &PotId,
    question: Question,
    claims: &[ClaimRow],
    similarity: impl Fn(&ClaimRow) -> Option<f64>,
    passages: &[ResourceHit],
) -> AgentEnvelope {
    let context = TaskContext {
        pot_id: pot_id.as_str().to_owned(),
        freshness_preference: question.freshness,
        now: question
            .as_of
            .map_or_else(now_utc_micros, |time| UtcMicros(time.utc_micros())),
        query: Some(question.query.clone()).filter(|query| !query.trim().is_empty()),
    };
    let budget = question.max_items;
    let mut items = Vec::new();
    let mut reports = Vec::new();
    let mut statuses = Vec::new();
    let mut readers = JsonMap::new();
    for &family in &question.families {
        let (found, pool, unit) = match family.reads() {
            Reads::Claims(_) | Reads::AllClaims => {
                let read: Vec<_> = claims
                    .iter()
                    .filter(|claim| question.reads_claim(family, claim))
                    .collect();
                let scope = match family {
                    Include::RawGraph => Some(0.5),
                    _ if question.anchors.is_empty() => None,
                    _ => Some(1.0),
                };
                let pool = read.len();
                (
                    rank_claims(read, scope, &similarity, &context),
                    pool,
                    "claims",
                )
            }
            Reads::Documents => (
                rank_passages(passages, &context),
                passages.len(),
                "reader_candidates",
            ),
            Reads::Code => (Vec::new(), 0, "reader_candidates"),
        };
        let kept = match budget {
            0 => found.len(),
            budget => found.len().min(budget),
        };
        let omitted = found.len() - kept;
        let status = coverage(kept, budget);
        statuses.push(status);
        reports.push(CoverageReport {
            include: family.as_str().to_owned(),
            status: status_name(status).to_owned(),
            candidate_pool: pool as i64,
            graph_view: Some(family.view().to_owned()),
            best_relevance: None,
        });
        let mut meta = json!({
            "result_limit": budget,
            "returned": kept,
            "page_full": kept >= budget,
            "candidate_pool": pool,
            "candidate_pool_unit": unit,
            "ranking_omitted": omitted,
            "completeness": if omitted > 0 { "truncated" } else { "unknown" },
        });
        if family == Include::Code {
            meta["match_mode"] = json!("disabled");
        }
        readers.insert(family.as_str().to_owned(), meta);

        let weight = family.weight(question.intent);
        items.extend(found.into_iter().take(kept).map(|mut one| {
            one.breakdown.insert("reader_score".to_owned(), one.score);
            one.breakdown.insert("include_weight".to_owned(), weight);
            EvidenceItem {
                include: family.as_str().to_owned(),
                candidate_key: one.key,
                score: one.score * weight,
                payload: one.payload,
                coverage_status: status_name(status).to_owned(),
                breakdown: one.breakdown,
            }
        }));
    }
    items.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.include.cmp(&b.include))
            .then_with(|| a.candidate_key.cmp(&b.candidate_key))
    });
    let available = count_by_family(&question.families, &items);
    items.truncate(budget);
    for item in &mut items {
        redact(&mut item.payload);
    }
    let returned = count_by_family(&question.families, &items);

    let mut omitted = JsonMap::new();
    let mut more = JsonMap::new();
    let mut crowded_out = Vec::new();
    for report in &reports {
        let (name, had) = (&report.include, available[&report.include]);
        let left_out = had - returned[name];
        let beyond_page = report.candidate_pool as usize > had && had >= budget;
        omitted.insert(name.clone(), json!(left_out));
        more.insert(name.clone(), json!(left_out > 0 || beyond_page));
        if had > 0 && returned[name] == 0 {
            crowded_out.push(name.clone());
        }
    }
    let any_more = more.values().any(|value| value == &Value::Bool(true));
    let names: Vec<_> = question.families.iter().map(|one| one.as_str()).collect();
    let mut metadata = question.metadata;
    metadata.extend(
        [
            ("readers", Value::Object(readers)),
            ("searched_families", json!(names)),
            (
                "match_status",
                json!(if available.values().all(|&n| n == 0) {
                    "no_matches"
                } else {
                    "possible_matches"
                }),
            ),
            ("total_result_budget", json!(budget)),
            ("returned_by_family", json!(returned)),
            ("omitted_by_total_budget", Value::Object(omitted)),
            ("families_with_candidates_omitted", json!(crowded_out)),
            ("more_results_available", json!(any_more)),
            ("more_results_by_family", Value::Object(more)),
        ]
        .map(|(field, value)| (field.to_owned(), value)),
    );
    let unsupported = question.unknown.into_iter().map(|name| UnsupportedInclude {
        name,
        reason: "unknown_include".to_owned(),
    });
    AgentEnvelope {
        pot_id: pot_id.as_str().to_owned(),
        intent: question.intent.as_str().to_owned(),
        items,
        coverage: reports,
        unsupported_includes: unsupported.collect(),
        overall_confidence: confidence(statuses).to_owned(),
        as_of: question.as_of,
        metadata,
    }
}

fn rank_claims(
    claims: Vec<&ClaimRow>,
    scope_overlap: Option<f64>,
    similarity: &impl Fn(&ClaimRow) -> Option<f64>,
    context: &TaskContext,
) -> Vec<Found> {
    let candidates = claims.into_iter().map(|claim| Candidate {
        candidate_key: claim.claim_key.clone(),
        payload: claim,
        strength: Some(claim.evidence_strength),
        valid_at: claim.interval.valid_at,
        corroboration_count: claim.source_refs.len().max(1) as u32,
        scope_overlap,
        semantic_similarity: similarity(claim),
        coverage_status: None,
        confidence: claim.confidence,
        invalid_at: claim.interval.end(),
    });
    let mut ranked = rank_candidates(candidates.collect(), context, DEFAULT_HALF_LIFE_SECS);
    // A claim that ended and began again is one claim: the better of the two.
    let mut seen = std::collections::HashSet::new();
    ranked.retain(|one| seen.insert(one.candidate.candidate_key.clone()));
    ranked
        .into_iter()
        .map(|one| found(claim_payload(one.candidate.payload), one))
        .collect()
}

fn rank_passages(passages: &[ResourceHit], context: &TaskContext) -> Vec<Found> {
    let candidates = passages.iter().map(|hit| {
        let place = hit.lexical_rank.into_iter().chain(hit.semantic_rank).min();
        Candidate {
            candidate_key: format!("{}/{}", hit.doc_slug, hit.chunk_id),
            payload: hit,
            strength: Some(EvidenceStrength::Attested),
            valid_at: None,
            corroboration_count: 1,
            scope_overlap: None,
            semantic_similarity: place
                .map(|place| RANK_DECAY / (RANK_DECAY - 1.0 + place.max(1) as f64)),
            coverage_status: None,
            confidence: None,
            invalid_at: None,
        }
    });
    rank_candidates(candidates.collect(), context, DEFAULT_HALF_LIFE_SECS)
        .into_iter()
        .map(|one| found(passage_payload(one.candidate.payload), one))
        .collect()
}

fn found<T>(payload: JsonMap, ranked: RankedItem<T>) -> Found {
    let parts = ranked.breakdown;
    let breakdown = [
        ("strength", parts.strength),
        ("recency", parts.recency),
        ("scope_overlap", parts.scope_overlap),
        ("corroboration", parts.corroboration),
        ("semantic_similarity", parts.semantic_similarity),
        ("coverage_quality", parts.coverage_quality),
    ];
    Found {
        key: ranked.candidate.candidate_key,
        score: ranked.score,
        breakdown: breakdown.map(|(name, part)| (name.to_owned(), part)).into(),
        payload,
    }
}

fn claim_payload(claim: &ClaimRow) -> JsonMap {
    let time = |at: Option<UtcMicros>| at.map(UtcMicros::to_iso8601);
    let environment = claim.environment.as_deref().map(str::trim);
    fields([
        ("predicate", json!(claim.predicate)),
        ("subject_key", json!(claim.subject_key)),
        ("object_key", json!(claim.object_key)),
        ("claim_key", json!(claim.claim_key)),
        ("subgraph", json!(claim.subgraph)),
        ("truth", json!(claim.truth)),
        ("description", json!(claim.description)),
        ("fact", json!(claim.fact)),
        (
            "environment",
            json!(environment
                .filter(|name| !name.is_empty())
                .map(str::to_lowercase)),
        ),
        (
            "source_refs",
            match (&claim.source_refs[..], &claim.source_ref) {
                ([], Some(source_ref)) => json!([source_ref]),
                (source_refs, _) => json!(source_refs),
            },
        ),
        ("source_system", json!(claim.source_system)),
        ("valid_at", json!(time(claim.interval.valid_at))),
        ("valid_until", json!(time(claim.interval.valid_until))),
        ("observed_at", json!(time(claim.observed_at))),
        ("evidence_strength", json!(claim.evidence_strength)),
        ("properties", json!(claim.properties)),
    ])
}

fn passage_payload(hit: &ResourceHit) -> JsonMap {
    fields([
        ("kind", json!("resource_chunk")),
        ("resource_id", json!(hit.chunk_id)),
        ("doc", json!(hit.doc_slug)),
        ("doc_title", json!(hit.doc_title)),
        ("section_title", json!(hit.heading)),
        ("snippet", json!(hit.snippet)),
        (
            "retrieval",
            json!({
                "lexical_rank": hit.lexical_rank,
                "semantic_rank": hit.semantic_rank,
            }),
        ),
    ])
}

fn fields<const N: usize>(fields: [(&str, Value); N]) -> JsonMap {
    fields
        .map(|(name, value)| (name.to_owned(), value))
        .into_iter()
        .collect()
}

fn count_by_family(families: &[Include], items: &[EvidenceItem]) -> BTreeMap<String, usize> {
    let mut counts: BTreeMap<_, _> = families
        .iter()
        .map(|family| (family.as_str().to_owned(), 0))
        .collect();
    for item in items {
        *counts.entry(item.include.clone()).or_default() += 1;
    }
    counts
}

const fn status_name(status: CoverageStatus) -> &'static str {
    match status {
        CoverageStatus::Complete => "complete",
        CoverageStatus::Partial => "partial",
        CoverageStatus::Sparse => "sparse",
        CoverageStatus::Empty => "empty",
    }
}

/// The entities that a scope names, as keys.
fn anchors(scope: &JsonMap) -> Vec<String> {
    const KINDS: [&str; 5] = ["service", "repo", "environment", "datastore", "cluster"];
    let mut keys = Vec::new();
    for kind in KINDS {
        let many = scope.get(&format!("{kind}s"));
        let values = match many.or_else(|| scope.get(kind)) {
            Some(Value::Array(values)) => &values[..],
            Some(value) => std::slice::from_ref(value),
            None => &[],
        };
        for value in values.iter().filter_map(Value::as_str).map(str::trim) {
            if value.contains(':') {
                keys.push(value.to_owned());
            } else if !value.is_empty() {
                keys.push(format!("{kind}:{}", value.to_lowercase()));
            }
        }
    }
    if keys.is_empty() {
        let anchor = scope.get("anchor_entity_key").and_then(Value::as_str);
        let anchor = anchor.map(str::trim).filter(|key| !key.is_empty());
        keys.extend(anchor.map(str::to_owned));
    }
    keys
}
