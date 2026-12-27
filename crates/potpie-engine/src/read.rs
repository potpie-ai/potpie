//! The `search` and `resolve` operations: ranked context, read by family.
//!
//! The families, their coverage and the shared budget are `INC-1` to `INC-3`
//! in `spec/rust-port/core-invariants.md`. The answer has the shape that
//! `ReadOrchestrator` gives it.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use potpie_core::claims::{ClaimRow, UtcMicros};
use potpie_core::document::ResourceId;
use potpie_core::identity::{short_entity_key, short_name};
use potpie_core::include::{confidence, coverage, is_knowledge, Include, Intent, Reads};
use potpie_core::ontology::EvidenceStrength;
use potpie_core::protocol::requests::{ReadRequest, ResolveRequest, SearchRequest};
use potpie_core::protocol::results::{
    AgentEnvelope, CoverageReport, EvidenceItem, UnsupportedInclude,
};
use potpie_core::protocol::{BoundaryError, JsonMap, Timestamp};
use potpie_core::ranking::{
    rank_candidates, Candidate, CoverageStatus, FreshnessPreference, Place, RankedItem,
    ScoreBreakdown, TaskContext, DEFAULT_HALF_LIFE_SECS,
};
use potpie_core::redaction::redact;
use potpie_core::scope::CodeScope;
use potpie_core::search::QueryWords;
use potpie_store::{
    claim_text_lowercase, ClaimPage, ClaimPaths, ClaimQueryFilter, ExactLookup, Near, PotId,
    ResourceHit,
};
use serde_json::{json, Value};

use crate::engine::{now_utc_micros, MAX_ANSWER_BYTES};
use crate::journal::size;

/// How slowly the score of a passage falls with its place among the hits.
const RANK_DECAY: f64 = 10.0;
/// How far a walk through the infrastructure goes (VW-6).
const DEFAULT_STEPS: i64 = 2;
const MAX_STEPS: i64 = 4;
/// How many passages compete for a page that takes only one document.
const DOCUMENT_POOL: usize = 1_000;

/// One question about a pot.
pub(crate) struct Question {
    intent: Intent,
    pub query: String,
    families: Vec<Include>,
    /// Whether the engine chose to read everything (RET-1).
    is_open: bool,
    unknown: Vec<String>,
    scope: JsonMap,
    walk: Walk,
    /// Only claims that cite one of these, unless there are none.
    source_refs: Vec<String>,
    /// Only claims at least this close to the query, by the embedder's measure.
    pub min_similarity: Option<f64>,
    as_of: Option<Timestamp>,
    since: Option<UtcMicros>,
    until: Option<UtcMicros>,
    pub max_items: usize,
    include_invalidated: bool,
    freshness: FreshnessPreference,
    metadata: JsonMap,
}

/// How `infra_topology` moves from its anchors.
struct Walk {
    steps: i64,
    outward: bool,
    inward: bool,
}

impl Walk {
    fn new(depth: Option<i64>, direction: Option<&str>) -> Self {
        let direction = direction.unwrap_or("both").to_lowercase();
        Self {
            steps: depth
                .filter(|&steps| steps > 0)
                .map_or(DEFAULT_STEPS, |steps| steps.min(MAX_STEPS)),
            outward: matches!(direction.as_str(), "out" | "both"),
            inward: matches!(direction.as_str(), "in" | "both"),
        }
    }
}

impl Question {
    pub fn search(request: SearchRequest) -> Result<Self, BoundaryError> {
        if request.query.trim().is_empty() {
            let message = "query is required";
            return Err(BoundaryError::domain("validation_error", message));
        }
        let intent = Intent::from_name(request.intent.as_deref());
        let (families, unknown) = Include::requested(intent, &request.include, &[]);
        let is_open = intent == Intent::Unknown && names_none(&request.include);
        let mut metadata = JsonMap::new();
        metadata.insert("mode".to_owned(), json!(request.mode));
        metadata.insert("search".to_owned(), json!(true));
        metadata.extend(request.metadata);
        Ok(Self {
            intent,
            query: request.query,
            families,
            is_open,
            unknown,
            scope: request.scope,
            walk: Walk::new(None, None),
            source_refs: Vec::new(),
            min_similarity: None,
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
        let is_open = intent == Intent::Unknown && names_none(&request.include);
        let mut metadata = JsonMap::new();
        metadata.insert("mode".to_owned(), json!(request.mode));
        metadata.insert("source_policy".to_owned(), json!(request.source_policy));
        metadata.extend(request.metadata);
        let micros = |time: Timestamp| UtcMicros(time.utc_micros());
        Self {
            intent,
            query: request.task.unwrap_or_default(),
            families,
            is_open,
            unknown,
            scope: request.scope,
            walk: Walk::new(None, None),
            source_refs: Vec::new(),
            min_similarity: None,
            as_of: request.as_of,
            since: request.since.map(micros),
            until: request.until.map(micros),
            max_items: request.max_items.max(0) as usize,
            include_invalidated: request.include_invalidated,
            freshness: freshness(&request.freshness_preference),
            metadata,
        }
    }

    /// Asks one family, for a `read` that its view accepts.
    pub fn view(family: Include, request: &ReadRequest) -> Self {
        let micros = |time: Timestamp| UtcMicros(time.utc_micros());
        let mut scope = request.scope.clone();
        if let Some(environment) = &request.environment {
            scope.insert("environment".to_owned(), json!(environment));
        }
        Self {
            intent: Intent::from_name(None),
            query: request.query.clone().unwrap_or_default(),
            families: vec![family],
            is_open: false,
            unknown: Vec::new(),
            scope,
            walk: Walk::new(request.depth, request.direction.as_deref()),
            source_refs: request.source_refs.clone(),
            min_similarity: request.query_threshold,
            as_of: request.as_of,
            since: request.since.map(micros),
            until: request.until.map(micros),
            max_items: request.limit.max(0) as usize,
            include_invalidated: request.include_invalidated,
            freshness: freshness(&request.freshness_preference),
            metadata: JsonMap::new(),
        }
    }

    /// How many passages to look for, or nothing if no family reads them.
    pub fn passages(&self) -> Option<usize> {
        let reads = self.families.contains(&Include::Resources) && !self.query.trim().is_empty();
        reads.then(|| match self.document() {
            Some(_) => DOCUMENT_POOL.max(self.max_items),
            None => self.max_items,
        })
    }

    /// The one document whose passages to read.
    pub fn document(&self) -> Option<&str> {
        names(&self.scope, "doc").next()
    }

    fn paths(&self) -> Option<ClaimPaths> {
        let roots = anchors(&self.scope, Include::InfraTopology);
        let environment = names(&self.scope, "environment")
            .next()
            .filter(|_| !flag(self.scope.get("include_unqualified_environment")))
            .map(|name| short_name(name).to_lowercase());
        (!roots.is_empty()).then_some(ClaimPaths {
            roots,
            steps: self.walk.steps as usize,
            inward: self.walk.inward,
            outward: self.walk.outward,
            environment,
        })
    }

    /// Only a standalone, text-free topology read can use a walk alone.
    pub fn walk_only(&self) -> Option<ClaimPaths> {
        if self.query.trim().is_empty() && self.families == [Include::InfraTopology] {
            return self.paths();
        }
        None
    }

    /// Whether a shortlist could change the answer (RET-5).
    pub fn needs_exact_read(&self) -> bool {
        self.query.trim().is_empty()
            || !self.scope.is_empty()
            || !self.source_refs.is_empty()
            || self.min_similarity.is_some()
            || self.as_of.is_some()
            || self.since.is_some()
            || self.until.is_some()
    }

    /// The exact index covers service-only scopes and standing questions.
    /// A blank or malformed service can have different meanings per family.
    pub fn exact_lookup<'a>(&'a self, near: Option<Near<'a>>) -> Option<ExactLookup<'a>> {
        if self.max_items == 0
            || self.include_invalidated
            || self.since.is_some()
            || self.until.is_some()
            || self.min_similarity.is_some()
            || !self.source_refs.is_empty()
            || self
                .scope
                .keys()
                .any(|k| !matches!(k.as_str(), "service" | "services"))
        {
            return None;
        }
        let services = code_scope(&self.scope, Include::Decisions).into_services();
        if services.is_empty() && (!self.scope.is_empty() || !self.query.trim().is_empty()) {
            return None;
        }
        Some(ExactLookup {
            families: &self.families,
            open: self.is_open,
            services,
            topology: self.paths(),
            query: self.query.trim(),
            near,
            freshness: self.freshness,
            limit: self.max_items,
        })
    }

    /// The moment that the question is about.
    fn moment(&self) -> UtcMicros {
        self.as_of
            .map_or_else(now_utc_micros, |time| UtcMicros(time.utc_micros()))
    }

    /// Selects every claim that one of the families reads, or nothing.
    pub fn claims(&self) -> Option<ClaimQueryFilter> {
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
            predicates,
            active_at: Some(self.moment()),
            include_invalidated: self.include_invalidated,
            ..Default::default()
        })
    }

    /// The claims that `family` answers with, and how well each fits the
    /// scope.
    fn select<'a>(&self, family: Include, claims: &'a [ClaimRow]) -> Vec<(&'a ClaimRow, Fit)> {
        let read = claims.iter().filter(|claim| self.reads(family, claim));
        let mut found: Vec<_> = match family {
            // A scope means for the rest what it means for decisions.
            Include::RawGraph if self.is_open => {
                let others = self.families.iter().filter(|&&one| one != family);
                let is_left =
                    |claim: &&ClaimRow| !others.clone().any(|&one| self.reads(one, claim));
                self.fitting(Include::Decisions, read.filter(is_left).collect())
            }
            Include::RawGraph => read.map(|claim| (claim, Some(0.5))).collect(),
            Include::InfraTopology => {
                let anchors = anchors(&self.scope, family);
                if anchors.is_empty() {
                    read.map(|claim| (claim, None)).collect()
                } else {
                    let fit = |claim| if touches(claim, &anchors) { 1.0 } else { 0.5 };
                    let reached = self.walk(&anchors, read.collect()).into_iter();
                    reached.map(|claim| (claim, Some(fit(claim)))).collect()
                }
            }
            _ => self.fitting(family, read.collect()),
        };
        // A claim without the citation can still lead to one that has it.
        found.retain(|(claim, _)| self.is_cited(claim));
        found
    }

    /// The claims that hold where the scope asks (SCP-1 to SCP-7).
    fn fitting<'a>(&self, family: Include, claims: Vec<&'a ClaimRow>) -> Vec<(&'a ClaimRow, Fit)> {
        let asked = code_scope(&self.scope, family);
        let mut anchors = anchors(&self.scope, family);
        if anchors.is_empty() && !asked.names_place() && takes_any_anchor(family) {
            let anchor = names(&self.scope, "anchor_entity_key").next();
            anchors.extend(anchor.map(short_entity_key));
        }
        if anchors.is_empty() && asked.is_empty() {
            return claims.into_iter().map(|claim| (claim, None)).collect();
        }
        let fit = |claim: &ClaimRow| {
            if touches(claim, &anchors) {
                return Some(1.0);
            }
            let by_scope = anchors.is_empty() || asked.names_place();
            by_scope.then(|| asked.fit(claim)).flatten()
        };
        let mut fits: Vec<Fit> = claims.iter().map(|claim| fit(claim)).collect();
        if family == Include::PriorBugs {
            follow(&claims, &mut fits);
        }
        let found = claims.into_iter().zip(fits);
        found.filter(|(_, fit)| fit.is_some()).collect()
    }

    fn reads(&self, family: Include, claim: &ClaimRow) -> bool {
        let of_family = match family.reads() {
            Reads::AllClaims => true,
            Reads::Claims(predicates) => predicates.contains(&claim.predicate.as_str()),
            Reads::Documents | Reads::Code => false,
        };
        let about_documents = claim.subgraph.as_deref().is_some_and(is_knowledge);
        let start = claim.interval.valid_at;
        let in_window = family != Include::Timeline
            || (self.since.is_none_or(|since| start >= Some(since))
                && self
                    .until
                    .is_none_or(|until| start.is_some_and(|at| at <= until)));
        of_family
            && in_window
            && self.in_environment(family, claim)
            && (!about_documents || family.reads_knowledge())
    }

    fn is_cited(&self, claim: &ClaimRow) -> bool {
        self.source_refs.is_empty()
            || self.source_refs.iter().any(|one| {
                claim.source_refs.contains(one) || claim.source_ref.as_ref() == Some(one)
            })
    }

    /// Topology belongs to an environment.
    fn in_environment(&self, family: Include, claim: &ClaimRow) -> bool {
        let wanted = names(&self.scope, "environment").next();
        let Some(wanted) = wanted.filter(|_| family == Include::InfraTopology) else {
            return true;
        };
        match claim.environment.as_deref().map(str::trim) {
            None | Some("") => flag(self.scope.get("include_unqualified_environment")),
            Some(name) => name.to_lowercase() == short_name(wanted).to_lowercase(),
        }
    }

    /// The claims on every path of at most `steps` claims from an anchor
    /// (VW-6).
    fn walk<'a>(&self, anchors: &[String], claims: Vec<&'a ClaimRow>) -> Vec<&'a ClaimRow> {
        let mut leaving: HashMap<&str, Vec<usize>> = HashMap::new();
        for (at, claim) in claims.iter().enumerate() {
            if self.walk.outward {
                leaving.entry(&claim.subject_key).or_default().push(at);
            }
            if self.walk.inward {
                leaving.entry(&claim.object_key).or_default().push(at);
            }
        }
        let mut visited: HashSet<&str> = anchors.iter().map(String::as_str).collect();
        let mut frontier: Vec<&str> = visited.iter().copied().collect();
        let mut reached = BTreeSet::new();
        for _ in 0..self.walk.steps {
            let mut next = Vec::new();
            for &at in frontier.iter().filter_map(|key| leaving.get(key)).flatten() {
                reached.insert(at);
                for key in [claims[at].subject_key.as_str(), &claims[at].object_key] {
                    if visited.insert(key) {
                        next.push(key);
                    }
                }
            }
            frontier = next;
        }
        reached.into_iter().map(|at| claims[at]).collect()
    }
}

fn names_none(include: &[String]) -> bool {
    include.iter().all(|name| name.trim().is_empty())
}

/// How well a claim fits the scope, if there is one.
type Fit = Option<f64>;

fn touches(claim: &ClaimRow, anchors: &[String]) -> bool {
    anchors.contains(&claim.subject_key) || anchors.contains(&claim.object_key)
}

/// Adds the claims about the subject of a claim that fits, such as the fix of
/// a bug and then the check of that fix (SCP-7).
fn follow(claims: &[&ClaimRow], fits: &mut [Fit]) {
    let mut about: HashMap<&str, Vec<usize>> = HashMap::new();
    for (at, claim) in claims.iter().enumerate() {
        about.entry(&claim.object_key).or_default().push(at);
    }
    let mut fitting: Vec<_> = (0..claims.len()).filter(|&at| fits[at].is_some()).collect();
    // Best first, so that a claim takes the best fit that leads to it.
    fitting.sort_by(|&a, &b| fits[b].partial_cmp(&fits[a]).unwrap_or(Ordering::Equal));
    let mut next = VecDeque::from(fitting);
    while let Some(at) = next.pop_front() {
        for &other in about
            .get(claims[at].subject_key.as_str())
            .into_iter()
            .flatten()
        {
            if fits[other].is_none() {
                fits[other] = fits[at];
                next.push_back(other);
            }
        }
    }
}

/// What the read of the claims left out.
#[derive(Default)]
pub(crate) struct Pool {
    /// How many claims the question allows that nobody read (RET-4).
    pub unread: usize,
    /// How many claims of the pot wait for their vectors.
    pub pending: usize,
    /// Exact pages already ranked by the store (RET-5).
    pub pages: BTreeMap<Include, ClaimPage>,
}

/// The metadata that says where a limit cut an answer.
pub(crate) const LIMITS: [&str; 3] = ["claims_not_read", "vectors_pending", "omitted_by_size"];

/// One piece of evidence before it competes with those of other families.
struct Found<'a> {
    key: Cow<'a, str>,
    /// Whether it has every word of the query (RET-3).
    has_words: bool,
    score: f64,
    parts: ScoreBreakdown,
    source: Source<'a>,
}

#[derive(Clone, Copy)]
enum Source<'a> {
    Claim(&'a ClaimRow),
    Passage(&'a ResourceHit),
}

/// A piece of evidence of one family.
struct Contender<'a> {
    family: Include,
    weight: f64,
    status: CoverageStatus,
    found: Found<'a>,
}

impl Contender<'_> {
    fn score(&self) -> f64 {
        self.found.score * self.weight
    }

    fn place(&self) -> Place<(&str, &str)> {
        Place {
            has_every_word: self.found.has_words,
            score: self.score(),
            key: (self.family.as_str(), &self.found.key),
        }
    }

    /// Only a winner is worth its payload.
    fn into_item(self) -> EvidenceItem {
        let score = self.score();
        let mut payload = match self.found.source {
            Source::Claim(claim) => claim_payload(claim),
            Source::Passage(hit) => passage_payload(hit),
        };
        redact(&mut payload);
        let parts = self.found.parts;
        let breakdown = [
            ("strength", parts.strength),
            ("recency", parts.recency),
            ("scope_overlap", parts.scope_overlap),
            ("corroboration", parts.corroboration),
            ("semantic_similarity", parts.semantic_similarity),
            ("coverage_quality", parts.coverage_quality),
            ("reader_score", self.found.score),
            ("include_weight", self.weight),
            ("has_every_word", f64::from(u8::from(self.found.has_words))),
        ];
        EvidenceItem {
            include: self.family.as_str().to_owned(),
            candidate_key: self.found.key.into_owned(),
            score,
            payload,
            coverage_status: status_name(self.status).to_owned(),
            breakdown: breakdown.map(|(name, part)| (name.to_owned(), part)).into(),
        }
    }
}

/// Ranks what each family found and fills one page with the best (INC-3).
///
/// `similarity` is how well a claim fits the query, where that is known.
pub(crate) fn answer(
    pot_id: &PotId,
    question: Question,
    claims: &[ClaimRow],
    pool: Pool,
    mut similarity: impl FnMut(&ClaimRow) -> Option<f64>,
    passages: &[ResourceHit],
) -> AgentEnvelope {
    let context = TaskContext {
        pot_id: pot_id.as_str().to_owned(),
        freshness_preference: question.freshness,
        now: question.moment(),
        query: Some(question.query.clone()).filter(|query| !query.trim().is_empty()),
    };
    let budget = question.max_items;
    let words = QueryWords::new(&question.query);
    let mut contenders = Vec::new();
    let mut reports = Vec::new();
    let mut statuses = Vec::new();
    let mut readers = JsonMap::new();
    for &family in &question.families {
        let is_bounded = pool.unread > 0 && !matches!(family.reads(), Reads::Documents);
        let page = pool.pages.get(&family);
        let (found, pool, unit) = if let Some(page) = page {
            let found = page.best.iter().map(|hit| Found {
                key: hit.claim.claim_key.as_str().into(),
                has_words: hit.has_words,
                score: hit.score,
                parts: hit.breakdown,
                source: Source::Claim(&hit.claim),
            });
            (found.collect(), page.matches, "claims")
        } else {
            match family.reads() {
                Reads::Claims(_) | Reads::AllClaims => {
                    let read = question.select(family, claims);
                    let pool = read.len();
                    (
                        rank_claims(read, &mut similarity, &words, &context),
                        pool,
                        "claims",
                    )
                }
                Reads::Documents => (
                    rank_passages(passages, &words, &context),
                    passages.len(),
                    "reader_candidates",
                ),
                Reads::Code => (Vec::new(), 0, "reader_candidates"),
            }
        };
        let kept = match budget {
            0 => found.len(),
            budget => found.len().min(budget),
        };
        let omitted = page.map_or(found.len(), |page| page.distinct) - kept;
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
            "completeness": match omitted {
                _ if is_bounded => "bounded",
                0 => "unknown",
                _ => "truncated",
            },
        });
        if family == Include::Code {
            meta["match_mode"] = json!("disabled");
        }
        readers.insert(family.as_str().to_owned(), meta);

        let weight = match family {
            Include::RawGraph if question.is_open => 1.0,
            family => family.weight(question.intent),
        };
        contenders.extend(found.into_iter().take(kept).map(|found| Contender {
            family,
            weight,
            status,
            found,
        }));
    }
    contenders.sort_by(|a, b| a.place().best_first(&b.place()));
    // Two families can read one claim (RET-2).
    let mut seen = HashSet::new();
    contenders.retain(|one| seen.insert(one.found.key.clone()));
    let families = contenders.iter().map(|one| one.family.as_str());
    let available = count_by_family(&question.families, families);
    let page = contenders.len().min(budget);
    let mut items: Vec<EvidenceItem> = Vec::with_capacity(page);
    let mut bytes = 0;
    for one in contenders.into_iter().take(budget) {
        let item = one.into_item();
        bytes += size(&item.payload);
        if bytes > MAX_ANSWER_BYTES && !items.is_empty() {
            break;
        }
        items.push(item);
    }
    let too_large = page - items.len();
    let families = items.iter().map(|item| item.include.as_str());
    let returned = count_by_family(&question.families, families);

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
    let limits = [pool.unread, pool.pending, too_large];
    let limits = LIMITS.into_iter().zip(limits).filter(|(_, n)| *n > 0);
    metadata.extend(limits.map(|(field, n)| (field.to_owned(), json!(n))));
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
        // Nobody expects every family to have something (RET-1).
        overall_confidence: match question.is_open {
            true => confidence([coverage(returned.values().sum(), budget)]),
            false => confidence(statuses),
        }
        .to_owned(),
        as_of: question.as_of,
        metadata,
    }
}

fn rank_claims<'a>(
    claims: Vec<(&'a ClaimRow, Fit)>,
    similarity: &mut impl FnMut(&ClaimRow) -> Option<f64>,
    words: &QueryWords,
    context: &TaskContext,
) -> Vec<Found<'a>> {
    let candidates = claims.into_iter().map(|(claim, scope_overlap)| Candidate {
        candidate_key: claim.claim_key.as_str().into(),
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
    let mut seen = HashSet::new();
    ranked.retain(|one| seen.insert(one.candidate.payload.claim_key.as_str()));
    let mut text = String::new();
    words_first(ranked.into_iter().map(|one| {
        let claim = one.candidate.payload;
        // A question without words is in no text.
        let has_words = !words.is_empty() && {
            claim_text_lowercase(claim, &mut text);
            words.all_in_lowercase(&text)
        };
        found(Source::Claim(claim), has_words, one)
    }))
}

fn rank_passages<'a>(
    passages: &'a [ResourceHit],
    words: &QueryWords,
    context: &TaskContext,
) -> Vec<Found<'a>> {
    let candidates = passages.iter().map(|hit| {
        let place = hit.lexical_rank.into_iter().chain(hit.semantic_rank).min();
        Candidate {
            candidate_key: hit.id.to_string().into(),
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
    let ranked = rank_candidates(candidates.collect(), context, DEFAULT_HALF_LIFE_SECS);
    words_first(ranked.into_iter().map(|one| {
        let hit = one.candidate.payload;
        let text = format!(
            "{} {} {} {}",
            hit.id, hit.section_title, hit.label, hit.snippet
        );
        found(Source::Passage(hit), words.all_in(&text), one)
    }))
}

/// Puts what has every word of the query first, and keeps the order otherwise.
fn words_first<'a>(found: impl Iterator<Item = Found<'a>>) -> Vec<Found<'a>> {
    let mut found: Vec<_> = found.collect();
    found.sort_by_key(|one| !one.has_words);
    found
}

fn found<'a, T>(source: Source<'a>, has_words: bool, ranked: RankedItem<'a, T>) -> Found<'a> {
    Found {
        key: ranked.candidate.candidate_key,
        has_words,
        score: ranked.score,
        parts: ranked.breakdown,
        source,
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
    let ResourceId { doc, section, .. } = &hit.id;
    fields([
        ("kind", json!("resource_chunk")),
        ("resource_id", json!(hit.id.to_string())),
        ("doc", json!(doc)),
        ("section", json!(section)),
        ("seq", json!(hit.id.seq)),
        ("revision", json!(hit.id.revision)),
        ("document_key", json!(format!("document:{doc}"))),
        ("section_key", json!(format!("docsection:{doc}:{section}"))),
        ("section_title", json!(hit.section_title)),
        ("label", json!(hit.label)),
        ("source_ref", json!(hit.source_ref)),
        ("snippet", json!(hit.snippet)),
        ("chars", json!(hit.chars)),
        (
            "retrieval",
            json!({
                "lexical_rank": hit.lexical_rank,
                "semantic_rank": hit.semantic_rank,
                "similarity": hit.similarity,
            }),
        ),
    ])
}

pub(crate) fn fields<const N: usize>(fields: [(&str, Value); N]) -> JsonMap {
    fields
        .map(|(name, value)| (name.to_owned(), value))
        .into_iter()
        .collect()
}

fn count_by_family<'a>(
    families: &[Include],
    found: impl Iterator<Item = &'a str>,
) -> BTreeMap<String, usize> {
    let mut counts: BTreeMap<_, _> = families
        .iter()
        .map(|family| (family.as_str().to_owned(), 0))
        .collect();
    for family in found {
        *counts.entry(family.to_owned()).or_default() += 1;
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

fn freshness(name: &str) -> FreshnessPreference {
    match name {
        "fresh" => FreshnessPreference::Fresh,
        "historical" => FreshnessPreference::Historical,
        _ => FreshnessPreference::Balanced,
    }
}

/// The kinds of entity in a scope that choose what `family` reads about, next
/// to the code that `CodeScope` matches.
fn anchor_kinds(family: Include) -> &'static [&'static str] {
    match family {
        Include::Decisions => &["environment", "datastore", "cluster"],
        Include::InfraTopology => &["service"],
        _ => &[],
    }
}

/// Whether a scope can name an entity of any kind for `family`.
fn takes_any_anchor(family: Include) -> bool {
    use Include::*;
    matches!(family, Decisions | Docs | Features | InfraTopology | Owners)
}

/// Whether `family` matches this kind of code scope against its claims.
fn matches_code(family: Include, kind: &str) -> bool {
    use Include::*;
    let only_rules = matches!(kind, "audience" | "environment");
    match family {
        Code | InfraTopology | RawGraph | Resources => false,
        CodingPreferences => CodeScope::takes(kind),
        _ => CodeScope::takes(kind) && !only_rules,
    }
}

/// Whether `family` looks at this key of a scope.
pub(crate) fn applies(family: Include, key: &str) -> bool {
    let kind = key.strip_suffix('s').unwrap_or(key);
    anchor_kinds(family).contains(&kind)
        || matches_code(family, kind)
        || match key {
            "anchor_entity_key" => takes_any_anchor(family),
            "environment" | "include_unqualified_environment" => family == Include::InfraTopology,
            "doc" => family == Include::Resources,
            _ => false,
        }
}

/// The code that a scope asks about.
fn code_scope(scope: &JsonMap, family: Include) -> CodeScope {
    let mut asked = CodeScope::default();
    for key in scope.keys() {
        let kind = key.strip_suffix('s').unwrap_or(key);
        if matches_code(family, kind) && (key == kind || !scope.contains_key(kind)) {
            for name in names(scope, kind) {
                asked.add(kind, name);
            }
        }
    }
    asked
}

/// The entities that a scope names, as keys.
fn anchors(scope: &JsonMap, family: Include) -> Vec<String> {
    let mut keys = Vec::new();
    for kind in anchor_kinds(family) {
        for name in names(scope, kind) {
            keys.push(match name.contains(':') {
                true => name.to_owned(),
                false => format!("{kind}:{}", name.to_lowercase()),
            });
        }
    }
    if keys.is_empty() && family == Include::InfraTopology {
        keys.extend(names(scope, "anchor_entity_key").next().map(str::to_owned));
    }
    // An upgrade shortened the keys that were too long (`UPG-13`).
    keys.iter().map(|key| short_entity_key(key)).collect()
}

/// The names in a scope under `kind`, or under its plural.
fn names<'a>(scope: &'a JsonMap, kind: &str) -> impl Iterator<Item = &'a str> {
    let many = scope.get(&format!("{kind}s"));
    let values = match many.or_else(|| scope.get(kind)) {
        Some(Value::Array(values)) => &values[..],
        Some(value) => std::slice::from_ref(value),
        None => &[],
    };
    let names = values.iter().filter_map(Value::as_str).map(str::trim);
    names.filter(|name| !name.is_empty())
}

fn flag(value: Option<&Value>) -> bool {
    match value {
        Some(Value::Bool(set)) => *set,
        Some(Value::String(text)) => {
            matches!(
                text.trim().to_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        }
        _ => false,
    }
}
