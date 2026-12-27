//! The `quality` operation: claims and entities that need attention.
//!
//! The rules are `QLT-1` to `QLT-5` in `spec/rust-port/core-invariants.md`.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashSet};

use indexmap::{IndexMap, IndexSet};
use potpie_core::claims::{newest_first, ClaimRow, UtcMicros};
use potpie_core::identity::{entity_key_prefix, short_name};
use potpie_core::ontology::{EdgeType, EntityLabel, ONTOLOGY_VERSION};
use potpie_core::protocol::requests::QualityRequest;
use potpie_core::protocol::results::{GraphQualityFinding, GraphQualityResult};
use potpie_core::protocol::{BoundaryError, JsonMap};
use potpie_core::quality::{exclusive_family, finding_limit, scan_limit, Conflict, Report};
use potpie_store::{ClaimCounter, ClaimQueryFilter, ClaimSummary, EntityKey};
use serde_json::{json, Value};
use sha1::{Digest, Sha1};

use crate::engine::{now_utc_micros, store_to_proto};
use crate::graph::ScopedGraph;

const LOW_CONFIDENCE: f64 = 0.5;
const REVIEW: &str = "Review findings, then use graph propose/commit for semantic \
    fact corrections or graph inbox add for uncertain work.";
const RUN_REPORT: &str = "Run the affected `graph quality <report>` command for details, then \
    use graph propose/commit for semantic corrections or graph inbox add for uncertain work.";

type Labels = BTreeMap<EntityKey, Vec<EntityLabel>>;
type Properties = BTreeMap<EntityKey, BTreeMap<String, Value>>;

/// The claims that every report of one request reads (QLT-5).
struct Scan<'a> {
    limit: usize,
    now: UtcMicros,
    /// The newest claims, whether they still apply or not.
    all: Vec<&'a ClaimRow>,
    /// The newest claims that apply now.
    current: Vec<&'a ClaimRow>,
    /// The entities of the current claims.
    labels: Labels,
    properties: Properties,
    low_confidence: f64,
}

struct Found {
    findings: Vec<GraphQualityFinding>,
    metrics: JsonMap,
}

/// The oldest claim is at the top of the heap. The order includes the record
/// ID, so a different store scan order never changes a tie at the cut.
struct Recent(Box<ClaimRow>);

impl Ord for Recent {
    fn cmp(&self, other: &Self) -> Ordering {
        newest_first(&self.0, &other.0)
    }
}

impl PartialOrd for Recent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Recent {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Recent {}

pub(crate) fn quality(
    graph: &ScopedGraph<'_>,
    request: &QualityRequest,
    broken_indexes: impl FnOnce() -> Result<Option<Vec<(String, usize)>>, BoundaryError>,
) -> Result<GraphQualityResult, BoundaryError> {
    let refuse = |message| BoundaryError::domain("validation_error", message);
    if request.report.trim().is_empty() {
        return Err(refuse("report is required".to_owned()));
    }
    let report = Report::parse(&request.report).map_err(refuse)?;
    let limit = finding_limit(request.limit);
    let pot_id = graph.pot_id();
    let subgraph = request.subgraph.as_deref().map(str::trim);
    let subgraph = subgraph.filter(|name| !name.is_empty());
    let mut filters = fields([("report", json!(report.as_str())), ("limit", json!(limit))]);
    if let Some(name) = subgraph {
        filters.insert("subgraph".to_owned(), json!(name));
    }
    if report == Report::LowConfidence {
        let threshold = json!(request.confidence_threshold);
        filters.insert("confidence_threshold".to_owned(), threshold);
    }
    let revision = graph.revision()?;
    let mut answer = GraphQualityResult {
        ok: true,
        pot_id: pot_id.as_str().to_owned(),
        report: report.as_str().to_owned(),
        status: "ok".to_owned(),
        findings: Vec::new(),
        metrics: JsonMap::new(),
        filters,
        warnings: Vec::new(),
        unsupported: Vec::new(),
        detail: None,
        recommended_next_action: None,
        subgraph_versions: BTreeMap::from([("_global".to_owned(), revision.0 as i64)]),
        graph_contract_version: "v2".to_owned(),
        ontology_version: ONTOLOGY_VERSION.to_owned(),
    };
    if report == Report::Integrity {
        let Some(broken) = broken_indexes()? else {
            answer.unsupported = vec![fields([
                ("name", json!("analytics.integrity")),
                ("reason", json!("scope_restricted")),
                (
                    "detail",
                    json!("this check needs access to every source of the pot"),
                ),
            ])];
            answer.status = "partial".to_owned();
            return Ok(answer);
        };
        let issues: usize = broken.iter().map(|(_, count)| count).sum();
        answer.metrics = fields([("issues", json!(issues))]);
        let findings = broken.into_iter().map(|(index, count)| {
            let summary = format!("{count} keys of the index of {index} differ from the claims");
            GraphQualityFinding {
                suggested_action: action(
                    "operator_repair",
                    "graph repair",
                    "Make the index again from the claims.",
                ),
                ..finding("integrity", "error", summary, &[], &[], None)
            }
        });
        answer.findings = findings.collect();
        status(&answer.findings).clone_into(&mut answer.status);
        return Ok(answer);
    }

    let now = now_utc_micros();
    let ended = matches!(
        report,
        Report::Summary | Report::StaleFacts | Report::OrphanEntities
    );
    let summary = report == Report::Summary;
    let subgraph = subgraph.map(short_name);
    let filter = ClaimQueryFilter {
        // The summary counts the whole pot from the same read.
        subgraph: subgraph.as_ref().filter(|_| !summary).cloned(),
        active_at: (!ended).then_some(now),
        include_invalidated: ended,
        ..Default::default()
    };
    let size = scan_limit(limit);
    let mut counts = summary.then(ClaimCounter::default);
    // A row outside the newest `size` of its own group cannot make the
    // combined sample. Keep the groups separate so expired rows never crowd
    // out the current sample, and no claim needs to be copied.
    let mut current = BinaryHeap::<Recent>::new();
    let mut other = BinaryHeap::<Recent>::new();
    graph
        .store
        .visit_facts(graph.reader, &filter, &mut |facts, read| {
            if let Some(counts) = &mut counts {
                counts.observe(facts);
            }
            let keep = if facts.interval.is_active_at(now) {
                &mut current
            } else {
                &mut other
            };
            // The start decides first, so the facts alone rule out most rows.
            let start = facts.interval.valid_at;
            let is_older = |oldest: &Recent| start < oldest.0.interval.valid_at;
            if keep.len() == size && keep.peek().is_some_and(is_older) {
                return Ok(());
            }
            let claim = read()?;
            if summary && subgraph.is_some() && claim.subgraph != subgraph {
                return Ok(());
            }
            if keep.len() < size {
                keep.push(Recent(Box::new(claim)));
            } else if let Some(mut oldest) = keep.peek_mut() {
                if newest_first(&claim, &oldest.0).is_lt() {
                    *oldest.0 = claim;
                }
            }
            Ok(())
        })
        .map_err(store_to_proto)?;
    let counts = counts.map(ClaimCounter::finish);
    let claims = current.into_iter().chain(other).map(|one| *one.0).collect();
    let mut claims = graph.clean(Ok(claims)).map_err(store_to_proto)?;
    claims.sort_unstable_by(newest_first);
    let applies = |claim: &&ClaimRow| claim.interval.is_active_at(now);
    let current: Vec<_> = claims.iter().filter(applies).take(size).collect();
    let keys: BTreeSet<&str> = ends(&current).collect();
    let keys: Vec<_> = keys.into_iter().map(EntityKey::from).collect();
    let reads = |reports: &[Report]| summary || reports.contains(&report);
    let labels = match reads(&[
        Report::DuplicateCandidates,
        Report::ProjectionDrift,
        Report::EntityLabelDrift,
    ]) {
        true => graph.entity_labels(&keys)?,
        false => Labels::new(),
    };
    let properties = match reads(&[Report::DuplicateCandidates]) {
        true => graph.entity_properties(&keys)?,
        false => Properties::new(),
    };
    let scan = Scan {
        limit,
        now,
        all: claims.iter().take(size).collect(),
        current,
        labels,
        properties,
        low_confidence: match summary {
            true => LOW_CONFIDENCE,
            false => request.confidence_threshold,
        },
    };

    if let Some(counts) = counts {
        summarize(&scan, &counts, &mut answer);
        return Ok(answer);
    }
    let found = scan.run(report);
    answer.status = status(&found.findings).to_owned();
    if !found.findings.is_empty() {
        answer.recommended_next_action = Some(REVIEW.to_owned());
    }
    answer.findings = found.findings;
    answer.metrics = found.metrics;
    Ok(answer)
}

/// Runs every report and keeps its counts.
fn summarize(scan: &Scan, counts: &ClaimSummary, answer: &mut GraphQualityResult) {
    let mut findings = Vec::new();
    let mut totals = JsonMap::new();
    let mut reports = JsonMap::new();
    for report in Report::DEEP {
        let found = scan.run(report);
        let mut severities = BTreeMap::<_, usize>::new();
        for finding in &found.findings {
            *severities.entry(finding.severity.clone()).or_default() += 1;
        }
        let name = report.as_str();
        totals.insert(name.replace('-', "_"), json!(found.findings.len()));
        let one = json!({
            "status": status(&found.findings),
            "finding_count": found.findings.len(),
            "severity_counts": severities,
            "unsupported_count": 0,
            "metrics": found.metrics,
        });
        reports.insert(name.to_owned(), one);
        findings.extend(found.findings);
    }
    let pot_status = if counts.claims == 0 { "empty" } else { "ok" };
    let time = |at: Option<UtcMicros>| at.map(UtcMicros::to_iso8601);
    answer.metrics = fields([
        (
            "counts",
            json!({
                "claims": counts.claims,
                "entities": counts.entities,
                "predicates": counts.predicates,
                "invalidated": counts.invalidated,
            }),
        ),
        (
            "freshness",
            json!({
                "oldest": time(counts.oldest),
                "newest": time(counts.newest),
                "stamped_claims": counts.stamped,
            }),
        ),
        (
            "backend_quality",
            json!({ "status": pot_status, "claim_count": counts.claims }),
        ),
        ("quality_counts", json!(totals)),
        ("quality_reports", json!(reports)),
        ("total_findings", json!(findings.len())),
    ]);
    answer.status = match status(&findings) {
        "ok" => pot_status,
        status => status,
    }
    .to_owned();
    if !findings.is_empty() {
        answer.recommended_next_action = Some(RUN_REPORT.to_owned());
    }
}

/// QLT-4.
fn status(findings: &[GraphQualityFinding]) -> &'static str {
    if findings.is_empty() {
        "ok"
    } else if findings.iter().any(|one| one.severity == "error") {
        "degraded"
    } else {
        "watch"
    }
}

impl Scan<'_> {
    fn run(&self, report: Report) -> Found {
        let scanned = match report {
            Report::StaleFacts | Report::OrphanEntities => &self.all,
            _ => &self.current,
        };
        let entities = || ends(scanned).collect::<HashSet<_>>().len();
        let claims = ("scanned_claims", json!(scanned.len()));
        let mut metrics = fields([claims]);
        let mut add = |name: &str, value| metrics.insert(name.to_owned(), value);
        let findings = match report {
            Report::DuplicateCandidates => {
                add("scanned_entities", json!(entities()));
                self.duplicates()
            }
            Report::StaleFacts => self.stale(),
            Report::ConflictingClaims => self.conflicts(),
            Report::OrphanEntities => {
                add("scanned_entities", json!(entities()));
                self.orphans()
            }
            Report::LowConfidence => self.unsure(),
            Report::ProjectionDrift => {
                // The stores draw the graph from the claims themselves, so
                // the drawing cannot differ from them.
                add("projection_checked", json!(true));
                self.invalid_ends()
            }
            Report::EntityLabelDrift => {
                metrics = fields([
                    ("scanned_entities", json!(entities())),
                    ("inspection_complete", json!(true)),
                ]);
                self.wrong_labels()
            }
            Report::Summary | Report::Integrity => Vec::new(),
        };
        Found { findings, metrics }
    }

    fn duplicates(&self) -> Vec<GraphQualityFinding> {
        let keys: BTreeSet<&str> = ends(&self.current).collect();
        let mut named: BTreeMap<(&str, String), Vec<&str>> = BTreeMap::new();
        for key in keys {
            let stored = EntityKey::from(key);
            let name = self.properties.get(&stored).and_then(|properties| {
                ["name", "display_name", "title", "summary"]
                    .iter()
                    .filter_map(|field| properties.get(*field)?.as_str())
                    .find(|name| !name.trim().is_empty())
            });
            let Some(name) = name else {
                continue;
            };
            let name = name.to_lowercase().replace('_', " ");
            let name = name.split_whitespace().collect::<Vec<_>>().join(" ");
            let label = self.labels.get(&stored).and_then(|labels| labels.first());
            let kind = match (label, key.split_once(':')) {
                (Some(label), _) => label.spec().name,
                (None, Some((prefix, _))) => prefix,
                (None, None) => "Entity",
            };
            named.entry((kind, name)).or_default().push(key);
        }
        let groups = named.into_iter().filter(|(_, keys)| keys.len() > 1);
        let groups = groups.map(|((label, name), keys)| {
            let count = keys.len();
            let summary = format!(
                "{count} {label} entities share display name {}",
                python_text(&name)
            );
            let about = self.current.iter().filter(|claim| {
                keys.contains(&claim.subject_key.as_str())
                    || keys.contains(&claim.object_key.as_str())
            });
            GraphQualityFinding {
                source_refs: source_refs(about.copied()),
                suggested_action: action(
                    "review",
                    "graph inbox add",
                    "Duplicate entity candidates need identity review before \
                     merge_duplicate_entities is proposed.",
                ),
                payload: fields([("label", json!(label)), ("normalized_name", json!(name))]),
                ..finding("duplicate-candidate", "warning", summary, &keys, &[], None)
            }
        });
        groups.take(self.limit).collect()
    }

    fn stale(&self) -> Vec<GraphQualityFinding> {
        let stale = self.all.iter().filter_map(|claim| {
            let mut reasons = Vec::new();
            if let Some(end) = claim.interval.valid_until.filter(|end| *end <= self.now) {
                reasons.push(format!("valid_until elapsed at {}", end.to_iso8601()));
            }
            let is_stale = |field| {
                let value = claim.properties.get(field).and_then(Value::as_str);
                value.is_some_and(|value| value.eq_ignore_ascii_case("stale"))
            };
            if is_stale("freshness") || is_stale("sync_status") {
                reasons.push("source reference is marked stale".to_owned());
            }
            if let Some(reason) = review_reason(&claim.properties) {
                reasons.push(format!("evidence needs review: {reason}"));
            }
            let reason = "Refresh, supersede, or end the stale fact.";
            (!reasons.is_empty()).then(|| {
                let summary = format!("{} claim is stale", claim.predicate);
                about_claim(claim, "stale-fact", "warning", summary, &reasons, reason)
            })
        });
        stale.take(self.limit).collect()
    }

    fn unsure(&self) -> Vec<GraphQualityFinding> {
        let threshold = self.low_confidence;
        let unsure = self.current.iter().filter_map(|claim| {
            let mut reasons = Vec::new();
            if let Some(confidence) = claim.confidence.filter(|one| *one < threshold) {
                reasons.push(format!(
                    "confidence {confidence:.2} is below {threshold:.2}"
                ));
            }
            let cited = !claim.evidence.is_empty()
                || !claim.source_refs.is_empty()
                || claim
                    .source_ref
                    .as_deref()
                    .is_some_and(|one| !one.is_empty());
            let needs = claim
                .truth
                .is_some_and(|truth| truth.requires_strong_evidence());
            let missing = needs && !cited;
            if missing {
                reasons.push("missing required evidence".to_owned());
            }
            let severity = if missing { "error" } else { "warning" };
            let reason = "Attach stronger evidence or retract/supersede the claim.";
            (!reasons.is_empty()).then(|| {
                let summary = format!("{} claim needs stronger evidence", claim.predicate);
                about_claim(claim, "low-confidence", severity, summary, &reasons, reason)
            })
        });
        unsure.take(self.limit).collect()
    }

    fn orphans(&self) -> Vec<GraphQualityFinding> {
        let live = self
            .all
            .iter()
            .filter(|claim| claim.interval.invalid_at.is_none());
        let live: HashSet<&str> = ends(live).collect();
        let all: BTreeSet<&str> = ends(&self.all).collect();
        let orphans = all.into_iter().filter(|key| !live.contains(key));
        let orphans = orphans.take(self.limit).map(|key| {
            let about = self
                .all
                .iter()
                .filter(|claim| claim.subject_key == key || claim.object_key == key);
            let summary = format!("{key} has no live useful claims");
            GraphQualityFinding {
                source_refs: source_refs(about.copied()),
                suggested_action: action(
                    "review",
                    "graph inbox add",
                    "Verify whether the entity should be reconnected or cleaned up.",
                ),
                ..finding("orphan-entity", "warning", summary, &[key], &[], None)
            }
        });
        orphans.collect()
    }

    fn conflicts(&self) -> Vec<GraphQualityFinding> {
        let mut findings = self.crowded_singletons();
        let mut subjects: IndexMap<(&str, &str), Vec<&ClaimRow>> = IndexMap::new();
        for claim in &self.current {
            let family = EdgeType::from_name(&claim.predicate).and_then(exclusive_family);
            if let (Some(family), None) = (family, claim.interval.invalid_at) {
                let subject = (family, claim.subject_key.as_str());
                subjects.entry(subject).or_default().push(claim);
            }
        }
        let start = |claim: &ClaimRow| claim.interval.valid_at.or(claim.observed_at);
        for ((family, subject), claims) in subjects {
            let mut seen = HashSet::new();
            for (at, &one) in claims.iter().enumerate() {
                for &other in &claims[at + 1..] {
                    if findings.len() >= self.limit {
                        return findings;
                    }
                    let pair = [one, other].map(|claim| claim.claim_key.as_str());
                    if one.object_key == other.object_key
                        || !seen.insert((pair[0].min(pair[1]), pair[0].max(pair[1])))
                    {
                        continue;
                    }
                    let one_first = match (start(one), start(other)) {
                        (Some(a), Some(b)) => a <= b,
                        (Some(_), None) => true,
                        (None, Some(_)) => false,
                        (None, None) => pair[0] <= pair[1],
                    };
                    let (older, newer) = match one_first {
                        true => (one, other),
                        false => (other, one),
                    };
                    let conflict = Conflict::between(start(one), start(other));
                    findings.push(rivals(family, subject, older, newer, conflict));
                }
            }
        }
        findings
    }

    /// Scopes with several live values of a predicate that allows one.
    fn crowded_singletons(&self) -> Vec<GraphQualityFinding> {
        let mut scopes: BTreeMap<_, Vec<&ClaimRow>> = BTreeMap::new();
        for claim in &self.current {
            if EdgeType::from_name(&claim.predicate).is_some_and(|edge| edge.spec().singleton) {
                let scope = claim.scope();
                let place = (
                    scope.subgraph,
                    scope.subject_key,
                    scope.predicate,
                    scope.environment,
                );
                scopes.entry(place).or_default().push(claim);
            }
        }
        let crowded = scopes.into_iter().filter_map(|(place, claims)| {
            let (_, subject, predicate, environment) = place;
            let objects: BTreeSet<_> = claims.iter().map(|one| one.object_key.as_str()).collect();
            if objects.len() < 2 {
                return None;
            }
            let entities: Vec<_> = [subject.as_str()]
                .into_iter()
                .chain(objects.clone())
                .collect();
            let named: IndexSet<_> = claims
                .iter()
                .filter_map(|claim| claim.subgraph.as_deref().filter(|name| !name.is_empty()))
                .collect();
            let subgraph = named.first().copied().filter(|_| named.len() == 1);
            let summary = format!("{subject} has conflicting live {predicate} claims");
            let sources = claims.iter().map(|claim| {
                json!({ "source_system": claim.source_system, "source_ref": claim.source_ref })
            });
            Some(GraphQualityFinding {
                source_refs: source_refs(claims.iter().copied()),
                evidence: claims.iter().flat_map(|claim| evidence(claim)).collect(),
                suggested_action: action(
                    "semantic_mutation",
                    "graph propose",
                    "Supersede or retract the incorrect singleton claim.",
                ),
                payload: fields([
                    ("object_keys", json!(objects)),
                    ("environment", json!(environment)),
                    (
                        "record_ids",
                        claims.iter().map(|one| one.record_id.as_str()).collect(),
                    ),
                    ("source_identities", sources.collect()),
                ]),
                ..finding(
                    "conflicting-claim",
                    "warning",
                    summary,
                    &entities,
                    &claims,
                    subgraph,
                )
            })
        });
        crowded.take(self.limit).collect()
    }

    fn invalid_ends(&self) -> Vec<GraphQualityFinding> {
        let labels = |key: &str| {
            let labels = self.labels.get(&EntityKey::from(key));
            labels.map_or(&[][..], Vec::as_slice)
        };
        let invalid = self.current.iter().filter_map(|claim| {
            let edge = EdgeType::from_name(&claim.predicate)?;
            let (subjects, objects) = (labels(&claim.subject_key), labels(&claim.object_key));
            let allowed = subjects
                .iter()
                .any(|&from| objects.iter().any(|&to| edge.allows_endpoints(from, to)));
            if subjects.is_empty() || objects.is_empty() || allowed {
                return None;
            }
            let pairs = edge.spec().allowed_pairs.iter();
            let pairs: BTreeSet<_> = pairs.map(|(from, to)| (from.name(), to.name())).collect();
            let pairs = pairs
                .iter()
                .map(|(from, to)| json!({ "subject": from, "object": to }));
            let ends = [claim.subject_key.as_str(), claim.object_key.as_str()];
            Some(GraphQualityFinding {
                source_refs: source_refs([*claim]),
                evidence: evidence(claim).collect(),
                suggested_action: action(
                    "semantic_mutation",
                    "graph propose",
                    "Retract, supersede, or rewrite this invalid claim.",
                ),
                payload: fields([
                    ("subject_labels", json!(names(subjects))),
                    ("object_labels", json!(names(objects))),
                    ("allowed_pairs", pairs.collect()),
                ]),
                ..finding(
                    "invalid-endpoint-pair",
                    "error",
                    format!("{} has invalid endpoint labels", claim.predicate),
                    &ends,
                    &[claim],
                    claim.subgraph.as_deref(),
                )
            })
        });
        invalid.take(self.limit).collect()
    }

    /// Entities stored with another type than their key says.
    fn wrong_labels(&self) -> Vec<GraphQualityFinding> {
        let wrong = self.labels.iter().filter_map(|(key, stored)| {
            let key = key.as_str();
            let expected = entity_key_prefix(key).and_then(EntityLabel::from_prefix)?;
            if stored.iter().all(|&label| label == expected) {
                return None;
            }
            let expected = expected.spec().name;
            let sorted: BTreeSet<_> = names(stored).into_iter().map(python_text).collect();
            let sorted: Vec<_> = sorted.into_iter().collect();
            Some(GraphQualityFinding {
                detail: Some(format!(
                    "stored=[{}]; expected=['{expected}']",
                    sorted.join(", ")
                )),
                suggested_action: action(
                    "operator_repair",
                    "graph repair --entity-labels",
                    "Remove stale canonical labels using the entity key.",
                ),
                payload: fields([
                    ("stored_labels", json!(names(stored))),
                    ("expected_labels", json!([expected])),
                ]),
                ..finding(
                    "entity-label-drift",
                    "error",
                    format!("{key} has canonical labels that conflict with its key"),
                    &[key],
                    &[],
                    None,
                )
            })
        });
        wrong.take(self.limit).collect()
    }
}

/// Two claims that answer one question differently (QLT-3).
fn rivals(
    family: &str,
    subject: &str,
    older: &ClaimRow,
    newer: &ClaimRow,
    conflict: Conflict,
) -> GraphQualityFinding {
    let (severity, level) = match conflict {
        Conflict::Contradiction => ("error", "blocking"),
        _ => ("warning", "warning"),
    };
    let resolvable = conflict == Conflict::SupersessionPending;
    let (kind, command, reason) = match resolvable {
        true => ("semantic_mutation", "graph propose", "supersede_older"),
        false => ("review", "graph inbox add", "human_review"),
    };
    let (a, b) = (&older.object_key, &newer.object_key);
    let subgraph = older.subgraph.as_deref();
    GraphQualityFinding {
        source_refs: source_refs([older, newer]),
        evidence: evidence(older).chain(evidence(newer)).collect(),
        suggested_action: action(kind, command, reason),
        payload: fields([
            ("family", json!(family)),
            ("subject_uuid", json!(subject)),
            ("edge_a_uuid", json!(older.claim_key)),
            ("edge_b_uuid", json!(newer.claim_key)),
            ("conflict_type", json!(conflict.as_str())),
            ("auto_resolvable", json!(resolvable)),
            ("suggested_action", json!(reason)),
            ("severity", json!(level)),
            ("kind", json!("conflict")),
        ]),
        ..finding(
            "conflicting-claim",
            severity,
            format!("{family} conflict between {a} and {b}"),
            &[subject, a, b],
            &[older, newer],
            subgraph.filter(|_| older.subgraph == newer.subgraph),
        )
    }
}

fn about_claim(
    claim: &ClaimRow,
    kind: &str,
    severity: &str,
    summary: String,
    reasons: &[String],
    advice: &str,
) -> GraphQualityFinding {
    let time = |at: Option<UtcMicros>| at.map(UtcMicros::to_iso8601);
    let source_refs = source_refs([claim]);
    GraphQualityFinding {
        evidence: evidence(claim).collect(),
        detail: Some(reasons.join("; ")),
        suggested_action: action("semantic_mutation", "graph propose", advice),
        payload: fields([
            ("claim_key", json!(claim.claim_key)),
            ("predicate", json!(claim.predicate)),
            ("subject_key", json!(claim.subject_key)),
            ("object_key", json!(claim.object_key)),
            ("truth", json!(claim.truth)),
            ("confidence", json!(claim.confidence)),
            ("valid_at", json!(time(claim.interval.valid_at))),
            ("valid_until", json!(time(claim.interval.valid_until))),
            ("observed_at", json!(time(claim.observed_at))),
            ("source_refs", json!(source_refs)),
        ]),
        source_refs,
        ..finding(
            kind,
            severity,
            summary,
            &[&claim.subject_key, &claim.object_key],
            &[claim],
            claim.subgraph.as_deref(),
        )
    }
}

/// A finding with its stable ID (QLT-2). The caller adds the advice.
fn finding(
    kind: &str,
    severity: &str,
    summary: String,
    entities: &[&str],
    claims: &[&ClaimRow],
    subgraph: Option<&str>,
) -> GraphQualityFinding {
    let entities: IndexSet<&str> = entities.iter().copied().collect();
    let keys: IndexSet<&str> = claims.iter().map(|one| one.claim_key.as_str()).collect();
    let predicates: IndexSet<&str> = claims.iter().map(|one| one.predicate.as_str()).collect();
    let parts = entities.iter().chain(&keys).chain(&predicates).copied();
    let parts: Vec<_> = parts
        .chain([subgraph.unwrap_or_default(), &summary])
        .collect();
    let digest = Sha1::digest(parts.join("|"));
    let digest: String = digest[..8]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let owned = |names: IndexSet<&str>| names.into_iter().map(str::to_owned).collect();
    GraphQualityFinding {
        finding_id: format!("quality:{kind}:{digest}"),
        kind: kind.to_owned(),
        severity: severity.to_owned(),
        summary,
        entity_keys: owned(entities),
        claim_keys: owned(keys),
        predicates: owned(predicates),
        subgraph: subgraph.map(str::to_owned),
        source_refs: Vec::new(),
        evidence: Vec::new(),
        detail: None,
        suggested_action: JsonMap::new(),
        payload: JsonMap::new(),
    }
}

fn ends<'a>(claims: impl IntoIterator<Item = &'a &'a ClaimRow>) -> impl Iterator<Item = &'a str> {
    let claims = claims.into_iter();
    claims.flat_map(|claim| [claim.subject_key.as_str(), claim.object_key.as_str()])
}

fn names(labels: &[EntityLabel]) -> Vec<&'static str> {
    labels.iter().map(|label| label.spec().name).collect()
}

fn source_refs<'a>(claims: impl IntoIterator<Item = &'a ClaimRow>) -> Vec<String> {
    let refs = claims
        .into_iter()
        .flat_map(|claim| claim.source_refs.iter().chain(&claim.source_ref));
    let refs: IndexSet<&String> = refs.collect();
    refs.into_iter().cloned().collect()
}

fn evidence(claim: &ClaimRow) -> impl Iterator<Item = JsonMap> + '_ {
    let items = claim.evidence.iter();
    items.filter_map(|item| item.as_object().cloned())
}

/// Why the evidence of a claim needs a review, if it does.
fn review_reason(properties: &BTreeMap<String, Value>) -> Option<String> {
    let set =
        |value: &&Value| !matches!(value, Value::Null | Value::Bool(false)) && **value != json!("");
    let field = |name| properties.get(name).filter(set);
    field("evidence_review_required")?;
    Some(match field("evidence_review_reason") {
        None => "source changed or disappeared".to_owned(),
        Some(Value::String(reason)) => reason.clone(),
        Some(other) => other.to_string(),
    })
}

fn action(kind: &str, command: &str, reason: &str) -> JsonMap {
    fields([
        ("type", json!(kind)),
        ("command", json!(command)),
        ("reason", json!(reason)),
    ])
}

/// `text` in quotes, as the reference writes it. It is part of a finding's ID.
fn python_text(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut quoted = String::from(quote);
    for c in text.chars() {
        match c {
            '\\' => quoted.push_str("\\\\"),
            c if c == quote => quoted.extend(['\\', c]),
            c if c.is_control() => quoted.push_str(&format!("\\x{:02x}", c as u32)),
            c => quoted.push(c),
        }
    }
    quoted.push(quote);
    quoted
}

pub(crate) fn fields<const N: usize>(fields: [(&str, Value); N]) -> JsonMap {
    let fields = fields.map(|(name, value)| (name.to_owned(), value));
    fields.into_iter().collect()
}
