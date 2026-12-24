//! The `read` operation: one named view of the graph.
//!
//! The rules are `VW-1` to `VW-6` in `spec/rust-port/core-invariants.md`. The
//! answer has the shape that `GraphService.read` gives it.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use potpie_core::include::Include;
use potpie_core::mutations::display_properties;
use potpie_core::ontology::{EntityLabel, GRAPH_CONTRACT_VERSION, ONTOLOGY_VERSION};
use potpie_core::redaction::redact;
use potpie_core::workbench::{self, View};
use potpie_protocol::requests::ReadRequest;
use potpie_protocol::results::{AgentEnvelope, EvidenceItem, GraphReadResult};
use potpie_protocol::{BoundaryError, JsonMap, Timestamp};
use potpie_store_api::{ClaimQuery, EntityKey, PotId};
use serde_json::{json, Value};

use crate::entities::display_labels;
use crate::read::{applies, fields};
use crate::service::store_to_proto;
use crate::workbench::refusal;

const MAX_RELATED_KEYS: usize = 10;

/// A request that its view can answer, at least in part.
pub(crate) struct Reading {
    view: &'static View,
    /// The request without the filters that the view cannot apply.
    pub request: ReadRequest,
    asked: ReadRequest,
    /// The filters that the view cannot apply (VW-4).
    unapplied: Vec<&'static str>,
    detail: String,
    relations: String,
}

/// What came of looking at a request.
pub(crate) enum Plan {
    Read(Reading),
    /// The view does not take the request, for the reason in the answer (VW-3).
    Refused(GraphReadResult),
}

/// Checks a request against the contract of its view, before any read.
pub(crate) fn plan(request: ReadRequest, match_mode: &str) -> Result<Plan, BoundaryError> {
    let invalid = |message: &str| Err(BoundaryError::domain("validation_error", message));
    if request.limit <= 0 {
        return invalid("limit must be positive for a bounded read");
    }
    if request
        .query_threshold
        .is_some_and(|threshold| !(0.0..=1.0).contains(&threshold))
    {
        return invalid("query_threshold must be between 0 and 1");
    }
    let micros = |time: Option<Timestamp>| time.map(Timestamp::utc_micros);
    if let (Some(since), Some(until)) = (micros(request.since), micros(request.until)) {
        if since > until {
            return invalid("since must not be after until");
        }
    }
    let detail = level("detail", &request.detail, ["compact", "full"])?;
    let relations = level("relations", &request.relations, ["summary", "full"])?;
    if request.subgraph.trim().is_empty() && !request.view.contains('.') {
        return invalid("--subgraph is required");
    }
    if request.view.trim().is_empty() {
        return invalid("--view is required");
    }
    let view = workbench::view(&request.subgraph, &request.view).map_err(refusal)?;

    let mut unsupported: Vec<_> = asked_filters(&request)
        .into_iter()
        .filter(|name| !view.supported_filters.iter().any(|one| one == name))
        .map(|name| {
            let detail = json!({ "view": view.name, "supported_filters": view.supported_filters });
            (name, "unsupported_filter", Some(detail))
        })
        .collect();
    let threshold = "query_threshold";
    let has_query = is_set(request.query.as_deref());
    if request.query_threshold.is_some() && !unsupported.iter().any(|one| one.0 == threshold) {
        // The embedder measures claims. The index of passages only orders them.
        let measured = view.family() == Include::CodingPreferences && match_mode == "vector";
        if !has_query {
            unsupported.push((threshold.to_owned(), "query_required", None));
        } else if !measured {
            unsupported.push((
                threshold.to_owned(),
                "semantic_similarity_unavailable",
                None,
            ));
        }
    }
    let missing = !(view.required_scope.iter().all(|key| has(&request, key))
        && (view.required_any_scope.is_empty()
            || view.required_any_scope.iter().any(|key| has(&request, key))));

    let mut unapplied = Vec::new();
    if has_query || !request.scope.is_empty() {
        let is_bugs = view.family() == Include::PriorBugs;
        unapplied = ["query_threshold", "since", "until"]
            .into_iter()
            .filter(|name| {
                if *name == threshold {
                    has_query
                } else {
                    is_bugs
                }
            })
            .filter(|name| unsupported.iter().any(|one| one.0 == *name))
            .collect();
    }
    let refused = unsupported
        .iter()
        .any(|one| !unapplied.contains(&one.0.as_str()));
    if refused || missing {
        // The filters that alone would leave a partial read come last.
        unsupported.sort_by_key(|one| unapplied.contains(&one.0.as_str()));
        let mut messages = Vec::new();
        if missing {
            let all = [
                ("all of ", &view.required_scope),
                ("one of ", &view.required_any_scope),
            ];
            let needs: Vec<_> = all
                .iter()
                .filter(|(_, keys)| !keys.is_empty())
                .map(|(which, keys)| format!("{which}{}", keys.join(", ")))
                .collect();
            let needs = needs.join("; ");
            messages.push(format!("graph read view '{}' requires {needs}", view.name));
        }
        if !unsupported.is_empty() {
            let names: Vec<_> = unsupported.iter().map(|one| one.0.as_str()).collect();
            messages.push(format!(
                "graph read view '{}' does not support {} {}; supported filters: {}",
                view.name,
                if names.len() == 1 {
                    "filter"
                } else {
                    "filters"
                },
                names.join(", "),
                view.supported_filters.join(", "),
            ));
        }
        let status = if missing {
            "missing_required_scope"
        } else {
            "unsupported_filter"
        };
        let mut items: Vec<_> = unsupported
            .into_iter()
            .map(|(name, reason, detail)| {
                let mut item = fields([("name", json!(name)), ("reason", json!(reason))]);
                item.extend(detail.map(|detail| ("detail".to_owned(), detail)));
                item
            })
            .collect();
        if missing {
            items.push(fields([
                ("name", json!(view.name)),
                ("reason", json!(status)),
                (
                    "detail",
                    json!({
                        "required_scope": view.required_scope,
                        "required_any_scope": view.required_any_scope,
                    }),
                ),
            ]));
        }
        return Ok(Plan::Refused(GraphReadResult {
            ok: false,
            status: Some(status.to_owned()),
            message: Some(messages.join("; ")),
            coverage: vec![not_covered(view)],
            freshness: fields([
                ("as_of", Value::Null),
                ("latest_observed_at", Value::Null),
                ("source_refs_count", json!(0)),
            ]),
            quality: fields([("status", json!("unsupported")), ("reason", json!(status))]),
            unsupported: items,
            ..blank(view, detail, relations)
        }));
    }

    let asked = request.clone();
    let mut request = request;
    for name in &unapplied {
        match *name {
            "since" => request.since = None,
            "until" => request.until = None,
            _ => request.query_threshold = None,
        }
    }
    Ok(Plan::Read(Reading {
        view,
        request,
        asked,
        unapplied,
        detail,
        relations,
    }))
}

impl Reading {
    pub fn family(&self) -> Include {
        self.view.family()
    }

    /// Shows what the read found as the view describes it.
    pub fn answer(
        self,
        graph: &impl ClaimQuery,
        pot_id: &PotId,
        found: AgentEnvelope,
        match_mode: &str,
        subgraph_versions: BTreeMap<String, i64>,
    ) -> Result<GraphReadResult, BoundaryError> {
        let view = self.view;
        let report = &found.coverage[0];
        let mut coverage = fields([
            ("view", json!(view.name)),
            ("status", json!(report.status)),
            ("page_status", json!(report.status)),
            ("candidate_pool", json!(report.candidate_pool)),
            ("best_relevance", json!(report.best_relevance)),
        ]);
        let mut metadata = match found.metadata["readers"].get(&report.include) {
            Some(Value::Object(reader)) => reader.clone(),
            _ => JsonMap::new(),
        };
        let match_mode = metadata
            .get("match_mode")
            .and_then(Value::as_str)
            .unwrap_or(match_mode)
            .to_owned();

        let shown = Shown::new(view, &found.items);
        let mut read_shape = view.result_shape.clone();
        let mut relation_count = 0;
        let mut items = if shown.entities.is_empty() {
            if shown.has_relations {
                read_shape = "flat_claims".to_owned();
            }
            found.items.iter().map(flat_item).collect()
        } else {
            read_shape = "entity_relations".to_owned();
            relation_count = shown.entities.iter().map(|one| one.relations.len()).sum();
            let limit = self.request.limit as usize;
            let omitted = shown.entities.len().saturating_sub(limit);
            let returned = shown.entities.len() - omitted;
            metadata.insert("projection_omitted".to_owned(), json!(omitted));
            metadata.insert("returned".to_owned(), json!(returned));
            metadata.insert("page_full".to_owned(), json!(returned >= limit));
            if omitted > 0 {
                metadata.insert("completeness".to_owned(), json!("truncated"));
            }
            shown.items(graph, pot_id, limit)?
        };
        items.iter_mut().for_each(redact);

        for name in ["completeness", "candidate_pool_unit"] {
            coverage.insert(name.to_owned(), metadata[name].clone());
        }
        for name in [
            "match_status",
            "searched_families",
            "more_results_available",
            "more_results_by_family",
        ] {
            metadata.insert(name.to_owned(), found.metadata[name].clone());
        }
        coverage.insert("metadata".to_owned(), Value::Object(metadata));

        let mut source_refs = Vec::new();
        let mut seen = HashSet::new();
        let mut latest: Option<&str> = None;
        let mut reviews = Vec::new();
        for item in &items {
            let claims = item.get("claim").and_then(Value::as_object);
            for row in std::iter::once(item).chain(relations(item)) {
                for one in row["source_refs"].as_array().into_iter().flatten() {
                    if let Some(one) = one.as_str().filter(|one| seen.insert(*one)) {
                        source_refs.push(one.to_owned());
                    }
                }
                reviews.extend(review_warning(item, row));
            }
            for row in claims.into_iter().chain(relations(item)) {
                let times = ["observed_at", "valid_at"].map(|name| row[name].as_str());
                latest = latest.max(times.into_iter().flatten().max());
            }
        }
        let mut warnings = self.ignored_scope();
        let mut seen = HashSet::new();
        reviews.retain(|one| seen.insert(one.clone()));
        let healthy = report.status != "empty" && reviews.is_empty();
        warnings.extend(reviews);
        let freshness = fields([
            ("as_of", iso(found.as_of)),
            ("latest_observed_at", json!(latest)),
            ("source_refs_count", json!(source_refs.len())),
        ]);
        let quality = fields([
            ("status", json!(if healthy { "ok" } else { "watch" })),
            ("coverage_statuses", json!([report.status])),
            ("confidence", json!(found.overall_confidence)),
        ]);
        let result = GraphReadResult {
            coverage: vec![coverage],
            freshness,
            quality,
            source_refs,
            warnings,
            match_mode,
            read_shape,
            inline_relation_count: relation_count as i64,
            as_of: found.as_of,
            effective_request: effective(pot_id, &self.request),
            subgraph_versions,
            items,
            ..blank(view, self.detail.clone(), self.relations.clone())
        };
        Ok(match self.unapplied.is_empty() {
            true => result,
            false => self.partial(pot_id, result),
        })
    }

    /// Sets a read apart that ran without some of its filters (VW-4).
    fn partial(self, pot_id: &PotId, result: GraphReadResult) -> GraphReadResult {
        let mut messages = Vec::new();
        if self.unapplied.contains(&"query_threshold") {
            messages.push(
                "Threshold not applied: this view/backend does not support a semantic \
                 similarity floor.",
            );
        }
        if self.unapplied.iter().any(|name| *name != "query_threshold") {
            messages.push(
                "Occurrence window not applied: bug occurrence timestamps are not reliably \
                 recorded; claim validity, fix time and observation time are different clocks. \
                 recent_changes.timeline can filter activity by event time, not bug occurrence \
                 time.",
            );
        }
        let mut asked = effective(pot_id, &self.asked);
        let unsupported = self.unapplied.iter().map(|name| {
            fields([
                ("name", json!(name)),
                ("reason", json!("unsupported_filter")),
                ("requested", asked[*name].clone()),
            ])
        });
        let unsupported = unsupported.collect();
        asked.insert("executed".to_owned(), json!(false));
        let mut fallback = document(&result);
        fallback.insert(
            "label".to_owned(),
            json!("Supplemental context; requested constraints were not applied."),
        );
        GraphReadResult {
            ok: false,
            status: Some("partial".to_owned()),
            message: Some(messages.join(" ")),
            items: Vec::new(),
            coverage: vec![not_covered(self.view)],
            source_refs: Vec::new(),
            inline_relation_count: 0,
            quality: fields([
                ("status", json!("unsupported")),
                ("reason", json!("unapplied_constraints")),
            ]),
            unsupported,
            effective_request: asked,
            fallback_context: fallback,
            ..result
        }
    }

    /// Says which parts of the scope the read did not look at, although the
    /// view takes them.
    fn ignored_scope(&self) -> Vec<String> {
        let ignored: Vec<_> = self
            .request
            .scope
            .iter()
            .filter(|(key, value)| !is_empty(value) && !applies(self.family(), key))
            .map(|(key, _)| key.as_str())
            .collect();
        if ignored.is_empty() {
            return Vec::new();
        }
        vec![format!(
            "This read did not narrow by {}; items outside it can appear.",
            ignored.join(", ")
        )]
    }
}

/// Finds the entities among the claims that were read (VW-5).
struct Shown<'a> {
    entities: Vec<Entity<'a>>,
    /// Whether the view shows entities at all.
    has_relations: bool,
}

struct Entity<'a> {
    key: &'a str,
    best: &'a EvidenceItem,
    relations: Vec<(&'a EvidenceItem, &'static str)>,
}

impl<'a> Shown<'a> {
    fn new(view: &View, found: &'a [EvidenceItem]) -> Self {
        let takes_all = view.family() == Include::RawGraph;
        let has_relations = takes_all || !view.inline_relations.is_empty();
        let mut entities: Vec<Entity> = Vec::new();
        let mut places = HashMap::new();
        for item in found.iter().filter(|_| has_relations) {
            let text = |name: &str| item.payload.get(name).and_then(Value::as_str);
            let (Some(predicate), Some(subject), Some(object)) =
                (text("predicate"), text("subject_key"), text("object_key"))
            else {
                continue;
            };
            let inline = view.inline_relations.iter().any(|one| one == predicate);
            if !takes_all && !inline {
                continue;
            }
            let ends = [(subject, "out"), (object, "in")];
            // A claim from an entity to itself is one relation.
            let ends = &ends[..if subject == object { 1 } else { 2 }];
            for &(key, direction) in ends {
                let at = *places.entry(key).or_insert_with(|| {
                    entities.push(Entity {
                        key,
                        best: item,
                        relations: Vec::new(),
                    });
                    entities.len() - 1
                });
                let entity = &mut entities[at];
                entity.relations.push((item, direction));
                if item.score > entity.best.score {
                    entity.best = item;
                }
            }
        }
        entities.sort_by(|a, b| b.best.score.total_cmp(&a.best.score));
        Self {
            entities,
            has_relations,
        }
    }

    fn items(
        self,
        graph: &impl ClaimQuery,
        pot_id: &PotId,
        limit: usize,
    ) -> Result<Vec<JsonMap>, BoundaryError> {
        let page = &self.entities[..self.entities.len().min(limit)];
        let keys: Vec<_> = page.iter().map(|one| EntityKey::from(one.key)).collect();
        let labels = graph.entity_labels(pot_id, &keys).map_err(store_to_proto)?;
        let properties = graph
            .entity_properties_many(pot_id, &keys)
            .map_err(store_to_proto)?;
        let items = page.iter().zip(&keys).map(|(entity, key)| {
            let summary = match properties.get(key) {
                Some(stored) => display_properties(entity.key, stored)["summary"].clone(),
                None => json!(entity.key),
            };
            entity.item(entity_type(entity.key, labels.get(key)), summary)
        });
        Ok(items.collect())
    }
}

impl Entity<'_> {
    fn item(&self, entity_type: Option<&str>, summary: Value) -> JsonMap {
        let mut source_refs = Vec::new();
        for (item, _) in &self.relations {
            for one in item.payload["source_refs"].as_array().into_iter().flatten() {
                if !source_refs.contains(one) {
                    source_refs.push(one.clone());
                }
            }
        }
        let mut truths = self
            .relations
            .iter()
            .map(|(item, _)| &item.payload["truth"]);
        let relations = self.relations.iter().map(|(item, direction)| {
            let claim = &item.payload;
            let (from, to) = (&claim["subject_key"], &claim["object_key"]);
            let mut relation = fields([
                ("type", claim["predicate"].clone()),
                ("direction", json!(direction)),
                ("from", from.clone()),
                ("to", to.clone()),
                ("from_key", from.clone()),
                ("to_key", to.clone()),
                (
                    "related_key",
                    if *direction == "out" { to } else { from }.clone(),
                ),
                ("score", json!(item.score)),
            ]);
            relation.extend(copy(
                claim,
                [
                    "predicate",
                    "fact",
                    "source_refs",
                    "truth",
                    "environment",
                    "valid_at",
                    "valid_until",
                    "observed_at",
                    "properties",
                    "claim_key",
                ],
            ));
            relation.extend(review(claim));
            Value::Object(relation)
        });
        fields([
            ("entity_key", json!(self.key)),
            ("entity_type", json!(entity_type)),
            ("score", json!(self.best.score)),
            ("summary", summary),
            ("status", Value::Null),
            ("relations", relations.collect()),
            ("source_refs", json!(source_refs)),
            (
                "truth",
                json!(truths.find(|truth| truth.as_str().is_some_and(|text| !text.is_empty()))),
            ),
            ("coverage_status", json!(self.best.coverage_status)),
            ("breakdown", json!(self.best.breakdown)),
        ])
    }
}

/// An item of a view that shows claims or passages.
fn flat_item(item: &EvidenceItem) -> JsonMap {
    let payload = &item.payload;
    let mut shown = fields([
        ("score", json!(item.score)),
        ("relations", json!([])),
        ("coverage_status", json!(item.coverage_status)),
        ("breakdown", json!(item.breakdown)),
    ]);
    if payload
        .get("kind")
        .is_some_and(|kind| kind == "resource_chunk")
    {
        shown.extend(fields([
            ("entity_key", json!(item.candidate_key)),
            ("entity_type", json!("ResourceChunk")),
            ("summary", payload["snippet"].clone()),
            ("chunk_ids", json!([payload["resource_id"]])),
            ("source_refs", json!([])),
            ("fetch", Value::Null),
            ("follow_up_commands", json!({})),
            ("retrieval", payload["retrieval"].clone()),
        ]));
        return shown;
    }
    let text = |value: &Value| {
        let text = value.as_str().map(str::trim).unwrap_or_default();
        (!text.is_empty()).then(|| text.to_owned())
    };
    let key = payload["subject_key"].as_str().unwrap_or_default();
    let summary = text(&payload["description"])
        .or_else(|| text(&payload["fact"]))
        .unwrap_or_else(|| item.candidate_key.clone());
    let claim = copy(
        payload,
        [
            "claim_key",
            "predicate",
            "subject_key",
            "object_key",
            "environment",
            "valid_at",
            "valid_until",
            "observed_at",
            "evidence_strength",
        ],
    );
    let chunks: Vec<_> = payload["source_refs"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|one| {
            one.as_str()
                .is_some_and(|one| one.starts_with("potpie://res/"))
        })
        .collect();
    if !chunks.is_empty() {
        shown.insert("chunk_ids".to_owned(), json!(chunks));
    }
    shown.extend(fields([
        ("entity_key", json!(key)),
        ("entity_type", json!(entity_type(key, None))),
        ("summary", json!(summary)),
        ("status", json!(text(&payload["properties"]["status"]))),
        ("claim", claim.collect()),
    ]));
    shown.extend(copy(payload, ["source_refs", "truth"]));
    shown.extend(review(payload));
    shown
}

fn copy<'a, const N: usize>(
    from: &'a JsonMap,
    names: [&'static str; N],
) -> impl Iterator<Item = (String, Value)> + 'a {
    let value = |name: &str| from.get(name).cloned().unwrap_or_default();
    names
        .into_iter()
        .map(move |name| (name.to_owned(), value(name)))
}

fn entity_type(key: &str, stored: Option<&Vec<EntityLabel>>) -> Option<&'static str> {
    display_labels(key, stored).first().copied()
}

fn relations(item: &JsonMap) -> impl Iterator<Item = &JsonMap> {
    let relations = item.get("relations").and_then(Value::as_array);
    relations.into_iter().flatten().filter_map(Value::as_object)
}

/// What a claim says if its source changed after it was made.
fn review(claim: &JsonMap) -> JsonMap {
    let properties = &claim["properties"];
    if properties["evidence_review_required"] != true {
        return JsonMap::new();
    }
    let refs = &properties["evidence_review_refs"];
    fields([
        ("evidence_review_required", json!(true)),
        (
            "evidence_review_reason",
            properties["evidence_review_reason"].clone(),
        ),
        (
            "evidence_review_refs",
            if refs.is_null() {
                json!([])
            } else {
                refs.clone()
            },
        ),
    ])
}

fn review_warning(item: &JsonMap, row: &JsonMap) -> Option<String> {
    row.get("evidence_review_required")?;
    let key = row
        .get("claim_key")
        .or_else(|| row.get("claim").map(|claim| &claim["claim_key"]))
        .and_then(Value::as_str)
        .or(item["entity_key"].as_str())?;
    let reason = row["evidence_review_reason"].as_str();
    let reason = reason.filter(|reason| !reason.is_empty());
    let reason = reason.unwrap_or("source changed or disappeared");
    Some(format!("Evidence for {key} needs review: {reason}."))
}

/// An answer about `view` that found nothing yet.
fn blank(view: &View, detail: String, relations: String) -> GraphReadResult {
    GraphReadResult {
        view: view.name.clone(),
        subgraph: view.subgraph.clone(),
        ok: true,
        status: None,
        message: None,
        items: Vec::new(),
        coverage: Vec::new(),
        freshness: JsonMap::new(),
        quality: JsonMap::new(),
        source_refs: Vec::new(),
        match_mode: String::new(),
        backed: view.backed,
        read_shape: view.result_shape.clone(),
        inline_relations: view.inline_relations.clone(),
        inline_relation_count: 0,
        graph_contract_version: GRAPH_CONTRACT_VERSION.to_owned(),
        ontology_version: ONTOLOGY_VERSION.to_owned(),
        subgraph_versions: BTreeMap::new(),
        unsupported: Vec::new(),
        warnings: Vec::new(),
        as_of: None,
        detail,
        relations,
        effective_request: JsonMap::new(),
        fallback_context: JsonMap::new(),
        output_budget: JsonMap::new(),
    }
}

fn not_covered(view: &View) -> JsonMap {
    fields([
        ("view", json!(view.name)),
        ("status", json!("unsupported")),
        ("candidate_pool", json!(0)),
    ])
}

/// A time inside a free-form part of the answer, with a `T` as in ISO 8601.
fn iso(time: Option<Timestamp>) -> Value {
    time.map_or(Value::Null, |time| {
        time.to_string().replace(' ', "T").into()
    })
}

/// The request as the read understood it.
fn effective(pot_id: &PotId, request: &ReadRequest) -> JsonMap {
    fields([
        ("pot_id", json!(pot_id.as_str())),
        ("scope", json!(request.scope)),
        ("query", json!(request.query)),
        ("limit", json!(request.limit)),
        ("since", iso(request.since)),
        ("until", iso(request.until)),
        ("as_of", iso(request.as_of)),
        ("query_threshold", json!(request.query_threshold)),
        ("environment", json!(request.environment)),
        ("source_refs", json!(request.source_refs)),
        ("depth", json!(request.depth)),
        ("direction", json!(request.direction)),
    ])
}

/// The result as the reference prints it, with items cut to the asked detail.
pub fn document(result: &GraphReadResult) -> JsonMap {
    let items = result.items.iter().map(|item| {
        let mut shown = match result.detail.as_str() {
            "full" => item.clone(),
            _ => compact(item),
        };
        shown.remove("relations");
        if result.relations == "full" {
            shown.insert("relations".to_owned(), item["relations"].clone());
            return Value::Object(shown);
        }
        let all: Vec<_> = relations(item).collect();
        shown.insert("relation_count".to_owned(), json!(all.len()));
        if !all.is_empty() {
            let of = |name: &'static str| all.iter().filter_map(move |one| one[name].as_str());
            let predicates: BTreeSet<_> = of("predicate").collect();
            shown.insert("relation_predicates".to_owned(), json!(predicates));
            let mut seen = HashSet::new();
            let related = of("related_key").filter(|key| seen.insert(*key));
            let related: Vec<_> = related.take(MAX_RELATED_KEYS).collect();
            shown.insert("related_keys".to_owned(), json!(related));
        }
        Value::Object(shown)
    });
    let mut shown = fields([
        ("ok", json!(result.ok)),
        (
            "graph_contract_version",
            json!(result.graph_contract_version),
        ),
        ("ontology_version", json!(result.ontology_version)),
        ("view", json!(result.view)),
        ("subgraph", json!(result.subgraph)),
        ("backed", json!(result.backed)),
        ("match_mode", json!(result.match_mode)),
        ("read_shape", json!(result.read_shape)),
        ("inline_relations", json!(result.inline_relations)),
        ("inline_relation_count", json!(result.inline_relation_count)),
        ("detail", json!(result.detail)),
        ("relations_detail", json!(result.relations)),
        ("items", items.collect()),
        ("coverage", json!(result.coverage)),
        ("freshness", json!(result.freshness)),
        ("quality", json!(result.quality)),
        ("source_refs", json!(result.source_refs)),
        ("subgraph_versions", json!(result.subgraph_versions)),
        ("unsupported", json!(result.unsupported)),
        ("warnings", json!(result.warnings)),
        ("as_of", iso(result.as_of)),
    ]);
    for (name, part) in [
        ("effective_request", &result.effective_request),
        ("fallback_context", &result.fallback_context),
        ("output_budget", &result.output_budget),
    ] {
        if !part.is_empty() {
            shown.insert(name.to_owned(), json!(part));
        }
    }
    for (name, text) in [("status", &result.status), ("message", &result.message)] {
        if let Some(text) = text {
            shown.insert(name.to_owned(), json!(text));
        }
    }
    shown
}

fn compact(item: &JsonMap) -> JsonMap {
    const KEPT: [&str; 12] = [
        "entity_key",
        "entity_type",
        "score",
        "summary",
        "status",
        "source_refs",
        "chunk_ids",
        "fetch",
        "retrieval",
        "follow_up_commands",
        "truth",
        "coverage_status",
    ];
    let kept = item
        .iter()
        .filter(|(name, _)| KEPT.contains(&name.as_str()));
    let mut shown: JsonMap = kept
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    if let Some(claim) = item.get("claim").and_then(Value::as_object) {
        let names = ["claim_key", "predicate", "subject_key", "object_key"];
        shown.insert("claim".to_owned(), copy(claim, names).collect());
    }
    shown
}

fn level(name: &str, value: &str, known: [&str; 2]) -> Result<String, BoundaryError> {
    let value = value.trim().to_lowercase();
    if value.is_empty() {
        return Ok(known[0].to_owned());
    }
    if known.contains(&value.as_str()) {
        return Ok(value);
    }
    let message = format!("{name} must be one of: {}", known.join(", "));
    Err(BoundaryError::domain("validation_error", message))
}

fn is_set(text: Option<&str>) -> bool {
    text.is_some_and(|text| !text.is_empty())
}

fn is_empty(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::String(text) => text.is_empty(),
        Value::Array(items) => items.is_empty(),
        _ => false,
    }
}

/// The filters that a request uses, by the names in a view's contract.
fn asked_filters(request: &ReadRequest) -> BTreeSet<String> {
    let scope = request.scope.iter().filter(|(_, value)| !is_empty(value));
    let mut asked: BTreeSet<_> = scope.map(|(key, _)| key.clone()).collect();
    let others = [
        ("query", is_set(request.query.as_deref())),
        ("since", request.since.is_some()),
        ("until", request.until.is_some()),
        ("depth", request.depth.is_some()),
        ("direction", is_set(request.direction.as_deref())),
        ("environment", is_set(request.environment.as_deref())),
        ("source_ref", !request.source_refs.is_empty()),
        ("query_threshold", request.query_threshold.is_some()),
    ];
    asked.extend(
        others
            .into_iter()
            .filter(|(_, is_asked)| *is_asked)
            .map(|(name, _)| name.to_owned()),
    );
    asked
}

/// Whether a request has the scope that a contract calls `key`.
fn has(request: &ReadRequest, key: &str) -> bool {
    let in_scope = |key: &str| request.scope.get(key).is_some_and(|value| !is_empty(value));
    let any = |keys: &[&str]| keys.iter().any(|key| in_scope(key));
    match key {
        "query" => request
            .query
            .as_deref()
            .is_some_and(|query| !query.trim().is_empty()),
        "scope" => request.scope.values().any(|value| !is_empty(value)),
        "environment" => is_set(request.environment.as_deref()) || any(&["environment", "env"]),
        "source_ref" => !request.source_refs.is_empty() || any(&["source_ref", "source_refs"]),
        "path" | "file_path" => any(&["path", "file_path"]),
        "service" => any(&["service", "services"]),
        "repo" => any(&["repo", "repo_name"]),
        "feature" => any(&["feature", "features"]),
        "anchor_entity_key" => any(&["anchor_entity_key", "entity", "entity_key"]),
        _ => in_scope(key),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use potpie_protocol::{OperationResult, Payload};
    use potpie_store_memory::{MemoryGraphStore, MemoryPlanStore, MemoryVectorIndex};

    use super::*;
    use crate::service::{DeterministicHashEmbedder, EngineRuntime};

    type Runtime = EngineRuntime<
        MemoryGraphStore,
        MemoryPlanStore,
        MemoryVectorIndex,
        DeterministicHashEmbedder,
    >;

    fn mutate(runtime: &Runtime, mutation: Value) {
        let request = serde_json::from_value(json!({ "mutation": mutation })).unwrap();
        let answer = runtime.execute(&"pot".into(), Payload::Mutate(request), "test");
        let Ok(OperationResult::Mutate(result)) = answer else {
            panic!("the write failed");
        };
        assert!(result.ok, "{result:?}");
    }

    /// `a -> b -> c -> d` in production, with `b -> e` in staging.
    fn services() -> Runtime {
        let runtime = EngineRuntime::new(
            Arc::new(MemoryGraphStore::new()),
            Arc::new(MemoryPlanStore::new()),
            Arc::new(MemoryVectorIndex::new()),
            Arc::new(DeterministicHashEmbedder::default()),
            "memory",
        );
        for (from, to, environment) in [
            ("a", "b", "prod"),
            ("b", "c", "prod"),
            ("c", "d", "prod"),
            ("b", "e", "staging"),
        ] {
            let claim = json!({
                "op": "link_entities",
                "subject": format!("service:{from}"),
                "predicate": "DEPENDS_ON",
                "object": format!("service:{to}"),
                "environment": environment,
                "description": format!("{from} calls {to}"),
            });
            mutate(&runtime, claim);
        }
        runtime
    }

    fn read(runtime: &Runtime, request: Value) -> GraphReadResult {
        let request = serde_json::from_value(request).unwrap();
        let answer = runtime.execute(&"pot".into(), Payload::Read(request), "test");
        let Ok(OperationResult::Read(result)) = answer else {
            panic!("the read failed");
        };
        result
    }

    fn keys(result: &GraphReadResult) -> BTreeSet<&str> {
        let keys = result.items.iter().map(|item| &item["entity_key"]);
        keys.filter_map(Value::as_str).collect()
    }

    /// VW-5 and VW-6.
    #[test]
    fn a_walk_stays_within_its_steps_direction_and_environment() {
        let runtime = services();
        let walk = |scope: &str, more: Value| {
            let mut request = json!({
                "subgraph": "infra_topology",
                "view": "service_neighborhood",
                "scope": { "service": scope },
                "environment": "prod",
            });
            let request_fields = request.as_object_mut().unwrap();
            request_fields.extend(more.as_object().unwrap().clone());
            read(&runtime, request)
        };
        let near = walk("a", json!({}));
        assert_eq!(keys(&near), ["service:a", "service:b", "service:c"].into());
        let far = walk("a", json!({ "depth": 3 }));
        assert!(keys(&far).contains("service:d"));
        let inward = walk("b", json!({ "direction": "in" }));
        assert_eq!(keys(&inward), ["service:a", "service:b"].into());

        // The one claim shows under both of its ends.
        assert_eq!(inward.inline_relation_count, 2);
        let page = walk("a", json!({ "limit": 1 }));
        assert_eq!(page.items.len(), 1);
        assert_eq!(page.coverage[0]["completeness"], "truncated");
    }

    /// VW-3 and VW-4.
    #[test]
    fn a_filter_that_was_not_applied_never_looks_like_a_miss() {
        let runtime = services();
        let refused = read(
            &runtime,
            json!({ "view": "features.feature_context", "since": "2026-01-01" }),
        );
        assert!(!refused.ok);
        assert_eq!(refused.status.as_deref(), Some("unsupported_filter"));
        assert_eq!(refused.unsupported[0]["name"], "since");

        let bugs = json!({ "view": "debugging.prior_occurrences", "limit": 5 });
        let missing = read(&runtime, bugs.clone());
        assert_eq!(missing.status.as_deref(), Some("missing_required_scope"));
        let mut bugs = bugs;
        bugs["query"] = json!("timeout");
        bugs["since"] = json!("2026-01-01");
        let partial = read(&runtime, bugs);
        assert_eq!(partial.status.as_deref(), Some("partial"));
        assert!(partial.items.is_empty());
        assert_eq!(partial.effective_request["executed"], false);
        assert_eq!(partial.fallback_context["ok"], true);
    }

    /// SCP-1 to SCP-7, on claims as the engine stores them.
    #[test]
    fn a_scope_finds_what_holds_there_and_nothing_else() {
        let runtime = services();
        let pot = "pot".into();
        let record = |request: Value| {
            let request = serde_json::from_value(request).unwrap();
            let answer = runtime.execute(&pot, Payload::Record(request), "test");
            assert!(answer.is_ok(), "{answer:?}");
        };
        for (summary, scope) in [
            ("everywhere", json!({})),
            ("web rule", json!({ "repo": "github.com/acme/web" })),
            (
                "web python",
                json!({ "repo": "github.com/acme/web", "language": "python" }),
            ),
            (
                "web file",
                json!({ "repo": "github.com/acme/web", "file_path": "src/a.py" }),
            ),
            ("api rule", json!({ "repo": "github.com/acme/api" })),
            ("project rule", json!({ "project": "core" })),
        ] {
            record(json!({
                "record_type": "preference",
                "summary": summary,
                "details": { "policy_kind": "style", "prescription": summary },
                "scope": scope,
            }));
        }
        let rules = |scope: Value| {
            let request = json!({ "view": "decisions.preferences_for_scope", "scope": scope });
            let result = read(&runtime, request);
            assert!(result.ok && result.warnings.is_empty(), "{result:?}");
            // The view also shows the place at the other end of each rule.
            let items = result.items.iter().filter(|item| {
                let key = item["entity_key"].as_str().unwrap();
                key.starts_with("preference:")
            });
            let found = items.map(|item| item["summary"].as_str());
            found
                .map(|one| one.unwrap().to_owned())
                .collect::<BTreeSet<_>>()
        };
        let expect = |names: &[&str]| names.iter().map(|&one| one.to_owned()).collect();
        assert_eq!(
            rules(json!({ "repo": "acme/web" })),
            expect(&["everywhere", "web rule", "web python", "web file"])
        );
        assert_eq!(
            rules(json!({ "repo": "acme/web", "path": "src/b.py", "language": "rust" })),
            expect(&["everywhere", "web rule"])
        );
        assert_eq!(
            rules(json!({ "project": "core" })),
            expect(&["everywhere", "project rule"])
        );

        for (subject, predicate, object) in [
            ("bug_pattern:slow", "REPRODUCES", "service:a"),
            ("fix:pool", "RESOLVED", "bug_pattern:slow"),
            ("activity:check", "VERIFIED", "fix:pool"),
            ("bug_pattern:other", "REPRODUCES", "service:b"),
            ("fix:other", "RESOLVED", "bug_pattern:other"),
        ] {
            let claim = json!({ "op": "link_entities", "subject": subject,
                "predicate": predicate, "object": object,
                "description": format!("{subject} {object}") });
            mutate(&runtime, claim);
        }
        let bugs = json!({ "view": "debugging.prior_occurrences", "scope": { "service": "a" } });
        let found = read(&runtime, bugs);
        let found = keys(&found);
        for key in ["bug_pattern:slow", "fix:pool", "activity:check"] {
            assert!(found.contains(key), "{key} is not in {found:?}");
        }
        assert!(!found.contains("bug_pattern:other") && !found.contains("fix:other"));
    }
}
