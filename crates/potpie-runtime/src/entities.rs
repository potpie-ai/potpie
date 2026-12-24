//! The `search_entities` operation: from what a caller calls an entity to its
//! key.
//!
//! The rules are `FND-1` to `FND-5` in `spec/rust-port/core-invariants.md`.

use std::borrow::Cow;
use std::collections::BTreeMap;

use indexmap::{IndexMap, IndexSet};
use potpie_core::claims::{ClaimRow, UtcMicros};
use potpie_core::identity::entity_key_prefix;
use potpie_core::mutations::display_properties;
use potpie_core::ontology::{EdgeType, EntityLabel};
use potpie_core::search::{pool_size, repositories, texts, ExactIdentity, RecordKind};
use potpie_protocol::requests::SearchEntitiesRequest;
use potpie_protocol::results::{GraphEntityCandidate, GraphEntitySearchResult};
use potpie_protocol::JsonMap;
use potpie_store_api::{ClaimQueryFilter, EntityKey, PotId};
use serde_json::{json, Value};

type Properties = BTreeMap<String, Value>;

/// One search, with its filters in the form that claims are stored in.
pub(crate) struct Search<'a> {
    request: &'a SearchEntitiesRequest,
    query: &'a str,
    identity: Option<ExactIdentity>,
    entity_type: Option<Cow<'a, str>>,
    predicate: Option<Cow<'a, str>>,
    source_refs: Vec<String>,
    /// The texts that a claim must hold to be in the scope.
    scope: Vec<String>,
    limit: usize,
}

/// A claim that passed the filters, with its likeness to the query.
pub(crate) struct Scored {
    claim: ClaimRow,
    score: f64,
}

#[derive(Default)]
struct Found<'a> {
    score: f64,
    claims: Vec<&'a ClaimRow>,
}

fn given(text: &Option<String>) -> Option<&str> {
    text.as_deref().filter(|text| !text.is_empty())
}

fn folded(text: &str) -> String {
    text.trim().to_lowercase()
}

impl<'a> Search<'a> {
    pub fn new(request: &'a SearchEntitiesRequest) -> Self {
        let query = request.query.trim();
        Self {
            request,
            query,
            identity: ExactIdentity::parse(query),
            entity_type: given(&request.r#type).map(entity_type),
            predicate: given(&request.predicate).map(predicate),
            source_refs: request
                .source_refs
                .iter()
                .map(|source_ref| folded(source_ref))
                .filter(|source_ref| !source_ref.is_empty())
                .collect(),
            scope: request
                .scope
                .iter()
                .flat_map(|(field, value)| scope_texts(field, value))
                .collect(),
            limit: request.limit.max(0) as usize,
        }
    }

    /// The reads that together select every claim to look at.
    pub fn claims(&self, pot_id: &PotId, now: UtcMicros) -> Vec<ClaimQueryFilter> {
        let filter = ClaimQueryFilter {
            pot_id: pot_id.as_str().to_owned(),
            subgraph: given(&self.request.subgraph).map(str::to_owned),
            predicates: self.predicate.iter().map(|name| name.to_string()).collect(),
            active_at: Some(now),
            ..Default::default()
        };
        // One record of one repository needs only the claims about it.
        let scope = &self.request.scope;
        let repository = ["repo", "repo_name"]
            .iter()
            .filter_map(|field| scope.get(*field)?.as_str())
            .find(|name| !name.is_empty())
            .and_then(repository_key)
            .filter(|_| self.identity.is_some());
        let Some(key) = repository else {
            return vec![filter];
        };
        let from = ClaimQueryFilter {
            subject_keys: vec![key.clone()],
            ..filter.clone()
        };
        let to = ClaimQueryFilter {
            object_keys: vec![key],
            ..filter
        };
        vec![from, to]
    }

    /// Whether a claim passes the filters that no index serves.
    pub fn wants(&self, claim: &ClaimRow) -> bool {
        let request = self.request;
        let start = claim.interval.valid_at;
        let micros = |time: potpie_protocol::Timestamp| UtcMicros(time.utc_micros());
        let truth = claim.truth.map_or("", |truth| truth.as_str());
        given(&request.truth).is_none_or(|wanted| folded(wanted) == truth)
            && given(&request.environment).is_none_or(|wanted| {
                claim.environment.as_deref().map(folded) == Some(folded(wanted))
            })
            && given(&request.source_system)
                .is_none_or(|wanted| claim.source_system.as_deref() == Some(wanted))
            && given(&request.source_family)
                .is_none_or(|wanted| source_family(claim).as_deref() == Some(wanted))
            && request
                .since
                .is_none_or(|since| start >= Some(micros(since)))
            && request
                .until
                .is_none_or(|until| start.is_none_or(|start| start <= micros(until)))
            && (self.source_refs.is_empty()
                || source_refs(claim).any(|one| self.source_refs.contains(&folded(one))))
            && (self.scope.is_empty() || in_scope(claim, &self.scope))
            && self
                .identity
                .as_ref()
                .is_none_or(|one| mentions(claim, one))
    }

    /// The text to compare claims with. An exact lookup compares nothing.
    pub fn similarity_query(&self) -> Option<&'a str> {
        (self.identity.is_none() && !self.query.is_empty()).then_some(self.query)
    }

    pub fn pool_size(&self) -> usize {
        pool_size(self.limit)
    }

    /// The best claims, in order (FND-4). An exact lookup keeps them all.
    pub fn pool(&self, claims: Vec<ClaimRow>, score: impl Fn(&ClaimRow) -> f64) -> Vec<Scored> {
        let mut pool: Vec<_> = claims
            .into_iter()
            .map(|claim| Scored {
                score: score(&claim),
                claim,
            })
            .collect();
        let by_likeness = self.similarity_query().is_some();
        pool.sort_unstable_by(|a, b| {
            let first = if by_likeness {
                b.score.total_cmp(&a.score)
            } else {
                b.claim.interval.valid_at.cmp(&a.claim.interval.valid_at)
            };
            let (a, b) = (&a.claim, &b.claim);
            first
                .then_with(|| a.claim_key.cmp(&b.claim_key))
                .then_with(|| a.predicate.cmp(&b.predicate))
                .then_with(|| a.subject_key.cmp(&b.subject_key))
                .then_with(|| a.object_key.cmp(&b.object_key))
                .then_with(|| a.record_id.cmp(&b.record_id))
        });
        if self.identity.is_none() {
            pool.truncate(self.pool_size());
        }
        pool
    }

    /// The entities to load: those of the claims, and the query as a key.
    pub fn keys(&self, pool: &[Scored]) -> Vec<EntityKey> {
        let ends = pool
            .iter()
            .flat_map(|one| [&one.claim.subject_key, &one.claim.object_key]);
        let keys: IndexSet<&str> = ends.map(String::as_str).collect();
        let mut keys: Vec<_> = keys.into_iter().map(EntityKey::from).collect();
        keys.extend(
            self.query_keys()
                .iter()
                .map(|key| EntityKey::from(key.as_str())),
        );
        keys
    }

    /// The query as an entity key, as it is and in lowercase.
    fn query_keys(&self) -> [String; 2] {
        [self.query.to_owned(), self.query.to_lowercase()]
    }

    /// The entities that the claims in `pool` name, best first.
    pub fn answer(
        &self,
        pool: &[Scored],
        labels: &BTreeMap<EntityKey, Vec<EntityLabel>>,
        properties: &BTreeMap<EntityKey, Properties>,
    ) -> GraphEntitySearchResult {
        let mut found: IndexMap<&str, Found> = IndexMap::new();
        for Scored { claim, score } in pool {
            for key in [&claim.subject_key, &claim.object_key] {
                let entity = found.entry(key).or_default();
                entity.score = entity.score.max(*score);
                entity.claims.push(claim);
            }
        }
        // FND-3.
        let query_keys = self.query_keys();
        let exact = query_keys.iter().map(String::as_str).find(|&key| {
            !key.is_empty()
                && (found.contains_key(key) || labels.contains_key(&EntityKey::from(key)))
        });
        if let Some(key) = exact {
            found.entry(key).or_default().score = 1.0;
        }

        let none = Properties::new();
        let mut entities = Vec::new();
        for (key, Found { score, claims }) in found {
            let stored = EntityKey::from(key);
            let shown_labels = display_labels(key, labels.get(&stored));
            if self
                .entity_type
                .as_ref()
                .is_some_and(|wanted| !shown_labels.contains(&wanted.as_ref()))
            {
                continue;
            }
            let shown = display_properties(key, properties.get(&stored).unwrap_or(&none));
            let external = given(&self.request.external_id).map(folded);
            if external.is_some_and(|id| !has_external_id(key, &shown, &claims, &id))
                || self
                    .identity
                    .as_ref()
                    .is_some_and(|one| !is_record(one, key, &shown, &claims))
            {
                continue;
            }
            let text = |field| shown.get(field).and_then(Value::as_str).map(str::to_owned);
            let supporting = self.request.supporting_claims.max(0) as usize;
            entities.push(GraphEntityCandidate {
                key: key.to_owned(),
                labels: shown_labels.into_iter().map(str::to_owned).collect(),
                name: text("name"),
                summary: text("summary"),
                description: text("description"),
                score,
                supporting_claims: claims.into_iter().take(supporting).map(brief).collect(),
            });
        }
        // The sort is stable, so equal entities keep the order of their claims.
        entities.sort_by(|a, b| {
            let first = |one: &GraphEntityCandidate| exact == Some(one.key.as_str());
            first(b)
                .cmp(&first(a))
                .then_with(|| b.score.total_cmp(&a.score))
        });

        // FND-5.
        let mut repos = Default::default();
        let status = if self.identity.is_some() {
            repos = repositories(entities.iter().flat_map(|one| {
                let shown = [&one.name, &one.summary, &one.description];
                let shown = shown.into_iter().filter_map(|text| text.as_deref());
                shown.chain([one.key.as_str()])
            }));
            match (repos.len(), entities.len()) {
                (2.., _) => "ambiguous_exact_match",
                (_, 0) => "no_exact_match",
                _ => "exact_match",
            }
        } else if entities.is_empty() {
            "no_matches"
        } else if exact == Some(entities[0].key.as_str()) {
            "exact_match"
        } else {
            "possible_matches"
        };
        let more = entities.len() > self.limit;
        entities.truncate(self.limit);
        GraphEntitySearchResult {
            entities,
            match_mode: String::new(),
            graph_contract_version: String::new(),
            ontology_version: String::new(),
            subgraph_versions: BTreeMap::new(),
            match_status: status.to_owned(),
            more_results_available: more,
            matching_repositories: repos.into_iter().collect(),
        }
    }
}

/// The entity type that `name` spells, or `name` if there is none.
fn entity_type(name: &str) -> Cow<'_, str> {
    let known = EntityLabel::ALL
        .iter()
        .map(|label| label.spec().name)
        .find(|known| known.eq_ignore_ascii_case(name.trim()));
    known.unwrap_or(name).into()
}

/// The predicate that `name` spells, or `name` if there is none.
fn predicate(name: &str) -> Cow<'_, str> {
    let spelled = name.trim().to_uppercase().replace([' ', '-'], "_");
    match EdgeType::from_name(&spelled) {
        Some(edge) => edge.spec().name.into(),
        None => name.into(),
    }
}

fn repository_key(name: &str) -> Option<String> {
    let name = folded(name);
    let name = name.trim_end_matches('/');
    let path = name.strip_prefix("https://").unwrap_or(name);
    match name {
        "" => None,
        _ if name.starts_with("repo:") => Some(name.to_owned()),
        _ if path.starts_with("github.com/") => Some(format!("repo:{path}")),
        _ => Some(format!("repo:github.com/{name}")),
    }
}

fn scope_texts(field: &str, value: &Value) -> Vec<String> {
    let values = match value {
        Value::Array(values) => values.as_slice(),
        value => std::slice::from_ref(value),
    };
    let texts = values.iter().filter_map(Value::as_str).map(folded);
    let texts = texts.filter(|text| !text.is_empty());
    let as_key = |text: String| {
        let prefix = match field {
            "repo" | "repo_name" => return repository_key(&text).unwrap_or(text),
            "service" | "services" => "service",
            "feature" | "features" => "feature",
            "environment" => "environment",
            _ => return text,
        };
        match text.contains(':') {
            true => text,
            false => format!("{prefix}:{text}"),
        }
    };
    texts.map(as_key).collect()
}

fn source_refs(claim: &ClaimRow) -> impl Iterator<Item = &str> {
    let refs = claim.source_ref.iter().chain(&claim.source_refs);
    refs.map(String::as_str)
}

fn in_scope(claim: &ClaimRow, scope: &[String]) -> bool {
    let text = |field: &Option<String>| field.clone().unwrap_or_default();
    let all = [
        claim.subject_key.clone(),
        claim.object_key.clone(),
        text(&claim.fact),
        text(&claim.description),
        text(&claim.subgraph),
        text(&claim.source_ref),
        claim.source_refs.join(" "),
        text(&claim.source_system),
        text(&claim.environment),
    ];
    let all = all.join(" ").to_lowercase();
    scope.iter().all(|wanted| all.contains(wanted))
}

/// Whether any text of a claim names the record. It selects the claims to
/// look at, and never makes an entity match.
fn mentions(claim: &ClaimRow, identity: &ExactIdentity) -> bool {
    let fields = [&claim.fact, &claim.description];
    let fields = fields.into_iter().filter_map(|text| text.as_deref());
    let keys = [&claim.subject_key, &claim.object_key, &claim.claim_key];
    keys.into_iter()
        .map(String::as_str)
        .chain(fields)
        .chain(source_refs(claim))
        .chain(claim.properties.values().flat_map(texts))
        .any(|text| identity.is_in(text))
}

fn source_family(claim: &ClaimRow) -> Option<String> {
    let system = claim.source_system.as_deref();
    let mut refs = claim.source_refs.iter().chain(
        claim
            .source_ref
            .iter()
            .filter(|_| claim.source_refs.is_empty()),
    );
    let source = system
        .filter(|system| !system.is_empty())
        .or_else(|| refs.find(|one| !one.trim().is_empty()).map(String::as_str))?;
    source.trim().split(':').next().map(str::to_lowercase)
}

/// An entity's type by its key, or else the types it is stored with.
fn display_labels(key: &str, stored: Option<&Vec<EntityLabel>>) -> Vec<&'static str> {
    if let Some(label) = entity_key_prefix(key).and_then(EntityLabel::from_prefix) {
        return vec![label.spec().name];
    }
    let stored = stored.into_iter().flatten();
    stored.map(|label| label.spec().name).collect()
}

fn has_external_id(key: &str, properties: &Properties, claims: &[&ClaimRow], id: &str) -> bool {
    if id.is_empty() {
        return true;
    }
    let is_id = |value: &Value| value.as_str().is_some_and(|text| folded(text) == id);
    let one = ["external_id", "externalId", "provider_id", "source_id"];
    let many = ["external_ids", "alternate_external_ids", "source_ids"];
    let cited = |claim: &&ClaimRow| {
        source_refs(claim).any(|one| folded(one) == id)
            || claim.evidence.iter().any(|one| is_id(&one["source_ref"]))
    };
    one.iter()
        .filter_map(|field| properties.get(*field))
        .any(is_id)
        || many
            .iter()
            .filter_map(|field| properties.get(*field)?.as_array())
            .any(|ids| ids.iter().any(is_id))
        || key.to_lowercase().ends_with(&format!(":{id}"))
        || claims.iter().any(cited)
}

/// Whether an entity is the record of an exact lookup (FND-1).
fn is_record(
    identity: &ExactIdentity,
    key: &str,
    properties: &Properties,
    claims: &[&ClaimRow],
) -> bool {
    // A repository is an end of every claim about its pull requests.
    if identity.kind != RecordKind::Ticket && key.starts_with("repo:") {
        return false;
    }
    let of_entity = properties
        .iter()
        .flat_map(|(field, value)| texts(value).into_iter().chain([field.as_str()]));
    let of_claims = claims.iter().flat_map(|claim| source_refs(claim));
    identity.is_entity(key, of_entity.chain(of_claims))
}

fn brief(claim: &ClaimRow) -> JsonMap {
    let refs = match (&claim.source_refs[..], &claim.source_ref) {
        ([], Some(source_ref)) => json!([source_ref]),
        (source_refs, _) => json!(source_refs),
    };
    let fields = [
        ("predicate", json!(claim.predicate)),
        ("subject_key", json!(claim.subject_key)),
        ("object_key", json!(claim.object_key)),
        ("claim_key", json!(claim.claim_key)),
        ("subgraph", json!(claim.subgraph)),
        ("truth", json!(claim.truth)),
        ("fact", json!(claim.fact)),
        (
            "environment",
            json!(claim.environment.as_deref().map(folded)),
        ),
        ("source_refs", refs),
    ];
    fields
        .map(|(field, value)| (field.to_owned(), value))
        .into_iter()
        .collect()
}
