//! The `history` operation: the plans of writes, and the claims in the pot.
//!
//! The rules are `HST-1` to `HST-4` in `spec/rust-port/core-invariants.md`.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashSet};

use potpie_core::claims::{newest_first, ClaimRow, UtcMicros};
use potpie_core::identity::{short_entity_key, short_name, MAX_NAME_BYTES};
use potpie_core::mutations::MutationBatch;
use potpie_core::ontology::ONTOLOGY_VERSION;
use potpie_core::protocol::requests::HistoryRequest;
use potpie_core::protocol::results::{GraphHistoryEntry, GraphHistoryResult};
use potpie_core::protocol::{BoundaryError, JsonMap, Timestamp};
use potpie_core::quality::finding_limit;
use potpie_store::{ClaimQueryFilter, PlanRecord, PlanStore};
use serde_json::{json, Value};

use crate::engine::store_to_proto;
use crate::graph::ScopedGraph;
use crate::read::fields;

/// What a request asks for, with blank names left out.
struct Filter<'a> {
    entity: Option<String>,
    claim: Option<String>,
    subgraph: Option<String>,
    plan: Option<&'a str>,
    mutation: Option<&'a str>,
    since: Option<UtcMicros>,
    until: Option<UtcMicros>,
}

impl<'a> Filter<'a> {
    fn new(request: &'a HistoryRequest) -> Self {
        let micros = |time: Option<Timestamp>| time.map(|time| UtcMicros(time.utc_micros()));
        Self {
            entity: name(&request.entity_key).map(short_entity_key),
            claim: name(&request.claim_key).map(str::to_owned),
            subgraph: name(&request.subgraph).map(short_name),
            plan: name(&request.plan_id),
            mutation: name(&request.mutation_id),
            since: micros(request.since),
            until: micros(request.until),
        }
    }

    /// Whether it asks for something that only a claim can tell.
    fn needs_claims(&self) -> bool {
        self.entity.is_some() || self.claim.is_some() || self.subgraph.is_some()
    }

    /// The claims to look at. The stores index both ends of a claim and its
    /// subgraph.
    fn claims(&self, graph: &ScopedGraph<'_>) -> Result<Vec<ClaimRow>, BoundaryError> {
        let all = ClaimQueryFilter {
            subgraph: self.subgraph.clone(),
            include_invalidated: true,
            ..Default::default()
        };
        let find = |filter| graph.find_claims(&filter);
        let mut claims = match self.entity.as_deref() {
            None => find(all)?,
            Some(key) => {
                let mut leaving = find(ClaimQueryFilter {
                    subject_keys: vec![key.to_owned()],
                    ..all.clone()
                })?;
                let entering = find(ClaimQueryFilter {
                    object_keys: vec![key.to_owned()],
                    ..all
                })?;
                leaving.extend(
                    entering
                        .into_iter()
                        .filter(|claim| claim.subject_key != key),
                );
                leaving
            }
        };
        claims.retain(|claim| {
            self.claim
                .as_deref()
                .is_none_or(|key| claim.claim_key == key)
        });
        Ok(claims)
    }

    /// UPG-13: A claim key that is too long for the stores is the one that a
    /// claim had before an upgrade shortened its names. It means the claim's key
    /// of today, which the claim keeps beside it.
    fn find_claim_key(&mut self, graph: &ScopedGraph<'_>) -> Result<(), BoundaryError> {
        let Some(asked) = self
            .claim
            .as_deref()
            .filter(|key| key.len() > MAX_NAME_BYTES)
        else {
            return Ok(());
        };
        let all = ClaimQueryFilter {
            include_invalidated: true,
            ..Default::default()
        };
        let claims = graph.find_claims(&all)?;
        let found = claims.into_iter().find(|claim| {
            claim
                .properties
                .get("legacy_claim_key")
                .and_then(Value::as_str)
                == Some(asked)
        });
        if let Some(found) = found {
            self.claim = Some(found.claim_key);
        }
        Ok(())
    }

    /// Whether something that started then is in the window (HST-2).
    fn holds(&self, start: Option<UtcMicros>) -> bool {
        self.since.is_none_or(|since| start >= Some(since))
            && self.until.is_none_or(|until| start <= Some(until))
    }

    /// Whether a change that is not in the graph would touch what the request is
    /// about (HST-3).
    fn takes_change(&self, change: &MutationBatch) -> bool {
        let is = |asked: Option<&str>, has: Option<&str>| asked.is_none() || asked == has;
        let entity = self.entity.as_deref();
        let subgraph = self.subgraph.as_deref();
        let made = change.edge_upserts.iter().any(|edge| {
            let text = |field| edge.properties.get(field).and_then(Value::as_str);
            let ends = [&edge.from_entity_key, &edge.to_entity_key];
            let has_end = |key| ends.iter().any(|end| *end == key);
            entity.is_none_or(has_end)
                && is(self.claim.as_deref(), text("claim_key"))
                && is(subgraph, text("subgraph"))
        });
        let ended = change.invalidations.iter().any(|one| {
            let edge = one.target_edge.iter();
            let mut ends = edge
                .flat_map(|(_, subject, object)| [subject, object])
                .chain(&one.target_entity_key);
            let has_key = |key| one.closed.iter().any(|claim| claim.claim_key == key);
            entity.is_none_or(|key| ends.any(|end| end == key))
                && self.claim.as_deref().is_none_or(has_key)
                && is(subgraph, one.subgraph.as_deref())
        });
        let only_entity = self.claim.is_none() && self.subgraph.is_none();
        let mut entities = change.entity_upserts.iter();
        made || ended || only_entity && entities.any(|one| Some(one.entity_key.as_str()) == entity)
    }

    fn takes_plan(&self, plan: &PlanRecord) -> bool {
        self.plan.is_none_or(|id| plan.plan_id.as_str() == id)
            && self.mutation.is_none_or(|id| mutation_id(plan) == Some(id))
            && (self.holds(Some(plan.created_at)) || self.holds(Some(time(plan))))
    }
}

/// One line of a history.
enum Change<'a> {
    Plan(&'a PlanRecord),
    Claim(&'a ClaimRow),
}

impl Change<'_> {
    fn time(&self) -> Option<UtcMicros> {
        match self {
            Self::Plan(plan) => Some(time(plan)),
            Self::Claim(claim) => {
                let interval = claim.interval;
                interval
                    .invalid_at
                    .or(interval.valid_at)
                    .or(claim.observed_at)
            }
        }
    }

    fn entry(&self) -> GraphHistoryEntry {
        let occurred_at = self.time();
        let occurred_at = occurred_at.and_then(|time| Timestamp::from_utc_micros(time.0));
        match self {
            Self::Plan(plan) => plan_entry(plan, occurred_at),
            Self::Claim(claim) => claim_entry(claim, occurred_at),
        }
    }
}

pub(crate) fn history(
    graph: &ScopedGraph<'_>,
    store: &dyn PlanStore,
    request: &HistoryRequest,
) -> Result<GraphHistoryResult, BoundaryError> {
    let limit = finding_limit(request.limit);
    let pot_id = graph.pot_id();
    let mut filter = Filter::new(request);
    filter.find_claim_key(graph)?;
    let mut plans = match filter.plan {
        Some(id) => store
            .get(pot_id, &id.into())
            .map_err(store_to_proto)?
            .into_iter()
            .collect(),
        None => store.list(pot_id).map_err(store_to_proto)?,
    };
    plans.retain(|plan| graph.sees_origin(plan) && filter.takes_plan(plan));
    if graph.reader.allowed.is_some() {
        let mut seen = Vec::with_capacity(plans.len());
        for plan in plans {
            let change = store
                .change(pot_id, &plan.plan_id)
                .map_err(store_to_proto)?;
            // Without its change, nobody can tell what a plan ends.
            let Some(change) = change else { continue };
            if graph.sees_ends(&change).map_err(store_to_proto)? {
                seen.push(plan);
            }
        }
        plans = seen;
    }
    if let (Some(until), Some(last)) = (filter.until, name(&request.until_plan_id)) {
        plans.retain(|plan| (time(plan), plan.plan_id.as_str()) < (until, last));
    }

    // Only a visible, landed plan can have matching claims. For a proposal
    // `takes_change` checks the frozen change instead.
    let mut claims = match (request.include_claims || filter.needs_claims())
        && (filter.plan.is_none() || plans.iter().any(|plan| plan.status.has_landed()))
    {
        true => filter.claims(graph)?,
        false => Vec::new(),
    };
    if filter.needs_claims() {
        let ids = claims
            .iter()
            .filter_map(|claim| claim.mutation_id.as_deref());
        let made: HashSet<_> = ids.collect();
        let mut about = Vec::with_capacity(plans.len());
        for plan in plans {
            let is_about = match mutation_id(&plan) {
                Some(id) => made.contains(id),
                None => {
                    let change = store.change(pot_id, &plan.plan_id);
                    let change = change.map_err(store_to_proto)?;
                    change.is_some_and(|change| filter.takes_change(&change))
                }
            };
            if is_about {
                about.push(plan);
            }
        }
        plans = about;
    }
    if filter.plan.is_some() || filter.mutation.is_some() {
        let mut wanted: HashSet<_> = plans.iter().filter_map(mutation_id).collect();
        if filter.plan.is_none() {
            wanted.extend(filter.mutation);
        }
        claims.retain(|claim| {
            let id = claim.mutation_id.as_deref();
            id.is_some_and(|id| wanted.contains(id))
        });
    }
    claims.retain(|claim| request.include_claims && filter.holds(claim.interval.valid_at));

    plans.sort_unstable_by(|a, b| b.plan_id.cmp(&a.plan_id));
    claims.sort_unstable_by(newest_first);
    let mut changes: Vec<_> = plans.iter().map(Change::Plan).collect();
    changes.extend(claims.iter().map(Change::Claim));
    // Stable, so changes at the same time keep the order from above.
    changes.sort_by_key(|change| Reverse(change.time()));
    changes.truncate(limit);
    let entries: Vec<_> = changes.iter().map(Change::entry).collect();

    let nothing = entries.is_empty();
    let revision = graph.revision()?;
    Ok(GraphHistoryResult {
        ok: true,
        pot_id: pot_id.as_str().to_owned(),
        filters: filters(request, &filter, limit),
        entries,
        warnings: Vec::new(),
        unsupported: Vec::new(),
        detail: nothing.then(|| "no graph history matched the supplied filters".to_owned()),
        recommended_next_action: nothing
            .then(|| "Relax the history filters or inspect current graph reads.".to_owned()),
        subgraph_versions: BTreeMap::from([("_global".to_owned(), revision.0 as i64)]),
        next_until: None,
        next_until_plan_id: None,
        graph_contract_version: "v2".to_owned(),
        ontology_version: ONTOLOGY_VERSION.to_owned(),
    })
}

fn name(text: &Option<String>) -> Option<&str> {
    let text = text.as_deref().map(str::trim);
    text.filter(|text| !text.is_empty())
}

fn mutation_id(plan: &PlanRecord) -> Option<&str> {
    // Before its commit, a plan only reserves the ID.
    plan.status.has_landed().then(|| plan.mutation_id.as_str())
}

fn committed_at(plan: &PlanRecord) -> Option<UtcMicros> {
    plan.status.has_landed().then_some(plan.updated_at)
}

fn time(plan: &PlanRecord) -> UtcMicros {
    committed_at(plan).unwrap_or(plan.created_at)
}

fn iso(time: Option<UtcMicros>) -> Value {
    json!(time.map(UtcMicros::to_iso8601))
}

fn plan_entry(plan: &PlanRecord, occurred_at: Option<Timestamp>) -> GraphHistoryEntry {
    let status = json!(plan.status).as_str().unwrap_or_default().to_owned();
    let mutation_id = mutation_id(plan).map(str::to_owned);
    let summary = match &mutation_id {
        Some(id) => format!("mutation plan {status} committed as {id}"),
        None => format!("mutation plan {status}"),
    };
    GraphHistoryEntry {
        kind: "plan".to_owned(),
        id: plan.plan_id.as_str().to_owned(),
        status: Some(status),
        occurred_at,
        plan_id: Some(plan.plan_id.as_str().to_owned()),
        mutation_id,
        claim_key: None,
        entity_keys: Vec::new(),
        subgraph: None,
        truth: None,
        source_refs: Vec::new(),
        evidence: Vec::new(),
        summary: Some(summary),
        detail: None,
        payload: fields([
            ("created_at", iso(Some(plan.created_at))),
            ("committed_at", iso(committed_at(plan))),
        ]),
    }
}

fn claim_entry(claim: &ClaimRow, occurred_at: Option<Timestamp>) -> GraphHistoryEntry {
    let interval = claim.interval;
    let status = match interval.invalid_at {
        Some(_) => "invalidated",
        None => "current",
    };
    let evidence = claim.evidence.iter().filter_map(|one| one.as_object());
    GraphHistoryEntry {
        kind: "claim".to_owned(),
        id: claim.record_id.clone(),
        status: Some(status.to_owned()),
        occurred_at,
        plan_id: None,
        mutation_id: claim.mutation_id.clone(),
        claim_key: Some(claim.claim_key.clone()),
        entity_keys: vec![claim.subject_key.clone(), claim.object_key.clone()],
        subgraph: claim.subgraph.clone(),
        truth: claim.truth.map(|truth| truth.as_str().to_owned()),
        source_refs: match &claim.source_refs[..] {
            [] => claim.source_ref.iter().cloned().collect(),
            many => many.to_vec(),
        },
        evidence: evidence.cloned().collect(),
        summary: claim.fact.clone().or_else(|| claim.description.clone()),
        detail: None,
        payload: fields([
            ("record_id", json!(claim.record_id)),
            ("predicate", json!(claim.predicate)),
            ("subject_key", json!(claim.subject_key)),
            ("object_key", json!(claim.object_key)),
            ("valid_at", iso(interval.valid_at)),
            ("invalid_at", iso(interval.invalid_at)),
            ("observed_at", iso(claim.observed_at)),
            ("valid_until", iso(interval.valid_until)),
            ("confidence", json!(claim.confidence)),
            ("evidence_strength", json!(claim.evidence_strength)),
            ("environment", json!(claim.environment)),
            ("fact", json!(claim.fact)),
            ("description", json!(claim.description)),
            ("source_system", json!(claim.source_system)),
            ("source_ref", json!(claim.source_ref)),
            ("properties", json!(claim.properties)),
        ]),
    }
}

/// The filters as the answer repeats them.
fn filters(request: &HistoryRequest, filter: &Filter, limit: usize) -> JsonMap {
    let iso = |time: Option<Timestamp>| time.map(|time| time.to_string().replace(' ', "T"));
    let mut shown = fields([
        ("entity", json!(name(&request.entity_key))),
        ("claim", json!(filter.claim)),
        ("subgraph", json!(name(&request.subgraph))),
        ("plan", json!(filter.plan)),
        ("mutation", json!(filter.mutation)),
        ("since", json!(iso(request.since))),
        ("until", json!(iso(request.until))),
        ("limit", json!(limit)),
    ]);
    shown.retain(|_, value| !value.is_null());
    shown
}

#[cfg(test)]
mod tests {
    use potpie_core::mutations::MutationRisk;
    use potpie_store::memory::{MemoryGraphStore, MemoryPlanStore};
    use potpie_store::{
        Fingerprint, MutationId, PlanId, PlanStatus, PotId, ProvenanceContext, Reader, Revision,
    };

    use super::*;

    /// HST-4, with several plans at one time.
    #[test]
    fn pages_of_plans_neither_repeat_nor_skip() {
        let (graph, plans) = (MemoryGraphStore::new(), MemoryPlanStore::new());
        let pot = PotId::from("pot");
        let reader = Reader::whole(&pot);
        let graph = ScopedGraph {
            store: &graph,
            reader: &reader,
        };
        for (id, status, created, updated) in [
            ("a", PlanStatus::Committed, 1, 5),
            ("b", PlanStatus::Validated, 5, 5),
            ("c", PlanStatus::Validated, 5, 9),
            ("d", PlanStatus::Committed, 3, 5),
            ("e", PlanStatus::Expired, 2, 8),
        ] {
            let plan = PlanRecord {
                plan_id: PlanId::from(id),
                pot_id: pot.clone(),
                mutation_id: MutationId::from(id),
                idempotency_key: None,
                reserves_idempotency: false,
                request_fingerprint: Fingerprint::from(id),
                batch_fingerprint: Fingerprint::from(id),
                status,
                risk: MutationRisk::Low,
                approval: None,
                expected_revision: Revision(0),
                committed_revision: None,
                provenance: ProvenanceContext::default(),
                created_at: UtcMicros(created),
                expires_at: UtcMicros(100),
                updated_at: UtcMicros(updated),
            };
            plans.add(&plan, &MutationBatch::default()).unwrap();
        }
        let mut request = HistoryRequest {
            limit: 1,
            ..Default::default()
        };
        let mut read = Vec::new();
        while let Some(last) = history(&graph, &plans, &request).unwrap().entries.pop() {
            read.push(last.id.clone());
            request.until = last.occurred_at;
            request.until_plan_id = Some(last.id);
        }
        assert_eq!(read, ["d", "c", "b", "a", "e"]);
    }
}
