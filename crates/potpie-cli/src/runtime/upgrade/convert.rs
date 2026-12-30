//! Old records as the native stores keep them (`UPG-6` and `UPG-7`).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use potpie_core::claims::{ClaimInterval, ClaimRow, ClaimWriteResolution, UtcMicros};
use potpie_core::identity::{
    entity_key_prefix, make_claim_key, short_entity_key, short_name, url_uuid, MAX_NAME_BYTES,
};
use potpie_core::mutations::{
    batch_fingerprint, ClosedClaim, EdgeUpsert, EntityUpsert, InvalidationOp, MutationBatch,
    MutationRisk,
};
use potpie_core::ontology::{EntityLabel, EvidenceStrength, TruthClass};
use potpie_core::protocol::Timestamp;
use potpie_engine::stored_request_fingerprint;
use potpie_store::{
    EntityKey, Fingerprint, GraphEntity, InboxItem, MutationId, MutationReceipt, MutationResult,
    PlanApproval, PlanId, PlanRecord, PlanStatus, PotId, ProvenanceContext, Revision,
};
use potpie_store_local::adopt::WholePot;
use serde::Deserialize;
use serde_json::{Map, Value};

use super::sources::{has_long_integer, rounded};

type Fields = Map<String, Value>;
type Properties = BTreeMap<String, Value>;

/// The graphs of all pots, as `graph.json` and `read_old_graph.py` write them.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct Document {
    pub schema_version: Option<u64>,
    pub rows: Vec<Fields>,
    pub labels: Vec<(String, String, Vec<String>)>,
    pub entity_properties: Vec<(String, String, Properties)>,
    pub graph_revisions: BTreeMap<String, u64>,
    pub mutation_receipts: Vec<Value>,
    /// The pots with journal entries, and the journals of `graph.json`.
    pub journals: Vec<String>,
    pub graph_journal: Value,
    /// The records that no pot of the old release showed, as it stored them.
    pub strays: Vec<Value>,
    /// The graphs in the same database that no release reads by this name.
    pub others: Vec<String>,
    /// What the reader found in the graph and this document does not have.
    pub partial: Vec<String>,
}

impl Document {
    pub fn has_records(&self) -> bool {
        !self.rows.is_empty() || !self.labels.is_empty() || !self.entity_properties.is_empty()
    }

    pub fn is_empty(&self) -> bool {
        !self.has_records()
            && self.graph_revisions.is_empty()
            && self.mutation_receipts.is_empty()
            && self.strays.is_empty()
            && self.others.is_empty()
            && self.partial.is_empty()
            && !self.has_journal()
    }

    fn has_journal(&self) -> bool {
        // A map of kinds, each with a map of pots.
        let kinds = self.graph_journal["value"].as_object();
        let mut kinds = kinds.into_iter().flat_map(Map::values);
        !self.journals.is_empty()
            || kinds.any(|kind| {
                kind["value"]
                    .as_object()
                    .is_some_and(|pots| !pots.is_empty())
            })
    }
}

/// Everything that an old home keeps in its graph, plan and inbox files.
#[derive(Debug, Default)]
pub struct Records {
    pub graph: Document,
    pub plans: Vec<Value>,
    pub inbox: Vec<Value>,
    /// What these records do not have in full (`UPG-17`).
    pub partial: Vec<String>,
}

/// The names of a pot that were too long, and the ones that they have now.
type Names = HashMap<String, String>;

/// The pots of `records`.
#[derive(Debug, Default)]
pub struct Converted {
    pub pots: BTreeMap<String, WholePot>,
    /// How many open plans lost their proof.
    pub to_propose_again: usize,
    /// How many names were too long for the new stores (`UPG-13`).
    pub shortened: usize,
    /// What the pots do not have in full (`UPG-17`).
    pub partial: Vec<String>,
}

pub fn pots(records: Records) -> Result<Converted, String> {
    let Records {
        graph,
        plans,
        inbox,
        mut partial,
    } = records;
    if graph.schema_version.is_some_and(|version| version != 1) {
        return Err("the graph is in a version that no release wrote".to_owned());
    }
    if graph.has_journal() {
        return Err("the graph has a commit journal, which this release cannot convert".to_owned());
    }
    let mut pots: BTreeMap<String, WholePot> = BTreeMap::new();
    entities(&graph, &mut pots, &mut partial)?;
    let mut ids = BTreeSet::new();
    for (at, row) in graph.rows.into_iter().enumerate() {
        let (claim, lost) =
            claim(row, at, &mut ids, &mut partial).map_err(|why| format!("claim {at}: {why}"))?;
        let pot = pots.entry(claim.pot_id.clone()).or_default();
        keep(pot, "claim", &claim.record_id, lost.into(), &mut partial);
        pot.claims.push(claim);
    }
    for (id, revision) in graph.graph_revisions {
        pots.entry(id).or_default().revision = Revision(revision);
    }
    for stored in &graph.mutation_receipts {
        let receipt = receipt(stored).ok_or_else(|| format!("unreadable receipt: {stored}"))?;
        let pot = pots.entry(receipt.pot_id.0.clone()).or_default();
        keep(
            pot,
            "receipt",
            receipt.mutation_id.as_str(),
            stored.clone(),
            &mut partial,
        );
        pot.revision = pot.revision.max(receipt.revision);
        pot.receipts.push(receipt);
    }
    let mut shortened = 0;
    let mut names = BTreeMap::new();
    for (id, pot) in &mut pots {
        ends(id, pot);
        let (found, count) = shorten(pot, &mut partial);
        shortened += count;
        names.insert(id.clone(), found);
    }
    for item in &inbox {
        let stored = item;
        let item = inbox_item(item).ok_or_else(|| format!("unreadable inbox item: {item}"))?;
        let pot = pots.entry(item.pot_id.0.clone()).or_default();
        keep(pot, "inbox", &item.item_id, stored.clone(), &mut partial);
        pot.inbox.push(item);
    }
    let mut reproposed = 0;
    let mut by_pot: BTreeMap<&str, Vec<&Value>> = BTreeMap::new();
    for plan in &plans {
        let pot = text(plan, "pot_id").ok_or_else(|| format!("unreadable plan: {plan}"))?;
        by_pot.entry(pot).or_default().push(plan);
    }
    for (id, plans) in by_pot {
        let pot = pots.entry(id.to_owned()).or_default();
        // Releases up to 2.0.1 kept the revision nowhere else.
        let last = plans
            .iter()
            .filter_map(|plan| version(plan, "final_subgraph_versions"));
        pot.revision = pot.revision.max(Revision(last.max().unwrap_or(0)));
        let view = View::of(pot);
        let names = names.get(id).filter(|names| !names.is_empty());
        let mut converted = Vec::new();
        for stored in plans {
            let original = stored;
            let mut stored = Cow::Borrowed(stored);
            if let Some(names) = names {
                rename(stored.to_mut(), names);
            }
            let stored = &*stored;
            let plan = plan(stored, &view)
                .ok_or_else(|| format!("unreadable plan {}", stored["plan_id"]))?;
            keep(
                pot,
                "plan",
                plan.0.plan_id.as_str(),
                original.clone(),
                &mut partial,
            );
            let ended = ["invalid", "conflict", "committed", "expired", "abandoned"];
            let was_open = text(stored, "status").is_some_and(|one| !ended.contains(&one));
            reproposed += usize::from(was_open && plan.0.status == PlanStatus::Conflict);
            converted.push(plan);
        }
        for (plan, change) in &converted {
            if plan.status == PlanStatus::Committed {
                // The receipt that a retried commit finds.
                pot.receipts
                    .retain(|one| one.mutation_id != plan.mutation_id);
                pot.receipts.push(landed(plan, change));
            }
        }
        pot.plans = converted;
    }
    for (id, pot) in &mut pots {
        if !pot.entities.is_empty() {
            pot.revision = pot.revision.max(Revision(1));
        }
        pot.sort().map_err(|error| format!("pot {id}: {error}"))?;
    }
    pots.retain(|_, pot| !pot.is_empty());
    Ok(Converted {
        pots,
        to_propose_again: reproposed,
        shortened,
        partial,
    })
}

/// Keeps what an old record had and its new form cannot hold, under
/// `<kind>/<id>` in the pot's legacy table (`UPG-14`). An empty object is
/// nothing. Two entities can share an ID. The first value then stays, and the
/// table does not say which of the two had what.
fn keep(pot: &mut WholePot, kind: &str, id: &str, value: Value, partial: &mut Vec<String>) {
    if value.as_object().is_some_and(Map::is_empty) {
        return;
    }
    let key = format!("{kind}/{id}");
    let Some(kept) = pot.legacy.get_mut(&key) else {
        pot.legacy.insert(key, value);
        return;
    };
    if *kept == value {
        return;
    }
    partial.push(format!("what each {kind} with the shared ID {id} had"));
    if let (Value::Object(kept), Value::Object(more)) = (kept, value) {
        for (name, value) in more {
            kept.entry(name).or_insert(value);
        }
    }
}

/// Adds a property that the upgrade makes. An old one of that name goes.
fn mark(properties: &mut Properties, name: &str, value: Value, partial: &mut Vec<String>) {
    let old = properties.insert(name.to_owned(), value);
    if old.is_some_and(|old| properties[name] != old) {
        partial.push(format!(
            "a property named {name}, a name that the upgrade uses"
        ));
    }
}

fn text<'a>(value: &'a Value, field: &str) -> Option<&'a str> {
    value[field].as_str().filter(|text| !text.trim().is_empty())
}

fn time(value: &Value, field: &str) -> Option<UtcMicros> {
    text(value, field).and_then(|text| moment(text).ok())
}

/// Reads a stored time. Old releases kept a plain date, such as `2026-03-01`,
/// as it was written; it means midnight UTC.
fn moment(text: &str) -> Result<UtcMicros, &'static str> {
    Timestamp::parse(text.trim())
        .map(|at| UtcMicros(at.utc_micros()))
        .ok_or("not an ISO 8601 date or time")
}

fn version(plan: &Value, field: &str) -> Option<u64> {
    plan[field]["_global"].as_u64()
}

fn texts(value: &Value) -> Vec<String> {
    let list = value.as_array().into_iter().flatten();
    list.filter_map(|one| one.as_str().map(str::to_owned))
        .collect()
}

/// The IDs that a record names in its properties.
fn given_ids(properties: &Properties) -> Vec<(&'static str, Value)> {
    let given = ["record_id", "uuid"].into_iter();
    let given = given.filter_map(|name| Some((name, properties.get(name)?.clone())));
    given.collect()
}

/// The IDs of `given` that are not `id`, which the record would lose.
fn other_ids(given: Vec<(&'static str, Value)>, id: &str) -> Map<String, Value> {
    let other = given
        .into_iter()
        .filter(|(_, value)| value.as_str() != Some(id));
    other
        .map(|(name, value)| (name.to_owned(), value))
        .collect()
}

/// Takes the ID of a record out of its properties.
fn take_id(properties: &mut Properties) -> Option<String> {
    let mut take = |name| match properties.remove(name) {
        Some(Value::String(id)) if !id.is_empty() => Some(id),
        _ => None,
    };
    let (own, uuid) = (take("record_id"), take("uuid"));
    own.or(uuid)
}

/// One entity, and the IDs that it had besides its own (`UPG-14`).
fn entity(
    pot: &str,
    key: &str,
    labels: &[String],
    mut properties: Properties,
    partial: &mut Vec<String>,
) -> (GraphEntity, Map<String, Value>) {
    let given = given_ids(&properties);
    let id = take_id(&mut properties);
    // The ID that the last Python release gives a record without one.
    let id = id.unwrap_or_else(|| url_uuid(&format!("potpie:legacy:entity:{pot}:{key}")));
    let lost = other_ids(given, &id);
    let mut known = Vec::new();
    let mut unknown = Vec::new();
    for name in labels.iter().filter(|name| *name != "Entity") {
        match EntityLabel::from_name(name) {
            Some(label) if !known.contains(&label) => known.push(label),
            Some(_) => {}
            None => unknown.push(name.clone()),
        }
    }
    if known.is_empty() {
        known.extend(entity_key_prefix(key).and_then(EntityLabel::from_prefix));
    }
    if !unknown.is_empty() {
        mark(&mut properties, "legacy_labels", unknown.into(), partial);
    }
    let entity = GraphEntity {
        key: EntityKey(key.to_owned()),
        record_id: id,
        labels: known,
        properties,
    };
    (entity, lost)
}

fn entities(
    graph: &Document,
    pots: &mut BTreeMap<String, WholePot>,
    partial: &mut Vec<String>,
) -> Result<(), String> {
    type Parts<'a> = (Option<&'a [String]>, Option<&'a Properties>);
    let mut found: BTreeMap<(&str, &str), Parts<'_>> = BTreeMap::new();
    let mut twice = |key: &str| partial.push(format!("two versions of the entity {key}"));
    for (pot, key, labels) in &graph.labels {
        let old = found.entry((pot, key)).or_default().0.replace(labels);
        if old.is_some_and(|old| old != labels) {
            twice(key);
        }
    }
    for (pot, key, properties) in &graph.entity_properties {
        let old = found.entry((pot, key)).or_default().1.replace(properties);
        if old.is_some_and(|old| old != properties) {
            twice(key);
        }
    }
    for ((pot, key), (labels, properties)) in found {
        let (labels, properties) = (labels.unwrap_or(&[]), properties.cloned());
        let properties = properties.unwrap_or_default();
        if properties.get("retired") == Some(&Value::Bool(true)) {
            return Err(format!("entity {key} was undone by a journal"));
        }
        let (entity, lost) = entity(pot, key, labels, properties, partial);
        let pot = pots.entry(pot.to_owned()).or_default();
        keep(pot, "entity", &entity.record_id, lost.into(), partial);
        pot.entities.push(entity);
    }
    Ok(())
}

/// Adds the entities that only a claim names. The old graph showed them too.
fn ends(id: &str, pot: &mut WholePot) {
    let there: BTreeSet<_> = pot.entities.iter().map(|one| one.key.0.clone()).collect();
    let named = pot.claims.iter();
    let named = named.flat_map(|claim| [&claim.subject_key, &claim.object_key]);
    let missing: BTreeSet<_> = named.filter(|key| !there.contains(*key)).cloned().collect();
    let made = missing
        .iter()
        .map(|key| entity(id, key, &[], Properties::new(), &mut Vec::new()).0);
    let made: Vec<_> = made.collect();
    pot.entities.extend(made);
}

/// Shortens every name that is too long for a key of the new stores, and keeps
/// the full one as a property (`UPG-13`). Returns the new names, also of claim
/// keys, and how many names the user knows are among them.
fn shorten(pot: &mut WholePot, partial: &mut Vec<String>) -> (Names, usize) {
    let is_long = |name: &&String| name.len() > MAX_NAME_BYTES;
    let keys = pot.entities.iter().map(|one| &one.key.0).filter(is_long);
    let mut names: Names = keys
        .map(|key| (key.clone(), short_entity_key(key)))
        .collect();
    let scopes = pot.claims.iter();
    let scopes = scopes.flat_map(|one| [&one.environment, &one.subgraph]);
    let scopes = scopes.flatten().filter(is_long);
    names.extend(scopes.map(|name| (name.clone(), short_name(name))));
    let count = names.len();
    if count == 0 {
        return (names, count);
    }
    let entities = pot.entities.iter_mut().map(|one| &mut one.properties);
    let claims = pot.claims.iter_mut().map(|one| &mut one.properties);
    for properties in entities.chain(claims) {
        for reference in ["merged_into", "superseded_by_object"] {
            if let Some(key) = properties.get_mut(reference) {
                rename(key, &names);
            }
        }
    }
    for entity in &mut pot.entities {
        if let Some(short) = names.get(&entity.key.0) {
            let long = std::mem::replace(&mut entity.key.0, short.clone());
            mark(&mut entity.properties, "legacy_key", long.into(), partial);
        }
    }
    for claim in &mut pot.claims {
        let old = claim_key_start(claim);
        for key in [&mut claim.subject_key, &mut claim.object_key] {
            if let Some(short) = names.get(key) {
                key.clone_from(short);
            }
        }
        for (kept, name) in [
            ("legacy_environment", &mut claim.environment),
            ("legacy_subgraph", &mut claim.subgraph),
        ] {
            if let Some((name, short)) = name.as_mut().and_then(|one| {
                let short = names.get(one)?;
                Some((one, short))
            }) {
                let long = std::mem::replace(name, short.clone());
                mark(&mut claim.properties, kept, long.into(), partial);
            }
        }
        // A new write of the same claim gets this key.
        if let Some(rest) = claim.claim_key.strip_prefix(&old) {
            let new = format!("{}{rest}", claim_key_start(claim));
            if new != claim.claim_key {
                let old = std::mem::replace(&mut claim.claim_key, new.clone());
                names.insert(old.clone(), new);
                mark(
                    &mut claim.properties,
                    "legacy_claim_key",
                    old.into(),
                    partial,
                );
            }
        }
    }
    (names, count)
}

/// The key of a claim up to the part that tells its sources apart.
fn claim_key_start(claim: &ClaimRow) -> String {
    let mut key = make_claim_key(
        &claim.pot_id,
        claim.subgraph.as_deref().unwrap_or("memory"),
        &claim.subject_key,
        &claim.predicate,
        &claim.object_key,
        None,
        claim.environment.as_deref(),
    );
    key.pop();
    key
}

/// Puts the new names into a plan, so that it still fits the graph and a
/// repeated request.
fn rename(value: &mut Value, names: &Names) {
    match value {
        Value::String(text) => {
            if let Some(name) = names.get(text) {
                text.clone_from(name);
            }
        }
        Value::Array(list) => list.iter_mut().for_each(|one| rename(one, names)),
        Value::Object(fields) => fields.values_mut().for_each(|one| rename(one, names)),
        _ => {}
    }
}

/// One claim. `at` is its place among all rows, which a missing ID is made of.
/// One claim, and what it had that the claim cannot hold (`UPG-14`).
fn claim(
    mut row: Fields,
    at: usize,
    ids: &mut BTreeSet<String>,
    partial: &mut Vec<String>,
) -> Result<(ClaimRow, Map<String, Value>), String> {
    let mut lost = Map::new();
    let mut written = Map::new();
    let native = row.remove("native").is_some();
    let mut take = |name: &str| row.remove(name).filter(|value| !value.is_null());
    let mut string = |name: &str| match take(name) {
        None => Ok(None),
        Some(Value::String(text)) => Ok(Some(text)),
        Some(other) => Err(format!("{name} is {other}")),
    };
    // A time keeps its moment. Its text is kept too if it says more than that.
    let mut when = |name: &str, text: Option<String>| match text.filter(|text| !text.is_empty()) {
        None => Ok::<_, String>(None),
        Some(text) => {
            let at = moment(&text).map_err(|error| format!("{name} {text:?}: {error}"))?;
            if at.to_iso8601() != text {
                written.insert(name.to_owned(), text.into());
            }
            Ok(Some(at))
        }
    };
    let need = |name: &str, text: Option<String>| text.ok_or_else(|| format!("it has no {name}"));

    let pot_id = need("pot", string("pot_id")?)?;
    let predicate = need("predicate", string("predicate")?)?;
    let subject_key = need("subject", string("subject_key")?)?;
    let object_key = need("object", string("object_key")?)?;
    let subgraph = string("subgraph")?;
    let claim_key = string("claim_key")?;
    let interval = ClaimInterval {
        valid_at: when("valid_at", string("valid_at")?)?,
        invalid_at: when("invalid_at", string("invalid_at")?)?,
        valid_until: when("valid_until", string("valid_until")?)?,
    };
    let observed_at = when("observed_at", string("observed_at")?)?;
    let truth = string("truth")?;
    let strength = string("evidence_strength")?;
    let record_id = string("record_id")?;
    let (environment, mutation_id) = (string("environment")?, string("mutation_id")?);
    let (source_system, source_ref) = (string("source_system")?, string("source_ref")?);
    let (fact, description) = (string("fact")?, string("description")?);
    let confidence = match take("confidence") {
        None => None,
        Some(value) => Some(value.as_f64().ok_or("confidence is not a number")?),
    };
    let retired = match take("retired") {
        None => false,
        Some(value) => value
            .as_bool()
            .ok_or_else(|| format!("retired is {value}"))?,
    };
    let mut list = |name: &str| match take(name) {
        None => Ok(Vec::new()),
        Some(Value::Array(list)) => Ok(list),
        // FalkorDB holds no list of maps, so it is there as text.
        Some(Value::String(text)) => {
            if has_long_integer(text.as_bytes()).unwrap_or(true) {
                partial.push(rounded(&format!("{name} of a claim")));
            }
            serde_json::from_str(&text).map_err(|error| format!("{name}: {error}"))
        }
        Some(other) => Err(format!("{name} is {other}")),
    };
    let refs = list("source_refs")?;
    if refs.iter().any(|one| !one.is_string()) {
        lost.insert("source_refs".to_owned(), refs.clone().into());
    }
    let source_refs = texts(&Value::Array(refs));
    let evidence = list("evidence")?;

    let mut properties = match row.remove("properties") {
        None | Some(Value::Null) => Properties::new(),
        Some(Value::Object(own)) if !native => own.into_iter().collect(),
        Some(other) => return Err(format!("properties are {other}")),
    };
    // They describe a vector, and vectors are made again.
    for name in ["fact_embedding", "embedding_model", "embedding_dim"] {
        row.remove(name);
        properties.remove(name);
    }
    let mut shadowed = Map::new();
    for (name, value) in row {
        match properties.get(&name) {
            _ if value.is_null() => {}
            None => drop(properties.insert(name, value)),
            Some(kept) if *kept != value => drop(shadowed.insert(name, value)),
            Some(_) => {}
        }
    }
    let given = given_ids(&properties);
    let uuid = take_id(&mut properties);
    let derived = || {
        let key = claim_key.as_deref().unwrap_or("None");
        url_uuid(&format!("potpie:legacy:claim:{pot_id}:{at}:{key}"))
    };
    let mut record_id = record_id
        .filter(|id| !id.is_empty())
        .or(uuid)
        .unwrap_or_else(derived);
    if !ids.insert(record_id.clone()) {
        // Two rows shared one ID. The first keeps it.
        mark(
            &mut properties,
            "legacy_record_id",
            record_id.into(),
            partial,
        );
        record_id = derived();
        ids.insert(record_id.clone());
    }
    lost.extend(other_ids(given, &record_id));
    if !written.is_empty() {
        lost.insert("times".to_owned(), written.into());
    }
    if !shadowed.is_empty() {
        lost.insert("fields".to_owned(), shadowed.into());
    }
    let known_truth = truth.as_deref().and_then(TruthClass::from_str_opt);
    let known_strength = strength.as_deref().and_then(EvidenceStrength::from_str_opt);
    for (name, old, is_known) in [
        ("legacy_truth", truth, known_truth.is_some()),
        (
            "legacy_evidence_strength",
            strength,
            known_strength.is_some(),
        ),
    ] {
        if let Some(old) = old.filter(|_| !is_known) {
            mark(&mut properties, name, old.into(), partial);
        }
    }
    let claim_key = claim_key.unwrap_or_else(|| {
        let subgraph = subgraph.as_deref().unwrap_or("memory");
        format!("claim:{pot_id}:{subgraph}:{subject_key}:{predicate}:{object_key}")
    });
    let claim = ClaimRow {
        record_id,
        claim_key,
        pot_id,
        subgraph,
        subject_key,
        predicate,
        object_key,
        environment,
        source_system,
        source_ref,
        fact,
        description,
        truth: known_truth,
        evidence_strength: known_strength
            .or_else(|| known_truth.map(TruthClass::evidence_strength))
            .unwrap_or(EvidenceStrength::Stated),
        confidence,
        mutation_id,
        interval,
        observed_at,
        retired,
        source_refs,
        evidence,
        fact_embedding: None,
        properties,
    };
    Ok((claim, lost))
}

fn receipt(stored: &Value) -> Option<MutationReceipt> {
    let result = &stored["result"];
    let summary = &result["mutation_summary"];
    let count = |at: usize, name: &str| {
        let count = stored["counts"][at].as_u64().or(summary[name].as_u64());
        count.unwrap_or(0) as usize
    };
    Some(MutationReceipt {
        pot_id: PotId(text(stored, "pot_id")?.to_owned()),
        mutation_id: MutationId(text(stored, "mutation_id")?.to_owned()),
        batch_fingerprint: Fingerprint(text(stored, "batch_fingerprint")?.to_owned()),
        revision: Revision(result["execution"]["version_after"].as_u64().unwrap_or(0)),
        result: MutationResult {
            entities_written: count(0, "entity_upserts_applied"),
            claims_written: count(1, "edge_upserts_applied"),
            claims_closed: count(2, "edge_deletes_applied") + count(3, "invalidations_applied"),
            commit_id: None,
        },
    })
}

fn landed(plan: &PlanRecord, change: &MutationBatch) -> MutationReceipt {
    MutationReceipt {
        pot_id: plan.pot_id.clone(),
        mutation_id: plan.mutation_id.clone(),
        batch_fingerprint: plan.batch_fingerprint.clone(),
        revision: plan.committed_revision.unwrap_or_default(),
        result: MutationResult {
            entities_written: change.entity_upserts.len(),
            claims_written: change.edge_upserts.len(),
            claims_closed: change
                .invalidations
                .iter()
                .map(|one| one.closed.len())
                .sum(),
            commit_id: None,
        },
    }
}

/// What the plans of a pot look up.
struct View {
    revision: Revision,
    receipts: HashMap<String, Revision>,
    by_key: HashMap<String, Vec<ClaimRow>>,
    writers: BTreeSet<String>,
}

impl View {
    fn of(pot: &WholePot) -> Self {
        let mut by_key: HashMap<_, Vec<_>> = HashMap::new();
        let mut writers = BTreeSet::new();
        for claim in &pot.claims {
            writers.extend(claim.mutation_id.clone());
            let same = by_key.entry(claim.claim_key.clone()).or_default();
            same.push(claim.clone());
        }
        let receipts = pot.receipts.iter();
        let receipts = receipts.map(|one| (one.mutation_id.0.clone(), one.revision));
        Self {
            revision: pot.revision,
            receipts: receipts.collect(),
            by_key,
            writers,
        }
    }

    /// The claim that a plan wrote under `key`.
    fn written(&self, key: &str, mutation_id: &str) -> Option<&ClaimRow> {
        let same = self.by_key.get(key)?;
        let own = |claim: &&ClaimRow| claim.mutation_id.as_deref() == Some(mutation_id);
        same.iter().find(own).or(same.last())
    }
}

fn plan(stored: &Value, view: &View) -> Option<(PlanRecord, MutationBatch)> {
    let id = text(stored, "plan_id")?;
    let pot_id = PotId(text(stored, "pot_id")?.to_owned());
    // An invalid proposal has no ID for its write, and never gets one.
    let mutation_id = text(stored, "mutation_id");
    let mutation_id = mutation_id.map_or_else(|| format!("none:{id}"), str::to_owned);
    let receipt = view.receipts.get(&mutation_id).copied();
    let status = text(stored, "status")?;
    let has_landed =
        status == "committed" || receipt.is_some() || view.writers.contains(&mutation_id);
    let change = change(&stored["lowered_batch"], &mutation_id, view);
    let payload = &stored["original_payload"];
    let request = payload.as_object();
    let fingerprint = request.and_then(|one| stored_request_fingerprint(&pot_id, one));
    let old = || {
        let prepared = &stored["prepared"]["request_fingerprint"];
        Fingerprint(prepared.as_str().unwrap_or("unknown").to_owned())
    };
    let key = text(payload, "idempotency_key").map(|key| key.trim().to_owned());
    let created_at = time(stored, "created_at")?;
    let landed_at = version(stored, "final_subgraph_versions").map(Revision);
    let landed_at = receipt.filter(|at| at.0 > 0).or(landed_at);
    let provenance = &stored["provenance"];
    let approval = &stored["approval"];
    let committed_at = time(stored, "committed_at").unwrap_or(created_at);
    let plan = PlanRecord {
        plan_id: PlanId(id.to_owned()),
        pot_id,
        // Nobody can send a longer key to this release.
        reserves_idempotency: has_landed
            && key.as_ref().is_some_and(|key| key.len() <= MAX_NAME_BYTES),
        idempotency_key: key,
        request_fingerprint: fingerprint.unwrap_or_else(old),
        batch_fingerprint: Fingerprint(batch_fingerprint(&change)),
        status: match status {
            _ if has_landed => PlanStatus::Committed,
            "expired" => PlanStatus::Expired,
            // Nobody can prove its frozen change here (`UPG-7`).
            _ => PlanStatus::Conflict,
        },
        risk: match text(stored, "risk") {
            Some("low") => MutationRisk::Low,
            Some("medium") => MutationRisk::Medium,
            _ => MutationRisk::High,
        },
        approval: text(approval, "approved_by").map(|name| PlanApproval {
            approved_by: name.to_owned(),
            approved_at: time(approval, "approved_at").unwrap_or(created_at),
        }),
        expected_revision: Revision(version(stored, "expected_subgraph_versions").unwrap_or(0)),
        committed_revision: has_landed.then(|| landed_at.unwrap_or(view.revision)),
        provenance: ProvenanceContext {
            source_system: text(provenance, "source_system").map(str::to_owned),
            source_ref: text(provenance, "source_ref").map(str::to_owned),
            actor_user_id: text(provenance, "actor_user_id")
                .or(text(&payload["created_by"], "user"))
                .map(str::to_owned),
            actor_surface: text(provenance, "actor_surface").map(str::to_owned),
            origin: Some("mutation".to_owned()),
            ..ProvenanceContext::default()
        },
        created_at,
        expires_at: time(stored, "expires_at").unwrap_or(created_at),
        updated_at: if has_landed { committed_at } else { created_at },
        mutation_id: MutationId(mutation_id),
    };
    Some((plan, change))
}

fn change(batch: &Value, mutation_id: &str, view: &View) -> MutationBatch {
    let list = |name: &str| batch[name].as_array().into_iter().flatten();
    let string = |value: &Value, name: &str| value[name].as_str().unwrap_or("").to_owned();
    let properties = |value: &Value| -> Properties {
        let own = value["properties"].as_object();
        own.into_iter()
            .flatten()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    };
    let mut change = MutationBatch::default();
    for one in list("entity_upserts") {
        let labels = texts(&one["labels"]);
        change.entity_upserts.push(EntityUpsert {
            entity_key: string(one, "entity_key"),
            labels: labels
                .iter()
                .filter_map(|name| EntityLabel::from_name(name))
                .collect(),
            properties: properties(one),
        });
    }
    for one in list("edge_upserts") {
        let edge = EdgeUpsert {
            edge_type: string(one, "edge_type"),
            from_entity_key: string(one, "from_entity_key"),
            to_entity_key: string(one, "to_entity_key"),
            properties: properties(one),
        };
        change
            .claim_resolutions
            .push(resolution(one, mutation_id, view));
        change.edge_upserts.push(edge);
    }
    // A delete ended claims just as an invalidation did.
    for one in list("invalidations").chain(list("edge_deletes")) {
        change.invalidations.push(ending(one, view));
    }
    change
}

fn resolution(edge: &Value, mutation_id: &str, view: &View) -> ClaimWriteResolution {
    let frozen = &edge["resolution"];
    let interval = |value: &Value| ClaimInterval {
        valid_at: time(value, "valid_at"),
        invalid_at: time(value, "invalid_at"),
        valid_until: time(value, "valid_until"),
    };
    if let Some(record_id) = text(frozen, "record_id") {
        return ClaimWriteResolution {
            record_id: record_id.to_owned(),
            existing: frozen["existing"] == true,
            effective_at: time(frozen, "effective_at").unwrap_or_default(),
            interval: interval(frozen),
            superseded_record_ids: texts(&frozen["superseded_record_ids"]),
            metadata_review: frozen["metadata_review"] == true,
        };
    }
    // Releases up to 2.0.1 froze no record. The graph says which one it was.
    let properties = &edge["properties"];
    let key = properties["claim_key"].as_str().unwrap_or("");
    let claim = view.written(key, mutation_id);
    let interval = claim.map_or_else(|| interval(properties), |claim| claim.interval);
    ClaimWriteResolution {
        record_id: claim.map_or_else(|| format!("unknown:{key}"), |one| one.record_id.clone()),
        existing: false,
        effective_at: interval.valid_at.unwrap_or_default(),
        interval,
        superseded_record_ids: Vec::new(),
        metadata_review: false,
    }
}

fn ending(one: &Value, view: &View) -> InvalidationOp {
    let owned = |name: &str| text(one, name).map(str::to_owned);
    let edge = match &one["target_edge"] {
        Value::Array(edge) => texts(&Value::Array(edge.clone())),
        _ => ["edge_type", "from_entity_key", "to_entity_key"]
            .into_iter()
            .filter_map(owned)
            .collect(),
    };
    let edge = <[String; 3]>::try_from(edge).ok();
    let valid_to = time(one, "valid_to").unwrap_or_default();
    let mut ids = texts(&one["target_claim_record_ids"]);
    let closures = one["closures"].as_array().into_iter().flatten();
    ids.extend(closures.filter_map(|one| text(one, "record_id").map(str::to_owned)));
    ids.sort();
    ids.dedup();
    let ended = view.by_key.values().flatten().filter(|claim| {
        let is_edge = edge.as_ref().is_some_and(|[predicate, subject, object]| {
            (&claim.predicate, &claim.subject_key, &claim.object_key)
                == (predicate, subject, object)
        });
        claim.interval.invalid_at.is_some()
            && (ids.contains(&claim.record_id) || ids.is_empty() && is_edge)
    });
    let mut closed: Vec<_> = ended
        .map(|claim| ClosedClaim {
            record_id: claim.record_id.clone(),
            claim_key: claim.claim_key.clone(),
            before: ClaimInterval {
                invalid_at: None,
                ..claim.interval
            },
            after: claim.interval,
        })
        .collect();
    closed.sort_by(|a, b| a.record_id.cmp(&b.record_id));
    InvalidationOp {
        target_entity_key: owned("target_entity_key"),
        target_edge: edge.map(|[predicate, subject, object]| (predicate, subject, object)),
        reason: owned("reason").unwrap_or_default(),
        superseded_by_key: owned("superseded_by_key"),
        valid_to,
        replacement_claim_key: owned("replacement_claim_key"),
        target_claim_keys: texts(&one["target_claim_keys"]),
        target_claim_record_ids: ids,
        closed,
        ..InvalidationOp::default()
    }
}

fn inbox_item(stored: &Value) -> Option<InboxItem> {
    let owned = |name: &str| text(stored, name).map(str::to_owned);
    Some(InboxItem {
        item_id: owned("item_id").or_else(|| owned("inbox_id"))?,
        pot_id: PotId(owned("pot_id")?),
        status: serde_json::from_value(stored["status"].clone()).ok()?,
        summary: owned("summary").unwrap_or_default(),
        details: owned("details"),
        evidence: texts(&stored["evidence"]),
        source_refs: texts(&stored["source_refs"]),
        suspected_subgraphs: texts(match &stored["suspected_subgraphs"] {
            Value::Null => &stored["suggested_subgraphs"],
            own => own,
        }),
        created_by: stored["created_by"]
            .as_object()
            .cloned()
            .unwrap_or_default(),
        created_at: time(stored, "created_at")?,
        claimed_by: owned("claimed_by"),
        claimed_at: time(stored, "claimed_at"),
        claim_expires_at: time(stored, "claim_expires_at"),
        closed_by: owned("closed_by"),
        closed_at: time(stored, "closed_at"),
        linked_plan_id: owned("linked_plan_id"),
        linked_mutation_id: owned("linked_mutation_id"),
        rejection_reason: owned("rejection_reason"),
    })
}
