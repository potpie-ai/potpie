//! What one write changes in a pot.
//!
//! A store gives a [`GraphView`] of the pot inside its own transaction. The
//! functions here read only the records that the write touches and return a
//! [`Delta`], which the store then persists. A write therefore costs as much as
//! it changes, however large the pot is.

use std::collections::{BTreeMap, BTreeSet};

use potpie_core::claims::{
    apply_claim_to_rows, close_claim_at, default_singleton_predicates,
    validate_incarnation_history, ClaimInterval, ClaimLifecycleError, ClaimRow,
    ClaimWriteResolution, UtcMicros,
};
use potpie_core::identity::{
    claim_record_id, entity_key_prefix, entity_record_id, sha256_hex, url_uuid,
};
use potpie_core::journal::{
    changed_fields, AccessLevel, CommitHeader, JournalError, JournalRecord, JournalRecordKind,
    JournalState, RecordChange, RestoreRecord, INVALID_JOURNAL,
};
use potpie_core::mutations::{
    canonical_json_bytes, ClosedClaim, EdgeUpsert, InvalidationOp, MutationBatch, ReviewMark,
};
use potpie_core::ontology::{EntityLabel, EvidenceStrength, TruthClass};
use potpie_core::settle::{settle, settled_row};
use potpie_core::snapshot::SnapshotV2;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{
    ClaimQuery, ClaimQueryFilter, EntityKey, GraphEntity, MutationId, MutationResult, PotId,
    ProvenanceContext, Reader, StoreError,
};

/// The live claims of one pot.
pub trait ClaimView {
    /// Backend failure that can also represent a store refusal.
    type Error: From<StoreError>;

    /// Looks up one claim incarnation by its record ID.
    fn claim(&mut self, record_id: &str) -> Result<Option<ClaimRow>, Self::Error>;
    /// Every claim of `subject` with `predicate`, also the ended ones.
    fn claims_from(&mut self, subject: &str, predicate: &str)
        -> Result<Vec<ClaimRow>, Self::Error>;
    /// Every claim with `entity` at either end, also the ended ones.
    fn claims_touching(&mut self, entity: &str) -> Result<Vec<ClaimRow>, Self::Error>;
}

/// The live records of one pot, inside the transaction of a write.
pub trait GraphView: ClaimView {
    /// Looks up the entity visible in this transaction.
    fn entity(&mut self, key: &str) -> Result<Option<GraphEntity>, Self::Error>;
    /// Allocates an identifier in the given namespace.
    fn new_id(&mut self, prefix: &str) -> Result<String, Self::Error>;
}

/// The claims of a pot, read outside a write.
pub struct StoredClaims<'a, G: ?Sized> {
    /// Backend from which to query claims.
    pub graph: &'a G,
    /// Pot and source permissions for the lookup.
    pub reader: Reader,
}

impl<G: ClaimQuery + ?Sized> StoredClaims<'_, G> {
    fn find(&self, narrow: impl Fn(&mut ClaimQueryFilter)) -> Result<Vec<ClaimRow>, StoreError> {
        let mut filter = ClaimQueryFilter {
            include_invalidated: true,
            include_retired: true,
            ..ClaimQueryFilter::default()
        };
        narrow(&mut filter);
        self.graph.find_claims(&self.reader, &filter)
    }
}

impl<G: ClaimQuery + ?Sized> ClaimView for StoredClaims<'_, G> {
    type Error = StoreError;

    fn claim(&mut self, record_id: &str) -> Result<Option<ClaimRow>, StoreError> {
        let mut found = self
            .graph
            .claims_by_id(&self.reader, &[record_id.to_owned()])?;
        Ok(found.pop())
    }

    fn claims_from(&mut self, subject: &str, predicate: &str) -> Result<Vec<ClaimRow>, StoreError> {
        self.find(|filter| {
            filter.subject_keys = vec![subject.to_owned()];
            filter.predicates = vec![predicate.to_owned()];
        })
    }

    fn claims_touching(&mut self, entity: &str) -> Result<Vec<ClaimRow>, StoreError> {
        let mut found = self.find(|filter| filter.subject_keys = vec![entity.to_owned()])?;
        let inward = self.find(|filter| filter.object_keys = vec![entity.to_owned()])?;
        found.extend(inward.into_iter().filter(|one| one.subject_key != entity));
        Ok(found)
    }
}

/// Settles the claims of `batch` against the stored ones (`CLM-8`): which
/// records it closes, extends, supersedes and makes.
///
/// It runs the write itself, without storing anything. A batch that the store
/// would refuse at this revision is therefore refused here.
pub fn settle_batch<V: ClaimView>(
    view: &mut V,
    pot_id: &PotId,
    mutation_id: &MutationId,
    batch: &mut MutationBatch,
    now: UtcMicros,
) -> Result<(), V::Error> {
    let singletons = default_singleton_predicates();
    let mut write = Write::new(view);
    for invalidation in &mut batch.invalidations {
        invalidation.closed = write.invalidate(invalidation, Some(now))?;
        let closed = invalidation.closed.iter();
        invalidation.target_claim_record_ids = closed.map(|one| one.record_id.clone()).collect();
    }
    let mut resolutions = Vec::with_capacity(batch.edge_upserts.len());
    for (index, edge) in batch.edge_upserts.iter().enumerate() {
        let record_id = claim_record_id(pot_id.as_str(), mutation_id.as_str(), index);
        let row = claim_row(pot_id, record_id, Some(mutation_id), edge)?;
        let stored = write.history(&row.subject_key, &row.predicate)?;
        let singleton = singletons.contains(&row.predicate);
        let resolution = settle(&row, &stored, singleton, now).map_err(lifecycle)?;
        write.assert(row, &resolution)?;
        resolutions.push(resolution);
    }
    for edge in &batch.edge_upserts {
        write.check_history(&edge.from_entity_key, &edge.edge_type)?;
    }
    batch.claim_resolutions = resolutions;
    Ok(())
}

/// One record before and after a write. `None` means that it is not there.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Change<T> {
    /// Row before the write, absent on insertion.
    pub before: Option<T>,
    /// Row after the write, absent on removal.
    pub after: Option<T>,
}

impl<T> Change<T> {
    /// The record as it is after the change, or as it was if it is gone.
    pub fn shown(&self) -> Option<&T> {
        self.after.as_ref().or(self.before.as_ref())
    }
}

impl<T: PartialEq> Change<T> {
    fn is_real(&self) -> bool {
        self.before != self.after
    }
}

/// The records that a write changes, in the order of their keys.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Delta {
    /// Before and after images of affected entities.
    pub entities: Vec<Change<GraphEntity>>,
    /// Changes to individual claim incarnations.
    pub claims: Vec<Change<ClaimRow>>,
}

impl Delta {
    /// Removes every one of these records.
    pub fn removal(
        entities: impl IntoIterator<Item = GraphEntity>,
        claims: impl IntoIterator<Item = ClaimRow>,
    ) -> Self {
        fn gone<T>(record: T) -> Change<T> {
            Change {
                before: Some(record),
                after: None,
            }
        }
        Self {
            entities: entities.into_iter().map(gone).collect(),
            claims: claims.into_iter().map(gone).collect(),
        }
    }

    /// The delta that applies `batch`, and the counts for its receipt.
    pub fn of_batch<V: GraphView>(
        view: &mut V,
        pot_id: &PotId,
        mutation_id: Option<&MutationId>,
        batch: &MutationBatch,
    ) -> Result<(Self, MutationResult), V::Error> {
        let mut write = Write::new(view);
        for upsert in &batch.entity_upserts {
            write.upsert_entity(pot_id, upsert)?;
        }
        let mut claims_closed = 0;
        for invalidation in &batch.invalidations {
            claims_closed += write.invalidate(invalidation, None)?.len();
        }
        for mark in &batch.reviews {
            write.ask_for_review(mark)?;
        }
        let mut scopes = BTreeSet::new();
        for (index, edge) in batch.edge_upserts.iter().enumerate() {
            let resolution = batch.claim_resolutions.get(index);
            let record_id = match resolution {
                Some(resolution) => resolution.record_id.clone(),
                None => write.view.new_id("clm")?,
            };
            let row = claim_row(pot_id, record_id, mutation_id, edge)?;
            scopes.insert((row.subject_key.clone(), row.predicate.clone()));
            match resolution {
                Some(resolution) => write.assert(row, resolution)?,
                None => write.set_claim(row)?,
            }
        }
        for (subject, predicate) in &scopes {
            write.check_history(subject, predicate)?;
        }
        let result = MutationResult {
            entities_written: batch.entity_upserts.len(),
            claims_written: batch.edge_upserts.len(),
            claims_closed,
            commit_id: None,
        };
        Ok((write.finish(), result))
    }

    /// The delta that merges a checked snapshot into the pot. An entity that is
    /// already there stays as it is, and a new one gets an ID of this pot
    /// (`SNP-3`).
    pub fn of_snapshot<V: GraphView>(
        view: &mut V,
        pot_id: &PotId,
        snapshot: &SnapshotV2,
    ) -> Result<(Self, MutationResult), V::Error> {
        let mut entities = BTreeMap::new();
        for entity in &snapshot.entities {
            if view.entity(&entity.key)?.is_some() {
                continue;
            }
            let entity = entity.without_id();
            let labels = entity.labels.iter();
            let after = Some(GraphEntity {
                key: EntityKey(entity.key.clone()),
                record_id: entity_record_id(pot_id.as_str(), &entity.key),
                labels: labels
                    .filter_map(|name| EntityLabel::from_name(name))
                    .collect(),
                properties: entity.properties,
            });
            let before = None;
            entities.insert(entity.key, Change { before, after });
        }
        let mut claims = BTreeMap::new();
        for claim in &snapshot.claims {
            let mut row = claim
                .to_claim_row(pot_id.as_str())
                .map_err(|error| StoreError::Snapshot(error.to_string()))?;
            if row.record_id.is_empty() {
                let content = sha256_hex(&canonical_json_bytes(&json!(claim)));
                let pot_id = pot_id.as_str();
                row.record_id = url_uuid(&format!("potpie:import:claim:{pot_id}:{content}"));
            }
            let before = view.claim(&row.record_id)?;
            let after = Some(row.clone());
            claims.insert(row.record_id, Change { before, after });
        }
        let delta = Self {
            entities: entities.into_values().filter(Change::is_real).collect(),
            claims: claims.into_values().filter(Change::is_real).collect(),
        };
        let result = MutationResult {
            entities_written: snapshot.entities.len(),
            claims_written: snapshot.claims.len(),
            claims_closed: 0,
            commit_id: None,
        };
        Ok((delta, result))
    }

    /// The delta that undoes `commits`, which are in the order they were made.
    ///
    /// Fails if a later write changed one of their records again, or if a later
    /// record needs one that would go.
    pub fn undoing<V: GraphView>(view: &mut V, commits: &[Self]) -> Result<Self, V::Error> {
        let mut entities = BTreeMap::new();
        let mut claims = BTreeMap::new();
        for commit in commits.iter().rev() {
            undo(&mut entities, &commit.entities, |one| &one.key.0);
            undo(&mut claims, &commit.claims, |one| &one.record_id);
        }
        for (key, undone) in &entities {
            unchanged_since(view.entity(key)? == undone.before, key)?;
        }
        for (record_id, undone) in &claims {
            unchanged_since(view.claim(record_id)? == undone.before, record_id)?;
        }
        let mut scopes: BTreeMap<_, BTreeSet<_>> = BTreeMap::new();
        for claim in claims.values().filter_map(|one| one.after.as_ref()) {
            let ids = scopes.entry(scope(claim)).or_default();
            ids.insert(claim.record_id.clone());
        }
        let checked: Vec<_> = scopes.keys().cloned().collect();
        let mut write = Write {
            view,
            entities,
            claims,
            scopes,
        };
        write.check_ends()?;
        for (subject, predicate) in &checked {
            write.check_history(subject, predicate)?;
        }
        Ok(write.finish())
    }

    /// Returns whether neither entities nor claims changed.
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty() && self.claims.is_empty()
    }

    /// Counts changed entity and claim records.
    pub fn len(&self) -> usize {
        self.entities.len() + self.claims.len()
    }

    /// The same change as the journal shows it.
    pub fn patches(&self, pot_id: &PotId) -> Vec<RestoreRecord> {
        let entity = |one: &GraphEntity, active| entity_record(pot_id, one, active);
        let claim = |one: &ClaimRow, active: bool| claim_record(one, active && !one.retired);
        let entities = self.entities.iter().filter_map(|one| patch(one, entity));
        let claims = self.claims.iter().filter_map(|one| patch(one, claim));
        entities.chain(claims).collect()
    }

    /// Some of the changes, in their order, as the journal shows them.
    pub fn changes(&self, pot_id: &PotId, offset: usize, limit: usize) -> Vec<RecordChange> {
        let entity = |one: &GraphEntity, active| entity_record(pot_id, one, active);
        let claim = |one: &ClaimRow, active: bool| claim_record(one, active && !one.retired);
        let entities = self.entities.iter().map(Record::Entity);
        entities
            .chain(self.claims.iter().map(Record::Claim))
            .skip(offset)
            .take(limit)
            .filter_map(|record| match record {
                Record::Entity(one) => patch(one, entity),
                Record::Claim(one) => patch(one, claim),
            })
            .map(record_change)
            .collect()
    }

    /// The journal entry of the commit that follows `journal`. `stored` is this
    /// delta as the store keeps it.
    pub fn header(
        &self,
        journal: &JournalState,
        provenance: Option<&ProvenanceContext>,
        rollback_supported: bool,
        fingerprint: &str,
        stored: &[u8],
    ) -> CommitHeader {
        let sequence = journal.sequence + 1;
        let provenance = provenance.cloned().unwrap_or_default();
        let named = |name: Option<String>, default: &str| name.unwrap_or_else(|| default.into());
        let entities = self.entities.iter().filter_map(Change::shown);
        let claims = self.claims.iter().filter_map(Change::shown);
        let keys = entities
            .map(|one| &one.key.0)
            .chain(claims.map(|one| &one.claim_key));
        let limit = journal.limits.max_records;
        let mut touched_keys: Vec<_> = keys.take(limit).cloned().collect();
        touched_keys.sort_unstable();
        touched_keys.dedup();
        let diff_complete = self.len() <= limit;
        let unsupported_reason = if !rollback_supported {
            Some("this operation cannot be undone".to_owned())
        } else if !diff_complete {
            Some(format!("it changed more than {limit} records"))
        } else {
            None
        };
        let receipt = [fingerprint.as_bytes(), b"\0", stored].concat();
        CommitHeader {
            pot_id: journal.pot_id.clone(),
            commit_id: format!("commit-{}-{sequence}", journal.generation),
            journal_generation: journal.generation.clone(),
            sequence,
            parent_commit_id: journal.head.clone(),
            actor: named(provenance.actor_user_id, "system"),
            origin: named(provenance.origin, "mutation"),
            message: named(provenance.message, "graph mutation"),
            committed_at: provenance.committed_at.unwrap_or(UtcMicros(0)),
            required_access: provenance.required_access.unwrap_or(AccessLevel::Write),
            rollback_supported: unsupported_reason.is_none(),
            unsupported_reason,
            diff_complete,
            affected_record_count: self.len(),
            resource_operation_id: None,
            touched_keys,
            receipt_hash: sha256_hex(&receipt),
        }
    }
}

enum Record<'a> {
    Entity(&'a Change<GraphEntity>),
    Claim(&'a Change<ClaimRow>),
}

/// The records that one write has read or changed so far.
struct Write<'a, V> {
    view: &'a mut V,
    entities: BTreeMap<String, Change<GraphEntity>>,
    claims: BTreeMap<String, Change<ClaimRow>>,
    /// The record IDs in `claims`, by subject and predicate.
    scopes: BTreeMap<(String, String), BTreeSet<String>>,
}

impl<V: GraphView> Write<'_, V> {
    /// Every claim that the write leaves needs both of its entities.
    fn check_ends(&mut self) -> Result<(), V::Error> {
        let gone = self.entities.iter().filter(|(_, one)| one.after.is_none());
        let gone: Vec<_> = gone.map(|(key, _)| key.clone()).collect();
        for key in &gone {
            for claim in self.view.claims_touching(key)? {
                let goes = self.claims.get(&claim.record_id);
                if goes.is_none_or(|change| change.after.is_some()) {
                    return Err(conflict(format!("a later claim still uses {key}")).into());
                }
            }
        }
        let back = self.claims.values().filter(|one| one.before.is_none());
        let ends: BTreeSet<_> = back
            .filter_map(|one| one.after.as_ref())
            .flat_map(|claim| [claim.subject_key.clone(), claim.object_key.clone()])
            .collect();
        for key in &ends {
            let there = match self.entities.get(key) {
                Some(change) => change.after.is_some(),
                None => self.view.entity(key)?.is_some(),
            };
            if !there {
                return Err(conflict(format!("{key} is no longer in the graph")).into());
            }
        }
        Ok(())
    }

    fn upsert_entity(
        &mut self,
        pot_id: &PotId,
        upsert: &potpie_core::mutations::EntityUpsert,
    ) -> Result<(), V::Error> {
        let key = &upsert.entity_key;
        let mut change = match self.entities.remove(key) {
            Some(change) => change,
            None => {
                let before = self.view.entity(key)?;
                Change {
                    after: before.clone(),
                    before,
                }
            }
        };
        let mut entity = match change.after.take() {
            Some(entity) => entity,
            None => GraphEntity {
                key: EntityKey(key.clone()),
                record_id: entity_record_id(pot_id.as_str(), key),
                labels: Vec::new(),
                properties: BTreeMap::new(),
            },
        };
        for label in &upsert.labels {
            if !entity.labels.contains(label) {
                entity.labels.push(*label);
            }
        }
        // The key says what an entity is (`FIX-2`).
        if let Some(label) = entity_key_prefix(key).and_then(EntityLabel::from_prefix) {
            entity.labels = vec![label];
        }
        entity.properties.extend(upsert.properties.clone());
        change.after = Some(entity);
        self.entities.insert(key.clone(), change);
        Ok(())
    }
}

impl<'a, V: ClaimView> Write<'a, V> {
    fn new(view: &'a mut V) -> Self {
        Self {
            view,
            entities: BTreeMap::new(),
            claims: BTreeMap::new(),
            scopes: BTreeMap::new(),
        }
    }

    /// Closes the open claims that `target` names. An end that is still ahead
    /// moves forward, and one that has come stays (`CLM-9`).
    ///
    /// `now` is the time of a write that is being settled. A write that is
    /// applied has none, and trusts `target.closed` instead.
    fn invalidate(
        &mut self,
        target: &InvalidationOp,
        now: Option<UtcMicros>,
    ) -> Result<Vec<ClosedClaim>, V::Error> {
        let named = if !target.target_claim_record_ids.is_empty() {
            let mut named = Vec::new();
            for record_id in &target.target_claim_record_ids {
                named.extend(self.view.claim(record_id)?);
            }
            named
        } else if let Some((predicate, subject, object)) = &target.target_edge {
            let mut named = self.view.claims_from(subject, predicate)?;
            named.retain(|claim| &claim.object_key == object);
            named
        } else if let Some(entity) = &target.target_entity_key {
            self.view.claims_touching(entity)?
        } else {
            Vec::new()
        };
        let named = named.into_iter().filter(|claim| is_meant(target, claim));
        let mut closed = Vec::new();
        for stored in named {
            // An earlier operation of the batch may have closed it.
            let claim = match self.claims.get(&stored.record_id) {
                Some(change) => change.after.clone().unwrap_or(stored),
                None => stored,
            };
            let is_over = claim.interval.invalid_at.is_some_and(|end| match now {
                Some(now) => end <= now,
                None => !target
                    .closed
                    .iter()
                    .any(|one| one.record_id == claim.record_id),
            });
            if is_over {
                continue;
            }
            // This leaves a claim alone that ends at or before `valid_to`.
            let ended =
                close_claim_at(&claim, target.valid_to, target.valid_to).map_err(lifecycle)?;
            if ended.interval != claim.interval {
                closed.push(ClosedClaim {
                    record_id: ended.record_id.clone(),
                    claim_key: ended.claim_key.clone(),
                    before: claim.interval,
                    after: ended.interval,
                });
                self.set_claim(ended)?;
            }
        }
        Ok(closed)
    }

    /// Marks a claim (`DOC-5`). The caller chose it among those that are open at
    /// this revision.
    fn ask_for_review(&mut self, mark: &ReviewMark) -> Result<(), V::Error> {
        let Some(mut claim) = self.claim(&mark.record_id)? else {
            return Ok(());
        };
        claim.properties.extend([
            ("evidence_review_required".to_owned(), json!(true)),
            ("evidence_review_reason".to_owned(), json!(mark.reason)),
            ("evidence_review_refs".to_owned(), json!(mark.refs)),
        ]);
        self.set_claim(claim)
    }

    /// Stores `row` as it was settled, and closes what it supersedes.
    fn assert(&mut self, row: ClaimRow, resolution: &ClaimWriteResolution) -> Result<(), V::Error> {
        let existing = self.claim(&resolution.record_id)?;
        if existing.is_some() != resolution.existing {
            return Err(lifecycle(ClaimLifecycleError::FrozenIncarnationMismatch).into());
        }
        let row = settled_row(row, existing.as_ref(), resolution);
        let mut touched: Vec<_> = existing.into_iter().collect();
        for predecessor in &resolution.superseded_record_ids {
            touched.push(self.claim(predecessor)?.ok_or_else(|| {
                lifecycle(ClaimLifecycleError::FrozenPredecessorMissing(
                    predecessor.clone(),
                ))
            })?);
        }
        for changed in apply_claim_to_rows(&touched, &row, resolution) {
            self.set_claim(changed)?;
        }
        Ok(())
    }

    /// The claim as the write has left it so far.
    fn claim(&mut self, record_id: &str) -> Result<Option<ClaimRow>, V::Error> {
        match self.claims.get(record_id) {
            Some(change) => Ok(change.after.clone()),
            None => self.view.claim(record_id),
        }
    }

    fn set_claim(&mut self, claim: ClaimRow) -> Result<(), V::Error> {
        let ids = self.scopes.entry(scope(&claim)).or_default();
        ids.insert(claim.record_id.clone());
        if let Some(change) = self.claims.get_mut(&claim.record_id) {
            change.after = Some(claim);
            return Ok(());
        }
        let before = self.view.claim(&claim.record_id)?;
        let record_id = claim.record_id.clone();
        let after = Some(claim);
        self.claims.insert(record_id, Change { before, after });
        Ok(())
    }

    /// The claims with this subject and predicate, as the write has left them.
    /// No other claim can share a scope with one of them.
    fn history(&mut self, subject: &str, predicate: &str) -> Result<Vec<ClaimRow>, V::Error> {
        let mut history = self.view.claims_from(subject, predicate)?;
        history.retain(|claim| !self.claims.contains_key(&claim.record_id));
        let scope = (subject.to_owned(), predicate.to_owned());
        let ids = self.scopes.get(&scope).into_iter().flatten();
        let written = ids.filter_map(|id| self.claims.get(id)?.after.as_ref());
        history.extend(written.cloned());
        Ok(history)
    }

    /// `CLM-5` for the claims that can overlap a claim of this write.
    fn check_history(&mut self, subject: &str, predicate: &str) -> Result<(), V::Error> {
        let history = self.history(subject, predicate)?;
        validate_incarnation_history(&history, &default_singleton_predicates())
            .map_err(lifecycle)?;
        Ok(())
    }

    fn finish(self) -> Delta {
        Delta {
            entities: self
                .entities
                .into_values()
                .filter(Change::is_real)
                .collect(),
            claims: self.claims.into_values().filter(Change::is_real).collect(),
        }
    }
}

fn scope(claim: &ClaimRow) -> (String, String) {
    (claim.subject_key.clone(), claim.predicate.clone())
}

/// Whether a correction means `claim`, among those that it points at.
fn is_meant(target: &InvalidationOp, claim: &ClaimRow) -> bool {
    let fits = |asked: &Option<String>, has: &Option<String>| asked.is_none() || asked == has;
    let keys = &target.target_claim_keys;
    (keys.is_empty() || keys.contains(&claim.claim_key))
        && fits(&target.environment, &claim.environment)
        && fits(&target.subgraph, &claim.subgraph)
        && fits(&target.source_system, &claim.source_system)
        && fits(&target.source_ref, &claim.source_ref)
}

fn lifecycle(error: ClaimLifecycleError) -> StoreError {
    StoreError::Lifecycle(error.to_string())
}

/// Takes `changes` back in `undone`, which holds the changes of later commits.
fn undo<T: Clone>(
    undone: &mut BTreeMap<String, Change<T>>,
    changes: &[Change<T>],
    key: impl Fn(&T) -> &String,
) {
    for change in changes {
        let Some(record) = change.before.as_ref().or(change.after.as_ref()) else {
            continue;
        };
        undone
            .entry(key(record).clone())
            .or_insert_with(|| Change {
                before: change.after.clone(),
                after: None,
            })
            .after = change.before.clone();
    }
}

fn unchanged_since(unchanged: bool, record: &str) -> Result<(), StoreError> {
    if unchanged {
        return Ok(());
    }
    Err(conflict(format!("a later commit changed {record} again")))
}

fn conflict(message: String) -> StoreError {
    StoreError::Journal(JournalError::new(INVALID_JOURNAL, message))
}

fn patch<T>(
    change: &Change<T>,
    record: impl Fn(&T, bool) -> JournalRecord,
) -> Option<RestoreRecord> {
    let shown = change.before.as_ref().or(change.after.as_ref())?;
    let side = |one: &Option<T>| match one {
        Some(one) => record(one, true),
        None => record(shown, false),
    };
    Some(RestoreRecord {
        before: side(&change.before),
        after: side(&change.after),
    })
}

/// One changed record as the journal shows it: whole if it came or went, and
/// otherwise by the fields that differ.
pub fn record_change(patch: RestoreRecord) -> RecordChange {
    let RestoreRecord { before, after } = patch;
    let active = |record: &JournalRecord| record.fields.get("active") == Some(&Value::Bool(true));
    let mut change = RecordChange {
        record_id: after.record_id.clone(),
        logical_key: after.logical_key.clone(),
        kind: after.kind,
        action: String::new(),
        fields: Vec::new(),
        before_record: None,
        after_record: None,
    };
    match (active(&before), active(&after)) {
        (false, true) => {
            change.action = "create".to_owned();
            change.after_record = Some(after);
        }
        (true, false) => {
            change.action = "retire".to_owned();
            change.before_record = Some(before);
        }
        _ => {
            change.action = "patch".to_owned();
            change.fields = changed_fields(&before.fields, &after.fields);
        }
    }
    change
}

fn entity_record(pot_id: &PotId, entity: &GraphEntity, active: bool) -> JournalRecord {
    let labels: Vec<_> = entity.labels.iter().map(|one| one.spec().name).collect();
    JournalRecord {
        record_id: entity.record_id.clone(),
        pot_id: pot_id.0.clone(),
        logical_key: entity.key.0.clone(),
        kind: JournalRecordKind::Entity,
        fields: BTreeMap::from([
            ("active".to_owned(), json!(active)),
            ("labels".to_owned(), json!(labels)),
            ("properties".to_owned(), json!(entity.properties)),
        ]),
    }
}

fn claim_record(claim: &ClaimRow, active: bool) -> JournalRecord {
    let time = |time: Option<UtcMicros>| json!(time.map(UtcMicros::to_iso8601));
    let end = |key: &str| entity_record_id(&claim.pot_id, key);
    JournalRecord {
        record_id: claim.record_id.clone(),
        pot_id: claim.pot_id.clone(),
        logical_key: claim.claim_key.clone(),
        kind: JournalRecordKind::Claim,
        fields: BTreeMap::from([
            ("active".to_owned(), json!(active)),
            ("predicate".to_owned(), json!(claim.predicate)),
            ("subject_key".to_owned(), json!(claim.subject_key)),
            ("object_key".to_owned(), json!(claim.object_key)),
            // The records of its ends, as the graph explorer draws a claim.
            (
                "subject_record_id".to_owned(),
                json!(end(&claim.subject_key)),
            ),
            ("object_record_id".to_owned(), json!(end(&claim.object_key))),
            ("valid_at".to_owned(), time(claim.interval.valid_at)),
            ("invalid_at".to_owned(), time(claim.interval.invalid_at)),
            ("properties".to_owned(), json!(claim.properties)),
        ]),
    }
}

/// The stored form of one lowered claim.
fn claim_row(
    pot_id: &PotId,
    record_id: String,
    mutation_id: Option<&MutationId>,
    edge: &EdgeUpsert,
) -> Result<ClaimRow, StoreError> {
    let property = |field: &str| edge.properties.get(field);
    let text = |field: &str| property(field)?.as_str().map(str::to_owned);
    let time = |field: &str| match property(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => UtcMicros::parse_iso8601(text)
            .map(Some)
            .map_err(|error| StoreError::Validation(format!("{field}: {error}"))),
        Some(_) => Err(StoreError::Validation(format!("{field}: expected string"))),
    };
    let list = |field: &str| property(field).and_then(Value::as_array);

    let interval = ClaimInterval {
        valid_at: time("valid_at")?.or(time("valid_from")?),
        invalid_at: time("invalid_at")?,
        valid_until: time("valid_until")?,
    };
    interval.validate().map_err(lifecycle)?;
    let truth = text("truth").as_deref().and_then(TruthClass::from_str_opt);
    let subgraph = text("subgraph");
    let claim_key = text("claim_key").unwrap_or_else(|| {
        format!(
            "claim:{}:{}:{}:{}:{}",
            pot_id.as_str(),
            subgraph.as_deref().unwrap_or("memory"),
            edge.from_entity_key,
            edge.edge_type,
            edge.to_entity_key
        )
    });
    Ok(ClaimRow {
        record_id,
        claim_key,
        pot_id: pot_id.0.clone(),
        subgraph,
        subject_key: edge.from_entity_key.clone(),
        predicate: edge.edge_type.clone(),
        object_key: edge.to_entity_key.clone(),
        environment: text("environment"),
        source_system: text("source_system"),
        source_ref: text("source_ref"),
        fact: text("fact"),
        description: text("description"),
        truth,
        evidence_strength: text("evidence_strength")
            .as_deref()
            .and_then(EvidenceStrength::from_str_opt)
            .or_else(|| truth.map(TruthClass::evidence_strength))
            .unwrap_or(EvidenceStrength::Stated),
        confidence: property("confidence").and_then(Value::as_f64),
        mutation_id: mutation_id.map(|one| one.0.clone()),
        interval,
        observed_at: time("observed_at")?,
        retired: false,
        source_refs: list("source_refs")
            .into_iter()
            .flatten()
            .filter_map(|one| one.as_str().map(str::to_owned))
            .collect(),
        evidence: list("evidence").cloned().unwrap_or_default(),
        fact_embedding: None,
        properties: edge.properties.clone(),
    })
}
