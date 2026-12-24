//! Thread-safe in-memory reference oracle for `potpie-store-api`.
//!
//! Serves two roles:
//! 1. Fast, deterministic test double and runtime fallback with zero disk I/O.
//! 2. Differential reference oracle against which every persistent storage
//!    backend (LMDB, SQLite, redb, FalkorDB) is tested for exact parity.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Mutex, RwLock};

use potpie_core::claims::{ClaimRow, UtcMicros};
use potpie_core::inspection::{Overview, Walk, MAX_NODES};
use potpie_core::journal::{
    AccessLevel, CommitReceipt, JournalLimits, JournalState, ResourceGuard, RestoreMode,
    RestorePlan,
};
use potpie_core::ontology::EntityLabel;
use potpie_core::snapshot::{
    normalize_snapshot_v2, validate_snapshot_merge, SnapshotClaim, SnapshotEntity, SnapshotV2,
    SNAPSHOT_FORMAT_VERSION,
};
use potpie_store_api::delta::{ClaimView, Delta, GraphView};
use potpie_store_api::{
    AppliedMutation, ClaimFacts, ClaimQuery, ClaimQueryFilter, ClaimSummary, CommitDetail,
    CommitSummary, Embedder, EntityKey, Fingerprint, GraphAnalytics, GraphCounts, GraphEntity,
    GraphFreshness, GraphInspection, GraphJournal, GraphMutationDoor, GraphSlice, GraphSnapshot,
    InboxChange, InboxFilter, InboxItem, InboxRefusal, InboxStore, MutationExecutionLookup,
    MutationId, MutationReceipt, MutationResult, PlanId, PlanRecord, PlanStore, PotId,
    PreparedMutation, ProvenanceContext, ReserveOutcome, Revision, StoreError,
    StoredRollbackPreview, VectorIndex, WriteDisposition,
};
use roaring::RoaringBitmap;
use sha2::{Digest, Sha256};

#[derive(Debug, Clone)]
struct PotState {
    revision: Revision,
    entities: BTreeMap<String, GraphEntity>,
    claims: BTreeMap<String, ClaimRow>,
    receipts: BTreeMap<String, MutationReceipt>,
    journal: JournalState,
    commits: Vec<CommitReceipt>,
    /// What each of `commits` changed.
    deltas: Vec<Delta>,
    previews: BTreeMap<String, (StoredRollbackPreview, Delta)>,
    next_id: u64,
}

impl PotState {
    fn new(pot_id: &str) -> Self {
        Self {
            revision: Revision(0),
            entities: BTreeMap::new(),
            claims: BTreeMap::new(),
            receipts: BTreeMap::new(),
            journal: JournalState {
                pot_id: pot_id.to_string(),
                generation: "gen-1".to_string(),
                sequence: 0,
                head: None,
                coverage_start: 1,
                resource_generation: 0,
                resource_guard: None,
                rollback_enabled: true,
                limits: JournalLimits::default(),
            },
            commits: Vec::new(),
            deltas: Vec::new(),
            previews: BTreeMap::new(),
            next_id: 1,
        }
    }

    fn alloc_id(&mut self, prefix: &str) -> String {
        let id = self.next_id;
        self.next_id += 1;
        format!("{prefix}-{id}")
    }
}

/// Thread-safe in-memory implementation of the Potpie graph traits.
#[derive(Debug, Default)]
pub struct MemoryGraphStore {
    pots: RwLock<BTreeMap<String, PotState>>,
}

impl MemoryGraphStore {
    pub fn new() -> Self {
        Self::default()
    }

    fn with_pot_read<T, F>(&self, pot_id: &PotId, f: F) -> Result<T, StoreError>
    where
        F: FnOnce(Option<&PotState>) -> Result<T, StoreError>,
    {
        let guard = self
            .pots
            .read()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
        f(guard.get(pot_id.as_str()))
    }

    fn with_pot_write<T, F>(&self, pot_id: &PotId, f: F) -> Result<T, StoreError>
    where
        F: FnOnce(&mut PotState) -> Result<T, StoreError>,
    {
        let mut guard = self
            .pots
            .write()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
        let state = guard
            .entry(pot_id.0.clone())
            .or_insert_with(|| PotState::new(&pot_id.0));
        f(state)
    }
}

impl ClaimView for PotState {
    type Error = StoreError;

    fn claim(&mut self, record_id: &str) -> Result<Option<ClaimRow>, StoreError> {
        Ok(self.claims.get(record_id).cloned())
    }

    fn claims_from(&mut self, subject: &str, predicate: &str) -> Result<Vec<ClaimRow>, StoreError> {
        let claims = self.claims.values();
        let found = claims.filter(|one| one.subject_key == subject && one.predicate == predicate);
        Ok(found.cloned().collect())
    }

    fn claims_touching(&mut self, entity: &str) -> Result<Vec<ClaimRow>, StoreError> {
        let claims = self.claims.values();
        let found = claims.filter(|one| one.subject_key == entity || one.object_key == entity);
        Ok(found.cloned().collect())
    }
}

impl GraphView for PotState {
    fn entity(&mut self, key: &str) -> Result<Option<GraphEntity>, StoreError> {
        Ok(self.entities.get(key).cloned())
    }

    fn new_id(&mut self, prefix: &str) -> Result<String, StoreError> {
        Ok(self.alloc_id(prefix))
    }
}

/// Applies `delta`, moves the revision on and adds the commit to the journal.
fn commit(
    state: &mut PotState,
    delta: Delta,
    provenance: Option<&ProvenanceContext>,
    rollback_supported: bool,
    fingerprint: &str,
) -> String {
    for change in &delta.entities {
        match (&change.before, &change.after) {
            (_, Some(entity)) => {
                state.entities.insert(entity.key.0.clone(), entity.clone());
            }
            (Some(entity), None) => {
                state.entities.remove(&entity.key.0);
            }
            (None, None) => {}
        }
    }
    for change in &delta.claims {
        match (&change.before, &change.after) {
            (_, Some(claim)) => {
                state.claims.insert(claim.record_id.clone(), claim.clone());
            }
            (Some(claim), None) => {
                state.claims.remove(&claim.record_id);
            }
            (None, None) => {}
        }
    }
    state.revision.0 += 1;
    let receipt = delta.receipt(&state.journal, provenance, rollback_supported, fingerprint);
    let commit_id = receipt.commit_id.clone();
    state.journal.sequence = receipt.sequence;
    state.journal.head = Some(commit_id.clone());
    state.commits.push(receipt);
    state.deltas.push(delta);
    commit_id
}

impl GraphMutationDoor for MemoryGraphStore {
    fn current_version(&self, pot_id: &PotId) -> Result<Revision, StoreError> {
        self.with_pot_read(pot_id, |state| {
            Ok(state.map(|s| s.revision).unwrap_or(Revision(0)))
        })
    }

    fn lookup_execution(
        &self,
        pot_id: &PotId,
        mutation_id: &MutationId,
        batch_fingerprint: &Fingerprint,
    ) -> Result<MutationExecutionLookup, StoreError> {
        self.with_pot_read(pot_id, |state| {
            let Some(st) = state else {
                return Ok(MutationExecutionLookup::NotFound);
            };
            match st.receipts.get(mutation_id.as_str()) {
                None => Ok(MutationExecutionLookup::NotFound),
                Some(receipt) if &receipt.batch_fingerprint == batch_fingerprint => {
                    Ok(MutationExecutionLookup::Found(receipt.clone()))
                }
                Some(receipt) => Ok(MutationExecutionLookup::FingerprintMismatch {
                    expected: receipt.batch_fingerprint.clone(),
                    actual: batch_fingerprint.clone(),
                }),
            }
        })
    }

    fn compare_and_apply(
        &self,
        pot_id: &PotId,
        expected_version: Revision,
        prepared: &PreparedMutation,
        provenance: Option<&ProvenanceContext>,
    ) -> Result<AppliedMutation, StoreError> {
        self.with_pot_write(pot_id, |state| {
            // Step 1 (GraphWrite.tla): Check receipt BEFORE version check.
            if let Some(mid) = &prepared.mutation_id {
                if let Some(existing) = state.receipts.get(mid.as_str()) {
                    if existing.batch_fingerprint == prepared.batch_fingerprint {
                        return Ok(AppliedMutation {
                            disposition: WriteDisposition::Replayed,
                            revision: existing.revision,
                            result: existing.result.clone(),
                        });
                    }
                    return Err(StoreError::MutationExecutionReuse {
                        mutation_id: mid.0.clone(),
                    });
                }
            }

            // Step 2: Optimistic concurrency version check.
            if state.revision != expected_version {
                return Err(StoreError::VersionConflict {
                    expected: expected_version,
                    actual: state.revision,
                });
            }

            if !prepared.batch.has_work() {
                let result = MutationResult::default();
                if let Some(mid) = &prepared.mutation_id {
                    state.receipts.insert(
                        mid.0.clone(),
                        MutationReceipt {
                            pot_id: pot_id.clone(),
                            mutation_id: mid.clone(),
                            batch_fingerprint: prepared.batch_fingerprint.clone(),
                            revision: state.revision,
                            result: result.clone(),
                        },
                    );
                }
                return Ok(AppliedMutation {
                    disposition: WriteDisposition::Applied,
                    revision: state.revision,
                    result,
                });
            }

            let mutation_id = prepared.mutation_id.as_ref();
            let (delta, mut result) = Delta::of_batch(state, pot_id, mutation_id, &prepared.batch)?;
            let fingerprint = prepared.batch_fingerprint.as_str();
            result.commit_id = Some(commit(state, delta, provenance, true, fingerprint));
            if let Some(mid) = &prepared.mutation_id {
                state.receipts.insert(
                    mid.0.clone(),
                    MutationReceipt {
                        pot_id: pot_id.clone(),
                        mutation_id: mid.clone(),
                        batch_fingerprint: prepared.batch_fingerprint.clone(),
                        revision: state.revision,
                        result: result.clone(),
                    },
                );
            }

            Ok(AppliedMutation {
                disposition: WriteDisposition::Applied,
                revision: state.revision,
                result,
            })
        })
    }

    fn reset_pot(
        &self,
        pot_id: &PotId,
        mutation_id: Option<&MutationId>,
    ) -> Result<AppliedMutation, StoreError> {
        let reset_fp = Fingerprint::from("reset_pot");
        self.with_pot_write(pot_id, |state| {
            // JournalRestore.tla: ResetBlockedWhileGuardActive
            if let Some(guard) = &state.journal.resource_guard {
                return Err(StoreError::ResourceGuardActive {
                    operation_id: guard.operation_id.clone(),
                });
            }

            // Receipt check first.
            if let Some(mid) = mutation_id {
                if let Some(existing) = state.receipts.get(mid.as_str()) {
                    if existing.batch_fingerprint == reset_fp {
                        return Ok(AppliedMutation {
                            disposition: WriteDisposition::Replayed,
                            revision: existing.revision,
                            result: existing.result.clone(),
                        });
                    }
                    return Err(StoreError::MutationExecutionReuse {
                        mutation_id: mid.0.clone(),
                    });
                }
            }

            let entities = state.entities.values().cloned();
            let delta = Delta::removal(entities, state.claims.values().cloned());
            // Prior receipts are preserved (`ReceiptsNeverLost`).
            let result = MutationResult {
                commit_id: Some(commit(state, delta, None, false, reset_fp.as_str())),
                ..MutationResult::default()
            };

            if let Some(mid) = mutation_id {
                state.receipts.insert(
                    mid.0.clone(),
                    MutationReceipt {
                        pot_id: pot_id.clone(),
                        mutation_id: mid.clone(),
                        batch_fingerprint: reset_fp,
                        revision: state.revision,
                        result: result.clone(),
                    },
                );
            }

            Ok(AppliedMutation {
                disposition: WriteDisposition::Applied,
                revision: state.revision,
                result,
            })
        })
    }
}

impl ClaimQuery for MemoryGraphStore {
    fn find_claims(&self, filter: &ClaimQueryFilter) -> Result<Vec<ClaimRow>, StoreError> {
        let pot = PotId(filter.pot_id.clone());
        self.with_pot_read(&pot, |state| {
            let Some(st) = state else {
                return Ok(Vec::new());
            };
            let mut out: Vec<ClaimRow> = st
                .claims
                .values()
                .filter(|c| matches_filter(c, filter))
                .cloned()
                .collect();
            out.sort_by(|a, b| a.record_id.cmp(&b.record_id));
            if let Some(limit) = filter.limit {
                out.truncate(limit);
            }
            Ok(out)
        })
    }

    fn claims_by_id(
        &self,
        pot_id: &PotId,
        record_ids: &[String],
    ) -> Result<Vec<ClaimRow>, StoreError> {
        self.with_pot_read(pot_id, |state| {
            let claims = state.map(|state| &state.claims);
            let found = record_ids.iter().filter_map(|id| claims?.get(id).cloned());
            Ok(found.collect())
        })
    }

    fn entity_labels(
        &self,
        pot_id: &PotId,
        keys: &[EntityKey],
    ) -> Result<BTreeMap<EntityKey, Vec<EntityLabel>>, StoreError> {
        self.with_pot_read(pot_id, |state| {
            let mut out = BTreeMap::new();
            let Some(st) = state else {
                return Ok(out);
            };
            for key in keys {
                if let Some(ent) = st.entities.get(key.as_str()) {
                    out.insert(key.clone(), ent.labels.clone());
                }
            }
            Ok(out)
        })
    }

    fn entity_properties_many(
        &self,
        pot_id: &PotId,
        keys: &[EntityKey],
    ) -> Result<BTreeMap<EntityKey, BTreeMap<String, serde_json::Value>>, StoreError> {
        self.with_pot_read(pot_id, |state| {
            let mut out = BTreeMap::new();
            let Some(st) = state else {
                return Ok(out);
            };
            for key in keys {
                if let Some(ent) = st.entities.get(key.as_str()) {
                    out.insert(key.clone(), ent.properties.clone());
                }
            }
            Ok(out)
        })
    }
}

fn matches_filter(claim: &ClaimRow, filter: &ClaimQueryFilter) -> bool {
    if !filter.include_retired && claim.retired {
        return false;
    }
    if let Some(at) = filter.active_at {
        if !filter.include_invalidated && !claim.interval.is_active_at(at) {
            return false;
        }
    } else if !filter.include_invalidated && claim.interval.end().is_some() {
        return false;
    }
    if let Some(sub) = &filter.subgraph {
        if claim.subgraph.as_deref() != Some(sub.as_str()) {
            return false;
        }
    }
    if !filter.predicates.is_empty() && !filter.predicates.contains(&claim.predicate) {
        return false;
    }
    if !filter.subject_keys.is_empty() && !filter.subject_keys.contains(&claim.subject_key) {
        return false;
    }
    if !filter.object_keys.is_empty() && !filter.object_keys.contains(&claim.object_key) {
        return false;
    }
    if let Some(env) = &filter.environment {
        if claim.environment.as_deref() != Some(env.as_str()) {
            return false;
        }
    }
    true
}

impl GraphInspection for MemoryGraphStore {
    fn neighborhood(&self, pot_id: &PotId, walk: &Walk) -> Result<GraphSlice, StoreError> {
        self.with_pot_read(pot_id, |state| {
            let Some(st) = state.filter(|st| st.entities.contains_key(&walk.root)) else {
                return Ok(GraphSlice::default());
            };
            let mut returned = BTreeSet::new();
            let (keys, drawn) = walk.run(|frontier| {
                let touching = st.claims.values().filter(|claim| {
                    (walk.outward && frontier.contains(&claim.subject_key)
                        || walk.inward && frontier.contains(&claim.object_key))
                        && returned.insert(claim.record_id.as_str())
                });
                Ok::<_, StoreError>(touching.cloned().collect())
            })?;
            let entities = keys.iter().filter_map(|key| st.entities.get(key).cloned());
            Ok(GraphSlice::new(entities.collect(), drawn))
        })
    }

    fn overview(&self, pot_id: &PotId, view: &Overview) -> Result<GraphSlice, StoreError> {
        self.with_pot_read(pot_id, |state| {
            let Some(st) = state else {
                return Ok(GraphSlice::default());
            };
            let (last, first): (Vec<_>, Vec<_>) = st
                .entities
                .keys()
                .partition(|key| Overview::comes_last(key));
            let mut keys: Vec<&str> = first.into_iter().chain(last).map(String::as_str).collect();
            let cut = keys.len() > MAX_NODES;
            keys.truncate(MAX_NODES);
            let mut by_subject: BTreeMap<&str, Vec<&ClaimRow>> = BTreeMap::new();
            for claim in st.claims.values() {
                by_subject
                    .entry(&claim.subject_key)
                    .or_default()
                    .push(claim);
            }
            let mut drawn = view.run(&keys, |key| {
                let claims = by_subject.get(key).into_iter().flatten();
                Ok::<_, StoreError>(claims.map(|&claim| claim.clone()).collect())
            })?;
            drawn.truncated |= cut;
            let entities = keys.iter().map(|&key| st.entities[key].clone());
            Ok(GraphSlice::new(entities.collect(), drawn))
        })
    }

    fn slice(&self, filter: &ClaimQueryFilter) -> Result<GraphSlice, StoreError> {
        let claims = self.find_claims(filter)?;
        let pot = PotId(filter.pot_id.clone());
        self.with_pot_read(&pot, |state| {
            let Some(st) = state else {
                return Ok(GraphSlice::default());
            };
            let mut keys: BTreeSet<&str> = BTreeSet::new();
            for c in &claims {
                keys.insert(&c.subject_key);
                keys.insert(&c.object_key);
            }
            let entities = keys
                .into_iter()
                .filter_map(|k| st.entities.get(k).cloned())
                .collect();
            Ok(GraphSlice {
                entities,
                claims,
                truncated: false,
            })
        })
    }

    fn path(
        &self,
        pot_id: &PotId,
        from: &EntityKey,
        to: &EntityKey,
        max_depth: u8,
    ) -> Result<Option<GraphSlice>, StoreError> {
        self.with_pot_read(pot_id, |state| {
            let Some(st) = state else {
                return Ok(None);
            };
            if !st.entities.contains_key(from.as_str()) || !st.entities.contains_key(to.as_str()) {
                return Ok(None);
            }
            if from == to {
                return Ok(Some(GraphSlice {
                    entities: vec![st.entities[from.as_str()].clone()],
                    claims: vec![],
                    truncated: false,
                }));
            }

            let bound = max_depth.min(4);
            let mut visited: BTreeSet<String> = BTreeSet::new();
            let mut parent: BTreeMap<String, (String, String)> = BTreeMap::new();
            let mut queue: VecDeque<(String, u8)> = VecDeque::new();
            visited.insert(from.0.clone());
            queue.push_back((from.0.clone(), 0));

            let mut found = false;
            while let Some((curr, d)) = queue.pop_front() {
                if d >= bound {
                    continue;
                }
                for claim in st.claims.values() {
                    if claim.retired || claim.interval.end().is_some() {
                        continue;
                    }
                    let next_key = if claim.subject_key == curr {
                        Some(&claim.object_key)
                    } else if claim.object_key == curr {
                        Some(&claim.subject_key)
                    } else {
                        None
                    };
                    if let Some(nk) = next_key {
                        if visited.insert(nk.clone()) {
                            parent.insert(nk.clone(), (curr.clone(), claim.record_id.clone()));
                            if nk == to.as_str() {
                                found = true;
                                break;
                            }
                            queue.push_back((nk.clone(), d + 1));
                        }
                    }
                }
                if found {
                    break;
                }
            }

            if !found {
                return Ok(None);
            }

            let mut path_entities = Vec::new();
            let mut path_claims = Vec::new();
            let mut cursor = to.0.clone();
            if let Some(ent) = st.entities.get(&cursor) {
                path_entities.push(ent.clone());
            }
            while let Some((prev, claim_id)) = parent.get(&cursor) {
                if let Some(c) = st.claims.get(claim_id) {
                    path_claims.push(c.clone());
                }
                if let Some(ent) = st.entities.get(prev) {
                    path_entities.push(ent.clone());
                }
                cursor = prev.clone();
            }
            path_entities.reverse();
            path_claims.reverse();
            Ok(Some(GraphSlice {
                entities: path_entities,
                claims: path_claims,
                truncated: false,
            }))
        })
    }
}

impl GraphAnalytics for MemoryGraphStore {
    fn claim_summary(&self, pot_id: &PotId) -> Result<ClaimSummary, StoreError> {
        self.with_pot_read(pot_id, |state| {
            let claims = state.into_iter().flat_map(|state| state.claims.values());
            ClaimSummary::of(claims.map(|claim| {
                Ok(ClaimFacts {
                    subject_key: (&claim.subject_key).into(),
                    predicate: (&claim.predicate).into(),
                    object_key: (&claim.object_key).into(),
                    interval: claim.interval,
                    retired: claim.retired,
                })
            }))
        })
    }

    fn counts(&self, pot_id: &PotId) -> Result<GraphCounts, StoreError> {
        self.with_pot_read(pot_id, |state| {
            let Some(st) = state else {
                return Ok(GraphCounts::default());
            };
            let mut by_label: BTreeMap<String, usize> = BTreeMap::new();
            for ent in st.entities.values() {
                for lbl in &ent.labels {
                    *by_label.entry(lbl.spec().name.to_string()).or_insert(0) += 1;
                }
            }
            let mut by_pred: BTreeMap<String, usize> = BTreeMap::new();
            let mut active = 0usize;
            for c in st.claims.values() {
                *by_pred.entry(c.predicate.clone()).or_insert(0) += 1;
                if !c.retired && c.interval.end().is_none() {
                    active += 1;
                }
            }
            Ok(GraphCounts {
                entity_count: st.entities.len(),
                active_claim_count: active,
                total_claim_count: st.claims.len(),
                entities_by_label: by_label,
                claims_by_predicate: by_pred,
            })
        })
    }

    fn freshness(&self, pot_id: &PotId) -> Result<GraphFreshness, StoreError> {
        self.with_pot_read(pot_id, |state| {
            let Some(st) = state else {
                return Ok(GraphFreshness::default());
            };
            let mut oldest: Option<UtcMicros> = None;
            let mut newest: Option<UtcMicros> = None;
            let mut newest_obs: Option<UtcMicros> = None;
            for c in st.claims.values() {
                if !c.retired && c.interval.end().is_none() {
                    if let Some(v) = c.interval.valid_at {
                        oldest = Some(oldest.map_or(v, |o| o.min(v)));
                        newest = Some(newest.map_or(v, |n| n.max(v)));
                    }
                }
                if let Some(obs) = c.observed_at {
                    newest_obs = Some(newest_obs.map_or(obs, |n| n.max(obs)));
                }
            }
            Ok(GraphFreshness {
                revision: st.revision,
                oldest_active_claim: oldest,
                newest_active_claim: newest,
                newest_observed_at: newest_obs,
            })
        })
    }
}

fn state_to_snapshot_parts(state: &PotState) -> (Vec<SnapshotEntity>, Vec<SnapshotClaim>) {
    let mut entities: Vec<SnapshotEntity> = state
        .entities
        .values()
        .map(|e| {
            let mut props = e.properties.clone();
            props.insert(
                "record_id".into(),
                serde_json::Value::String(e.record_id.clone()),
            );
            let mut labels: Vec<String> =
                e.labels.iter().map(|l| l.spec().name.to_string()).collect();
            labels.sort();
            SnapshotEntity {
                key: e.key.0.clone(),
                labels,
                properties: props,
            }
        })
        .collect();
    entities.sort_by(|a, b| a.key.cmp(&b.key));

    let mut claims: Vec<SnapshotClaim> = state
        .claims
        .values()
        .filter(|c| !c.retired)
        .map(|c| SnapshotClaim {
            record_id: Some(c.record_id.clone()),
            claim_key: c.claim_key.clone(),
            predicate: c.predicate.clone(),
            subject_key: c.subject_key.clone(),
            object_key: c.object_key.clone(),
            source_system: c.source_system.clone(),
            source_ref: c.source_ref.clone(),
            fact: c.fact.clone(),
            subgraph: c.subgraph.clone(),
            truth: c.truth.map(|t| t.as_str().to_string()),
            description: c.description.clone(),
            environment: c.environment.clone(),
            mutation_id: c.mutation_id.clone(),
            graph_contract_version: None,
            ontology_version: None,
            valid_at: c.interval.valid_at.map(UtcMicros::to_iso8601),
            invalid_at: c.interval.invalid_at.map(UtcMicros::to_iso8601),
            observed_at: c.observed_at.map(UtcMicros::to_iso8601),
            valid_until: c.interval.valid_until.map(UtcMicros::to_iso8601),
            confidence: c.confidence,
            evidence_strength: c.evidence_strength.as_str().to_string(),
            source_refs: c.source_refs.clone(),
            evidence: c.evidence.clone(),
            fact_embedding: c.fact_embedding.clone(),
            properties: c.properties.clone(),
        })
        .collect();
    claims.sort_by(|a, b| {
        a.snapshot_identity()
            .unwrap_or_default()
            .cmp(&b.snapshot_identity().unwrap_or_default())
    });
    (entities, claims)
}

impl GraphSnapshot for MemoryGraphStore {
    fn export_snapshot(&self, pot_id: &PotId) -> Result<SnapshotV2, StoreError> {
        self.with_pot_read(pot_id, |state| {
            let Some(st) = state else {
                return Ok(SnapshotV2 {
                    format_version: SNAPSHOT_FORMAT_VERSION.to_string(),
                    pot_id: pot_id.0.clone(),
                    entities: Vec::new(),
                    claims: Vec::new(),
                });
            };
            let (entities, claims) = state_to_snapshot_parts(st);
            Ok(SnapshotV2 {
                format_version: SNAPSHOT_FORMAT_VERSION.to_string(),
                pot_id: pot_id.0.clone(),
                entities,
                claims,
            })
        })
    }

    fn import_snapshot(
        &self,
        pot_id: &PotId,
        snapshot: &SnapshotV2,
        expected_version: Revision,
    ) -> Result<AppliedMutation, StoreError> {
        let raw =
            serde_json::to_value(snapshot).map_err(|e| StoreError::Snapshot(e.to_string()))?;
        let normalized = normalize_snapshot_v2(&raw, pot_id.as_str())
            .map_err(|e| StoreError::Snapshot(e.to_string()))?;

        self.with_pot_write(pot_id, |state| {
            if state.revision != expected_version {
                return Err(StoreError::VersionConflict {
                    expected: expected_version,
                    actual: state.revision,
                });
            }

            let (existing_entities, existing_claims) = state_to_snapshot_parts(state);
            validate_snapshot_merge(&existing_entities, &existing_claims, &normalized)
                .map_err(|e| StoreError::Snapshot(e.to_string()))?;

            let (delta, mut result) = Delta::of_snapshot(state, pot_id, &normalized)?;
            result.commit_id = Some(commit(state, delta, None, true, "snapshot-import"));
            Ok(AppliedMutation {
                disposition: WriteDisposition::Applied,
                revision: state.revision,
                result,
            })
        })
    }
}

impl GraphJournal for MemoryGraphStore {
    fn journal_status(&self, pot_id: &PotId) -> Result<JournalState, StoreError> {
        self.with_pot_read(pot_id, |state| {
            Ok(state
                .map(|s| s.journal.clone())
                .unwrap_or_else(|| PotState::new(&pot_id.0).journal))
        })
    }

    fn set_rollback_enabled(&self, pot_id: &PotId, enabled: bool) -> Result<(), StoreError> {
        self.with_pot_write(pot_id, |state| {
            state.journal.rollback_enabled = enabled;
            Ok(())
        })
    }

    fn set_resource_guard(
        &self,
        pot_id: &PotId,
        guard: Option<ResourceGuard>,
    ) -> Result<(), StoreError> {
        self.with_pot_write(pot_id, |state| {
            state.journal.resource_guard = guard;
            Ok(())
        })
    }

    fn list_commits(&self, pot_id: &PotId, limit: usize) -> Result<Vec<CommitSummary>, StoreError> {
        self.with_pot_read(pot_id, |state| {
            let Some(st) = state else {
                return Ok(Vec::new());
            };
            let out = st
                .commits
                .iter()
                .rev()
                .take(limit)
                .map(|c| CommitSummary {
                    commit_id: c.commit_id.clone(),
                    sequence: c.sequence,
                    parent_commit_id: c.parent_commit_id.clone(),
                    committed_at: c.committed_at,
                    actor: c.actor.clone(),
                    message: c.message.clone(),
                    origin: c.origin.clone(),
                    rollback_supported: c.rollback_supported,
                })
                .collect();
            Ok(out)
        })
    }

    fn get_commit(
        &self,
        pot_id: &PotId,
        commit_id: &str,
    ) -> Result<Option<CommitDetail>, StoreError> {
        self.with_pot_read(pot_id, |state| {
            let Some(st) = state else {
                return Ok(None);
            };
            Ok(st
                .commits
                .iter()
                .find(|c| c.commit_id == commit_id)
                .cloned()
                .map(|receipt| CommitDetail { receipt }))
        })
    }

    fn create_restore_preview(
        &self,
        pot_id: &PotId,
        target_commit_id: &str,
        mode: RestoreMode,
    ) -> Result<StoredRollbackPreview, StoreError> {
        self.with_pot_write(pot_id, |state| {
            if !state.journal.rollback_enabled {
                return Err(StoreError::RollbackDisabled {
                    pot_id: pot_id.0.clone(),
                });
            }
            if let Some(guard) = &state.journal.resource_guard {
                return Err(StoreError::ResourceGuardActive {
                    operation_id: guard.operation_id.clone(),
                });
            }
            let expected_head = state
                .journal
                .head
                .clone()
                .ok_or_else(|| StoreError::NotFound("journal has no head commit".into()))?;

            let target_idx = state
                .commits
                .iter()
                .position(|c| c.commit_id == target_commit_id)
                .ok_or_else(|| StoreError::NotFound(format!("commit {target_commit_id}")))?;

            let selected = match mode {
                RestoreMode::Revert if target_commit_id != expected_head => {
                    return Err(StoreError::Journal(
                        "revert currently requires HEAD commit; use rollback for ancestors".into(),
                    ));
                }
                RestoreMode::Revert => target_idx..target_idx + 1,
                RestoreMode::Rollback => target_idx + 1..state.commits.len(),
            };
            let commits = &state.commits[selected.clone()];
            if let Some(barrier) = commits.iter().find(|one| !one.can_undo()) {
                return Err(StoreError::Journal(format!(
                    "non-revertible barrier: {}",
                    barrier.commit_id
                )));
            }
            let selected_ids = commits.iter().map(|one| one.commit_id.clone()).collect();
            let undone = state.deltas[selected].to_vec();
            let delta = Delta::undoing(state, &undone)?;
            let plan = RestorePlan::new(
                pot_id.0.clone(),
                state.journal.generation.clone(),
                state.journal.resource_generation,
                expected_head,
                delta.patches(pot_id),
                selected_ids,
                AccessLevel::Write,
                mode,
                target_commit_id.to_string(),
                state.journal.limits,
            )
            .map_err(|e| StoreError::Journal(e.to_string()))?;

            let preview_id = state.alloc_id("preview");
            let stored = StoredRollbackPreview {
                preview_id: preview_id.clone(),
                plan,
            };
            state.previews.insert(preview_id, (stored.clone(), delta));
            Ok(stored)
        })
    }

    fn apply_restore_preview(
        &self,
        pot_id: &PotId,
        preview_id: &str,
    ) -> Result<AppliedMutation, StoreError> {
        self.with_pot_write(pot_id, |state| {
            if !state.journal.rollback_enabled {
                return Err(StoreError::RollbackDisabled {
                    pot_id: pot_id.0.clone(),
                });
            }
            if let Some(guard) = &state.journal.resource_guard {
                return Err(StoreError::ResourceGuardActive {
                    operation_id: guard.operation_id.clone(),
                });
            }
            let (preview, delta) = state
                .previews
                .get(preview_id)
                .cloned()
                .ok_or_else(|| StoreError::NotFound(format!("preview {preview_id}")))?;

            // JournalRestore.tla: RestoreMatchesHeadAndHash
            if state.journal.head.as_deref() != Some(preview.plan.expected_head.as_str())
                || !preview.plan.verify_inverse_hash()
            {
                return Err(StoreError::PreviewStale {
                    preview_id: preview_id.to_string(),
                });
            }

            let result = MutationResult {
                entities_written: delta.entities.len(),
                claims_written: delta.claims.len(),
                claims_closed: 0,
                commit_id: Some(commit(state, delta, None, true, &preview.plan.inverse_hash)),
            };
            // The preview stays, so that applying it again reports `PreviewStale`
            // and not `NotFound`.
            Ok(AppliedMutation {
                disposition: WriteDisposition::Applied,
                revision: state.revision,
                result,
            })
        })
    }
}

// ---------------------------------------------------------------------------
// MemoryPlanStore (IdempotencyKeyV2.tla reference oracle)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
pub struct MemoryPlanStore {
    /// Keyed by `(pot_id, plan_id)`.
    plans: RwLock<BTreeMap<(String, String), PlanRecord>>,
}

impl MemoryPlanStore {
    pub fn new() -> Self {
        Self::default()
    }
}

impl PlanStore for MemoryPlanStore {
    fn get(&self, pot_id: &PotId, plan_id: &PlanId) -> Result<Option<PlanRecord>, StoreError> {
        let guard = self
            .plans
            .read()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
        Ok(guard.get(&(pot_id.0.clone(), plan_id.0.clone())).cloned())
    }

    fn list(&self, pot_id: &PotId) -> Result<Vec<PlanRecord>, StoreError> {
        let guard = self
            .plans
            .read()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
        Ok(guard
            .iter()
            .filter(|((p, _), _)| p == pot_id.as_str())
            .map(|(_, r)| r.clone())
            .collect())
    }

    fn save(&self, record: &PlanRecord) -> Result<(), StoreError> {
        let mut guard = self
            .plans
            .write()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
        guard.insert(
            (record.pot_id.0.clone(), record.plan_id.0.clone()),
            record.clone(),
        );
        Ok(())
    }

    fn compare_and_set(
        &self,
        expected: &PlanRecord,
        replacement: &PlanRecord,
    ) -> Result<bool, StoreError> {
        let mut guard = self
            .plans
            .write()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
        let key = (expected.pot_id.0.clone(), expected.plan_id.0.clone());
        match guard.get(&key) {
            Some(curr) if curr == expected => {
                guard.insert(key, replacement.clone());
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn get_reservation(
        &self,
        pot_id: &PotId,
        idempotency_key: &str,
    ) -> Result<Option<PlanRecord>, StoreError> {
        let guard = self
            .plans
            .read()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
        Ok(guard
            .values()
            .find(|r| {
                r.pot_id == *pot_id
                    && r.reserves_idempotency
                    && r.idempotency_key.as_deref() == Some(idempotency_key)
            })
            .cloned())
    }

    fn reserve_idempotency(
        &self,
        record: &PlanRecord,
        idempotency_key: &str,
        request_fingerprint: &Fingerprint,
        retire_failed_owner: bool,
    ) -> Result<ReserveOutcome, StoreError> {
        let mut guard = self
            .plans
            .write()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;

        // Find current owner of (pot_id, idempotency_key) inside single write lock.
        let existing_key = guard
            .iter()
            .find(|(_, r)| {
                r.pot_id == record.pot_id
                    && r.reserves_idempotency
                    && r.idempotency_key.as_deref() == Some(idempotency_key)
            })
            .map(|(k, _)| k.clone());

        if let Some(owner_key) = existing_key {
            let owner = guard[&owner_key].clone();
            if owner.request_fingerprint != *request_fingerprint {
                return Err(StoreError::IdempotencyConflict {
                    key: idempotency_key.to_string(),
                });
            }
            // IdempotencyKeyV2.tla: atomic retirement of failed, never-applied owner.
            if retire_failed_owner
                && owner.status.is_retirable_failure()
                && owner.committed_revision.is_none()
            {
                let mut demoted = owner;
                demoted.reserves_idempotency = false;
                guard.insert(owner_key, demoted);
            } else {
                return Ok(ReserveOutcome::ExistingOwner(owner));
            }
        }

        let mut new_owner = record.clone();
        new_owner.idempotency_key = Some(idempotency_key.to_string());
        new_owner.request_fingerprint = request_fingerprint.clone();
        new_owner.reserves_idempotency = true;
        guard.insert(
            (new_owner.pot_id.0.clone(), new_owner.plan_id.0.clone()),
            new_owner.clone(),
        );
        Ok(ReserveOutcome::Reserved(new_owner))
    }
}

// ---------------------------------------------------------------------------
// MemoryVectorIndex (Exact pre-filtered cosine similarity reference oracle)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
pub struct MemoryVectorIndex {
    vectors: RwLock<BTreeMap<String, BTreeMap<u32, Vec<f32>>>>,
    bindings: RwLock<BTreeMap<String, (String, usize)>>,
}

impl MemoryVectorIndex {
    pub fn new() -> Self {
        Self::default()
    }
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 || !denom.is_finite() {
        0.0
    } else {
        (dot / denom) as f32
    }
}

impl VectorIndex for MemoryVectorIndex {
    fn check_or_bind_embedder(
        &self,
        pot_id: &PotId,
        embedder_id: &str,
        dims: usize,
    ) -> Result<(), StoreError> {
        let mut guard = self
            .bindings
            .write()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
        if let Some((existing_id, existing_dims)) = guard.get(pot_id.as_str()) {
            if existing_id != embedder_id || *existing_dims != dims {
                return Err(StoreError::EmbedderMismatch {
                    expected: format!("{existing_id} ({existing_dims}d)"),
                    actual: format!("{embedder_id} ({dims}d)"),
                });
            }
            return Ok(());
        }
        guard.insert(pot_id.0.clone(), (embedder_id.to_string(), dims));
        Ok(())
    }

    fn bound_embedder(&self, pot_id: &PotId) -> Result<Option<(String, usize)>, StoreError> {
        let guard = self
            .bindings
            .read()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
        Ok(guard.get(pot_id.as_str()).cloned())
    }

    fn clear_pot(&self, pot_id: &PotId) -> Result<(), StoreError> {
        if let Ok(mut g) = self.vectors.write() {
            g.remove(pot_id.as_str());
        }
        if let Ok(mut g) = self.bindings.write() {
            g.remove(pot_id.as_str());
        }
        Ok(())
    }

    fn upsert(&self, pot_id: &PotId, id: u32, vector: &[f32]) -> Result<(), StoreError> {
        let mut guard = self
            .vectors
            .write()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
        guard
            .entry(pot_id.0.clone())
            .or_default()
            .insert(id, vector.to_vec());
        Ok(())
    }

    fn remove(&self, pot_id: &PotId, id: u32) -> Result<(), StoreError> {
        let mut guard = self
            .vectors
            .write()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
        if let Some(map) = guard.get_mut(pot_id.as_str()) {
            map.remove(&id);
        }
        Ok(())
    }

    fn search_filtered(
        &self,
        pot_id: &PotId,
        query: &[f32],
        candidates: &RoaringBitmap,
        k: usize,
    ) -> Result<Vec<(u32, f32)>, StoreError> {
        if k == 0 || candidates.is_empty() {
            return Ok(Vec::new());
        }
        let guard = self
            .vectors
            .read()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
        let Some(map) = guard.get(pot_id.as_str()) else {
            return Ok(Vec::new());
        };
        let mut scored: Vec<(u32, f32)> = candidates
            .iter()
            .filter_map(|id| map.get(&id).map(|vec| (id, cosine_similarity(query, vec))))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(k);
        Ok(scored)
    }
}

// ---------------------------------------------------------------------------
// HashEmbedder (C6 built-in zero-dependency deterministic embedder)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct HashEmbedder {
    dims: usize,
    id: String,
}

impl HashEmbedder {
    pub fn new(dims: usize) -> Self {
        let d = dims.max(8);
        Self {
            dims: d,
            id: format!("hash:v1:{d}"),
        }
    }
}

impl Default for HashEmbedder {
    fn default() -> Self {
        Self::new(384)
    }
}

impl Embedder for HashEmbedder {
    fn embedder_id(&self) -> &str {
        &self.id
    }

    fn dimensions(&self) -> usize {
        self.dims
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, StoreError> {
        let mut vec = vec![0.0_f32; self.dims];
        for token in text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
        {
            let lower = token.to_ascii_lowercase();
            let digest = Sha256::digest(lower.as_bytes());
            let bucket = u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]) as usize
                % self.dims;
            let sign = if (digest[4] & 1) == 0 {
                1.0_f32
            } else {
                -1.0_f32
            };
            vec[bucket] += sign;
        }
        let norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in &mut vec {
                *v /= norm;
            }
        }
        Ok(vec)
    }
}

// ---------------------------------------------------------------------------
// MemoryInboxStore (Graph V2 inbox staging oracle)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
pub struct MemoryInboxStore {
    /// Items by pot and item ID.
    items: Mutex<BTreeMap<(String, String), InboxItem>>,
}

impl MemoryInboxStore {
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> Result<InboxItems<'_>, StoreError> {
        self.items
            .lock()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))
    }
}

type InboxItems<'a> = std::sync::MutexGuard<'a, BTreeMap<(String, String), InboxItem>>;

fn inbox_key(pot_id: &PotId, item_id: &str) -> (String, String) {
    (pot_id.0.clone(), item_id.to_owned())
}

impl InboxStore for MemoryInboxStore {
    fn add_inbox_item(&self, item: &InboxItem) -> Result<(), StoreError> {
        let mut items = self.lock()?;
        let key = inbox_key(&item.pot_id, &item.item_id);
        if items.contains_key(&key) {
            return Err(StoreError::Validation(format!(
                "inbox item '{}' already exists",
                item.item_id
            )));
        }
        items.insert(key, item.clone());
        Ok(())
    }

    fn get_inbox_item(
        &self,
        pot_id: &PotId,
        item_id: &str,
    ) -> Result<Option<InboxItem>, StoreError> {
        Ok(self.lock()?.get(&inbox_key(pot_id, item_id)).cloned())
    }

    fn list_inbox_items(
        &self,
        pot_id: &PotId,
        filter: &InboxFilter,
        limit: usize,
    ) -> Result<Vec<InboxItem>, StoreError> {
        let found = self
            .lock()?
            .values()
            .filter(|item| item.pot_id == *pot_id && filter.matches(item))
            .cloned()
            .collect();
        Ok(InboxFilter::newest(found, limit))
    }

    fn change_inbox_item(
        &self,
        pot_id: &PotId,
        item_id: &str,
        change: &InboxChange,
    ) -> Result<Option<(InboxItem, Option<InboxRefusal>)>, StoreError> {
        let mut items = self.lock()?;
        Ok(items.get_mut(&inbox_key(pot_id, item_id)).map(|item| {
            let refusal = item.apply(change);
            (item.clone(), refusal)
        }))
    }
}

// ---------------------------------------------------------------------------
// MemoryResourceStore (Hybrid lexical + dense reference oracle)
// ---------------------------------------------------------------------------

/// One embedded chunk window: `(pot_id, slug, chunk_id, window_idx)`.
type WindowKey = (String, String, String, usize);

/// Fused score with the lexical and semantic ranks that produced it.
type FusedRank = (f64, Option<usize>, Option<usize>);

#[derive(Debug, Default)]
pub struct MemoryResourceStore {
    docs: RwLock<BTreeMap<(String, String), potpie_store_api::ResourceDocument>>,
    windows: RwLock<BTreeMap<WindowKey, Vec<f32>>>,
    embedder_ids: RwLock<BTreeMap<String, String>>,
}

impl MemoryResourceStore {
    pub fn new() -> Self {
        Self::default()
    }

    fn index_doc_windows(
        &self,
        doc: &potpie_store_api::ResourceDocument,
        embedder: Option<&dyn Embedder>,
    ) -> Result<(), StoreError> {
        use potpie_core::fts::{
            split_embedding_windows, EMBED_WINDOW_CHARS, EMBED_WINDOW_OVERLAP_CHARS,
        };
        let Some(emb) = embedder else {
            return Ok(());
        };
        {
            let mut eids = self
                .embedder_ids
                .write()
                .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
            if let Some(existing) = eids.get(doc.pot_id.as_str()) {
                if existing != emb.embedder_id() {
                    return Err(StoreError::EmbedderMismatch {
                        expected: existing.clone(),
                        actual: emb.embedder_id().to_string(),
                    });
                }
            } else {
                eids.insert(doc.pot_id.0.clone(), emb.embedder_id().to_string());
            }
        }
        let mut wguard = self
            .windows
            .write()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
        wguard.retain(|(p, s, _, _), _| !(p == doc.pot_id.as_str() && s == &doc.slug));
        for ch in &doc.chunks {
            let text = match &ch.heading {
                Some(h) if !h.is_empty() => format!("{h}\n{}", ch.body),
                _ => ch.body.clone(),
            };
            let wins =
                split_embedding_windows(&text, EMBED_WINDOW_CHARS, EMBED_WINDOW_OVERLAP_CHARS);
            for (idx, win) in wins.into_iter().enumerate() {
                let vec = emb.embed(&win)?;
                wguard.insert(
                    (
                        doc.pot_id.0.clone(),
                        doc.slug.clone(),
                        ch.chunk_id.clone(),
                        idx,
                    ),
                    vec,
                );
            }
        }
        Ok(())
    }
}

impl potpie_store_api::ResourceStore for MemoryResourceStore {
    fn import_resource(
        &self,
        doc: potpie_store_api::ResourceDocument,
        embedder: Option<&dyn Embedder>,
    ) -> Result<potpie_store_api::ResourceSummary, StoreError> {
        let summary = potpie_store_api::ResourceSummary {
            pot_id: doc.pot_id.clone(),
            slug: doc.slug.clone(),
            title: doc.title.clone(),
            source_kind: doc.source_kind.clone(),
            source_ref: doc.source_ref.clone(),
            imported_at: doc.imported_at,
            chunk_count: doc.chunks.len(),
        };
        {
            let mut guard = self
                .docs
                .write()
                .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
            guard.insert((doc.pot_id.0.clone(), doc.slug.clone()), doc.clone());
        }
        self.index_doc_windows(&doc, embedder)?;
        Ok(summary)
    }

    fn get_resource(
        &self,
        pot_id: &PotId,
        slug: &str,
    ) -> Result<Option<potpie_store_api::ResourceDocument>, StoreError> {
        let guard = self
            .docs
            .read()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
        Ok(guard.get(&(pot_id.0.clone(), slug.to_string())).cloned())
    }

    fn list_resources(
        &self,
        pot_id: &PotId,
    ) -> Result<Vec<potpie_store_api::ResourceSummary>, StoreError> {
        let guard = self
            .docs
            .read()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
        Ok(guard
            .iter()
            .filter(|((p, _), _)| p == pot_id.as_str())
            .map(|(_, d)| potpie_store_api::ResourceSummary {
                pot_id: d.pot_id.clone(),
                slug: d.slug.clone(),
                title: d.title.clone(),
                source_kind: d.source_kind.clone(),
                source_ref: d.source_ref.clone(),
                imported_at: d.imported_at,
                chunk_count: d.chunks.len(),
            })
            .collect())
    }

    fn remove_resource(&self, pot_id: &PotId, slug: &str) -> Result<bool, StoreError> {
        let removed = {
            let mut guard = self
                .docs
                .write()
                .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
            guard
                .remove(&(pot_id.0.clone(), slug.to_string()))
                .is_some()
        };
        if removed {
            if let Ok(mut wguard) = self.windows.write() {
                wguard.retain(|(p, s, _, _), _| !(p == pot_id.as_str() && s == slug));
            }
        }
        Ok(removed)
    }
}

impl potpie_store_api::ResourceIndex for MemoryResourceStore {
    fn resource_index_status(
        &self,
        pot_id: &PotId,
    ) -> Result<potpie_store_api::ResourceIndexStatus, StoreError> {
        let dguard = self
            .docs
            .read()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
        let mut doc_count = 0usize;
        let mut chunk_count = 0usize;
        for ((p, _), d) in dguard.iter() {
            if p == pot_id.as_str() {
                doc_count += 1;
                chunk_count += d.chunks.len();
            }
        }
        let wguard = self
            .windows
            .read()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
        let indexed_windows = wguard
            .keys()
            .filter(|(p, _, _, _)| p == pot_id.as_str())
            .count();
        let embedder_id = self
            .embedder_ids
            .read()
            .ok()
            .and_then(|g| g.get(pot_id.as_str()).cloned());
        Ok(potpie_store_api::ResourceIndexStatus {
            pot_id: pot_id.clone(),
            backend: "memory".to_string(),
            document_count: doc_count,
            chunk_count,
            indexed_windows,
            pending_windows: 0,
            embedder_id,
        })
    }

    fn build_resource_index(
        &self,
        pot_id: &PotId,
        embedder: Option<&dyn Embedder>,
    ) -> Result<potpie_store_api::ResourceIndexStatus, StoreError> {
        let docs: Vec<_> = {
            let guard = self
                .docs
                .read()
                .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
            guard
                .iter()
                .filter(|((p, _), _)| p == pot_id.as_str())
                .map(|(_, d)| d.clone())
                .collect()
        };
        for d in &docs {
            self.index_doc_windows(d, embedder)?;
        }
        self.resource_index_status(pot_id)
    }

    fn rebuild_resource_index(
        &self,
        pot_id: &PotId,
        embedder: Option<&dyn Embedder>,
    ) -> Result<potpie_store_api::ResourceIndexStatus, StoreError> {
        if let Ok(mut wguard) = self.windows.write() {
            wguard.retain(|(p, _, _, _), _| p != pot_id.as_str());
        }
        if let Ok(mut eids) = self.embedder_ids.write() {
            eids.remove(pot_id.as_str());
        }
        self.build_resource_index(pot_id, embedder)
    }

    fn search_resources(
        &self,
        pot_id: &PotId,
        query: &str,
        embedder: Option<&dyn Embedder>,
        limit: usize,
    ) -> Result<Vec<potpie_store_api::ResourceHit>, StoreError> {
        use potpie_core::fts::tokenize_fts_query;
        use potpie_core::ranking::RRF_K;

        let q_tokens: Vec<String> = tokenize_fts_query(query)
            .into_iter()
            .map(|t| t.to_ascii_lowercase())
            .collect();
        if q_tokens.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }

        let dguard = self
            .docs
            .read()
            .map_err(|_| StoreError::Internal("poisoned lock".into()))?;

        // Lexical arm
        let mut lex_scores: Vec<((String, String), f64)> = Vec::new();
        let mut chunk_meta: BTreeMap<(String, String), (String, Option<String>, String)> =
            BTreeMap::new();
        for ((p, slug), d) in dguard.iter() {
            if p != pot_id.as_str() {
                continue;
            }
            for ch in &d.chunks {
                let hay = format!(
                    "{} {} {}",
                    d.title,
                    ch.heading.as_deref().unwrap_or(""),
                    ch.body
                )
                .to_ascii_lowercase();
                let hits = q_tokens.iter().filter(|t| hay.contains(t.as_str())).count();
                chunk_meta.insert(
                    (slug.clone(), ch.chunk_id.clone()),
                    (d.title.clone(), ch.heading.clone(), ch.body.clone()),
                );
                if hits > 0 {
                    lex_scores.push(((slug.clone(), ch.chunk_id.clone()), hits as f64));
                }
            }
        }
        lex_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // Semantic arm (best window per chunk)
        let mut sem_best: BTreeMap<(String, String), f32> = BTreeMap::new();
        if let Some(emb) = embedder {
            let qvec = emb.embed(query)?;
            let wguard = self
                .windows
                .read()
                .map_err(|_| StoreError::Internal("poisoned lock".into()))?;
            for ((p, slug, cid, _), vec) in wguard.iter() {
                if p != pot_id.as_str() {
                    continue;
                }
                let sim = cosine_similarity(&qvec, vec);
                let key = (slug.clone(), cid.clone());
                sem_best
                    .entry(key)
                    .and_modify(|s| {
                        if sim > *s {
                            *s = sim;
                        }
                    })
                    .or_insert(sim);
            }
        }
        let mut sem_scores: Vec<((String, String), f32)> = sem_best.into_iter().collect();
        sem_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // RRF fusion
        let mut fused: BTreeMap<(String, String), FusedRank> = BTreeMap::new();
        for (idx, (k, _)) in lex_scores.iter().enumerate() {
            let entry = fused.entry(k.clone()).or_insert((0.0, None, None));
            entry.0 += 1.0 / ((RRF_K + idx + 1) as f64);
            entry.1 = Some(idx + 1);
        }
        for (idx, (k, sim)) in sem_scores.iter().enumerate() {
            if *sim <= 0.0 {
                continue;
            }
            let entry = fused.entry(k.clone()).or_insert((0.0, None, None));
            entry.0 += 1.0 / ((RRF_K + idx + 1) as f64);
            entry.2 = Some(idx + 1);
        }

        let mut ranked: Vec<_> = fused.into_iter().collect();
        ranked.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(limit);

        let mut out = Vec::with_capacity(ranked.len());
        for ((slug, cid), (score, lrank, srank)) in ranked {
            if let Some((title, heading, body)) = chunk_meta.get(&(slug.clone(), cid.clone())) {
                let snippet: String = body.chars().take(240).collect();
                out.push(potpie_store_api::ResourceHit {
                    pot_id: pot_id.clone(),
                    doc_slug: slug,
                    doc_title: title.clone(),
                    chunk_id: cid,
                    heading: heading.clone(),
                    snippet,
                    score,
                    lexical_rank: lrank,
                    semantic_rank: srank,
                });
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use potpie_store_api::conformance;

    #[test]
    fn memory_graph_passes_mutation_door_conformance() {
        let store = MemoryGraphStore::new();
        conformance::verify_mutation_door_contract(&store);
        conformance::verify_settled_write_contract(&store);
    }

    #[test]
    fn memory_plan_store_passes_idempotency_v2_conformance() {
        let plans = MemoryPlanStore::new();
        conformance::verify_plan_store_idempotency_v2(&plans);
    }

    #[test]
    fn memory_graph_passes_snapshot_and_query_conformance() {
        let store = MemoryGraphStore::new();
        conformance::verify_snapshot_and_query_contract(&store);
    }

    #[test]
    fn memory_graph_passes_journal_restore_conformance() {
        let store = MemoryGraphStore::new();
        conformance::verify_journal_restore_contract(&store);
    }

    #[test]
    fn memory_vector_index_passes_conformance() {
        let idx = MemoryVectorIndex::new();
        conformance::verify_vector_index_contract(&idx);
    }

    #[test]
    fn memory_inspection_passes_conformance() {
        conformance::verify_inspection_contract(&MemoryGraphStore::new());
    }

    #[test]
    fn memory_inbox_store_passes_conformance() {
        let inbox = MemoryInboxStore::new();
        conformance::verify_inbox_store_contract(&inbox);
    }

    #[test]
    fn memory_resource_store_passes_conformance() {
        let res = MemoryResourceStore::new();
        let emb = HashEmbedder::default();
        conformance::verify_resource_store_and_index_contract(&res, &emb);
    }

    #[test]
    fn hash_embedder_is_deterministic_and_unit_normalized() {
        let embedder = HashEmbedder::default();
        let v1 = embedder.embed("checkout service latency spike").unwrap();
        let v2 = embedder.embed("Checkout Service Latency Spike!").unwrap();
        assert_eq!(v1.len(), 384);
        assert_eq!(v1, v2);
        let norm: f32 = v1.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }
}
