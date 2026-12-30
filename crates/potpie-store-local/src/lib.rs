//! The local stores: one LMDB environment for each pot, with its claim vectors
//! in files beside it, and SQLite for documents.
//!
//! Several processes can use one home. `spec/rust-port/core-invariants.md`
//! section 22 has the rules for that.
//!
//! **Owns:** the LMDB graph, plans and receipts, SQLite resources and durable
//! vector files.
//!
//! **May depend on:** `potpie-core` and `potpie-store`.
//!
//! **Must never touch:** a server driver, model inference or access policy.
//!
//! # Inspect a new store in a temporary directory
//!
//! Use the same root and pot ID for both backends. The graph revision starts
//! at zero. Reading the document list does not advance it.
//!
//! ```
//! use potpie_store::{GraphMutationDoor, PotId, ResourceStore, Revision};
//! use potpie_store_local::{LmdbStore, SqliteResourceStore};
//!
//! let root = tempfile::tempdir()?;
//! let graph = LmdbStore::open(root.path(), Default::default())?;
//! let docs = SqliteResourceStore::open(root.path(), Default::default())?;
//! let pot = PotId("demo".into());
//! assert!(docs.documents(&pot)?.is_empty());
//! assert_eq!(graph.current_version(&pot)?, Revision(0));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod adopt;
mod codec;
pub mod db;
pub mod journal;
pub mod resources;
mod retrieval;
pub mod upgrade;
pub mod vector;

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::PathBuf;

use heed::byteorder::BE;
use heed::types::{Bytes, Str, U64};
use heed::{Database, PutFlags, RoTxn, RwTxn};
use potpie_core::claims::{ClaimInterval, ClaimRow, UtcMicros};
use potpie_core::include::Include;
use potpie_core::inspection::{Overview, Walk, MAX_NODES};
use potpie_core::journal::{
    CommitHeader, JournalState, ResourceGuard, RestorePlan, RestorePreview,
};
use potpie_core::mutations::MutationBatch;
use potpie_core::ontology::EntityLabel;
use potpie_core::search::QueryWords;
use potpie_core::snapshot::{
    normalize_snapshot_v2, validate_snapshot_merge, SnapshotClaim, SnapshotEntity, SnapshotV2,
    SNAPSHOT_FORMAT_VERSION,
};
use potpie_store::delta::{Change, ClaimView, Delta, GraphView};
use potpie_store::restore::{
    self, commit_sequence, AppliedRestore, CommitFilter, CommitPage, JournalView, RestoreRequest,
};
use potpie_store::{
    claim_text, AppliedMutation, Candidates, ClaimCounter, ClaimIndex, ClaimIndexStatus, ClaimPage,
    ClaimPaths, ClaimQuery, ClaimQueryFilter, ClaimSummary, Embedder, EntityKey, ExactLookup,
    FactVisitor, Fingerprint, GraphAnalytics, GraphCounts, GraphEntity, GraphInspection,
    GraphJournal, GraphMutationDoor, GraphSlice, GraphSnapshot, GraphStore, InboxChange,
    InboxFilter, InboxItem, InboxRefusal, InboxStore, LocalStoreOptions, Lookup,
    MutationExecutionLookup, MutationId, MutationReceipt, MutationResult, Near, PlanId, PlanRecord,
    PlanStore, PotId, PreparedMutation, ProvenanceContext, Reader, Revision, StoreError,
    WriteDisposition,
};
use roaring::RoaringBitmap;
use serde::ser::{SerializeSeq, Serializer};
use serde::Serialize;

use crate::db::{
    end_entry, is_key, lookup, map_heed_err, read_bitmap, read_end, read_interval, write_bitmap,
    BitmapBucket, PotDb, PotPool, TxnErr,
};
pub use crate::resources::SqliteResourceStore;
use crate::vector::VectorFiles;

/// Persistent per-pot LMDB store implementing all Potpie graph and plan traits.
pub struct LmdbStore {
    pool: PotPool,
    vectors: VectorFiles,
}

impl LmdbStore {
    /// Creates a local store rooted at the supplied directory. Pot environments open on demand.
    pub fn open(root: impl Into<PathBuf>, options: LocalStoreOptions) -> Result<Self, StoreError> {
        let root = root.into();
        let vectors = VectorFiles::new(root.clone(), options);
        let pool = PotPool::new(root, options)?;
        Ok(Self { pool, vectors })
    }

    /// Flushes this pot's vector files and LMDB writes after a bulk import.
    /// This does not synchronize the separate SQLite document store.
    pub fn sync_pot(&self, pot_id: &PotId) -> Result<(), StoreError> {
        // First the vectors, because the marks say what is missing (`IDX-4`).
        self.vectors.sync(pot_id)?;
        let db = self.pool.get_or_open(pot_id)?;
        db.force_sync()
    }
}

// ---------------------------------------------------------------------------
// Internal helpers for loading / indexing claims & entities
// ---------------------------------------------------------------------------

fn load_all_entities(
    db: &PotDb,
    txn: &RoTxn<'_>,
) -> Result<BTreeMap<String, GraphEntity>, StoreError> {
    let mut out = BTreeMap::new();
    let iter = db.entities.iter(txn).map_err(map_heed_err)?;
    for item in iter {
        let (k, bytes) = item.map_err(map_heed_err)?;
        out.insert(k.to_string(), codec::decode_entity(k, bytes)?);
    }
    Ok(out)
}

fn load_all_claims(db: &PotDb, txn: &RoTxn<'_>) -> Result<BTreeMap<String, ClaimRow>, StoreError> {
    let mut out = BTreeMap::new();
    let iter = db.claims.iter(txn).map_err(map_heed_err)?;
    for item in iter {
        let (_ord, bytes) = item.map_err(map_heed_err)?;
        let row = codec::decode_claim(&db.pot_id, bytes)?;
        out.insert(row.record_id.clone(), row);
    }
    Ok(out)
}

struct TxnView<'a, 'env> {
    db: &'a PotDb,
    txn: &'a mut RwTxn<'env>,
}

impl ClaimView for TxnView<'_, '_> {
    type Error = TxnErr;

    fn claim(&mut self, record_id: &str) -> Result<Option<ClaimRow>, TxnErr> {
        Ok(read_claim(self.db, self.txn, record_id)?)
    }

    fn claims_from(&mut self, subject: &str, predicate: &str) -> Result<Vec<ClaimRow>, TxnErr> {
        let mut found = read_bitmap(&self.db.idx_subject, self.txn, subject)?;
        if !found.is_empty() {
            found &= read_bitmap(&self.db.idx_predicate, self.txn, predicate)?;
        }
        Ok(read_claims(self.db, self.txn, &found)?)
    }

    fn claims_touching(&mut self, entity: &str) -> Result<Vec<ClaimRow>, TxnErr> {
        let mut found = read_bitmap(&self.db.idx_subject, self.txn, entity)?;
        found |= read_bitmap(&self.db.idx_object, self.txn, entity)?;
        Ok(read_claims(self.db, self.txn, &found)?)
    }
}

impl GraphView for TxnView<'_, '_> {
    fn entity(&mut self, key: &str) -> Result<Option<GraphEntity>, TxnErr> {
        Ok(read_entity(self.db, self.txn, key)?)
    }

    fn new_id(&mut self, prefix: &str) -> Result<String, TxnErr> {
        self.db.alloc_id(self.txn, prefix)
    }
}

impl JournalView for TxnView<'_, '_> {
    fn journal(&mut self) -> Result<JournalState, TxnErr> {
        Ok(self.db.read_journal_state(self.txn)?)
    }

    fn header(&mut self, sequence: u64) -> Result<Option<CommitHeader>, TxnErr> {
        Ok(read_commit(&self.db.commits, self.txn, sequence)?)
    }

    fn delta(&mut self, sequence: u64) -> Result<Option<Delta>, TxnErr> {
        Ok(read_commit(&self.db.commit_deltas, self.txn, sequence)?)
    }

    fn preview(&mut self, preview_id: &str) -> Result<Option<RestorePreview>, TxnErr> {
        let stored = lookup(&self.db.previews, self.txn, preview_id)?;
        Ok(stored.map(decode).transpose()?)
    }

    fn put_preview(&mut self, preview: &RestorePreview) -> Result<(), TxnErr> {
        let bytes = encode(preview)?;
        let previews = &self.db.previews;
        previews
            .put(self.txn, &preview.preview_id, &bytes)
            .map_err(TxnErr::from_heed)
    }

    fn commit(
        &mut self,
        delta: &Delta,
        provenance: &ProvenanceContext,
        fingerprint: &str,
    ) -> Result<CommitHeader, TxnErr> {
        let (_, header) = commit(
            self.db,
            self.txn,
            delta,
            Some(provenance),
            true,
            fingerprint,
        )?;
        Ok(header)
    }
}

/// What `table` keeps about the commit with this sequence.
fn read_commit<T: serde::de::DeserializeOwned>(
    table: &Database<U64<BE>, Bytes>,
    txn: &RoTxn<'_>,
    sequence: u64,
) -> Result<Option<T>, StoreError> {
    let stored = table.get(txn, &sequence).map_err(map_heed_err)?;
    stored.map(journal::read).transpose()
}

fn claim_ordinal(db: &PotDb, txn: &RoTxn<'_>, record_id: &str) -> Result<Option<u32>, StoreError> {
    if !is_key(record_id) {
        return Ok(None);
    }
    db.claim_by_record_id
        .get(txn, record_id)
        .map_err(map_heed_err)
}

fn read_claim(
    db: &PotDb,
    txn: &RoTxn<'_>,
    record_id: &str,
) -> Result<Option<ClaimRow>, StoreError> {
    let Some(ordinal) = claim_ordinal(db, txn, record_id)? else {
        return Ok(None);
    };
    let stored = db.claims.get(txn, &ordinal).map_err(map_heed_err)?;
    let claim = stored.map(|bytes| codec::decode_claim(&db.pot_id, bytes));
    claim.transpose()
}

fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>, StoreError> {
    serde_json::to_vec(value).map_err(|error| StoreError::Internal(error.to_string()))
}

/// The claims that one commit puts into bitmaps and takes out of them.
///
/// A bitmap grows with the pot, so a commit writes each one once, and not once
/// for each claim.
#[derive(Default)]
struct IndexMoves(BTreeMap<(Index, String), [RoaringBitmap; 2]>);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Index {
    All,
    Predicate,
    Subject,
    Object,
    Subgraph,
    Environment,
    Minority,
    Word,
    Service,
}

impl Index {
    const ALL: [Self; 9] = [
        Self::All,
        Self::Predicate,
        Self::Subject,
        Self::Object,
        Self::Subgraph,
        Self::Environment,
        Self::Minority,
        Self::Word,
        Self::Service,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::All => "claims",
            Self::Predicate => "predicates",
            Self::Subject => "subjects",
            Self::Object => "objects",
            Self::Subgraph => "subgraphs",
            Self::Environment => "environments",
            Self::Minority => "ended claims",
            Self::Word => "words",
            Self::Service => "services",
        }
    }

    fn table(self, db: &PotDb) -> &Database<Str, Bytes> {
        match self {
            Self::All => &db.meta,
            Self::Predicate => &db.idx_predicate,
            Self::Subject => &db.idx_subject,
            Self::Object => &db.idx_object,
            Self::Subgraph => &db.idx_subgraph,
            Self::Environment => &db.idx_environment,
            Self::Minority => &db.idx_minority,
            Self::Word => &db.idx_word,
            Self::Service => &db.idx_service,
        }
    }
}

const ALL_CLAIMS: &str = "all_ordinals";

/// The keys under which the indexes list a claim, except its words. The few
/// claims that ended or were retired have an index of their own.
fn index_keys(claim: &ClaimRow) -> [(Index, Option<&str>); 8] {
    let ended = claim.interval.end().map(|_| "_invalidated");
    [
        (Index::All, Some(ALL_CLAIMS)),
        (Index::Predicate, Some(&claim.predicate)),
        (Index::Subject, Some(&claim.subject_key)),
        (Index::Object, Some(&claim.object_key)),
        (Index::Subgraph, claim.subgraph.as_deref()),
        (Index::Environment, claim.environment.as_deref()),
        (Index::Minority, ended),
        (Index::Minority, claim.retired.then_some("_retired")),
    ]
}

/// What is wrong with the indexes of a pot, and what should be there (`FIX-1`).
#[derive(Default)]
struct Broken {
    bitmaps: Vec<(Index, String, RoaringBitmap)>,
    record_ids: Vec<(String, Option<u32>)>,
    ends: Vec<(Vec<u8>, Option<i64>)>,
    starts: Vec<(Vec<u8>, bool)>,
    ranks: Vec<(u32, Option<Vec<u8>>)>,
}

impl Broken {
    fn find(db: &PotDb, txn: &RoTxn<'_>) -> Result<Self, StoreError> {
        let mut wanted: BTreeMap<(Index, String), RoaringBitmap> = BTreeMap::new();
        let mut ordinals = BTreeMap::new();
        let mut ends = BTreeMap::new();
        let mut starts = BTreeSet::new();
        let mut ranked = RoaringBitmap::new();
        // An older pot that has not built the optional indexes is sound.
        let indexed = db.has_retrieval(txn)?;
        let mut broken = Self::default();
        for item in db.claims.iter(txn).map_err(map_heed_err)? {
            let (ordinal, bytes) = item.map_err(map_heed_err)?;
            let claim = codec::decode_claim(&db.pot_id, bytes)?;
            let words = QueryWords::new(&claim_text(&claim));
            let words = words.iter().map(|word| (Index::Word, Some(word)));
            for (index, key) in index_keys(&claim).into_iter().chain(words) {
                if let Some(key) = key.filter(|key| is_key(key)) {
                    let claims = wanted.entry((index, key.to_owned())).or_default();
                    claims.insert(ordinal);
                }
            }
            if indexed {
                let (names, rank) = retrieval::entry(&claim)?;
                for name in names {
                    wanted
                        .entry((Index::Service, name))
                        .or_default()
                        .insert(ordinal);
                }
                if let Some(time) = claim.interval.valid_at {
                    starts.insert(db::time_key(time, ordinal));
                }
                ranked.insert(ordinal);
                if db.claim_ranks.get(txn, &ordinal).map_err(map_heed_err)? != Some(&rank) {
                    broken.ranks.push((ordinal, Some(rank)));
                }
            }
            ends.extend(end_entry(claim.interval, ordinal));
            ordinals.insert(claim.record_id, ordinal);
        }
        for index in Index::ALL {
            if index == Index::Service && !indexed {
                continue;
            }
            for item in index.table(db).iter(txn).map_err(map_heed_err)? {
                let (key, bytes) = item.map_err(map_heed_err)?;
                if index == Index::All && key != ALL_CLAIMS {
                    continue;
                }
                let key = (index, key.to_owned());
                let claims = wanted.remove(&key).unwrap_or_default();
                let stored = RoaringBitmap::deserialize_from(bytes);
                if stored.is_ok_and(|stored| stored == claims) {
                    continue;
                }
                broken.bitmaps.push((key.0, key.1, claims));
            }
        }
        let missing = wanted.into_iter();
        let missing = missing.map(|((index, key), claims)| (index, key, claims));
        broken.bitmaps.extend(missing);
        for item in db.claim_by_record_id.iter(txn).map_err(map_heed_err)? {
            let (id, ordinal) = item.map_err(map_heed_err)?;
            let wanted = ordinals.remove(id);
            if wanted != Some(ordinal) {
                broken.record_ids.push((id.to_owned(), wanted));
            }
        }
        let missing = ordinals.into_iter().map(|(id, at)| (id, Some(at)));
        broken.record_ids.extend(missing);
        for item in db.claim_ends.iter(txn).map_err(map_heed_err)? {
            let (key, start) = item.map_err(map_heed_err)?;
            let wanted = ends.remove(key);
            if wanted != Some(start) {
                broken.ends.push((key.to_owned(), wanted));
            }
        }
        let missing = ends.into_iter();
        let missing = missing.map(|(key, start)| (key.to_vec(), Some(start)));
        broken.ends.extend(missing);
        if indexed {
            for item in db.claim_starts.iter(txn).map_err(map_heed_err)? {
                let (key, ()) = item.map_err(map_heed_err)?;
                if !starts.remove(key) {
                    broken.starts.push((key.to_vec(), false));
                }
            }
            broken
                .starts
                .extend(starts.into_iter().map(|key| (key.to_vec(), true)));
            for item in db.claim_ranks.iter(txn).map_err(map_heed_err)? {
                let (id, _) = item.map_err(map_heed_err)?;
                if !ranked.contains(id) {
                    broken.ranks.push((id, None));
                }
            }
        }
        Ok(broken)
    }

    fn count(&self) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        for (index, ..) in &self.bitmaps {
            *counts.entry(index.name().to_owned()).or_default() += 1;
        }
        if !self.record_ids.is_empty() {
            counts.insert("record IDs".to_owned(), self.record_ids.len());
        }
        if !self.ends.is_empty() {
            counts.insert("claim ends".to_owned(), self.ends.len());
        }
        if !self.starts.is_empty() {
            counts.insert("claim starts".to_owned(), self.starts.len());
        }
        if !self.ranks.is_empty() {
            counts.insert("claim ranks".to_owned(), self.ranks.len());
        }
        counts
    }

    fn repair(&self, db: &PotDb, wtxn: &mut RwTxn<'_>) -> Result<(), TxnErr> {
        for (index, key, claims) in &self.bitmaps {
            write_bitmap(index.table(db), wtxn, key, claims.clone())?;
        }
        for (id, ordinal) in &self.record_ids {
            let table = &db.claim_by_record_id;
            match ordinal {
                Some(ordinal) => table.put(wtxn, id, ordinal),
                None => table.delete(wtxn, id).map(drop),
            }
            .map_err(TxnErr::from_heed)?;
        }
        for (key, start) in &self.ends {
            match start {
                Some(start) => db.claim_ends.put(wtxn, key, start),
                None => db.claim_ends.delete(wtxn, key).map(drop),
            }
            .map_err(TxnErr::from_heed)?;
        }
        for (key, present) in &self.starts {
            match present {
                true => db.claim_starts.put(wtxn, key, &()),
                false => db.claim_starts.delete(wtxn, key).map(drop),
            }
            .map_err(TxnErr::from_heed)?;
        }
        for (id, rank) in &self.ranks {
            match rank {
                Some(rank) => db.claim_ranks.put(wtxn, id, rank),
                None => db.claim_ranks.delete(wtxn, id).map(drop),
            }
            .map_err(TxnErr::from_heed)?;
        }
        // A cached bitmap belongs to its revision (`MAP-2`).
        let revision = Revision(db.read_revision(wtxn)?.0 + 1);
        db.write_revision(wtxn, revision)?;
        db.mark_every_end(wtxn)
    }
}

impl IndexMoves {
    /// Moves a claim from one key of an index to another.
    fn add(&mut self, index: Index, ordinal: u32, from: Option<&str>, to: Option<&str>) {
        if from == to {
            return;
        }
        for (side, key) in [from, to].into_iter().enumerate() {
            if let Some(key) = key {
                let moves = self.0.entry((index, key.to_owned())).or_default();
                moves[side].insert(ordinal);
            }
        }
    }

    fn write(self, db: &PotDb, wtxn: &mut RwTxn<'_>) -> Result<(), TxnErr> {
        for ((index, key), [gone, new]) in self.0 {
            let index = index.table(db);
            let mut bitmap = read_bitmap(index, wtxn, &key)?;
            bitmap -= gone;
            bitmap |= new;
            write_bitmap(index, wtxn, &key, bitmap)?;
        }
        Ok(())
    }
}

/// Stores one changed claim, and adds its moves between index keys to `moves`.
/// If its text changed, its vector is pending from `revision` on (`IDX-1`).
fn write_claim(
    db: &PotDb,
    wtxn: &mut RwTxn<'_>,
    change: &Change<ClaimRow>,
    revision: Revision,
    moves: &mut IndexMoves,
) -> Result<(), TxnErr> {
    let (before, after) = (change.before.as_ref(), change.after.as_ref());
    let Some(claim) = after.or(before) else {
        return Ok(());
    };
    let (ordinal, is_new) = match claim_ordinal(db, wtxn, &claim.record_id)? {
        Some(ordinal) => (ordinal, false),
        None => (db.alloc_ordinal(wtxn)?, true),
    };
    if db.has_retrieval(wtxn)? {
        db.index_claim(wtxn, moves, ordinal, before, after)?;
    }
    let (old_text, new_text) = (before.map(claim_text), after.map(claim_text));
    if old_text != new_text {
        db.claim_pending
            .put(wtxn, &ordinal, &revision.0)
            .map_err(TxnErr::from_heed)?;
        let words = |text: Option<String>| QueryWords::new(&text.unwrap_or_default());
        let (old, new) = (words(old_text), words(new_text));
        for word in old.iter().filter(|word| is_key(word)) {
            moves.add(Index::Word, ordinal, Some(word), None);
        }
        for word in new.iter().filter(|word| is_key(word)) {
            moves.add(Index::Word, ordinal, None, Some(word));
        }
    }
    match after {
        Some(after) => {
            let bytes = codec::encode_claim(&db.pot_id, after)?;
            if is_new {
                db.claims
                    .put_with_flags(wtxn, PutFlags::APPEND, &ordinal, &bytes)
                    .map_err(TxnErr::from_heed)?;
            } else {
                db.claims
                    .put(wtxn, &ordinal, &bytes)
                    .map_err(TxnErr::from_heed)?;
            }
            db.claim_by_record_id
                .put(wtxn, &after.record_id, &ordinal)
                .map_err(TxnErr::from_heed)?;
        }
        None => {
            db.claims
                .delete(wtxn, &ordinal)
                .map_err(TxnErr::from_heed)?;
            db.claim_by_record_id
                .delete(wtxn, &claim.record_id)
                .map_err(TxnErr::from_heed)?;
        }
    }
    let end_of = |claim: Option<&ClaimRow>| end_entry(claim?.interval, ordinal);
    let (old, new) = (end_of(before), end_of(after));
    if old != new {
        if let Some((key, _)) = old {
            db.claim_ends
                .delete(wtxn, &key)
                .map_err(TxnErr::from_heed)?;
        }
        if let Some((key, start)) = new {
            db.claim_ends
                .put(wtxn, &key, &start)
                .map_err(TxnErr::from_heed)?;
        }
    }
    let (old, new) = (before.map(index_keys), after.map(index_keys));
    let index_of = |keys: &Option<[(Index, Option<_>); 8]>, at: usize| keys.map(|keys| keys[at]);
    for at in 0..8 {
        let (old, new) = (index_of(&old, at), index_of(&new, at));
        if let Some((index, _)) = old.or(new) {
            let key = |one: Option<(Index, Option<_>)>| one.and_then(|(_, key)| key);
            moves.add(index, ordinal, key(old), key(new));
        }
    }
    Ok(())
}

/// What an earlier write with this ID did.
fn replay(
    db: &PotDb,
    txn: &RoTxn<'_>,
    mutation_id: &MutationId,
    fingerprint: &Fingerprint,
) -> Result<Option<AppliedMutation>, StoreError> {
    let Some(bytes) = lookup(&db.receipts, txn, mutation_id.as_str())? else {
        return Ok(None);
    };
    let receipt: MutationReceipt = decode(bytes)?;
    if &receipt.batch_fingerprint != fingerprint {
        return Err(StoreError::MutationExecutionReuse {
            mutation_id: mutation_id.0.clone(),
        });
    }
    Ok(Some(AppliedMutation {
        disposition: WriteDisposition::Replayed,
        revision: receipt.revision,
        result: receipt.result,
    }))
}

fn keep_receipt(
    db: &PotDb,
    wtxn: &mut RwTxn<'_>,
    mutation_id: &MutationId,
    fingerprint: &Fingerprint,
    revision: Revision,
    result: &MutationResult,
) -> Result<(), TxnErr> {
    check_name("a mutation ID", mutation_id.as_str())?;
    let receipt = MutationReceipt {
        pot_id: PotId(db.pot_id.clone()),
        mutation_id: mutation_id.clone(),
        batch_fingerprint: fingerprint.clone(),
        revision,
        result: result.clone(),
    };
    db.receipts
        .put(wtxn, mutation_id.as_str(), &encode(&receipt)?)
        .map_err(TxnErr::from_heed)
}

/// Refuses a name that LMDB cannot use as a key (`MUT-9`).
fn check_name(what: &str, name: &str) -> Result<(), StoreError> {
    if is_key(name) {
        return Ok(());
    }
    let message = format!("{what} has {} bytes; it must have 1 to 511", name.len());
    Err(StoreError::Validation(message))
}

/// The same for every name that `delta` stores.
fn check_names(delta: &Delta) -> Result<(), StoreError> {
    for entity in delta.entities.iter().filter_map(|one| one.after.as_ref()) {
        check_name("an entity key", entity.key.as_str())?;
    }
    for claim in delta.claims.iter().filter_map(|one| one.after.as_ref()) {
        check_name("a record ID", &claim.record_id)?;
        for (index, key) in index_keys(claim) {
            if let Some(key) = key {
                check_name(&format!("a key of the index of {}", index.name()), key)?;
            }
        }
    }
    Ok(())
}

/// Applies `delta`, moves the revision on and adds the commit to the journal.
/// Returns the new revision and the commit.
fn commit(
    db: &PotDb,
    wtxn: &mut RwTxn<'_>,
    delta: &Delta,
    provenance: Option<&ProvenanceContext>,
    rollback_supported: bool,
    fingerprint: &str,
) -> Result<(Revision, CommitHeader), TxnErr> {
    check_names(delta)?;
    for change in &delta.entities {
        match (&change.before, &change.after) {
            (_, Some(entity)) => {
                let bytes = codec::encode_entity(entity)?;
                db.entities
                    .put(wtxn, entity.key.as_str(), &bytes)
                    .map_err(TxnErr::from_heed)?;
            }
            (Some(entity), None) => {
                db.entities
                    .delete(wtxn, entity.key.as_str())
                    .map_err(TxnErr::from_heed)?;
            }
            (None, None) => {}
        }
    }
    let revision = Revision(db.read_revision(wtxn)?.0 + 1);
    db.write_revision(wtxn, revision)?;
    let mut moves = IndexMoves::default();
    for change in &delta.claims {
        write_claim(db, wtxn, change, revision, &mut moves)?;
    }
    moves.write(db, wtxn)?;

    let mut journal = db.read_journal_state(wtxn)?;
    let delta_bytes = encode(delta)?;
    let header = delta.header(
        &journal,
        provenance,
        rollback_supported,
        fingerprint,
        &delta_bytes,
    );
    let packed = journal::pack(&encode(&header)?)?;
    db.commits
        .put_with_flags(wtxn, PutFlags::APPEND, &header.sequence, &packed)
        .map_err(TxnErr::from_heed)?;
    let packed = journal::pack(&delta_bytes)?;
    db.commit_deltas
        .put_with_flags(wtxn, PutFlags::APPEND, &header.sequence, &packed)
        .map_err(TxnErr::from_heed)?;
    journal.sequence = header.sequence;
    journal.head = Some(header.commit_id.clone());
    db.write_journal_state(wtxn, &journal)?;
    Ok((revision, header))
}

/// The door of `GraphWrite.tla`, inside the transaction of its caller.
fn apply(
    db: &PotDb,
    wtxn: &mut RwTxn<'_>,
    pot_id: &PotId,
    expected_version: Revision,
    prepared: &PreparedMutation,
    provenance: Option<&ProvenanceContext>,
) -> Result<AppliedMutation, TxnErr> {
    // Step 1 (GraphWrite.tla): Check receipt BEFORE expected_version CAS.
    if let Some(mid) = &prepared.mutation_id {
        if let Some(before) = replay(db, wtxn, mid, &prepared.batch_fingerprint)? {
            return Ok(before);
        }
    }

    // Step 2: Optimistic concurrency version check.
    let current_rev = db.read_revision(wtxn).map_err(TxnErr::Store)?;
    if current_rev != expected_version {
        return Err(TxnErr::Store(StoreError::VersionConflict {
            expected: expected_version,
            actual: current_rev,
        }));
    }

    if !prepared.batch.has_work() {
        let result = MutationResult::default();
        if let Some(mid) = &prepared.mutation_id {
            keep_receipt(
                db,
                wtxn,
                mid,
                &prepared.batch_fingerprint,
                current_rev,
                &result,
            )?;
        }
        return Ok(AppliedMutation {
            disposition: WriteDisposition::Applied,
            revision: current_rev,
            result,
        });
    }

    let mut view = TxnView { db, txn: wtxn };
    let mutation_id = prepared.mutation_id.as_ref();
    let (delta, mut result) = Delta::of_batch(&mut view, pot_id, mutation_id, &prepared.batch)?;
    let fingerprint = prepared.batch_fingerprint.as_str();
    let (next_rev, header) = commit(db, wtxn, &delta, provenance, true, fingerprint)?;
    result.commit_id = Some(header.commit_id);
    if let Some(mid) = &prepared.mutation_id {
        keep_receipt(
            db,
            wtxn,
            mid,
            &prepared.batch_fingerprint,
            next_rev,
            &result,
        )?;
    }

    Ok(AppliedMutation {
        disposition: WriteDisposition::Applied,
        revision: next_rev,
        result,
    })
}

// ---------------------------------------------------------------------------
// GraphMutationDoor
// ---------------------------------------------------------------------------

impl GraphMutationDoor for LmdbStore {
    fn current_version(&self, pot_id: &PotId) -> Result<Revision, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| db.read_revision(rtxn))
    }

    fn lookup_execution(
        &self,
        pot_id: &PotId,
        mutation_id: &MutationId,
        batch_fingerprint: &Fingerprint,
    ) -> Result<MutationExecutionLookup, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let Some(bytes) = lookup(&db.receipts, rtxn, mutation_id.as_str())? else {
                return Ok(MutationExecutionLookup::NotFound);
            };
            let receipt: MutationReceipt = serde_json::from_slice(bytes)
                .map_err(|e| StoreError::Internal(format!("corrupt receipt: {e}")))?;
            if &receipt.batch_fingerprint == batch_fingerprint {
                Ok(MutationExecutionLookup::Found(receipt))
            } else {
                Ok(MutationExecutionLookup::FingerprintMismatch {
                    expected: receipt.batch_fingerprint,
                    actual: batch_fingerprint.clone(),
                })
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
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| apply(&db, wtxn, pot_id, expected_version, prepared, provenance))
    }

    fn reset_pot(
        &self,
        pot_id: &PotId,
        mutation_id: Option<&MutationId>,
        provenance: Option<&ProvenanceContext>,
    ) -> Result<AppliedMutation, StoreError> {
        let reset_fp = Fingerprint::from("reset_pot");
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            let jstate = db.read_journal_state(wtxn).map_err(TxnErr::Store)?;
            if let Some(guard) = jstate.resource_guard {
                return Err(TxnErr::Store(StoreError::ResourceGuardActive {
                    operation_id: guard.operation_id,
                }));
            }

            if let Some(mid) = mutation_id {
                if let Some(before) = replay(&db, wtxn, mid, &reset_fp)? {
                    return Ok(before);
                }
            }

            let entities = load_all_entities(&db, wtxn)?.into_values();
            let delta = Delta::removal(entities, load_all_claims(&db, wtxn)?.into_values());
            let (next_rev, header) =
                commit(&db, wtxn, &delta, provenance, false, reset_fp.as_str())?;
            let result = MutationResult {
                commit_id: Some(header.commit_id),
                ..MutationResult::default()
            };
            if let Some(mid) = mutation_id {
                keep_receipt(&db, wtxn, mid, &reset_fp, next_rev, &result)?;
            }

            Ok(AppliedMutation {
                disposition: WriteDisposition::Applied,
                revision: next_rev,
                result,
            })
        })
    }
}

// ---------------------------------------------------------------------------
// ClaimQuery (RoaringBitmap multi-axis intersections + minority-set subtraction)
// ---------------------------------------------------------------------------

/// Reading a claim takes as long as reading more than this many entries of
/// `claim_ends`. So for a question about one in 32 of the claims with an end, or
/// about more, it takes less to read the whole table.
const ENDS_IN_THE_TIME_OF_A_CLAIM: u64 = 32;
/// How many entries a narrower question reads for each of its claims, before it
/// reads the claims instead.
const ENDS_BEFORE_THE_CLAIMS: u64 = 8;

/// Those of `ended`, which are claims with an end, whose times pass `holds`.
/// If there is an `at`, `holds` refuses every claim that has ended by then.
fn holding(
    db: &PotDb,
    rtxn: &RoTxn<'_>,
    ended: &RoaringBitmap,
    at: Option<UtcMicros>,
    holds: impl Fn(ClaimInterval) -> bool,
) -> Result<RoaringBitmap, StoreError> {
    if ended.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    if let Some(at) = at {
        if let Some(found) = holding_by_end(db, rtxn, ended, at, &holds)? {
            return Ok(found);
        }
    }
    let mut found = RoaringBitmap::new();
    for ordinal in ended {
        if let Some(bytes) = db.claims.get(rtxn, &ordinal).map_err(map_heed_err)? {
            if holds(read_interval(ordinal, bytes)?) {
                found.insert(ordinal);
            }
        }
    }
    Ok(found)
}

/// The same from the ends after `at`. `None` if `claim_ends` cannot tell, or if
/// it takes less to read the claims (`MAP-3`).
fn holding_by_end(
    db: &PotDb,
    rtxn: &RoTxn<'_>,
    ended: &RoaringBitmap,
    at: UtcMicros,
    holds: impl Fn(ClaimInterval) -> bool,
) -> Result<Option<RoaringBitmap>, StoreError> {
    if !db.has_every_end(rtxn)? {
        return Ok(None);
    }
    let ends = db.claim_ends.len(rtxn).map_err(map_heed_err)?;
    let most = match ends <= ended.len() * ENDS_IN_THE_TIME_OF_A_CLAIM {
        true => ends,
        false => ended.len() * ENDS_BEFORE_THE_CLAIMS,
    };
    let mut found = RoaringBitmap::new();
    for (read, entry) in (0..).zip(db.ends_after(rtxn, at)?) {
        if read == most {
            return Ok(None);
        }
        let (key, start) = entry.map_err(map_heed_err)?;
        let (ordinal, interval) = read_end(key, start)?;
        if ended.contains(ordinal) && holds(interval) {
            found.insert(ordinal);
        }
    }
    Ok(Some(found))
}

/// The claims that `filter` allows before checking starts and visibility.
fn allowed_claims(
    db: &PotDb,
    rtxn: &RoTxn<'_>,
    filter: &ClaimQueryFilter,
) -> Result<RoaringBitmap, StoreError> {
    let rev = db.read_revision(rtxn)?;
    let mut candidates = read_bitmap(&db.meta, rtxn, "all_ordinals")?;
    if candidates.is_empty() {
        return Ok(candidates);
    }
    // Walks and filters take claims out of the result one at a time, which is
    // slow in runs.
    candidates.remove_run_compression();

    // Subtract rare minority bitmaps first (served from revision-keyed hot cache).
    if !filter.include_retired {
        let retired = db.read_cached_bitmap(
            rtxn,
            rev,
            BitmapBucket::Minority,
            &db.idx_minority,
            "_retired",
        )?;
        candidates -= &*retired;
    }

    if let Some(sub) = &filter.subgraph {
        let bm = db.read_cached_bitmap(rtxn, rev, BitmapBucket::Subgraph, &db.idx_subgraph, sub)?;
        candidates &= &*bm;
    }
    if let Some(env) = &filter.environment {
        let bm = db.read_cached_bitmap(
            rtxn,
            rev,
            BitmapBucket::Environment,
            &db.idx_environment,
            env,
        )?;
        candidates &= &*bm;
    }
    if !filter.predicates.is_empty() {
        let mut union = RoaringBitmap::new();
        for p in &filter.predicates {
            let bm =
                db.read_cached_bitmap(rtxn, rev, BitmapBucket::Predicate, &db.idx_predicate, p)?;
            union |= &*bm;
        }
        candidates &= union;
    }
    if !filter.subject_keys.is_empty() {
        let mut union = RoaringBitmap::new();
        for s in &filter.subject_keys {
            let bm = db.read_cached_bitmap(rtxn, rev, BitmapBucket::Subject, &db.idx_subject, s)?;
            union |= &*bm;
        }
        candidates &= union;
    }
    if !filter.object_keys.is_empty() {
        let mut union = RoaringBitmap::new();
        for o in &filter.object_keys {
            let bm = db.read_cached_bitmap(rtxn, rev, BitmapBucket::Object, &db.idx_object, o)?;
            union |= &*bm;
        }
        candidates &= union;
    }
    if !filter.include_invalidated {
        // The index holds every claim with an end, also one that is still ahead.
        let with_end = db.read_cached_bitmap(
            rtxn,
            rev,
            BitmapBucket::Minority,
            &db.idx_minority,
            "_invalidated",
        )?;
        let ended = &candidates & &*with_end;
        candidates -= &ended;
        candidates |= holding(db, rtxn, &ended, filter.active_at, |one| filter.allows(one))?;
    }

    Ok(candidates)
}

/// Imported names can have different spellings for the same folded name.
fn matching_names(
    index: &Database<Str, Bytes>,
    rtxn: &RoTxn<'_>,
    accept: impl Fn(&str) -> bool,
) -> Result<RoaringBitmap, StoreError> {
    let mut matching = RoaringBitmap::new();
    for item in index.iter(rtxn).map_err(map_heed_err)? {
        let (name, bytes) = item.map_err(map_heed_err)?;
        if accept(name) {
            matching |= RoaringBitmap::deserialize_from(bytes)
                .map_err(|e| StoreError::Internal(e.to_string()))?;
        }
    }
    Ok(matching)
}

fn in_environment(
    db: &PotDb,
    rtxn: &RoTxn<'_>,
    filter: &ClaimQueryFilter,
    environment: Option<&str>,
) -> Result<RoaringBitmap, StoreError> {
    let mut allowed = allowed_claims(db, rtxn, filter)?;
    if let Some(wanted) = environment.filter(|name| !name.is_empty()) {
        allowed &= matching_names(&db.idx_environment, rtxn, |name| {
            name.trim().to_lowercase() == wanted
        })?;
    }
    Ok(allowed)
}

fn incident(
    db: &PotDb,
    rtxn: &RoTxn<'_>,
    frontier: &BTreeSet<String>,
    outward: bool,
    inward: bool,
) -> Result<RoaringBitmap, StoreError> {
    let mut touching = RoaringBitmap::new();
    // One list of runs would turn the union into runs, and each claim of a later
    // list would then be inserted among them on its own.
    let mut add = |index, key| {
        let mut claims = read_bitmap(index, rtxn, key)?;
        claims.remove_run_compression();
        touching |= claims;
        Ok::<_, StoreError>(())
    };
    for key in frontier {
        if outward {
            add(&db.idx_subject, key)?;
        }
        if inward {
            add(&db.idx_object, key)?;
        }
    }
    Ok(touching)
}

/// The visible rows of one read, before ordering or taking a page.
fn visit_allowed(
    db: &PotDb,
    rtxn: &RoTxn<'_>,
    reader: &Reader,
    filter: &ClaimQueryFilter,
    allowed: &RoaringBitmap,
    mut visit: impl FnMut(u32, ClaimRow),
) -> Result<(), StoreError> {
    for ord in allowed {
        if let Some(bytes) = db.claims.get(rtxn, &ord).map_err(map_heed_err)? {
            let row = codec::decode_claim(&db.pot_id, bytes)?;
            if filter.allows(row.interval) && reader.sees(&row.properties) {
                visit(ord, row);
            }
        }
    }
    Ok(())
}

/// The claims of `allowed` that `filter` finds, with their ordinals, by record ID.
fn read_allowed(
    db: &PotDb,
    rtxn: &RoTxn<'_>,
    reader: &Reader,
    filter: &ClaimQueryFilter,
    allowed: &RoaringBitmap,
) -> Result<Vec<(u32, ClaimRow)>, StoreError> {
    let mut out = Vec::with_capacity(allowed.len() as usize);
    visit_allowed(db, rtxn, reader, filter, allowed, |ord, row| {
        out.push((ord, row))
    })?;
    out.sort_by(|(_, a), (_, b)| a.record_id.cmp(&b.record_id));
    if let Some(limit) = filter.limit {
        out.truncate(limit);
    }
    Ok(out)
}

fn matching_claims(
    db: &PotDb,
    rtxn: &RoTxn<'_>,
    reader: &Reader,
    filter: &ClaimQueryFilter,
) -> Result<Vec<(u32, ClaimRow)>, StoreError> {
    let allowed = allowed_claims(db, rtxn, filter)?;
    read_allowed(db, rtxn, reader, filter, &allowed)
}

/// Up to `limit` of `allowed` that have the words of a query: first those with
/// every word, and then those with the rarest one. The newest come first.
fn with_words(
    db: &PotDb,
    rtxn: &RoTxn<'_>,
    words: &QueryWords,
    allowed: &RoaringBitmap,
    limit: usize,
) -> Result<RoaringBitmap, StoreError> {
    let mut found = Vec::new();
    for word in words.iter() {
        found.push(read_bitmap(&db.idx_word, rtxn, word)? & allowed);
    }
    found.sort_by_key(RoaringBitmap::len);
    let every = found.iter().cloned().reduce(|all, one| all & one);
    let mut picked = RoaringBitmap::new();
    for claims in every.into_iter().chain(found) {
        let room = limit.saturating_sub(picked.len() as usize);
        let new = claims - &picked;
        picked.extend(new.iter().rev().take(room));
    }
    Ok(picked)
}

impl ClaimQuery for LmdbStore {
    fn find_claims(
        &self,
        reader: &Reader,
        filter: &ClaimQueryFilter,
    ) -> Result<Vec<ClaimRow>, StoreError> {
        let db = self.pool.get_or_open(&reader.pot_id)?;
        db.read_txn(|rtxn| {
            let allowed = allowed_claims(&db, rtxn, filter)?;
            // A second list without the ordinals would copy every row.
            let mut found = Vec::with_capacity(allowed.len() as usize);
            visit_allowed(&db, rtxn, reader, filter, &allowed, |_, row| {
                found.push(row)
            })?;
            found.sort_by(|a, b| a.record_id.cmp(&b.record_id));
            if let Some(limit) = filter.limit {
                found.truncate(limit);
            }
            Ok(found)
        })
    }

    fn path_candidates(
        &self,
        reader: &Reader,
        filter: &ClaimQueryFilter,
        paths: &ClaimPaths,
    ) -> Result<Vec<ClaimRow>, StoreError> {
        if filter.limit.is_some() {
            return self.find_claims(reader, filter);
        }
        let db = self.pool.get_or_open(&reader.pot_id)?;
        db.read_txn(|rtxn| {
            let mut left = in_environment(&db, rtxn, filter, paths.environment.as_deref())?;
            let mut frontier: BTreeSet<_> = paths.roots.iter().cloned().collect();
            let mut visited = frontier.clone();
            let mut found = Vec::new();
            for step in 0..paths.steps {
                if frontier.is_empty() || left.is_empty() {
                    break;
                }
                let mut hop = incident(&db, rtxn, &frontier, paths.outward, paths.inward)?;
                hop &= &left;
                left -= &hop;
                frontier.clear();
                visit_allowed(&db, rtxn, reader, filter, &hop, |_, row| {
                    if step + 1 < paths.steps {
                        for key in [&row.subject_key, &row.object_key] {
                            if visited.insert(key.clone()) {
                                frontier.insert(key.clone());
                            }
                        }
                    }
                    found.push(row);
                })?;
            }
            found.sort_unstable_by(|a, b| a.record_id.cmp(&b.record_id));
            Ok(found)
        })
    }

    fn visit_claims(
        &self,
        reader: &Reader,
        filter: &ClaimQueryFilter,
        visit: &mut dyn FnMut(ClaimRow),
    ) -> Result<(), StoreError> {
        if filter.limit.is_some() {
            // A limit chooses rows in record ID order, not ordinal order.
            self.find_claims(reader, filter)?
                .into_iter()
                .for_each(visit);
            return Ok(());
        }
        let db = self.pool.get_or_open(&reader.pot_id)?;
        db.read_txn(|rtxn| {
            let allowed = allowed_claims(&db, rtxn, filter)?;
            visit_allowed(&db, rtxn, reader, filter, &allowed, |_, row| visit(row))
        })
    }

    fn visit_facts(
        &self,
        reader: &Reader,
        filter: &ClaimQueryFilter,
        visit: &mut FactVisitor<'_>,
    ) -> Result<(), StoreError> {
        if filter.limit.is_some() {
            for claim in self.find_claims(reader, filter)? {
                visit(&(&claim).into(), &|| Ok(claim.clone()))?;
            }
            return Ok(());
        }
        let db = self.pool.get_or_open(&reader.pot_id)?;
        db.read_txn(|rtxn| {
            // Whoever looks for the newest claims finds most of them at the end,
            // and then needs no other whole row.
            for ord in allowed_claims(&db, rtxn, filter)?.iter().rev() {
                let Some(bytes) = db.claims.get(rtxn, &ord).map_err(map_heed_err)? else {
                    continue;
                };
                let facts = codec::claim_facts(bytes)?;
                let read = || codec::decode_claim(&db.pot_id, bytes);
                if filter.allows(facts.interval)
                    && (reader.allowed.is_none() || reader.sees(&read()?.properties))
                {
                    visit(&facts, &read)?;
                }
            }
            Ok(())
        })
    }

    fn claims_by_id(
        &self,
        reader: &Reader,
        record_ids: &[String],
    ) -> Result<Vec<ClaimRow>, StoreError> {
        let db = self.pool.get_or_open(&reader.pot_id)?;
        db.read_txn(|rtxn| {
            let found = record_ids.iter().map(|id| read_claim(&db, rtxn, id));
            let found = found.filter_map(Result::transpose);
            let sees = |one: &Result<ClaimRow, _>| {
                one.as_ref()
                    .map_or(true, |claim| reader.sees(&claim.properties))
            };
            found.filter(sees).collect()
        })
    }

    fn entity_labels(
        &self,
        reader: &Reader,
        keys: &[EntityKey],
    ) -> Result<BTreeMap<EntityKey, Vec<EntityLabel>>, StoreError> {
        let db = self.pool.get_or_open(&reader.pot_id)?;
        db.read_txn(|rtxn| {
            let mut out = BTreeMap::new();
            for key in keys {
                if let Some(entity) = seen_entity(&db, rtxn, reader, key.as_str())? {
                    out.insert(key.clone(), entity.labels);
                }
            }
            Ok(out)
        })
    }

    fn entity_properties_many(
        &self,
        reader: &Reader,
        keys: &[EntityKey],
    ) -> Result<BTreeMap<EntityKey, BTreeMap<String, serde_json::Value>>, StoreError> {
        let db = self.pool.get_or_open(&reader.pot_id)?;
        db.read_txn(|rtxn| {
            let mut out = BTreeMap::new();
            for key in keys {
                if let Some(entity) = seen_entity(&db, rtxn, reader, key.as_str())? {
                    out.insert(key.clone(), entity.properties);
                }
            }
            Ok(out)
        })
    }
}

// ---------------------------------------------------------------------------
// ClaimIndex (marks in LMDB, vectors in files)
// ---------------------------------------------------------------------------

/// Amortize the file syncs over a burst, but release the lock between batches
/// so searches can pass (IDX-4, IDX-7).
const EMBED_BATCH: usize = 256;

struct Pending {
    ordinal: u32,
    /// The revision that made it pending.
    since: u64,
    /// `None` if the claim is gone, and its vector should go too.
    text: Option<String>,
}

fn pending(db: &PotDb, rtxn: &RoTxn<'_>, limit: usize) -> Result<Vec<Pending>, StoreError> {
    let marks = db.claim_pending.iter(rtxn).map_err(map_heed_err)?;
    marks
        .take(limit)
        .map(|mark| {
            let (ordinal, since) = mark.map_err(map_heed_err)?;
            let stored = db.claims.get(rtxn, &ordinal).map_err(map_heed_err)?;
            let claim = stored.map(|bytes| codec::decode_claim(&db.pot_id, bytes));
            let claim = claim.transpose()?;
            Ok(Pending {
                ordinal,
                since,
                text: claim.as_ref().map(claim_text),
            })
        })
        .collect()
}

impl LmdbStore {
    /// Brings `batch` up to date, except what changed since it was read, and
    /// returns how many that were.
    fn store_vectors(
        &self,
        pot_id: &PotId,
        db: &PotDb,
        embedder: &dyn Embedder,
        mut batch: Vec<Pending>,
    ) -> Result<usize, StoreError> {
        let texts: Vec<_> = batch.iter().filter_map(|one| one.text.as_deref()).collect();
        // Keep the model's working set and time holding its session separate
        // from the number of vectors that share a file sync.
        let mut vectors = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(64) {
            let embedded = embedder.embed_batch(chunk)?;
            if embedded.len() != chunk.len() {
                let message = "the embedder did not return one vector for each text".to_owned();
                return Err(StoreError::Internal(message));
            }
            vectors.extend(embedded);
        }
        let mut vectors = vectors.into_iter();
        let mut vector_of: BTreeMap<u32, Vec<f32>> = batch
            .iter()
            .filter(|one| one.text.is_some())
            .filter_map(|one| Some((one.ordinal, vectors.next()?)))
            .collect();
        self.vectors.change(pot_id, |files| {
            db.read_txn(|rtxn| {
                let mut same = Vec::with_capacity(batch.len());
                for one in batch.drain(..) {
                    let since = db.claim_pending.get(rtxn, &one.ordinal);
                    if since.map_err(map_heed_err)? == Some(one.since) {
                        same.push(one);
                    }
                }
                batch = same;
                Ok(())
            })?;
            let mut has_new = false;
            for one in &batch {
                match vector_of.remove(&one.ordinal) {
                    Some(vector) => {
                        if !has_new {
                            files.bind(embedder)?;
                            has_new = true;
                        }
                        files.put(one.ordinal, &vector)?;
                    }
                    None => files.remove(one.ordinal)?,
                }
            }
            if has_new {
                files.sync()?;
            }
            db.write_txn(|wtxn| {
                for one in &batch {
                    let marks = &db.claim_pending;
                    let since = marks.get(wtxn, &one.ordinal).map_err(TxnErr::from_heed)?;
                    if since == Some(one.since) {
                        marks
                            .delete(wtxn, &one.ordinal)
                            .map_err(TxnErr::from_heed)?;
                    }
                }
                Ok(batch.len())
            })
        })
    }
}

impl ClaimIndex for LmdbStore {
    fn pending_claim_count(&self, pot_id: &PotId) -> Result<usize, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        let pending = db.read_txn(|rtxn| db.claim_pending.len(rtxn).map_err(map_heed_err))?;
        Ok(pending as usize)
    }

    fn claim_index_status(&self, pot_id: &PotId) -> Result<ClaimIndexStatus, StoreError> {
        Ok(ClaimIndexStatus {
            pending: self.pending_claim_count(pot_id)?,
            embedder: self.vectors.embedder(pot_id)?,
        })
    }

    fn embed_claims(
        &self,
        pot_id: &PotId,
        embedder: &dyn Embedder,
        budget: usize,
    ) -> Result<(usize, usize), StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        let (mut tried, mut done) = (0, 0);
        while tried < budget {
            let size = EMBED_BATCH.min(budget - tried);
            let batch = db.read_txn(|rtxn| pending(&db, rtxn, size))?;
            if batch.is_empty() {
                break;
            }
            tried += batch.len();
            done += self.store_vectors(pot_id, &db, embedder, batch)?;
        }
        let left = db.read_txn(|rtxn| db.claim_pending.len(rtxn).map_err(map_heed_err))?;
        Ok((done, left as usize))
    }

    fn rebuild_claim_index(&self, pot_id: &PotId) -> Result<(), StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        // Under the lock of the files, so that no drain clears a mark whose
        // vector goes (`IDX-8`).
        self.vectors.change(pot_id, |files| {
            db.write_txn(|wtxn| {
                let revision = db.read_revision(wtxn)?;
                for ordinal in &read_bitmap(&db.meta, wtxn, "all_ordinals")? {
                    db.claim_pending
                        .put(wtxn, &ordinal, &revision.0)
                        .map_err(TxnErr::from_heed)?;
                }
                Ok(())
            })?;
            files.clear()
        })
    }

    fn find_similar_claims(
        &self,
        reader: &Reader,
        filter: &ClaimQueryFilter,
        near: &Near<'_>,
    ) -> Result<Vec<(ClaimRow, Option<f32>)>, StoreError> {
        self.score_matching(reader, filter, near, None, &|_| true)
    }

    fn exact_pages(
        &self,
        reader: &Reader,
        filter: &ClaimQueryFilter,
        lookup: &ExactLookup<'_>,
    ) -> Result<Option<BTreeMap<Include, ClaimPage>>, StoreError> {
        if reader.allowed.is_some() || filter.include_invalidated || filter.limit.is_some() {
            return Ok(None);
        }
        let db = self.pool.get_or_open(&reader.pot_id)?;
        db.prepare_retrieval();
        // Take the file lock *before* opening the one read transaction for
        // selection, scoring and the page (IDX-6, RET-6).
        match lookup.near {
            Some(_) => self.vectors.read(&reader.pot_id, |files| {
                db.read_txn(|txn| db.pages(txn, filter, lookup, Some(files)))
            }),
            None => db.read_txn(|txn| db.pages(txn, filter, lookup, None)),
        }
    }

    fn score_matching(
        &self,
        reader: &Reader,
        filter: &ClaimQueryFilter,
        near: &Near<'_>,
        environment: Option<&str>,
        wants: &dyn Fn(&ClaimRow) -> bool,
    ) -> Result<Vec<(ClaimRow, Option<f32>)>, StoreError> {
        // Moving a predicate ahead of either cut could promote a different row.
        let before = filter.limit.is_none() && near.limit == usize::MAX;
        let db = self.pool.get_or_open(&reader.pot_id)?;
        let (found, measured) = db.read_txn(|rtxn| {
            let found = if before {
                let allowed = in_environment(&db, rtxn, filter, environment)?;
                let mut found = Vec::new();
                visit_allowed(&db, rtxn, reader, filter, &allowed, |ord, row| {
                    if wants(&row) {
                        found.push((ord, row));
                    }
                })?;
                found.sort_unstable_by(|(_, a), (_, b)| a.record_id.cmp(&b.record_id));
                found
            } else {
                matching_claims(&db, rtxn, reader, filter)?
            };
            let mut measured: RoaringBitmap = found.iter().map(|(ordinal, _)| *ordinal).collect();
            for mark in db.claim_pending.iter(rtxn).map_err(map_heed_err)? {
                measured.remove(mark.map_err(map_heed_err)?.0);
            }
            Ok((found, measured))
        })?;
        // After the transaction, because this can wait for a drain (`IDX-6`).
        let pot_id = &reader.pot_id;
        let hits = match measured.is_empty() {
            true => Vec::new(),
            false => {
                self.vectors
                    .search(pot_id, near.embedder_id, near.vector, &measured, near.limit)?
            }
        };
        let similarity: BTreeMap<u32, f32> = hits.into_iter().collect();
        let found = found.into_iter();
        Ok(found
            .filter(|(_, claim)| before || wants(claim))
            .map(|(ordinal, claim)| (claim, similarity.get(&ordinal).copied()))
            .collect())
    }

    fn find_candidates(
        &self,
        reader: &Reader,
        filter: &ClaimQueryFilter,
        lookup: &Lookup<'_>,
    ) -> Result<Candidates, StoreError> {
        let db = self.pool.get_or_open(&reader.pot_id)?;
        let picked = db.read_txn(|rtxn| {
            let allowed = allowed_claims(&db, rtxn, filter)?;
            if reader.allowed.is_some() || allowed.len() <= lookup.whole as u64 {
                return Ok(None);
            }
            let mut picked = with_words(&db, rtxn, lookup.words, &allowed, lookup.by_words)?;
            picked.extend(allowed.iter().rev().take(lookup.newest));
            let mut measured = RoaringBitmap::new();
            if lookup.near.is_some() {
                let mut waiting = RoaringBitmap::new();
                for mark in db.claim_pending.iter(rtxn).map_err(map_heed_err)? {
                    waiting.insert(mark.map_err(map_heed_err)?.0);
                }
                measured = &allowed - waiting;
            }
            Ok(Some((picked, measured, allowed, db.read_revision(rtxn)?)))
        })?;
        let Some((mut picked, measured, allowed, revision)) = picked else {
            let claims = match &lookup.near {
                Some(near) => {
                    let every = Near {
                        limit: usize::MAX,
                        ..*near
                    };
                    self.find_similar_claims(reader, filter, &every)?
                }
                None => {
                    let found = self.find_claims(reader, filter)?.into_iter();
                    found.map(|claim| (claim, None)).collect()
                }
            };
            let allowed = claims.len();
            return Ok(Candidates { claims, allowed });
        };
        // Outside of a transaction, because this can wait for a drain (`IDX-6`).
        let mut similarity = BTreeMap::new();
        if let Some(near) = &lookup.near {
            let search = |among: &RoaringBitmap, limit| {
                let vectors = &self.vectors;
                vectors.search(&reader.pot_id, near.embedder_id, near.vector, among, limit)
            };
            let extra = &picked & &measured;
            similarity.extend(search(&extra, usize::MAX)?);
            similarity.extend(search(&measured, near.limit)?);
            picked.extend(similarity.keys());
        }
        db.read_txn(|rtxn| {
            let allowed = match db.read_revision(rtxn)? == revision {
                true => allowed,
                false => allowed_claims(&db, rtxn, filter)?,
            };
            picked &= &allowed;
            // A claim that changed since does not have the similarity it had.
            for ordinal in &picked {
                if !similarity.contains_key(&ordinal) {
                    continue;
                }
                let mark = db.claim_pending.get(rtxn, &ordinal);
                if mark.map_err(map_heed_err)?.is_some() {
                    similarity.remove(&ordinal);
                }
            }
            let found = read_allowed(&db, rtxn, reader, filter, &picked)?.into_iter();
            Ok(Candidates {
                claims: found
                    .map(|(ordinal, claim)| (claim, similarity.get(&ordinal).copied()))
                    .collect(),
                allowed: allowed.len() as usize,
            })
        })
    }
}

// ---------------------------------------------------------------------------
// GraphInspection (Bounded frontier BFS using RoaringBitmap adjacency indexes)
// ---------------------------------------------------------------------------

fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, StoreError> {
    serde_json::from_slice(bytes).map_err(|e| StoreError::Internal(e.to_string()))
}

fn read_entity(db: &PotDb, rtxn: &RoTxn<'_>, key: &str) -> Result<Option<GraphEntity>, StoreError> {
    let bytes = lookup(&db.entities, rtxn, key)?;
    let entity = bytes.map(|bytes| codec::decode_entity(key, bytes));
    entity.transpose()
}

fn read_claims(
    db: &PotDb,
    rtxn: &RoTxn<'_>,
    ordinals: &RoaringBitmap,
) -> Result<Vec<ClaimRow>, StoreError> {
    let mut claims = Vec::with_capacity(ordinals.len() as usize);
    for ordinal in ordinals {
        if let Some(bytes) = db.claims.get(rtxn, &ordinal).map_err(map_heed_err)? {
            claims.push(codec::decode_claim(&db.pot_id, bytes)?);
        }
    }
    Ok(claims)
}

fn seen_entity(
    db: &PotDb,
    rtxn: &RoTxn<'_>,
    reader: &Reader,
    key: &str,
) -> Result<Option<GraphEntity>, StoreError> {
    let entity = read_entity(db, rtxn, key)?;
    Ok(entity.filter(|one| reader.sees(&one.properties)))
}

fn seen_claims(
    db: &PotDb,
    rtxn: &RoTxn<'_>,
    reader: &Reader,
    ordinals: &RoaringBitmap,
) -> Result<Vec<ClaimRow>, StoreError> {
    let mut claims = read_claims(db, rtxn, ordinals)?;
    claims.retain(|claim| reader.sees(&claim.properties));
    Ok(claims)
}

impl GraphInspection for LmdbStore {
    fn neighborhood(&self, reader: &Reader, walk: &Walk) -> Result<GraphSlice, StoreError> {
        let db = self.pool.get_or_open(&reader.pot_id)?;
        db.read_txn(|rtxn| {
            if seen_entity(&db, rtxn, reader, &walk.root)?.is_none() {
                return Ok(GraphSlice::default());
            }
            let matching = walk
                .predicate_filter()
                .map(|accept| matching_names(&db.idx_predicate, rtxn, accept))
                .transpose()?;
            // Claims that were returned before, and those that never are.
            let mut done = read_bitmap(&db.idx_minority, rtxn, "_retired")?;
            let (keys, drawn) = walk.run(|frontier| {
                let mut touching = incident(&db, rtxn, frontier, walk.outward, walk.inward)?;
                if let Some(matching) = &matching {
                    touching &= matching;
                }
                touching -= &done;
                done |= &touching;
                seen_claims(&db, rtxn, reader, &touching)
            })?;
            let mut entities = Vec::with_capacity(keys.len());
            for key in &keys {
                entities.extend(seen_entity(&db, rtxn, reader, key)?);
            }
            Ok(GraphSlice::new(entities, drawn))
        })
    }

    fn overview(&self, reader: &Reader, view: &Overview) -> Result<GraphSlice, StoreError> {
        let db = self.pool.get_or_open(&reader.pot_id)?;
        db.read_txn(|rtxn| {
            let mut entities: Vec<GraphEntity> = Vec::new();
            let mut cut = false;
            'pages: for last in [false, true] {
                for row in db.entities.iter(rtxn).map_err(map_heed_err)? {
                    let (key, bytes) = row.map_err(map_heed_err)?;
                    if Overview::comes_last(key) != last {
                        continue;
                    }
                    let entity = codec::decode_entity(key, bytes)?;
                    if !reader.sees(&entity.properties) {
                        continue;
                    }
                    if entities.len() == MAX_NODES {
                        cut = true;
                        break 'pages;
                    }
                    entities.push(entity);
                }
            }
            let retired = read_bitmap(&db.idx_minority, rtxn, "_retired")?;
            let keys: Vec<&str> = entities.iter().map(|one| one.key.as_str()).collect();
            let mut drawn = view.run(&keys, |key| {
                let leaving = read_bitmap(&db.idx_subject, rtxn, key)? - &retired;
                seen_claims(&db, rtxn, reader, &leaving)
            })?;
            drawn.truncated |= cut;
            Ok(GraphSlice::new(entities, drawn))
        })
    }
}

// ---------------------------------------------------------------------------
// GraphAnalytics (Bitmap cardinality counts)
// ---------------------------------------------------------------------------

fn active_count(
    db: &PotDb,
    txn: &RoTxn<'_>,
    all: &RoaringBitmap,
    at: UtcMicros,
) -> Result<usize, StoreError> {
    // CLM-9 counts a claim until its end, even before its start.
    let ended = all & read_bitmap(&db.idx_minority, txn, "_invalidated")?;
    let open = holding(db, txn, &ended, Some(at), |one| {
        one.end().is_some_and(|end| end > at)
    })?;
    let mut inactive = read_bitmap(&db.idx_minority, txn, "_retired")?;
    inactive |= ended - open;
    Ok(all.difference_len(&inactive) as usize)
}

impl GraphAnalytics for LmdbStore {
    fn all_labels(&self, pot_id: &PotId) -> Result<Vec<(EntityKey, Vec<EntityLabel>)>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let entities = db.entities.iter(rtxn).map_err(map_heed_err)?;
            let labels = entities.map(|item| {
                let (key, bytes) = item.map_err(map_heed_err)?;
                codec::entity_labels(key, bytes)
            });
            labels.collect()
        })
    }

    fn check_indexes(
        &self,
        pot_id: &PotId,
        repair: bool,
    ) -> Result<BTreeMap<String, usize>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        if repair {
            db.complete_retrieval()?;
        }
        let counts = db.read_txn(|rtxn| Ok(Broken::find(&db, rtxn)?.count()))?;
        if !repair || counts.is_empty() {
            return Ok(counts);
        }
        db.write_txn(|wtxn| {
            let broken = Broken::find(&db, wtxn)?;
            broken.repair(&db, wtxn)?;
            Ok(broken.count())
        })
    }

    fn claim_summary(&self, reader: &Reader) -> Result<ClaimSummary, StoreError> {
        let db = self.pool.get_or_open(&reader.pot_id)?;
        db.read_txn(|rtxn| {
            let claims = db.claims.iter(rtxn).map_err(map_heed_err)?;
            if reader.allowed.is_some() {
                let mut counts = ClaimCounter::default();
                for item in claims {
                    let (_, bytes) = item.map_err(map_heed_err)?;
                    let claim = codec::decode_claim(&db.pot_id, bytes)?;
                    if reader.sees(&claim.properties) {
                        counts.observe(&(&claim).into());
                    }
                }
                return Ok(counts.finish());
            }
            ClaimSummary::of(claims.map(|item| {
                let (_, bytes) = item.map_err(map_heed_err)?;
                codec::claim_facts(bytes)
            }))
        })
    }

    fn totals(&self, reader: &Reader, at: UtcMicros) -> Result<(usize, usize), StoreError> {
        if reader.allowed.is_some() {
            let counts = self.counts(reader, at)?;
            return Ok((counts.entity_count, counts.active_claim_count));
        }
        let db = self.pool.get_or_open(&reader.pot_id)?;
        db.read_txn(|txn| {
            let entities = db.entities.len(txn).map_err(map_heed_err)?;
            let all = read_bitmap(&db.meta, txn, ALL_CLAIMS)?;
            Ok((entities as usize, active_count(&db, txn, &all, at)?))
        })
    }

    fn counts(&self, reader: &Reader, at: UtcMicros) -> Result<GraphCounts, StoreError> {
        let db = self.pool.get_or_open(&reader.pot_id)?;
        db.read_txn(|rtxn| {
            let mut by_label: BTreeMap<String, usize> = BTreeMap::new();
            let mut entity_count = 0usize;
            for item in db.entities.iter(rtxn).map_err(map_heed_err)? {
                let (key, bytes) = item.map_err(map_heed_err)?;
                // Whoever sees the whole pot needs only the labels.
                let labels = match reader.allowed {
                    None => codec::entity_labels(key, bytes)?.1,
                    Some(_) => {
                        let entity = codec::decode_entity(key, bytes)?;
                        if !reader.sees(&entity.properties) {
                            continue;
                        }
                        entity.labels
                    }
                };
                entity_count += 1;
                for lbl in labels {
                    *by_label.entry(lbl.spec().name.to_string()).or_insert(0) += 1;
                }
            }

            let mut all = read_bitmap(&db.meta, rtxn, "all_ordinals")?;
            if reader.allowed.is_some() {
                let mut visible = RoaringBitmap::new();
                let any_time = ClaimQueryFilter {
                    include_invalidated: true,
                    ..Default::default()
                };
                visit_allowed(&db, rtxn, reader, &any_time, &all, |ordinal, _| {
                    visible.insert(ordinal);
                })?;
                all = visible;
            }
            let active = active_count(&db, rtxn, &all, at)?;

            let mut by_pred: BTreeMap<String, usize> = BTreeMap::new();
            for item in db.idx_predicate.iter(rtxn).map_err(map_heed_err)? {
                let (pred, bytes) = item.map_err(map_heed_err)?;
                let bm = RoaringBitmap::deserialize_from(bytes)
                    .map_err(|e| StoreError::Internal(e.to_string()))?;
                let count = bm.intersection_len(&all) as usize;
                if count > 0 {
                    by_pred.insert(pred.to_string(), count);
                }
            }

            Ok(GraphCounts {
                entity_count,
                active_claim_count: active,
                total_claim_count: all.len() as usize,
                entities_by_label: by_label,
                claims_by_predicate: by_pred,
            })
        })
    }
}

// ---------------------------------------------------------------------------
// GraphSnapshot
// ---------------------------------------------------------------------------

fn snapshot_entities<'a>(
    db: &PotDb,
    txn: &'a RoTxn<'_>,
) -> Result<impl Iterator<Item = Result<SnapshotEntity, StoreError>> + 'a, StoreError> {
    let entities = db.entities.iter(txn).map_err(map_heed_err)?;
    Ok(entities.map(|item| {
        let (key, bytes) = item.map_err(map_heed_err)?;
        let mut e = codec::decode_entity(key, bytes)?;
        if e.key.as_str() != key {
            return Err(StoreError::Internal(format!("wrong entity at {key:?}")));
        }
        e.properties.insert("record_id".into(), e.record_id.into());
        let mut labels: Vec<_> = e.labels.iter().map(|l| l.spec().name.to_owned()).collect();
        labels.sort_unstable();
        Ok(SnapshotEntity {
            key: e.key.0,
            labels,
            properties: e.properties,
        })
    }))
}

/// Every stored claim has a record ID. Its index already has snapshot order,
/// unlike the ordinal table. Don't publish a partial graph if the index needs repair.
fn snapshot_claims<'a>(
    db: &'a PotDb,
    txn: &'a RoTxn<'_>,
) -> Result<impl Iterator<Item = Result<SnapshotClaim, StoreError>> + 'a, StoreError> {
    let ids = &db.claim_by_record_id;
    let broken = || StoreError::Internal("corrupt claim record ID index; run graph repair".into());
    if ids.len(txn).map_err(map_heed_err)? != db.claims.len(txn).map_err(map_heed_err)? {
        return Err(broken());
    }
    let rows = ids.iter(txn).map_err(map_heed_err)?.map(move |item| {
        let (id, ordinal) = item.map_err(map_heed_err)?;
        let bytes = db.claims.get(txn, &ordinal).map_err(map_heed_err)?;
        let c = codec::decode_claim(&db.pot_id, bytes.ok_or_else(broken)?)?;
        if c.record_id != id {
            return Err(broken());
        }
        if c.retired {
            return Ok(None);
        }
        Ok(Some(SnapshotClaim {
            record_id: Some(c.record_id),
            claim_key: c.claim_key,
            predicate: c.predicate,
            subject_key: c.subject_key,
            object_key: c.object_key,
            source_system: c.source_system,
            source_ref: c.source_ref,
            fact: c.fact,
            subgraph: c.subgraph,
            truth: c.truth.map(|t| t.as_str().to_string()),
            description: c.description,
            environment: c.environment,
            mutation_id: c.mutation_id,
            graph_contract_version: None,
            ontology_version: None,
            valid_at: c.interval.valid_at.map(UtcMicros::to_iso8601),
            invalid_at: c.interval.invalid_at.map(UtcMicros::to_iso8601),
            observed_at: c.observed_at.map(UtcMicros::to_iso8601),
            valid_until: c.interval.valid_until.map(UtcMicros::to_iso8601),
            confidence: c.confidence,
            evidence_strength: c.evidence_strength.as_str().to_string(),
            source_refs: c.source_refs,
            evidence: c.evidence,
            fact_embedding: c.fact_embedding,
            properties: c.properties,
        }))
    });
    Ok(rows.filter_map(Result::transpose))
}

fn write_rows<T: Serialize>(
    out: &mut dyn Write,
    rows: impl Iterator<Item = Result<T, StoreError>>,
) -> Result<usize, StoreError> {
    let error = |e: serde_json::Error| StoreError::Snapshot(e.to_string());
    let mut json = serde_json::Serializer::new(out);
    let mut array = json.serialize_seq(None).map_err(error)?;
    let mut count = 0;
    for row in rows {
        array.serialize_element(&row?).map_err(error)?;
        count += 1;
    }
    array.end().map_err(error)?;
    Ok(count)
}

impl GraphSnapshot for LmdbStore {
    fn export_snapshot(&self, pot_id: &PotId) -> Result<SnapshotV2, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            Ok(SnapshotV2 {
                format_version: SNAPSHOT_FORMAT_VERSION.to_string(),
                pot_id: pot_id.0.clone(),
                entities: snapshot_entities(&db, rtxn)?.collect::<Result<_, _>>()?,
                claims: snapshot_claims(&db, rtxn)?.collect::<Result<_, _>>()?,
            })
        })
    }

    fn write_snapshot(
        &self,
        pot_id: &PotId,
        out: &mut dyn Write,
    ) -> Result<(usize, usize), StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        let error = |e: std::io::Error| StoreError::Snapshot(e.to_string());
        db.read_txn(|txn| {
            write!(
                out,
                "{{\"format_version\":{},\"pot_id\":{},\"entities\":",
                serde_json::json!(SNAPSHOT_FORMAT_VERSION),
                serde_json::json!(pot_id),
            )
            .map_err(error)?;
            let entities = write_rows(out, snapshot_entities(&db, txn)?)?;
            out.write_all(b",\"claims\":").map_err(error)?;
            let claims = write_rows(out, snapshot_claims(&db, txn)?)?;
            out.write_all(b"}").map_err(error)?;
            Ok((entities, claims))
        })
    }

    fn import_snapshot(
        &self,
        pot_id: &PotId,
        snapshot: &SnapshotV2,
        expected_version: Revision,
        execution: Option<(&MutationId, &Fingerprint)>,
        provenance: Option<&ProvenanceContext>,
    ) -> Result<AppliedMutation, StoreError> {
        let raw =
            serde_json::to_value(snapshot).map_err(|e| StoreError::Snapshot(e.to_string()))?;
        let normalized = normalize_snapshot_v2(&raw, pot_id.as_str())
            .map_err(|e| StoreError::Snapshot(e.to_string()))?;

        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            if let Some((mutation_id, fingerprint)) = execution {
                if let Some(before) = replay(&db, wtxn, mutation_id, fingerprint)? {
                    return Ok(before);
                }
            }
            let current_rev = db.read_revision(wtxn).map_err(TxnErr::Store)?;
            if current_rev != expected_version {
                return Err(TxnErr::Store(StoreError::VersionConflict {
                    expected: expected_version,
                    actual: current_rev,
                }));
            }

            let existing_entities = snapshot_entities(&db, wtxn)?.collect::<Result<Vec<_>, _>>()?;
            let existing_claims = snapshot_claims(&db, wtxn)?.collect::<Result<Vec<_>, _>>()?;
            validate_snapshot_merge(&existing_entities, &existing_claims, &normalized)
                .map_err(|e| TxnErr::Store(StoreError::Snapshot(e.to_string())))?;
            let mut view = TxnView { db: &db, txn: wtxn };
            let (delta, mut result) = Delta::of_snapshot(&mut view, pot_id, &normalized)?;
            let written = execution.map_or("snapshot-import", |(_, one)| one.as_str());
            let (revision, header) = commit(&db, wtxn, &delta, provenance, true, written)?;
            result.commit_id = Some(header.commit_id);
            if let Some((mutation_id, fingerprint)) = execution {
                keep_receipt(&db, wtxn, mutation_id, fingerprint, revision, &result)?;
            }
            Ok(AppliedMutation {
                disposition: WriteDisposition::Applied,
                revision,
                result,
            })
        })
    }
}

// ---------------------------------------------------------------------------
// GraphJournal
// ---------------------------------------------------------------------------

impl GraphJournal for LmdbStore {
    fn journal_status(
        &self,
        pot_id: &PotId,
    ) -> Result<potpie_core::journal::JournalState, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| db.read_journal_state(rtxn))
    }

    fn is_durable(&self) -> bool {
        true
    }

    fn disable_rollback(&self, pot_id: &PotId) -> Result<JournalState, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            let mut state = db.read_journal_state(wtxn)?;
            state.rollback_enabled = false;
            db.write_journal_state(wtxn, &state)?;
            Ok(state)
        })
    }

    fn set_resource_guard(
        &self,
        pot_id: &PotId,
        guard: Option<ResourceGuard>,
    ) -> Result<(), StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            let mut jstate = db.read_journal_state(wtxn).map_err(TxnErr::Store)?;
            jstate.resource_guard = guard.clone();
            db.write_journal_state(wtxn, &jstate)
        })
    }

    fn list_commits(
        &self,
        pot_id: &PotId,
        filter: &CommitFilter<'_>,
    ) -> Result<CommitPage, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let older = ..filter.before.unwrap_or(u64::MAX);
            let stored = db.commits.rev_range(rtxn, &older).map_err(map_heed_err)?;
            let headers = stored.map(|item| journal::read(item.map_err(map_heed_err)?.1));
            CommitPage::read(headers, filter)
        })
    }

    fn get_commit(
        &self,
        pot_id: &PotId,
        commit_id: &str,
    ) -> Result<Option<(CommitHeader, Delta)>, StoreError> {
        let Some(sequence) = commit_sequence(commit_id) else {
            return Ok(None);
        };
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let header: Option<CommitHeader> = read_commit(&db.commits, rtxn, sequence)?;
            let Some(header) = header.filter(|header| header.commit_id == commit_id) else {
                return Ok(None);
            };
            let delta = read_commit(&db.commit_deltas, rtxn, sequence)?;
            Ok(delta.map(|delta| (header, delta)))
        })
    }

    fn create_restore_preview(
        &self,
        pot_id: &PotId,
        request: &RestoreRequest<'_>,
    ) -> Result<(RestorePreview, RestorePlan), StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|txn| restore::create_preview(&mut TxnView { db: &db, txn }, request))
    }

    fn apply_restore_preview(
        &self,
        pot_id: &PotId,
        preview_id: &str,
        actor: &str,
        host: &str,
        now: UtcMicros,
    ) -> Result<AppliedRestore, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|txn| {
            let mut view = TxnView { db: &db, txn };
            restore::apply_preview(&mut view, preview_id, actor, host, now)
        })
    }
}

// ---------------------------------------------------------------------------
// PlanStore (Per-pot co-located, IdempotencyKeyV2.tla atomic reservation)
// ---------------------------------------------------------------------------

fn decode_plan(bytes: &[u8]) -> Result<PlanRecord, StoreError> {
    serde_json::from_slice(bytes).map_err(|e| StoreError::Internal(format!("corrupt plan: {e}")))
}

/// What [`PlanStore::add`] does, inside the transaction of its caller.
fn add_plan(
    db: &PotDb,
    wtxn: &mut RwTxn<'_>,
    plan: &PlanRecord,
    change: &MutationBatch,
) -> Result<Option<PlanRecord>, TxnErr> {
    let id = plan.plan_id.as_str();
    if let Some(key) = plan.idempotency_key.as_deref() {
        if !is_key(key) {
            let message = "an idempotency key has 1 to 511 bytes".to_owned();
            return Err(TxnErr::Store(StoreError::Validation(message)));
        }
        let owner = match db
            .plan_reservations
            .get(wtxn, key)
            .map_err(TxnErr::from_heed)?
        {
            Some(owner) => db.plans.get(wtxn, owner).map_err(TxnErr::from_heed)?,
            None => None,
        };
        let owner = owner.map(decode_plan).transpose().map_err(TxnErr::Store)?;
        if let Some(mut owner) = owner {
            if owner.request_fingerprint != plan.request_fingerprint {
                return Err(TxnErr::Store(StoreError::IdempotencyConflict {
                    key: key.to_owned(),
                }));
            }
            if !owner.status.has_failed() {
                return Ok(Some(owner));
            }
            owner.reserves_idempotency = false;
            db.plans
                .put(
                    wtxn,
                    owner.plan_id.as_str(),
                    &encode(&owner).map_err(TxnErr::Store)?,
                )
                .map_err(TxnErr::from_heed)?;
        }
        db.plan_reservations
            .put(wtxn, key, id)
            .map_err(TxnErr::from_heed)?;
    }
    db.plans
        .put(wtxn, id, &encode(plan).map_err(TxnErr::Store)?)
        .map_err(TxnErr::from_heed)?;
    db.plan_changes
        .put(wtxn, id, &journal::pack(&encode(change)?)?)
        .map_err(TxnErr::from_heed)?;
    Ok(None)
}

impl PlanStore for LmdbStore {
    fn get(&self, pot_id: &PotId, plan_id: &PlanId) -> Result<Option<PlanRecord>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let found = lookup(&db.plans, rtxn, plan_id.as_str())?;
            found.map(decode_plan).transpose()
        })
    }

    fn list(&self, pot_id: &PotId) -> Result<Vec<PlanRecord>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let plans = db.plans.iter(rtxn).map_err(map_heed_err)?;
            plans
                .map(|item| decode_plan(item.map_err(map_heed_err)?.1))
                .collect()
        })
    }

    fn change(
        &self,
        pot_id: &PotId,
        plan_id: &PlanId,
    ) -> Result<Option<MutationBatch>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let found = lookup(&db.plan_changes, rtxn, plan_id.as_str())?;
            found.map(journal::read).transpose()
        })
    }

    fn add(
        &self,
        plan: &PlanRecord,
        change: &MutationBatch,
    ) -> Result<Option<PlanRecord>, StoreError> {
        let db = self.pool.get_or_open(&plan.pot_id)?;
        db.write_txn(|wtxn| add_plan(&db, wtxn, plan, change))
    }

    fn add_and_apply(
        &self,
        graph: &dyn GraphStore,
        plan: &PlanRecord,
        mutation: &PreparedMutation,
    ) -> Result<Option<PlanRecord>, StoreError> {
        if !std::ptr::addr_eq(graph, self) {
            return Ok(None);
        }
        let db = self.pool.get_or_open(&plan.pot_id)?;
        let provenance = plan.write_provenance();
        db.write_txn(|wtxn| {
            if let Some(owner) = add_plan(&db, wtxn, plan, &mutation.batch)? {
                return Ok(Some(owner));
            }
            let (pot_id, expected) = (&plan.pot_id, plan.expected_revision);
            let applied = apply(&db, wtxn, pot_id, expected, mutation, Some(&provenance))?;
            let landed = plan.landed_at(applied.revision);
            db.plans
                .put(wtxn, plan.plan_id.as_str(), &encode(&landed)?)
                .map_err(TxnErr::from_heed)?;
            Ok(Some(landed))
        })
    }

    fn owner_of(
        &self,
        pot_id: &PotId,
        idempotency_key: &str,
    ) -> Result<Option<PlanRecord>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        if !is_key(idempotency_key) {
            return Ok(None);
        }
        db.read_txn(|rtxn| {
            let owner = db
                .plan_reservations
                .get(rtxn, idempotency_key)
                .map_err(map_heed_err)?;
            let Some(owner) = owner else {
                return Ok(None);
            };
            let plan = db.plans.get(rtxn, owner).map_err(map_heed_err)?;
            plan.map(decode_plan).transpose()
        })
    }

    fn compare_and_set(
        &self,
        expected: &PlanRecord,
        replacement: &PlanRecord,
    ) -> Result<bool, StoreError> {
        let db = self.pool.get_or_open(&expected.pot_id)?;
        let id = expected.plan_id.as_str();
        db.write_txn(|wtxn| {
            let found = db.plans.get(wtxn, id).map_err(TxnErr::from_heed)?;
            let current = found.map(decode_plan).transpose().map_err(TxnErr::Store)?;
            if current.as_ref() != Some(expected) {
                return Ok(false);
            }
            db.plans
                .put(wtxn, id, &encode(replacement).map_err(TxnErr::Store)?)
                .map_err(TxnErr::from_heed)?;
            Ok(true)
        })
    }
}

// ---------------------------------------------------------------------------
// InboxStore (co-located per-pot LMDB named database `inbox`)
// ---------------------------------------------------------------------------

fn read_inbox_item(
    db: &PotDb,
    txn: &RoTxn<'_>,
    item_id: &str,
) -> Result<Option<InboxItem>, StoreError> {
    lookup(&db.inbox, txn, item_id)?
        .map(decode_inbox_item)
        .transpose()
}

fn decode_inbox_item(bytes: &[u8]) -> Result<InboxItem, StoreError> {
    serde_json::from_slice(bytes)
        .map_err(|e| StoreError::Internal(format!("corrupt inbox item: {e}")))
}

fn write_inbox_item(db: &PotDb, txn: &mut RwTxn<'_>, item: &InboxItem) -> Result<(), TxnErr> {
    let bytes = serde_json::to_vec(item).map_err(|e| StoreError::Internal(e.to_string()))?;
    db.inbox
        .put(txn, &item.item_id, &bytes)
        .map_err(TxnErr::from_heed)
}

impl InboxStore for LmdbStore {
    fn add_inbox_item(&self, item: &InboxItem) -> Result<(), StoreError> {
        let db = self.pool.get_or_open(&item.pot_id)?;
        db.write_txn(|wtxn| {
            if read_inbox_item(&db, wtxn, &item.item_id)?.is_some() {
                return Err(TxnErr::Store(StoreError::Validation(format!(
                    "inbox item '{}' already exists",
                    item.item_id
                ))));
            }
            write_inbox_item(&db, wtxn, item)
        })
    }

    fn get_inbox_item(
        &self,
        pot_id: &PotId,
        item_id: &str,
    ) -> Result<Option<InboxItem>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| read_inbox_item(&db, rtxn, item_id))
    }

    fn list_inbox_items(
        &self,
        pot_id: &PotId,
        filter: &InboxFilter,
        limit: usize,
    ) -> Result<Vec<InboxItem>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        let mut found = Vec::new();
        db.read_txn(|rtxn| {
            for entry in db.inbox.iter(rtxn).map_err(map_heed_err)? {
                let item = decode_inbox_item(entry.map_err(map_heed_err)?.1)?;
                if filter.matches(&item) {
                    found.push(item);
                }
            }
            Ok(())
        })?;
        Ok(InboxFilter::newest(found, limit))
    }

    fn change_inbox_item(
        &self,
        pot_id: &PotId,
        item_id: &str,
        change: &InboxChange,
    ) -> Result<Option<(InboxItem, Option<InboxRefusal>)>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            let Some(mut item) = read_inbox_item(&db, wtxn, item_id)? else {
                return Ok(None);
            };
            let refusal = item.apply(change);
            if refusal.is_none() {
                write_inbox_item(&db, wtxn, &item)?;
            }
            Ok(Some((item, refusal)))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use potpie_core::mutations::{EdgeUpsert, EntityUpsert, MutationBatch};
    use potpie_store::memory::MemoryGraphStore;
    use potpie_store::HashEmbedder;
    use potpie_store::{conformance, PlanStatus, ResourceIndex};
    use proptest::prelude::*;
    use tempfile::TempDir;

    fn temp_store() -> (TempDir, LmdbStore) {
        let dir = TempDir::new().unwrap();
        let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        (dir, store)
    }

    #[test]
    fn adopt_outgrows_the_eighth_map_and_survives_reopen() {
        let (dir, store) = temp_store();
        let id = PotId::from("large");
        let db = store.pool.get_or_open(&id).unwrap();
        // Scale down the starting map, not the number of real MapFull retries.
        // SAFETY: this test alone owns the store and no transaction is open.
        unsafe { db.env.resize(64 * 1024) }.unwrap();
        let eighth = db.env.info().map_size << 7;
        drop(db);
        let pot = adopt::WholePot {
            revision: Revision(42),
            legacy: (0..128)
                .map(|i| (format!("record/{i}"), "x".repeat(eighth / 128).into()))
                .collect(),
            ..Default::default()
        };
        store.adopt(&id, &pot).unwrap();
        drop(store);
        let reopened = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        assert_eq!(reopened.whole(&id).unwrap(), pot);
    }

    #[test]
    fn lmdb_passes_mutation_door_conformance() {
        let (_dir, store) = temp_store();
        conformance::verify_mutation_door_contract(&store);
        conformance::verify_settled_write_contract(&store);
    }

    #[test]
    fn lmdb_passes_plan_store_conformance() {
        let (_dir, store) = temp_store();
        conformance::verify_plan_store_contract(&store);
    }

    /// PLN-12.
    #[test]
    fn a_plan_lands_with_its_change_or_not_at_all() {
        let (_dir, store) = temp_store();
        let pot = PotId::from("pot-at-once");
        let write = |id: &str, expected: u64, entity: &str| {
            let entity = EntityUpsert {
                entity_key: entity.to_owned(),
                labels: vec![EntityLabel::Service],
                properties: BTreeMap::new(),
            };
            let batch = MutationBatch {
                entity_upserts: vec![entity],
                ..MutationBatch::default()
            };
            let mutation = PreparedMutation::from_batch(Some(MutationId::from(id)), batch);
            let plan = PlanRecord {
                plan_id: PlanId::from(id),
                pot_id: pot.clone(),
                mutation_id: MutationId::from(id),
                idempotency_key: Some(id.to_owned()),
                reserves_idempotency: true,
                request_fingerprint: Fingerprint::from("request"),
                batch_fingerprint: mutation.batch_fingerprint.clone(),
                status: PlanStatus::Committing,
                risk: potpie_core::mutations::MutationRisk::Low,
                approval: None,
                expected_revision: Revision(expected),
                committed_revision: None,
                provenance: ProvenanceContext::default(),
                created_at: UtcMicros(1),
                expires_at: UtcMicros(9),
                updated_at: UtcMicros(1),
            };
            (plan, mutation)
        };
        let transactions = || {
            let db = store.pool.get_or_open(&pot).unwrap();
            db.env.info().last_txn_id
        };
        let (plan, mutation) = write("one", 0, "service:a");
        let elsewhere = temp_store();
        let apart = store.add_and_apply(&elsewhere.1, &plan, &mutation);
        assert_eq!(apart.unwrap(), None);

        let before = transactions();
        let landed = store.add_and_apply(&store, &plan, &mutation).unwrap();
        assert_eq!(transactions(), before + 1);
        assert_eq!(landed, Some(plan.landed_at(Revision(1))));
        assert_eq!(store.get(&pot, &plan.plan_id).unwrap(), landed);
        assert_eq!(
            store.change(&pot, &plan.plan_id).unwrap(),
            Some(mutation.batch.clone())
        );
        let found = store.lookup_execution(&pot, &plan.mutation_id, &plan.batch_fingerprint);
        assert!(matches!(found.unwrap(), MutationExecutionLookup::Found(_)));

        // The owner of the key is the answer, and nothing else is written.
        let (mut other, change) = write("two", 1, "service:b");
        other.idempotency_key = plan.idempotency_key;
        let owner = store.add_and_apply(&store, &other, &change).unwrap();
        assert_eq!(owner, landed);

        let refused = [
            write("late", 0, "service:b"),
            write("long", 1, &format!("service:{}", "n".repeat(600))),
        ];
        let refused = refused.map(|(plan, mutation)| {
            let error = store.add_and_apply(&store, &plan, &mutation).unwrap_err();
            assert_eq!(store.owner_of(&pot, plan.plan_id.as_str()).unwrap(), None);
            error
        });
        assert!(matches!(refused[0], StoreError::VersionConflict { .. }));
        assert!(matches!(refused[1], StoreError::Validation(_)));
        assert_eq!(store.list(&pot).unwrap().len(), 1);
        assert_eq!(store.current_version(&pot).unwrap(), Revision(1));
    }

    #[test]
    fn lmdb_inspection_passes_conformance() {
        let dir = TempDir::new().unwrap();
        let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        conformance::verify_inspection_contract(&store);
    }

    #[test]
    fn lmdb_inbox_store_passes_conformance_and_reopen() {
        let dir = TempDir::new().unwrap();
        {
            let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
            conformance::verify_inbox_store_contract(&store);
        }
        // Reopen LMDB and confirm persisted terminal inbox items survive.
        let reopened = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        let pot = PotId::from("pot-inbox");
        let item = reopened.get_inbox_item(&pot, "inb-1").unwrap().unwrap();
        assert_eq!(item.status, potpie_store::InboxStatus::Applied);
        assert_eq!(item.linked_plan_id.as_deref(), Some("plan-99"));
    }

    #[test]
    fn sqlite_resource_store_passes_conformance_and_reopen() {
        let dir = TempDir::new().unwrap();
        let embedder = HashEmbedder::new(64);
        {
            let store =
                SqliteResourceStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
            conformance::verify_resource_store_and_index_contract(&store, &embedder);
        }

        let pot = PotId::from("pot-res");
        let reopened = SqliteResourceStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        let search = |embedder: &HashEmbedder| {
            reopened.search_resources(&pot, "ERR_LIMIT", None, Some(embedder), 5)
        };
        assert_eq!(reopened.embed_pending(&pot, &embedder, 99).unwrap(), (2, 0));
        assert!(search(&embedder).unwrap()[0].similarity.is_some());

        // Another embedder is refused until the index is made anew.
        let another = HashEmbedder::new(128);
        let refused = search(&another).unwrap_err();
        assert!(matches!(refused, StoreError::EmbedderMismatch { .. }));
        reopened.rebuild_resource_index(&pot, None).unwrap();
        assert_eq!(reopened.embed_pending(&pot, &another, 99).unwrap(), (2, 0));
        assert!(search(&another).unwrap()[0].similarity.is_some());
    }

    #[test]
    fn lmdb_passes_snapshot_and_query_conformance() {
        let (_dir, store) = temp_store();
        conformance::verify_snapshot_and_query_contract(&store);
    }

    #[test]
    fn lmdb_passes_claim_index_conformance() {
        for memory_budget_mb in [None, Some(0)] {
            let dir = TempDir::new().unwrap();
            let options = LocalStoreOptions {
                memory_budget_mb,
                ..LocalStoreOptions::default()
            };
            let store = LmdbStore::open(dir.path(), options).unwrap();
            conformance::verify_claim_index_contract(&store);
        }
    }

    /// FIX-1: a write keeps every index true, and a repair makes damaged ones
    /// again.
    #[test]
    fn a_repair_makes_only_damaged_indexes_again() {
        let (_dir, store) = temp_store();
        conformance::verify_settled_write_contract(&store);
        conformance::verify_candidates_contract(&store);
        for pot in ["pot-settled", "pot-candidates"] {
            let sound = store.check_indexes(&PotId::from(pot), true).unwrap();
            assert_eq!(sound, BTreeMap::new());
        }

        let pot = PotId::from("pot-candidates");
        let revision = store.current_version(&pot).unwrap();
        let every = ClaimQueryFilter {
            predicates: vec!["OWNED_BY".into()],
            ..Default::default()
        };
        let find = || store.find_claims(&Reader::whole(&pot), &every).unwrap();
        let before = find();
        assert!(before.len() > 40);
        let db = store.pool.get_or_open(&pot).unwrap();
        db.write_txn(|wtxn| {
            let gone = db.idx_predicate.delete(wtxn, "OWNED_BY");
            gone.map_err(TxnErr::from_heed)?;
            db.idx_word.clear(wtxn).map_err(TxnErr::from_heed)?;
            let ghost = RoaringBitmap::from_iter([9_999]);
            write_bitmap(&db.idx_subject, wtxn, "service:ghost", ghost.clone())?;
            write_bitmap(&db.idx_service, wtxn, "ghost", ghost)?;
            let start = db::time_key(UtcMicros(-1), 9_999);
            db.claim_starts.put(wtxn, &start, &()).unwrap();
            let first = claim_ordinal(&db, wtxn, &before[0].record_id)?.unwrap();
            db.claim_ranks.put(wtxn, &first, b"broken").unwrap();
            db.claim_ranks.put(wtxn, &9_999, b"ghost").unwrap();
            let ids = &db.claim_by_record_id;
            ids.delete(wtxn, &before[0].record_id)
                .map_err(TxnErr::from_heed)?;
            ids.put(wtxn, "ghost", &7).map_err(TxnErr::from_heed)?;
            // The end of the only claim that has one moves.
            db.claim_ends.clear(wtxn).map_err(TxnErr::from_heed)?;
            let ghost = ClaimInterval {
                valid_at: None,
                invalid_at: Some(UtcMicros(i64::MAX)),
                valid_until: None,
            };
            let (key, start) = end_entry(ghost, 1).unwrap();
            let put = db.claim_ends.put(wtxn, &key, &start);
            put.map_err(TxnErr::from_heed)
        })
        .unwrap();
        let found = store.check_indexes(&pot, false).unwrap();
        assert_eq!(found["predicates"], 1);
        assert_eq!(found["subjects"], 1);
        assert_eq!(found["services"], 1);
        assert_eq!(found["record IDs"], 2);
        assert_eq!(found["claim ends"], 2);
        assert_eq!(found["claim starts"], 1);
        assert_eq!(found["claim ranks"], 2);
        assert!(found["words"] > 3);
        assert_eq!(store.current_version(&pot).unwrap(), revision);
        // There are as many record IDs as claims, but one points to another row.
        assert!(store.write_snapshot(&pot, &mut std::io::sink()).is_err());

        assert_eq!(store.check_indexes(&pot, true).unwrap(), found);
        assert_eq!(store.check_indexes(&pot, false).unwrap(), BTreeMap::new());
        assert!(store.current_version(&pot).unwrap() > revision);
        assert_eq!(find(), before);
        store.write_snapshot(&pot, &mut std::io::sink()).unwrap();
    }

    /// An older build stored the same list without runs. Both are sound.
    #[test]
    fn a_list_of_claims_is_stored_as_runs() {
        let (_dir, store) = temp_store();
        let pot = PotId::from("pot-runs");
        let change = |number| (number, None, Some([Some(1), None, None]));
        let changes: Vec<_> = (0..5_000).map(change).collect();
        set_times(&store, &pot, &changes, false);
        let db = store.pool.get_or_open(&pot).unwrap();
        let stored = |txn: &RoTxn<'_>| {
            let bytes = lookup(&db.idx_object, txn, "service:hub")?;
            Ok(bytes.unwrap().len())
        };
        assert!(db.read_txn(stored).unwrap() < 100);
        db.write_txn(|wtxn| {
            let mut plain = read_bitmap(&db.idx_object, wtxn, "service:hub")?;
            assert_eq!(plain.len(), 5_000);
            plain.remove_run_compression();
            let mut bytes = Vec::new();
            plain.serialize_into(&mut bytes).unwrap();
            assert!(bytes.len() > 8_000);
            let put = db.idx_object.put(wtxn, "service:hub", &bytes);
            put.map_err(TxnErr::from_heed)
        })
        .unwrap();
        assert_eq!(store.check_indexes(&pot, false).unwrap(), BTreeMap::new());
        set_times(&store, &pot, &[change(5_000)], false);
        assert!(db.read_txn(stored).unwrap() < 100);
        assert_eq!(store.check_indexes(&pot, false).unwrap(), BTreeMap::new());
    }

    #[test]
    fn lmdb_passes_candidates_conformance() {
        let (_dir, store) = temp_store();
        conformance::verify_candidates_contract(&store);
        conformance::verify_claim_times_contract(&store);
        let pot = PotId::from("pot-times");
        assert_eq!(store.check_indexes(&pot, false).unwrap(), BTreeMap::new());
    }

    #[test]
    fn lmdb_passes_visibility_conformance() {
        let (_dir, store) = temp_store();
        conformance::verify_visibility_contract(&store);
    }

    #[test]
    fn lmdb_passes_journal_restore_conformance() {
        let (_dir, store) = temp_store();
        conformance::verify_journal_restore_contract(&store);
    }

    #[test]
    fn persistence_survives_full_drop_and_reopen() {
        let dir = TempDir::new().unwrap();
        let pot = PotId::from("pot-persist");
        let t1 = UtcMicros::from_secs(1_700_000_000);

        let batch = MutationBatch {
            entity_upserts: vec![
                EntityUpsert {
                    entity_key: "service:auth".into(),
                    labels: vec![EntityLabel::Service],
                    properties: BTreeMap::new(),
                },
                EntityUpsert {
                    entity_key: "team:security".into(),
                    labels: vec![EntityLabel::Team],
                    properties: BTreeMap::new(),
                },
            ],
            edge_upserts: vec![EdgeUpsert {
                edge_type: "OWNED_BY".into(),
                from_entity_key: "service:auth".into(),
                to_entity_key: "team:security".into(),
                properties: BTreeMap::from([
                    (
                        "claim_key".into(),
                        serde_json::json!("claim:pot-persist:code_topology:service:auth:OWNED_BY:team:security:s1"),
                    ),
                    ("subgraph".into(), serde_json::json!("code_topology")),
                    ("truth".into(), serde_json::json!("authoritative_fact")),
                    ("evidence_strength".into(), serde_json::json!("deterministic")),
                    ("valid_at".into(), serde_json::json!(t1.to_iso8601())),
                ]),
            }],
            invalidations: vec![],
            claim_resolutions: vec![],
reviews: vec![],
        };
        let prepared = PreparedMutation::from_batch(Some(MutationId::from("m-persist")), batch);

        {
            let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
            let applied = store
                .compare_and_apply(&pot, Revision(0), &prepared, None)
                .unwrap();
            assert_eq!(applied.revision, Revision(1));
        } // Drop entire LmdbStore + close LMDB env

        let reopened = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        assert_eq!(reopened.current_version(&pot).unwrap(), Revision(1));
        assert_eq!(
            reopened
                .counts(&Reader::whole(&pot), UtcMicros::from_secs(2_000_000_000))
                .unwrap()
                .entity_count,
            2
        );
        assert_eq!(
            reopened
                .counts(&Reader::whole(&pot), UtcMicros::from_secs(2_000_000_000))
                .unwrap()
                .active_claim_count,
            1
        );

        // Receipt survived reopen -> replay succeeds even with stale Revision(0).
        let replay = reopened
            .compare_and_apply(&pot, Revision(0), &prepared, None)
            .unwrap();
        assert_eq!(replay.disposition, WriteDisposition::Replayed);
        assert_eq!(replay.revision, Revision(1));
    }

    /// More threads than the 126 readers that LMDB allows by default.
    #[test]
    fn many_threads_can_read_one_pot() {
        const THREADS: usize = 160;
        let (_dir, store) = temp_store();
        let db = store.pool.get_or_open(&PotId::from("pot")).unwrap();
        // Every transaction is still open when the last one begins.
        let all_read = std::sync::Barrier::new(THREADS);
        let failed: Vec<_> = std::thread::scope(|threads| {
            let readers: Vec<_> = (0..THREADS)
                .map(|_| {
                    threads.spawn(|| {
                        let read = db.read_txn(|_| {
                            all_read.wait();
                            Ok(())
                        });
                        if read.is_err() {
                            all_read.wait();
                        }
                        read
                    })
                })
                .collect();
            let read = readers.into_iter().map(|reader| reader.join().unwrap());
            read.filter_map(Result::err).collect()
        });
        assert!(failed.is_empty(), "{} failed: {}", failed.len(), failed[0]);
    }

    /// A reader slot is free again when its read ends, and not only when its
    /// thread does. So more threads than slots can read, one after another.
    #[test]
    fn a_thread_that_has_read_holds_no_slot() {
        const THREADS: usize = 1_100;
        let (_dir, store) = temp_store();
        let db = store.pool.get_or_open(&PotId::from("pot")).unwrap();
        // Every thread is still alive when the last one reads.
        let all_read = std::sync::Barrier::new(THREADS);
        let failed: Vec<_> = std::thread::scope(|threads| {
            let readers: Vec<_> = (0..THREADS)
                .map(|_| {
                    threads.spawn(|| {
                        let read = db.read_txn(|_| Ok(()));
                        all_read.wait();
                        read
                    })
                })
                .collect();
            let read = readers.into_iter().map(|reader| reader.join().unwrap());
            read.filter_map(Result::err).collect()
        });
        assert!(failed.is_empty(), "{} failed: {}", failed.len(), failed[0]);
    }

    #[test]
    fn lru_eviction_and_bulk_sync_across_many_pots() {
        let dir = TempDir::new().unwrap();
        let store = LmdbStore::open(
            dir.path(),
            LocalStoreOptions {
                durability: potpie_store::DurabilityMode::Bulk,
                max_open_pots: 2,
                initial_map_bytes: 1024 * 1024,
                memory_budget_mb: None,
            },
        )
        .unwrap();

        let t1 = UtcMicros::from_secs(1_700_000_000);
        for i in 0..5 {
            let pot = PotId(format!("pot-lru-{i}"));
            let batch = MutationBatch {
                entity_upserts: vec![EntityUpsert {
                    entity_key: format!("service:svc-{i}"),
                    labels: vec![EntityLabel::Service],
                    properties: BTreeMap::from([(
                        "valid_at".into(),
                        serde_json::json!(t1.to_iso8601()),
                    )]),
                }],
                edge_upserts: vec![],
                invalidations: vec![],
                claim_resolutions: vec![],
                reviews: vec![],
            };
            let prep = PreparedMutation::from_batch(Some(MutationId(format!("m-{i}"))), batch);
            store
                .compare_and_apply(&pot, Revision(0), &prep, None)
                .unwrap();
            store.sync_pot(&pot).unwrap();
        }
        // Re-read all 5 pots across repeated LRU evictions.
        for i in 0..5 {
            let pot = PotId(format!("pot-lru-{i}"));
            assert_eq!(store.current_version(&pot).unwrap(), Revision(1));
            assert_eq!(
                store
                    .counts(&Reader::whole(&pot), UtcMicros::from_secs(2_000_000_000))
                    .unwrap()
                    .entity_count,
                1
            );
        }
    }

    /// The times of a claim, or `None` if there is no claim.
    type Times = Option<[Option<i64>; 3]>;

    /// Gives some claims other times in one commit. An older build leaves
    /// the time and retrieval indexes and their marks as they were.
    fn set_times(store: &LmdbStore, pot: &PotId, changes: &[(usize, Times, Times)], older: bool) {
        let row = |number: usize, times: Times| {
            let [valid_at, invalid_at, valid_until] = times?.map(|time| time.map(UtcMicros));
            Some(ClaimRow {
                record_id: format!("r{number}"),
                claim_key: format!("k{number}"),
                pot_id: pot.0.clone(),
                subgraph: None,
                subject_key: format!("service:s{number}"),
                predicate: if number == 0 { "USES" } else { "DEPENDS_ON" }.into(),
                object_key: "service:hub".into(),
                environment: None,
                source_system: None,
                source_ref: None,
                fact: None,
                description: None,
                truth: None,
                evidence_strength: potpie_core::ontology::EvidenceStrength::Stated,
                confidence: None,
                mutation_id: None,
                interval: ClaimInterval {
                    valid_at,
                    invalid_at,
                    valid_until,
                },
                observed_at: None,
                retired: false,
                source_refs: vec![],
                evidence: vec![],
                fact_embedding: None,
                properties: BTreeMap::new(),
            })
        };
        let changes = changes.iter().map(|(number, before, after)| Change {
            before: row(*number, *before),
            after: row(*number, *after),
        });
        let delta = Delta {
            entities: vec![],
            claims: changes.collect(),
        };
        let db = store.pool.get_or_open(pot).unwrap();
        db.write_txn(|wtxn| {
            let mark = db.meta.get(wtxn, "ends_revision").unwrap();
            let mark = mark.map(<[u8]>::to_owned);
            let ends = db.claim_ends.iter(wtxn).unwrap();
            let ends = ends.map(|one| one.map(|(key, start)| (key.to_owned(), start)));
            let ends: Vec<_> = ends.collect::<Result<_, _>>().unwrap();
            let stamp = db
                .meta
                .get(wtxn, "retrieval_revision")
                .unwrap()
                .map(<[u8]>::to_owned);
            if older {
                db.meta.delete(wtxn, "retrieval_revision").unwrap();
            }
            commit(&db, wtxn, &delta, None, true, "times")?;
            if older {
                db.meta
                    .put(wtxn, "retrieval_revision", &stamp.unwrap())
                    .unwrap();
                db.meta.put(wtxn, "ends_revision", &mark.unwrap()).unwrap();
                db.claim_ends.clear(wtxn).unwrap();
                for (key, start) in &ends {
                    db.claim_ends.put(wtxn, key, start).unwrap();
                }
            }
            Ok(())
        })
        .unwrap();
    }

    /// MAP-4: neither a live reader nor a later writer trusts the old page.
    #[test]
    fn an_older_write_invalidates_exact_pages_until_they_are_rebuilt() {
        let (dir, store) = temp_store();
        let pot = PotId::from("pot-pages");
        let page = |store: &LmdbStore, at| {
            let filter = ClaimQueryFilter {
                active_at: Some(UtcMicros(at)),
                ..Default::default()
            };
            let lookup = ExactLookup {
                families: &[Include::RawGraph],
                open: true,
                services: vec!["s0".into()],
                topology: None,
                query: "",
                near: None,
                freshness: potpie_core::ranking::FreshnessPreference::Balanced,
                limit: 1,
            };
            store
                .exact_pages(&Reader::whole(&pot), &filter, &lookup)
                .unwrap()
                .map(|pages| pages[&Include::RawGraph].matches)
        };
        let first = Some([Some(-2), None, None]);
        let later = Some([Some(1), None, Some(3)]);
        set_times(&store, &pot, &[(0, None, first)], false);
        assert_eq!(page(&store, 0), Some(1));
        set_times(&store, &pot, &[(0, first, later)], true);
        assert_eq!(page(&store, 0), None);
        set_times(&store, &pot, &[(1, None, first)], false);
        assert_eq!(page(&store, 0), None);
        drop(store);
        let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        assert_eq!(page(&store, 0), Some(0));
        assert_eq!(page(&store, 1), Some(1));
        assert_eq!(page(&store, 3), Some(0));
        assert!(store.check_indexes(&pot, false).unwrap().is_empty());
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        /// MAP-3: whatever happens to the times of claims, also to impossible
        /// ones, and whichever build writes them, the filter allows what the
        /// times allow. A pot that is opened again has every end.
        #[test]
        fn the_filter_follows_every_change_of_an_end(
            steps in prop::collection::vec(
                (
                    prop::collection::vec(
                        (0usize..24, prop::option::weighted(0.9, prop::array::uniform3(
                            prop::option::weighted(0.8, -3i64..4),
                        ))),
                        1..24,
                    ),
                    prop::bool::weighted(0.2),
                    prop::bool::weighted(0.2),
                ),
                1..8,
            )
        ) {
            let dir = TempDir::new().unwrap();
            let open = || LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
            let mut store = open();
            let pot = PotId::from("pot-ends");
            let mut now: Vec<Times> = vec![None; 24];
            let mut is_behind = false;
            for (changes, older, reopen) in steps {
                let new: BTreeMap<usize, Times> = changes.into_iter().collect();
                let changes: Vec<_> = new
                    .into_iter()
                    .map(|(number, after)| (number, std::mem::replace(&mut now[number], after), after))
                    .collect();
                set_times(&store, &pot, &changes, older);
                is_behind |= older;
                if reopen {
                    drop(store);
                    store = open();
                    is_behind = false;
                }
                let db = store.pool.get_or_open(&pot).unwrap();
                db.read_txn(|rtxn| {
                    assert_eq!(db.has_every_end(rtxn)?, !is_behind);
                    if !is_behind {
                        assert_eq!(Broken::find(&db, rtxn)?.count(), BTreeMap::new());
                        let ends = now.iter().flatten().filter(|one| one[1].or(one[2]).is_some());
                        assert_eq!(db.claim_ends.len(rtxn).unwrap(), ends.count() as u64);
                    }
                    for at in -4..=4 {
                        let ends = |times: &[Option<i64>; 3]| times[1..].iter().flatten().any(|end| *end <= at);
                        let open = now.iter().flatten().filter(|times| !ends(times)).count();
                        let counts = store.counts(&Reader::whole(&pot), UtcMicros(at))?;
                        assert_eq!(counts.active_claim_count, open, "at {at}");
                    }
                    for at in (-4..=4).map(Some).chain([None]) {
                        for predicate in [None, Some("USES"), Some("DEPENDS_ON")] {
                            let filter = ClaimQueryFilter {
                                active_at: at.map(UtcMicros),
                                predicates: predicate.into_iter().map(Into::into).collect(),
                                ..Default::default()
                            };
                            let allows = |[start, invalid, until]: [Option<i64>; 3]| match at {
                                None => invalid.is_none(),
                                // The shortlist does not check starts (`RET-4`).
                                Some(_) if invalid.or(until).is_none() => true,
                                Some(at) => {
                                    start.is_none_or(|start| start <= at)
                                        && invalid.is_none_or(|end| at < end)
                                        && until.is_none_or(|end| at < end)
                                }
                            };
                            let mut wanted = RoaringBitmap::new();
                            for (number, times) in now.iter().enumerate() {
                                let is_asked = predicate.is_none_or(|one| (one == "USES") == (number == 0));
                                if is_asked && times.is_some_and(allows) {
                                    let id = format!("r{number}");
                                    wanted.insert(claim_ordinal(&db, rtxn, &id)?.unwrap());
                                }
                            }
                            assert_eq!(allowed_claims(&db, rtxn, &filter)?, wanted, "{filter:?}");
                        }
                    }
                    Ok(())
                })
                .unwrap();
            }
        }
    }

    /// MAP-3: a claim that cannot be read keeps the table from being made, and
    /// not the pot from being opened.
    #[test]
    fn a_pot_with_a_broken_claim_opens() {
        let (dir, store) = temp_store();
        let pot = PotId::from("pot-broken");
        let times = Some([None, Some(1), None]);
        set_times(&store, &pot, &[(0, None, times), (1, None, times)], false);
        let db = store.pool.get_or_open(&pot).unwrap();
        db.write_txn(|wtxn| {
            db.meta.delete(wtxn, "ends_revision").unwrap();
            let ordinal = claim_ordinal(&db, wtxn, "r0")?.unwrap();
            let put = db.claims.put(wtxn, &ordinal, b"{");
            put.map_err(TxnErr::from_heed)
        })
        .unwrap();
        drop((db, store));
        let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        assert_eq!(store.current_version(&pot).unwrap(), Revision(1));
        set_times(&store, &pot, &[(2, None, times)], false);
        let narrow = ClaimQueryFilter {
            subject_keys: vec!["service:s1".into(), "service:s2".into()],
            active_at: Some(UtcMicros(0)),
            ..Default::default()
        };
        let found = store.find_claims(&Reader::whole(&pot), &narrow).unwrap();
        assert_eq!(found.len(), 2);
    }

    /// An older build can leave a pot whose map has no room for `claim_ends`.
    #[test]
    fn a_full_pot_of_an_older_build_opens() {
        let dir = TempDir::new().unwrap();
        let options = LocalStoreOptions {
            initial_map_bytes: 1024 * 1024,
            ..LocalStoreOptions::default()
        };
        let pot = PotId::from("pot-full");
        let times = Some([None, Some(1), None]);
        {
            let store = LmdbStore::open(dir.path(), options).unwrap();
            set_times(&store, &pot, &[(0, None, times)], false);
            let db = store.pool.get_or_open(&pot).unwrap();
            let mut wtxn = db.env.write_txn().unwrap();
            db.meta.delete(&mut wtxn, "ends_revision").unwrap();
            // SAFETY: nothing uses the table before the environment closes.
            unsafe { db.claim_ends.remove(&mut wtxn) }.unwrap();
            wtxn.commit().unwrap();
            for size in [100_000, 10_000] {
                let fill = |number: usize| {
                    let mut wtxn = db.env.write_txn()?;
                    let key = format!("{size}-{number}");
                    db.previews.put(&mut wtxn, &key, &vec![0; size])?;
                    wtxn.commit()
                };
                assert!((0..100).any(|number| fill(number).is_err()));
            }
        }
        {
            // Then with other tables, each where `claim_ends` would be, until one
            // more has no room.
            let path = dir.path().join(potpie_core::identity::pot_dir_name(&pot.0));
            let mut all = heed::EnvOpenOptions::new().read_txn_without_tls();
            all.max_dbs(5_000).map_size(options.initial_map_bytes);
            // SAFETY: nothing else has the pot open.
            let env = unsafe { all.open(path) }.unwrap();
            let fill = |number: usize| {
                let mut wtxn = env.write_txn()?;
                env.create_database::<Bytes, Bytes>(
                    &mut wtxn,
                    Some(&format!("claim_ends{}", 9_999 - number)),
                )?;
                wtxn.commit()
            };
            assert!((0..5_000).any(|number| fill(number).is_err()));
        }
        let store = LmdbStore::open(dir.path(), options).unwrap();
        assert_eq!(store.check_indexes(&pot, false).unwrap(), BTreeMap::new());
        let db = store.pool.get_or_open(&pot).unwrap();
        assert!(db.read_txn(|rtxn| db.has_every_end(rtxn)).unwrap());
    }

    #[derive(Debug, Clone)]
    enum DiffOp {
        Write { svc_idx: u8, mid: u8, stale: bool },
        Reset { mid: u8 },
    }

    proptest! {
            #![proptest_config(ProptestConfig::with_cases(32))]

            #[test]
            fn differential_parity_lmdb_matches_memory_oracle(
                ops in prop::collection::vec(
                    prop_oneof![
                        (0u8..5, 0u8..6, any::<bool>()).prop_map(|(s, m, stale)| DiffOp::Write { svc_idx: s, mid: m, stale }),
                        (10u8..13).prop_map(|m| DiffOp::Reset { mid: m }),
                    ],
                    1..12
                )
            ) {
                let dir = TempDir::new().unwrap();
                let lmdb = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
                let mem = MemoryGraphStore::new();
                let pot = PotId::from("pot-diff");

                for (step, op) in ops.into_iter().enumerate() {
                    match op {
                        DiffOp::Write { svc_idx, mid, stale } => {
                            let rev = mem.current_version(&pot).unwrap();
                            prop_assert_eq!(lmdb.current_version(&pot).unwrap(), rev);
                            let expected = if stale && rev.0 > 0 { Revision(rev.0 - 1) } else { rev };
                            let svc = format!("service:s{svc_idx}");
                            let env_key = format!("environment:e{svc_idx}");
                            let ts = UtcMicros::from_secs(1_700_000_000 + (step as i64) * 10);
                            let batch = MutationBatch {
                                entity_upserts: vec![
                                    EntityUpsert {
                                        entity_key: svc.clone(),
                                        labels: vec![EntityLabel::Service],
                                        properties: BTreeMap::new(),
                                    },
                                    EntityUpsert {
                                        entity_key: env_key.clone(),
                                        labels: vec![EntityLabel::Environment],
                                        properties: BTreeMap::new(),
                                    },
                                ],
                                edge_upserts: vec![EdgeUpsert {
                                    edge_type: "DEPLOYED_TO".into(),
                                    from_entity_key: svc.clone(),
                                    to_entity_key: env_key.clone(),
                                    properties: BTreeMap::from([
                                        ("claim_key".into(), serde_json::json!(format!("claim:pot-diff:infra:{svc}:DEPLOYED_TO:{env_key}:m{mid}"))),
                                        ("subgraph".into(), serde_json::json!("infra_topology")),
                                        ("truth".into(), serde_json::json!("agent_claim")),
                                        ("evidence_strength".into(), serde_json::json!("stated")),
                                        ("valid_at".into(), serde_json::json!(ts.to_iso8601())),
                                    ]),
                                }],
                                invalidations: vec![],
                                claim_resolutions: vec![],
    reviews: vec![],
                            };
                            let prepared = PreparedMutation::from_batch(Some(MutationId(format!("m-{mid}"))), batch);
                            let r_mem = mem.compare_and_apply(&pot, expected, &prepared, None);
                            let r_lmdb = lmdb.compare_and_apply(&pot, expected, &prepared, None);
                            match (r_mem, r_lmdb) {
                                (Ok(a), Ok(b)) => {
                                    prop_assert_eq!(a.disposition, b.disposition);
                                    prop_assert_eq!(a.revision, b.revision);
                                }
                                (Err(e1), Err(e2)) => {
                                    prop_assert_eq!(std::mem::discriminant(&e1), std::mem::discriminant(&e2));
                                }
                                (a, b) => prop_assert!(false, "oracle mismatch: mem={a:?} vs lmdb={b:?}"),
                            }
                        }
                        DiffOp::Reset { mid } => {
                            let m = MutationId(format!("m-{mid}"));
                            let r_mem = mem.reset_pot(&pot, Some(&m), None);
                            let r_lmdb = lmdb.reset_pot(&pot, Some(&m), None);
                            match (r_mem, r_lmdb) {
                                (Ok(a), Ok(b)) => {
                                    prop_assert_eq!(a.disposition, b.disposition);
                                    prop_assert_eq!(a.revision, b.revision);
                                }
                                (Err(e1), Err(e2)) => {
                                    prop_assert_eq!(std::mem::discriminant(&e1), std::mem::discriminant(&e2));
                                }
                                (a, b) => prop_assert!(false, "reset mismatch: mem={a:?} vs lmdb={b:?}"),
                            }
                        }
                    }
                    prop_assert_eq!(mem.counts(&Reader::whole(&pot), UtcMicros::from_secs(2_000_000_000)).unwrap(), lmdb.counts(&Reader::whole(&pot), UtcMicros::from_secs(2_000_000_000)).unwrap());
                    prop_assert_eq!(mem.claim_summary(&Reader::whole(&pot)).unwrap(), lmdb.claim_summary(&Reader::whole(&pot)).unwrap());
                }
            }
        }
}
