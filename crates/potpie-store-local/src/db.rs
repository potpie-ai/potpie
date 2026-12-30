//! Per-pot LMDB environment management, bounded LRU handle cache, dynamic
//! `map_size` growth, and `RoaringBitmap` index codecs.

use std::collections::BTreeMap;
use std::fs;
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock, RwLockReadGuard};

use heed::byteorder::BE;
use heed::types::{Bytes, Str, Unit, I64, U32, U64};
use heed::{Database, Env, EnvFlags, EnvOpenOptions, MdbError, RoRange, RoTxn, RwTxn, WithoutTls};
use potpie_core::claims::{ClaimInterval, UtcMicros};
use potpie_core::identity::pot_dir_name;
use potpie_core::journal::{JournalLimits, JournalState};
use potpie_store::{DurabilityMode, LocalStoreOptions, PotId, Revision, StoreError};
use roaring::RoaringBitmap;

use crate::codec;
use crate::retrieval::KeptPages;

/// Named database capacity for one LMDB environment.
pub const MAX_NAMED_DBS: u32 = 25;
/// How many reads all processes together can have open on one pot. LMDB allows
/// 126 by default, and the engine runs two for each core. The process that opens
/// a pot first sets the size for all that join it.
const MAX_READERS: u32 = 1024;
/// Upper bound on attempts to double a nonempty map, including the attempt
/// that overflows. Taking over another process's map is not a doubling.
pub const MAX_MAP_RESIZE_ATTEMPTS: usize = usize::BITS as usize;
const MAX_CACHED_BITMAPS_PER_BUCKET: usize = 4096;

fn doubled_map_size(size: usize) -> Option<usize> {
    size.checked_mul(2).filter(|&next| next > size)
}

fn map_exhausted() -> StoreError {
    StoreError::Internal("cannot double the LMDB map size".into())
}

/// Secondary index used to cache sets of claim ordinals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitmapBucket {
    /// Claims grouped by relation.
    Predicate,
    /// Claims grouped by originating entity.
    Subject,
    /// Claims grouped by destination entity.
    Object,
    /// Claims grouped by graph partition.
    Subgraph,
    /// Claims grouped by deployment context.
    Environment,
    /// Special sets such as retired claims.
    Minority,
}

#[derive(Default)]
struct HotBitmapCache {
    version_stamp: (u64, u64),
    predicates: BTreeMap<String, Arc<RoaringBitmap>>,
    subjects: BTreeMap<String, Arc<RoaringBitmap>>,
    objects: BTreeMap<String, Arc<RoaringBitmap>>,
    subgraphs: BTreeMap<String, Arc<RoaringBitmap>>,
    environments: BTreeMap<String, Arc<RoaringBitmap>>,
    minority: BTreeMap<String, Arc<RoaringBitmap>>,
}

impl HotBitmapCache {
    fn clear(&mut self) {
        self.predicates.clear();
        self.subjects.clear();
        self.objects.clear();
        self.subgraphs.clear();
        self.environments.clear();
        self.minority.clear();
    }

    fn bucket(&self, kind: BitmapBucket) -> &BTreeMap<String, Arc<RoaringBitmap>> {
        match kind {
            BitmapBucket::Predicate => &self.predicates,
            BitmapBucket::Subject => &self.subjects,
            BitmapBucket::Object => &self.objects,
            BitmapBucket::Subgraph => &self.subgraphs,
            BitmapBucket::Environment => &self.environments,
            BitmapBucket::Minority => &self.minority,
        }
    }

    fn bucket_mut(&mut self, kind: BitmapBucket) -> &mut BTreeMap<String, Arc<RoaringBitmap>> {
        match kind {
            BitmapBucket::Predicate => &mut self.predicates,
            BitmapBucket::Subject => &mut self.subjects,
            BitmapBucket::Object => &mut self.objects,
            BitmapBucket::Subgraph => &mut self.subgraphs,
            BitmapBucket::Environment => &mut self.environments,
            BitmapBucket::Minority => &mut self.minority,
        }
    }
}

/// All named LMDB databases inside one per-pot environment.
pub struct PotDb {
    /// Pot assigned to this environment.
    pub pot_id: String,
    /// Shared LMDB environment for transactions. Use `read_txn`, `write_txn`
    /// and `force_sync` on `PotDb` when shared. Direct access bypasses the
    /// resize gate.
    pub env: Env<WithoutTls>,
    /// Metadata such as revision and allocation counters.
    pub meta: Database<Str, Bytes>,
    /// Serialized entities by canonical key.
    pub entities: Database<Str, Bytes>,
    /// Serialized claims by local ordinal.
    pub claims: Database<U32<BE>, Bytes>,
    /// Maps a stable incarnation ID to its local ordinal.
    pub claim_by_record_id: Database<Str, U32<BE>>,
    /// Ordinals by predicate.
    pub idx_predicate: Database<Str, Bytes>,
    /// Ordinals by subject key.
    pub idx_subject: Database<Str, Bytes>,
    /// Ordinals by object key.
    pub idx_object: Database<Str, Bytes>,
    /// Ordinals by graph partition.
    pub idx_subgraph: Database<Str, Bytes>,
    /// Ordinals by deployment environment.
    pub idx_environment: Database<Str, Bytes>,
    /// Minority-set RoaringBitmaps (`"_invalidated"`, `"_retired"`).
    pub idx_minority: Database<Str, Bytes>,
    /// Execution receipts for replay checks.
    pub receipts: Database<Str, Bytes>,
    /// The header of each commit, under its sequence number. [`crate::journal`]
    /// says how this table and the two like it keep their values.
    pub commits: Database<U64<BE>, Bytes>,
    /// What each commit changed, under the sequence number of the commit.
    pub commit_deltas: Database<U64<BE>, Bytes>,
    /// Restore proposals by preview ID.
    pub previews: Database<Str, Bytes>,
    /// Persisted plan metadata.
    pub plans: Database<Str, Bytes>,
    /// The frozen change of each plan. It is written once.
    pub plan_changes: Database<Str, Bytes>,
    /// Idempotency key to owning plan.
    pub plan_reservations: Database<Str, Str>,
    /// Co-located Graph V2 staging inbox items (`item_id -> JSON`).
    pub inbox: Database<Str, Bytes>,
    /// The claims with each word of their text (`RET-4`).
    pub idx_word: Database<Str, Bytes>,
    /// The claims whose vector is not up to date, under their ordinal, and the
    /// revision that made them so (`IDX-1`).
    pub claim_pending: Database<U32<BE>, U64<BE>>,
    /// The start of each claim that has an end, under [`end_entry`]'s key. It is
    /// only as good as [`PotDb::has_every_end`] says (`MAP-3`).
    pub claim_ends: Database<Bytes, I64<BE>>,
    /// Secondary indexes for exact questions (`MAP-4`).
    pub(crate) claim_starts: Database<Bytes, Unit>,
    pub(crate) idx_service: Database<Str, Bytes>,
    pub(crate) claim_ranks: Database<U32<BE>, Bytes>,
    pub(crate) retrieval_checked: OnceLock<()>,
    /// Shortlists for standing questions, of one revision (`MAP-5`).
    pub(crate) kept_pages: KeptPages,
    /// What an upgrade read from a Python release and could not put anywhere
    /// else, as JSON under `<kind>/<id>` (`UPG-14`). Only an upgrade writes it.
    pub legacy: Database<Str, Bytes>,
    /// Revision-keyed hot RoaringBitmap cache invalidated on every write commit.
    bitmap_cache: RwLock<HotBitmapCache>,
    write_epoch: AtomicU64,
    /// Shared by transactions and syncs, exclusive during resize. LMDB unmaps
    /// before remapping, so a failed resize makes this handle unusable.
    resize_gate: RwLock<Result<(), StoreError>>,
    last_used: AtomicU64,
}

impl PotDb {
    /// Opens the pot environment and initializes its named databases.
    pub fn open(pot_id: &str, dir: &Path, options: LocalStoreOptions) -> Result<Self, StoreError> {
        fs::create_dir_all(dir)
            .map_err(|e| StoreError::Internal(format!("create pot dir {}: {e}", dir.display())))?;

        // Without thread-local storage, a reader slot is free again when its read
        // ends, and not only when its thread does.
        let mut opts = EnvOpenOptions::new().read_txn_without_tls();
        opts.max_dbs(MAX_NAMED_DBS);
        opts.max_readers(MAX_READERS);
        opts.map_size(options.initial_map_bytes.max(1024 * 1024));
        if options.durability == DurabilityMode::Bulk {
            // SAFETY: Bulk mode explicitly trades per-txn fsync for throughput;
            // callers invoke `sync_pot` after batch completion.
            unsafe {
                opts.flags(EnvFlags::NO_SYNC | EnvFlags::NO_META_SYNC);
            }
        }

        // SAFETY: PotPool reserves one slot per pot before opening it and
        // never evicts a slot while an opener or a user holds it.
        let env = unsafe { opts.open(dir) }
            .map_err(|e| StoreError::Internal(format!("open lmdb {}: {e}", dir.display())))?;

        let mut wtxn = loop {
            match env.write_txn() {
                // Another process has grown the map since it was opened here.
                // SAFETY: nobody else has this environment yet.
                Err(heed::Error::Mdb(MdbError::MapResized)) => {
                    unsafe { env.resize(0) }.map_err(map_heed_err)?
                }
                begun => break begun.map_err(map_heed_err)?,
            }
        };
        let meta = env
            .create_database(&mut wtxn, Some("meta"))
            .map_err(map_heed_err)?;
        let entities = env
            .create_database(&mut wtxn, Some("entities"))
            .map_err(map_heed_err)?;
        let claims = env
            .create_database(&mut wtxn, Some("claims"))
            .map_err(map_heed_err)?;
        let claim_by_record_id = env
            .create_database(&mut wtxn, Some("claim_by_record_id"))
            .map_err(map_heed_err)?;
        let idx_predicate = env
            .create_database(&mut wtxn, Some("idx_predicate"))
            .map_err(map_heed_err)?;
        let idx_subject = env
            .create_database(&mut wtxn, Some("idx_subject"))
            .map_err(map_heed_err)?;
        let idx_object = env
            .create_database(&mut wtxn, Some("idx_object"))
            .map_err(map_heed_err)?;
        let idx_subgraph = env
            .create_database(&mut wtxn, Some("idx_subgraph"))
            .map_err(map_heed_err)?;
        let idx_environment = env
            .create_database(&mut wtxn, Some("idx_environment"))
            .map_err(map_heed_err)?;
        let idx_minority = env
            .create_database(&mut wtxn, Some("idx_minority"))
            .map_err(map_heed_err)?;
        let receipts = env
            .create_database(&mut wtxn, Some("receipts"))
            .map_err(map_heed_err)?;
        let commits = env
            .create_database(&mut wtxn, Some("commits"))
            .map_err(map_heed_err)?;
        let commit_deltas = env
            .create_database(&mut wtxn, Some("commit_deltas"))
            .map_err(map_heed_err)?;
        let previews = env
            .create_database(&mut wtxn, Some("previews"))
            .map_err(map_heed_err)?;
        let plans = env
            .create_database(&mut wtxn, Some("plans"))
            .map_err(map_heed_err)?;
        let plan_changes = env
            .create_database(&mut wtxn, Some("plan_changes"))
            .map_err(map_heed_err)?;
        let plan_reservations = env
            .create_database(&mut wtxn, Some("plan_reservations"))
            .map_err(map_heed_err)?;
        let inbox = env
            .create_database(&mut wtxn, Some("inbox"))
            .map_err(map_heed_err)?;
        let idx_word = env
            .create_database(&mut wtxn, Some("idx_word"))
            .map_err(map_heed_err)?;
        let claim_pending = env
            .create_database(&mut wtxn, Some("claim_pending"))
            .map_err(map_heed_err)?;
        wtxn.commit().map_err(map_heed_err)?;
        // An older build can leave a pot without these tables and a full map.
        let (claim_ends, claim_starts, idx_service, claim_ranks, legacy) = loop {
            let made = env.write_txn().and_then(|mut wtxn| {
                let tables = (
                    env.create_database(&mut wtxn, Some("claim_ends"))?,
                    env.create_database(&mut wtxn, Some("claim_starts"))?,
                    env.create_database(&mut wtxn, Some("idx_service"))?,
                    env.create_database(&mut wtxn, Some("claim_ranks"))?,
                    env.create_database(&mut wtxn, Some("legacy"))?,
                );
                wtxn.commit()?;
                Ok(tables)
            });
            let size = match made {
                Err(heed::Error::Mdb(MdbError::MapFull)) => {
                    doubled_map_size(env.info().map_size).ok_or_else(map_exhausted)?
                }
                Err(heed::Error::Mdb(MdbError::MapResized)) => 0,
                made => break made.map_err(map_heed_err)?,
            };
            // SAFETY: nobody else has this environment yet.
            unsafe { env.resize(size) }.map_err(map_heed_err)?;
        };
        // A process that died while it read would keep old pages in use.
        env.clear_stale_readers().map_err(map_heed_err)?;

        let db = Self {
            pot_id: pot_id.to_string(),
            env,
            meta,
            entities,
            claims,
            claim_by_record_id,
            idx_predicate,
            idx_subject,
            idx_object,
            idx_subgraph,
            idx_environment,
            idx_minority,
            receipts,
            commits,
            commit_deltas,
            previews,
            plans,
            plan_changes,
            plan_reservations,
            inbox,
            idx_word,
            claim_pending,
            claim_ends,
            claim_starts,
            idx_service,
            claim_ranks,
            retrieval_checked: OnceLock::new(),
            kept_pages: KeptPages::default(),
            legacy,
            bitmap_cache: RwLock::new(HotBitmapCache::default()),
            write_epoch: AtomicU64::new(1),
            resize_gate: RwLock::new(Ok(())),
            last_used: AtomicU64::new(0),
        };
        // A pot with a claim that cannot be read, or on a full disk, still opens.
        // Its questions then read the claims themselves.
        let _ = db.complete_ends();
        // Start new pots indexed. Don't charge every daemon startup for
        // decoding every claim of every older pot.
        if db.read_txn(|txn| db.claims.is_empty(txn).map_err(map_heed_err))? {
            db.prepare_retrieval();
        }
        Ok(db)
    }

    /// Whether `claim_ends` has the end of every claim. An older build writes
    /// claims without it, and so moves the revision away from the mark.
    pub fn has_every_end(&self, txn: &RoTxn<'_>) -> Result<bool, StoreError> {
        let marked = self.meta.get(txn, "ends_revision").map_err(map_heed_err)?;
        Ok(marked == Some(&self.read_revision(txn)?.0.to_le_bytes()))
    }

    /// Marks the claim end index complete in this transaction.
    pub fn mark_every_end(&self, wtxn: &mut RwTxn<'_>) -> Result<(), TxnErr> {
        let revision = self.read_revision(wtxn)?.0.to_le_bytes();
        self.meta
            .put(wtxn, "ends_revision", &revision)
            .map_err(TxnErr::from_heed)
    }

    /// What `claim_ends` has to hold.
    pub(crate) fn wanted_ends(
        &self,
        txn: &RoTxn<'_>,
    ) -> Result<BTreeMap<TimeKey, i64>, StoreError> {
        let mut ends = BTreeMap::new();
        for ordinal in &read_bitmap(&self.idx_minority, txn, "_invalidated")? {
            if let Some(bytes) = self.claims.get(txn, &ordinal).map_err(map_heed_err)? {
                ends.extend(end_entry(read_interval(ordinal, bytes)?, ordinal));
            }
        }
        Ok(ends)
    }

    /// Makes `claim_ends` again if an older build wrote to the pot.
    fn complete_ends(&self) -> Result<(), StoreError> {
        if self.read_txn(|rtxn| self.has_every_end(rtxn))? {
            return Ok(());
        }
        self.write_txn(|wtxn| {
            // Another opener may have finished while we waited for the writer.
            if self.has_every_end(wtxn)? {
                return Ok(());
            }
            let ends = self.wanted_ends(wtxn)?;
            self.claim_ends.clear(wtxn).map_err(TxnErr::from_heed)?;
            for (key, start) in &ends {
                self.claim_ends
                    .put(wtxn, key, start)
                    .map_err(TxnErr::from_heed)?;
            }
            self.mark_every_end(wtxn)
        })
    }

    /// The entries of `claim_ends` whose end is after `at`.
    pub fn ends_after<'txn>(
        &self,
        txn: &'txn RoTxn<'_>,
        at: UtcMicros,
    ) -> Result<RoRange<'txn, Bytes, I64<BE>>, StoreError> {
        let last = time_key(at, u32::MAX);
        let after = (Bound::Excluded(&last[..]), Bound::Unbounded);
        self.claim_ends.range(txn, &after).map_err(map_heed_err)
    }

    /// Read a `RoaringBitmap` from LMDB, using the per-pot hot bitmap cache
    /// keyed by `(revision, write_epoch)` so repeated reads at the same revision
    /// avoid LMDB deserialization and every commit immediately invalidates it.
    pub fn read_cached_bitmap(
        &self,
        txn: &RoTxn<'_>,
        rev: Revision,
        bucket: BitmapBucket,
        db: &Database<Str, Bytes>,
        key: &str,
    ) -> Result<Arc<RoaringBitmap>, StoreError> {
        let stamp = (rev.0, self.write_epoch.load(Ordering::Acquire));
        if let Ok(cache) = self.bitmap_cache.read() {
            if cache.version_stamp == stamp {
                if let Some(hit) = cache.bucket(bucket).get(key) {
                    return Ok(Arc::clone(hit));
                }
            }
        }
        let bm = Arc::new(read_bitmap(db, txn, key)?);
        if let Ok(mut cache) = self.bitmap_cache.write() {
            if cache.version_stamp != stamp {
                cache.clear();
                cache.version_stamp = stamp;
            }
            let map = cache.bucket_mut(bucket);
            if map.len() < MAX_CACHED_BITMAPS_PER_BUCKET {
                map.insert(key.to_string(), Arc::clone(&bm));
            }
        }
        Ok(bm)
    }

    fn gate(&self) -> Result<RwLockReadGuard<'_, Result<(), StoreError>>, StoreError> {
        let gate = self
            .resize_gate
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        gate.clone()?;
        Ok(gate)
    }

    /// Reads in one transaction. `read` must not wait for the vector files
    /// (`IDX-6`).
    pub fn read_txn<T, F>(&self, read: F) -> Result<T, StoreError>
    where
        F: FnOnce(&RoTxn<'_>) -> Result<T, StoreError>,
    {
        loop {
            let gate = self.gate()?;
            match self.env.read_txn() {
                Ok(txn) => return read(&txn),
                Err(heed::Error::Mdb(MdbError::MapResized)) => {}
                Err(error) => return Err(map_heed_err(error)),
            }
            let size = self.env.info().map_size;
            drop(gate);
            self.resize_map(size, 0)?;
        }
    }

    /// Writes in one transaction. It runs `write` again if the map was too small
    /// or if another process has changed its size (`MAP-1`).
    pub fn write_txn<T, F>(&self, mut write: F) -> Result<T, StoreError>
    where
        F: FnMut(&mut RwTxn<'_>) -> Result<T, TxnErr>,
    {
        // A whole pot can take many doublings. Retry only with a larger map.
        loop {
            let gate = self.gate()?;
            let size = self.env.info().map_size;
            let written = match self.env.write_txn() {
                Ok(mut txn) => match write(&mut txn) {
                    Ok(value) => txn.commit().map(|()| value).map_err(TxnErr::from_heed),
                    Err(error) => {
                        txn.abort();
                        Err(error)
                    }
                },
                Err(error) => Err(TxnErr::from_heed(error)),
            };
            drop(gate);
            match written {
                Ok(value) => {
                    self.write_epoch.fetch_add(1, Ordering::Release);
                    return Ok(value);
                }
                Err(TxnErr::MapFull) => {
                    self.resize_map(size, doubled_map_size(size).ok_or_else(map_exhausted)?)?
                }
                Err(TxnErr::MapResized) => self.resize_map(size, 0)?,
                Err(TxnErr::Store(error)) => return Err(error),
            }
        }
    }

    /// Grow from `size` to `next`, or adopt another process's size (`next == 0`).
    fn resize_map(&self, size: usize, next: usize) -> Result<(), StoreError> {
        let mut gate = self
            .resize_gate
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        gate.clone()?;
        let info = self.env.info();
        // Another thread got here first. Even resize(0) could undo its growth
        // because LMDB publishes the new size only at the next commit.
        if info.map_size > size {
            return Ok(());
        }
        if next == 0 {
            // MapResized means committed pages extend beyond this mapping.
            // Never adopt a smaller map or spin without making progress.
            if info.last_page_number < size / self.env.stat().page_size as usize {
                return Err(StoreError::Internal("no larger LMDB map to adopt".into()));
            }
        } else {
            self.env.clear_stale_readers().map_err(map_heed_err)?;
        }
        // SAFETY: every local transaction and sync has left the gate, and no
        // new one can enter until we record the result of the remap.
        *gate = unsafe { self.env.resize(next) }.map_err(map_heed_err);
        gate.clone()
    }

    /// Flushes pending LMDB changes to disk.
    pub fn force_sync(&self) -> Result<(), StoreError> {
        // mdb_env_sync reads the mapped metadata even without a transaction.
        let _gate = self.gate()?;
        self.env.force_sync().map_err(map_heed_err)
    }

    /// Reads the graph version visible to the transaction.
    pub fn read_revision(&self, txn: &RoTxn<'_>) -> Result<Revision, StoreError> {
        match self.meta.get(txn, "revision").map_err(map_heed_err)? {
            Some(bytes) if bytes.len() == 8 => {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(bytes);
                Ok(Revision(u64::from_le_bytes(arr)))
            }
            _ => Ok(Revision(0)),
        }
    }

    /// Sets the graph version in the current write.
    pub fn write_revision(&self, wtxn: &mut RwTxn<'_>, rev: Revision) -> Result<(), TxnErr> {
        let had_every_end = self.has_every_end(wtxn)?;
        let indexed = self.has_retrieval(wtxn)?;
        self.meta
            .put(wtxn, "revision", &rev.0.to_le_bytes())
            .map_err(TxnErr::from_heed)?;
        if had_every_end {
            self.mark_every_end(wtxn)?;
        }
        if indexed {
            self.mark_retrieval(wtxn)?;
        }
        Ok(())
    }

    /// Allocates a prefixed identifier within this transaction.
    pub fn alloc_id(&self, wtxn: &mut RwTxn<'_>, prefix: &str) -> Result<String, TxnErr> {
        let next = match self.meta.get(wtxn, "next_id").map_err(TxnErr::from_heed)? {
            Some(bytes) if bytes.len() == 8 => {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(bytes);
                u64::from_le_bytes(arr)
            }
            _ => 1,
        };
        self.meta
            .put(wtxn, "next_id", &(next + 1).to_le_bytes())
            .map_err(TxnErr::from_heed)?;
        Ok(format!("{prefix}-{next}"))
    }

    /// Allocates the next numeric claim key.
    pub fn alloc_ordinal(&self, wtxn: &mut RwTxn<'_>) -> Result<u32, TxnErr> {
        let next = match self
            .meta
            .get(wtxn, "next_ordinal")
            .map_err(TxnErr::from_heed)?
        {
            Some(bytes) if bytes.len() == 4 => {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(bytes);
                u32::from_le_bytes(arr)
            }
            _ => 1,
        };
        self.meta
            .put(wtxn, "next_ordinal", &(next + 1).to_le_bytes())
            .map_err(TxnErr::from_heed)?;
        Ok(next)
    }

    /// Reads the journal metadata visible to this transaction.
    pub fn read_journal_state(&self, txn: &RoTxn<'_>) -> Result<JournalState, StoreError> {
        match self.meta.get(txn, "journal_state").map_err(map_heed_err)? {
            Some(bytes) => serde_json::from_slice(bytes)
                .map_err(|e| StoreError::Internal(format!("corrupt journal_state: {e}"))),
            None => Ok(JournalState {
                pot_id: self.pot_id.clone(),
                generation: "gen-1".to_string(),
                sequence: 0,
                head: None,
                coverage_start: 1,
                resource_generation: 0,
                resource_guard: None,
                rollback_enabled: true,
                limits: JournalLimits::default(),
            }),
        }
    }

    /// Replaces journal metadata in the current write.
    pub fn write_journal_state(
        &self,
        wtxn: &mut RwTxn<'_>,
        state: &JournalState,
    ) -> Result<(), TxnErr> {
        let bytes = serde_json::to_vec(state)
            .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
        self.meta
            .put(wtxn, "journal_state", &bytes)
            .map_err(TxnErr::from_heed)
    }
}

/// Why a write did not land. The first two are tried again.
pub enum TxnErr {
    /// The transaction needs a larger map.
    MapFull,
    /// Another opener changed the map size.
    MapResized,
    /// A store failure that resizing cannot resolve.
    Store(StoreError),
}

impl TxnErr {
    /// Distinguishes retryable map errors from other LMDB failures.
    pub fn from_heed(err: heed::Error) -> Self {
        match err {
            heed::Error::Mdb(MdbError::MapFull) => Self::MapFull,
            heed::Error::Mdb(MdbError::MapResized) => Self::MapResized,
            other => Self::Store(map_heed_err(other)),
        }
    }
}

impl From<StoreError> for TxnErr {
    fn from(e: StoreError) -> Self {
        Self::Store(e)
    }
}

/// Converts an LMDB error into a backend failure.
pub fn map_heed_err(err: heed::Error) -> StoreError {
    StoreError::Internal(format!("LMDB error: {err}"))
}

/// Sorts by the time, and then by the claim.
pub(crate) type TimeKey = [u8; 12];

pub(crate) fn time_key(at: UtcMicros, ordinal: u32) -> TimeKey {
    let mut key = [0; 12];
    // With the sign bit flipped, the bytes are in the order of the times.
    key[..8].copy_from_slice(&(at.0 ^ i64::MIN).to_be_bytes());
    key[8..].copy_from_slice(&ordinal.to_be_bytes());
    key
}

/// The entry of a claim in `claim_ends`. No start is the same as the first one.
pub fn end_entry(interval: ClaimInterval, ordinal: u32) -> Option<(TimeKey, i64)> {
    let start = interval.valid_at.map_or(i64::MIN, |start| start.0);
    Some((time_key(interval.end()?, ordinal), start))
}

pub(crate) fn read_time_key(key: &[u8]) -> Result<(u32, UtcMicros), StoreError> {
    let parts = key.split_first_chunk::<8>();
    let parts = parts.and_then(|(time, ordinal)| Some((time, ordinal.try_into().ok()?)));
    let (time, ordinal) = parts.ok_or_else(|| StoreError::Internal("corrupt claim time".into()))?;
    Ok((
        u32::from_be_bytes(ordinal),
        UtcMicros(i64::from_be_bytes(*time) ^ i64::MIN),
    ))
}

/// The claim of an entry, and an interval that holds when the claim does.
pub fn read_end(key: &[u8], start: i64) -> Result<(u32, ClaimInterval), StoreError> {
    let (ordinal, end) = read_time_key(key)?;
    let interval = ClaimInterval {
        valid_at: Some(UtcMicros(start)),
        invalid_at: Some(end),
        valid_until: None,
    };
    Ok((ordinal, interval))
}

/// The times of a stored claim.
pub fn read_interval(ordinal: u32, bytes: &[u8]) -> Result<ClaimInterval, StoreError> {
    codec::claim_interval(bytes)
        .map_err(|e| StoreError::Internal(format!("corrupt claim {ordinal}: {e}")))
}

/// LMDB refuses an empty key and a longer one, so none is stored.
const MAX_KEY_BYTES: usize = potpie_core::identity::MAX_NAME_BYTES;

/// Checks that a key is nonempty and fits the byte limit.
pub fn is_key(key: &str) -> bool {
    !key.is_empty() && key.len() <= MAX_KEY_BYTES
}

/// The value under `key`, which a caller may have made up.
pub fn lookup<'txn>(
    db: &Database<Str, Bytes>,
    txn: &'txn RoTxn<'_>,
    key: &str,
) -> Result<Option<&'txn [u8]>, StoreError> {
    if !is_key(key) {
        return Ok(None);
    }
    db.get(txn, key).map_err(map_heed_err)
}

/// Reads the claim ordinals for an index key.
pub fn read_bitmap(
    db: &Database<Str, Bytes>,
    txn: &RoTxn<'_>,
    key: &str,
) -> Result<RoaringBitmap, StoreError> {
    match lookup(db, txn, key)? {
        Some(bytes) => RoaringBitmap::deserialize_from(bytes)
            .map_err(|e| StoreError::Internal(format!("corrupt roaring bitmap {key:?}: {e}"))),
        None => Ok(RoaringBitmap::new()),
    }
}

/// Stores a set of ordinals or removes the key for an empty set. Claims get
/// their ordinals in order, so many sets hold long runs, which take a few bytes
/// each when they are stored as runs.
pub fn write_bitmap(
    db: &Database<Str, Bytes>,
    wtxn: &mut RwTxn<'_>,
    key: &str,
    mut bm: RoaringBitmap,
) -> Result<(), TxnErr> {
    if bm.is_empty() {
        db.delete(wtxn, key).map_err(TxnErr::from_heed)?;
        return Ok(());
    }
    bm.optimize();
    let mut buf = Vec::with_capacity(bm.serialized_size());
    bm.serialize_into(&mut buf)
        .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
    db.put(wtxn, key, &buf).map_err(TxnErr::from_heed)
}

/// Callers waiting on the same open share its result, including a failure.
type Slot = OnceLock<Result<Arc<PotDb>, StoreError>>;

/// Bounded LRU pool of per-pot `PotDb` handles (LMDB uses 3 FDs per open pot).
pub struct PotPool {
    root: PathBuf,
    options: LocalStoreOptions,
    open: Mutex<BTreeMap<String, Arc<Slot>>>,
    clock: AtomicU64,
}

impl PotPool {
    /// Creates a pool rooted at the supplied directory with one policy for all pots.
    pub fn new(root: PathBuf, options: LocalStoreOptions) -> Result<Self, StoreError> {
        fs::create_dir_all(&root)
            .map_err(|e| StoreError::Internal(format!("create store root: {e}")))?;
        Ok(Self {
            root,
            options,
            open: Mutex::new(BTreeMap::new()),
            clock: AtomicU64::new(1),
        })
    }

    fn slot(&self, pot_id: &PotId) -> Result<Arc<Slot>, StoreError> {
        let mut guard = self
            .open
            .lock()
            .map_err(|_| StoreError::Internal("poisoned pool lock".into()))?;
        if let Some(existing) = guard.get(pot_id.as_str()) {
            return Ok(Arc::clone(existing));
        }

        // An opener holds the slot. A transaction holds the database itself.
        let max_open = self.options.max_open_pots.max(1);
        while guard.len() >= max_open {
            let victim = guard
                .iter()
                .filter(|(_, slot)| Arc::strong_count(slot) == 1)
                .filter_map(|(key, slot)| Some((key, slot.get()?.as_ref().ok()?)))
                .filter(|(_, db)| Arc::strong_count(db) == 1)
                .min_by_key(|(_, db)| db.last_used.load(Ordering::Relaxed))
                .map(|(k, _)| k.clone());
            match victim {
                Some(key) => {
                    guard.remove(&key);
                }
                None => break,
            }
        }
        let slot = Arc::new(Slot::new());
        guard.insert(pot_id.0.clone(), Arc::clone(&slot));
        Ok(slot)
    }

    /// Reuses the pot's shared environment or opens it on first access.
    pub fn get_or_open(&self, pot_id: &PotId) -> Result<Arc<PotDb>, StoreError> {
        // Opening can wait for another process, grow the map and backfill
        // claim_ends. None of those should block a different pot.
        let slot = self.slot(pot_id)?;
        let opened = slot.get_or_init(|| {
            let dir = self.root.join(pot_dir_name(pot_id.as_str()));
            PotDb::open(pot_id.as_str(), &dir, self.options).map(Arc::new)
        });
        if let Ok(db) = opened {
            let tick = self.clock.fetch_add(1, Ordering::Relaxed);
            db.last_used.store(tick, Ordering::Relaxed);
        } else {
            // Allow a retry without removing a newer slot for the same pot.
            let mut guard = self.open.lock().unwrap_or_else(PoisonError::into_inner);
            if guard
                .get(&pot_id.0)
                .is_some_and(|one| Arc::ptr_eq(one, &slot))
            {
                guard.remove(&pot_id.0);
            }
        }
        opened.clone()
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    /// MAP-1: the next retry has more space, or the size cannot be doubled.
    #[kani::proof]
    fn growth_never_wraps_or_stalls() {
        let size: usize = kani::any();
        match doubled_map_size(size) {
            Some(next) => assert!(next > size && next - size == size),
            None => assert!(size == 0 || size > usize::MAX / 2),
        }
    }

    /// LMDB compares unsigned bytes, including across the epoch and on ties.
    #[kani::proof]
    #[kani::unwind(13)]
    fn claim_end_order_and_round_trip() {
        let (t, id): (i64, u32) = kani::any();
        let (other, tie): (i64, u32) = kani::any();
        let key = time_key(UtcMicros(t), id);
        assert!((key < time_key(UtcMicros(other), tie)) == ((t, id) < (other, tie)));
        let start: i64 = kani::any();
        let Ok((ordinal, interval)) = read_end(&key, start) else {
            panic!("a generated key must decode");
        };
        assert!(ordinal == id);
        assert!(interval.valid_at == Some(UtcMicros(start)));
        assert!(interval.end() == Some(UtcMicros(t)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_malformed_claim_end_keys() {
        for len in [0, 7, 8, 11, 13] {
            assert!(read_end(&[0; 13][..len], 0).is_err());
        }
    }

    #[test]
    fn transactions_exclude_resize_and_stale_requests_cannot_shrink_the_map() {
        let dir = tempfile::tempdir().unwrap();
        let db = PotDb::open("pot", dir.path(), LocalStoreOptions::default()).unwrap();
        let size = db.env.info().map_size;
        db.read_txn(|_| {
            assert!(db.resize_gate.try_write().is_err());
            Ok(())
        })
        .unwrap();
        db.write_txn(|_| {
            assert!(db.resize_gate.try_write().is_err());
            Ok(())
        })
        .unwrap();

        // A writer grew twice before the threads that saw the old size got
        // the gate. Neither another doubling nor an adoption may undo that.
        db.resize_map(size, size * 2).unwrap();
        db.resize_map(size * 2, size * 4).unwrap();
        db.resize_map(size, size * 2).unwrap();
        db.resize_map(size, 0).unwrap();
        assert_eq!(db.env.info().map_size, size * 4);
        assert!(db.resize_map(size * 4, 0).is_err());
        assert_eq!(db.env.info().map_size, size * 4);
    }

    #[test]
    fn no_access_to_the_mapping_after_a_failed_resize() {
        let dir = tempfile::tempdir().unwrap();
        let db = PotDb::open("pot", dir.path(), LocalStoreOptions::default()).unwrap();
        let size = db.env.info().map_size;
        // An unaligned size gets a real heed error without exhausting memory.
        let failed = db.resize_map(size, size + 1);
        assert!(failed.is_err());
        assert_eq!(db.read_txn(|_| Ok(())), failed);
        assert_eq!(db.write_txn(|_| Ok(())), failed);
        assert_eq!(db.force_sync(), failed);
        assert_eq!(db.resize_map(size, size * 2), failed);
    }
}
