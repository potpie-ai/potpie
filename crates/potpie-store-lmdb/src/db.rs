//! Per-pot LMDB environment management, bounded LRU handle cache, dynamic
//! `map_size` growth, and `RoaringBitmap` index codecs.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock, RwLockReadGuard};

use heed::byteorder::BE;
use heed::types::{Bytes, Str, U32, U64};
use heed::{Database, Env, EnvFlags, EnvOpenOptions, MdbError, RoTxn, RwTxn, WithoutTls};
use potpie_core::identity::pot_dir_name;
use potpie_core::journal::{JournalLimits, JournalState};
use potpie_store_api::{DurabilityMode, LocalStoreOptions, PotId, Revision, StoreError};
use roaring::RoaringBitmap;

pub const MAX_NAMED_DBS: u32 = 20;
/// How many reads all processes together can have open on one pot. LMDB allows
/// 126 by default, and the engine runs two for each core. The process that opens
/// a pot first sets the size for all that join it.
const MAX_READERS: u32 = 1024;
pub const MAX_MAP_RESIZE_ATTEMPTS: usize = 8;
const MAX_CACHED_BITMAPS_PER_BUCKET: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitmapBucket {
    Predicate,
    Subject,
    Object,
    Subgraph,
    Environment,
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
    pub pot_id: String,
    pub env: Env<WithoutTls>,
    pub meta: Database<Str, Bytes>,
    pub entities: Database<Str, Bytes>,
    pub claims: Database<U32<BE>, Bytes>,
    pub claim_by_record_id: Database<Str, U32<BE>>,
    pub idx_predicate: Database<Str, Bytes>,
    pub idx_subject: Database<Str, Bytes>,
    pub idx_object: Database<Str, Bytes>,
    pub idx_subgraph: Database<Str, Bytes>,
    pub idx_environment: Database<Str, Bytes>,
    /// Minority-set RoaringBitmaps (`"_invalidated"`, `"_retired"`).
    pub idx_minority: Database<Str, Bytes>,
    pub receipts: Database<Str, Bytes>,
    /// The header of each commit, under its sequence number.
    pub commits: Database<U64<BE>, Bytes>,
    /// What each commit changed, under the sequence number of the commit.
    pub commit_deltas: Database<U64<BE>, Bytes>,
    pub previews: Database<Str, Bytes>,
    pub plans: Database<Str, Bytes>,
    /// The frozen change of each plan. It is written once.
    pub plan_changes: Database<Str, Bytes>,
    pub plan_reservations: Database<Str, Str>,
    /// Co-located Graph V2 staging inbox items (`item_id -> JSON`).
    pub inbox: Database<Str, Bytes>,
    /// The claims with each word of their text (`RET-4`).
    pub idx_word: Database<Str, Bytes>,
    /// The claims whose vector is not up to date, under their ordinal, and the
    /// revision that made them so (`IDX-1`).
    pub claim_pending: Database<U32<BE>, U64<BE>>,
    /// Revision-keyed hot RoaringBitmap cache invalidated on every write commit.
    bitmap_cache: RwLock<HotBitmapCache>,
    write_epoch: AtomicU64,
    /// Held by every transaction of this process, and alone while the map gets
    /// another size.
    resize_gate: RwLock<()>,
    last_used: AtomicU64,
}

impl PotDb {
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

        // SAFETY: Each pot directory is owned by this `LmdbStore` instance and
        // never opened twice concurrently within the same process (enforced by
        // the `PotPool` mutex + bounded LRU cache).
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
        // A process that died while it read would keep old pages in use.
        env.clear_stale_readers().map_err(map_heed_err)?;

        Ok(Self {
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
            bitmap_cache: RwLock::new(HotBitmapCache::default()),
            write_epoch: AtomicU64::new(1),
            resize_gate: RwLock::new(()),
            last_used: AtomicU64::new(0),
        })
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

    fn gate(&self) -> RwLockReadGuard<'_, ()> {
        self.resize_gate
            .read()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Reads in one transaction. `read` must not wait for the vector files
    /// (`IDX-6`).
    pub fn read_txn<T, F>(&self, read: F) -> Result<T, StoreError>
    where
        F: FnOnce(&RoTxn<'_>) -> Result<T, StoreError>,
    {
        loop {
            let gate = self.gate();
            match self.env.read_txn() {
                Ok(txn) => return read(&txn),
                Err(heed::Error::Mdb(MdbError::MapResized)) => {}
                Err(error) => return Err(map_heed_err(error)),
            }
            drop(gate);
            self.adopt_map()?;
        }
    }

    /// Writes in one transaction. It runs `write` again if the map was too small
    /// or if another process has changed its size (`MAP-1`).
    pub fn write_txn<T, F>(&self, mut write: F) -> Result<T, StoreError>
    where
        F: FnMut(&mut RwTxn<'_>) -> Result<T, TxnErr>,
    {
        for _ in 0..MAX_MAP_RESIZE_ATTEMPTS {
            let gate = self.gate();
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
                Err(TxnErr::MapFull) => self.grow_map(size)?,
                Err(TxnErr::MapResized) => self.adopt_map()?,
                Err(TxnErr::Store(error)) => return Err(error),
            }
        }
        Err(StoreError::Internal(
            "the LMDB map is still too small after every attempt to grow it".into(),
        ))
    }

    /// Doubles the map, unless another thread did so since it had `size`.
    fn grow_map(&self, size: usize) -> Result<(), StoreError> {
        let _alone = self
            .resize_gate
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        self.env.clear_stale_readers().map_err(map_heed_err)?;
        if self.env.info().map_size > size {
            return Ok(());
        }
        // SAFETY: the gate is held alone, so this process has no transaction.
        unsafe { self.env.resize(size.saturating_mul(2)) }.map_err(map_heed_err)
    }

    /// Takes over the size that another process gave the map.
    fn adopt_map(&self) -> Result<(), StoreError> {
        let _alone = self
            .resize_gate
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        // SAFETY: the gate is held alone, so this process has no transaction.
        unsafe { self.env.resize(0) }.map_err(map_heed_err)
    }

    pub fn force_sync(&self) -> Result<(), StoreError> {
        self.env.force_sync().map_err(map_heed_err)
    }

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

    pub fn write_revision(&self, wtxn: &mut RwTxn<'_>, rev: Revision) -> Result<(), TxnErr> {
        self.meta
            .put(wtxn, "revision", &rev.0.to_le_bytes())
            .map_err(TxnErr::from_heed)
    }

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
    MapFull,
    MapResized,
    Store(StoreError),
}

impl TxnErr {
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

pub fn map_heed_err(err: heed::Error) -> StoreError {
    StoreError::Internal(format!("LMDB error: {err}"))
}

/// LMDB refuses an empty key and a longer one, so none is stored.
const MAX_KEY_BYTES: usize = potpie_core::identity::MAX_NAME_BYTES;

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

pub fn write_bitmap(
    db: &Database<Str, Bytes>,
    wtxn: &mut RwTxn<'_>,
    key: &str,
    bm: &RoaringBitmap,
) -> Result<(), TxnErr> {
    if bm.is_empty() {
        db.delete(wtxn, key).map_err(TxnErr::from_heed)?;
        return Ok(());
    }
    let mut buf = Vec::with_capacity(bm.serialized_size());
    bm.serialize_into(&mut buf)
        .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
    db.put(wtxn, key, &buf).map_err(TxnErr::from_heed)
}

/// Bounded LRU pool of per-pot `PotDb` handles (LMDB uses 3 FDs per open pot).
pub struct PotPool {
    root: PathBuf,
    options: LocalStoreOptions,
    open: Mutex<BTreeMap<String, Arc<PotDb>>>,
    clock: AtomicU64,
}

impl PotPool {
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

    pub fn get_or_open(&self, pot_id: &PotId) -> Result<Arc<PotDb>, StoreError> {
        let tick = self.clock.fetch_add(1, Ordering::Relaxed);
        let mut guard = self
            .open
            .lock()
            .map_err(|_| StoreError::Internal("poisoned pool lock".into()))?;
        if let Some(existing) = guard.get(pot_id.as_str()) {
            existing.last_used.store(tick, Ordering::Relaxed);
            return Ok(Arc::clone(existing));
        }

        // Evict least-recently-used unreferenced pot when at capacity.
        let max_open = self.options.max_open_pots.max(1);
        while guard.len() >= max_open {
            let victim = guard
                .iter()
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

        let dir = self.root.join(pot_dir_name(pot_id.as_str()));
        let db = Arc::new(PotDb::open(pot_id.as_str(), &dir, self.options)?);
        db.last_used.store(tick, Ordering::Relaxed);
        guard.insert(pot_id.0.clone(), Arc::clone(&db));
        Ok(db)
    }
}
