//! Pure-Rust disk-backed flat `SQ8` (`i8`) + top-80 `f32` rescore `VectorIndex`.
//!
//! Selected by the DGX Spark C5 local storage benchmarks:
//! - Stores per-pot vectors on disk in three files under `<root>/<pot_dir>/`:
//!   - `vectors.sq8`: dense `i8` slots (`slot * dims` bytes, 384 B/vector at 384-D)
//!   - `vectors.f32`: dense little-endian `f32` slots (`slot * dims * 4` bytes,
//!     never mapped into RAM; only top-80 coarse candidates are `pread`ed)
//!   - `vectors.slots`: 4-byte little-endian `u32` slot-to-id table (`u32::MAX` = free)
//!   - `vectors.meta.json`: atomic metadata (`embedder_id`, `dims`, `slot_count`)
//! - When `memory_budget_mb` is `None` or `vectors.sq8` fits within the budget,
//!   coarse scan uses a read-only file-backed `mmap` (OS page cache, zero private
//!   heap copy). When `vectors.sq8` exceeds `memory_budget_mb`, coarse scan streams
//!   fixed 4 MiB chunks via `pread` (`read_at`) to strictly bound RAM usage.
//! - Uses a bounded LRU pool (`max_open_pots`) so open file descriptors and
//!   mappings stay bounded across many pots.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use memmap2::Mmap;
use potpie_core::identity::pot_dir_name;
use potpie_store_api::{LocalStoreOptions, PotId, StoreError, VectorIndex};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

/// Number of SQ8 coarse candidates re-scored with exact `f32` dot products.
pub const SQ8_RESCORE_OVERSAMPLE: usize = 80;

/// Fixed chunk size (4 MiB) used when streaming `vectors.sq8` over `pread`
/// under a `memory_budget_mb` cap.
pub const STREAM_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Sentinel value stored in `vectors.slots` for tombstoned/free slots.
const FREE_SLOT_SENTINEL: u32 = u32::MAX;

/// Normalize `v` to unit L2 length and quantize to symmetric `i8` (`[-127, 127]`).
pub fn normalize_and_quantize_sq8(v: &[f32]) -> (Vec<f32>, Vec<i8>) {
    let mut norm_sq = 0.0_f64;
    for &x in v {
        let xf = x as f64;
        norm_sq += xf * xf;
    }
    let norm = norm_sq.sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return (vec![0.0_f32; v.len()], vec![0_i8; v.len()]);
    }
    let inv = 1.0 / norm;
    let mut unit = Vec::with_capacity(v.len());
    let mut q = Vec::with_capacity(v.len());
    for &x in v {
        let u = ((x as f64) * inv) as f32;
        unit.push(u);
        let scaled = (u * 127.0_f32).round().clamp(-127.0, 127.0) as i8;
        q.push(scaled);
    }
    (unit, q)
}

#[inline]
fn dot_i8_bytes(query_q: &[i8], raw_slot: &[u8]) -> i32 {
    // 4-way unrolled accumulation auto-vectorizes cleanly to NEON/AVX2.
    let mut acc0 = 0_i32;
    let mut acc1 = 0_i32;
    let mut acc2 = 0_i32;
    let mut acc3 = 0_i32;
    let chunks_a = query_q.chunks_exact(4);
    let chunks_b = raw_slot.chunks_exact(4);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();
    for (ca, cb) in chunks_a.zip(chunks_b) {
        acc0 += (ca[0] as i32) * (cb[0] as i8 as i32);
        acc1 += (ca[1] as i32) * (cb[1] as i8 as i32);
        acc2 += (ca[2] as i32) * (cb[2] as i8 as i32);
        acc3 += (ca[3] as i32) * (cb[3] as i8 as i32);
    }
    let mut total = acc0 + acc1 + acc2 + acc3;
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        total += (x as i32) * (y as i8 as i32);
    }
    total
}

#[inline]
fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    let mut acc0 = 0_i32;
    let mut acc1 = 0_i32;
    let mut acc2 = 0_i32;
    let mut acc3 = 0_i32;
    let chunks_a = a.chunks_exact(4);
    let chunks_b = b.chunks_exact(4);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();
    for (ca, cb) in chunks_a.zip(chunks_b) {
        acc0 += (ca[0] as i32) * (cb[0] as i32);
        acc1 += (ca[1] as i32) * (cb[1] as i32);
        acc2 += (ca[2] as i32) * (cb[2] as i32);
        acc3 += (ca[3] as i32) * (cb[3] as i32);
    }
    let mut total = acc0 + acc1 + acc2 + acc3;
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        total += (x as i32) * (y as i32);
    }
    total
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x as f64) * (y as f64);
    }
    acc as f32
}

#[inline]
fn dot_f32_le_bytes(query_unit: &[f32], raw_le: &[u8]) -> f32 {
    let mut acc = 0.0_f64;
    for (&q, chunk) in query_unit.iter().zip(raw_le.chunks_exact(4)) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        acc += (q as f64) * (v as f64);
    }
    acc as f32
}

fn read_exact_at(file: &mut File, offset: u64, buf: &mut [u8]) -> Result<(), StoreError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let mut read = 0usize;
        while read < buf.len() {
            let n = file
                .read_at(&mut buf[read..], offset + read as u64)
                .map_err(|e| StoreError::Internal(format!("vector read_at: {e}")))?;
            if n == 0 {
                return Err(StoreError::Internal("unexpected EOF in vector file".into()));
            }
            read += n;
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| StoreError::Internal(format!("vector seek: {e}")))?;
        file.read_exact(buf)
            .map_err(|e| StoreError::Internal(format!("vector read: {e}")))
    }
}

fn write_all_at(file: &mut File, offset: u64, data: &[u8]) -> Result<(), StoreError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let mut written = 0usize;
        while written < data.len() {
            let n = file
                .write_at(&data[written..], offset + written as u64)
                .map_err(|e| StoreError::Internal(format!("vector write_at: {e}")))?;
            if n == 0 {
                return Err(StoreError::Internal("short write in vector file".into()));
            }
            written += n;
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| StoreError::Internal(format!("vector seek: {e}")))?;
        file.write_all(data)
            .map_err(|e| StoreError::Internal(format!("vector write: {e}")))
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct VectorMeta {
    embedder_id: Option<String>,
    dims: usize,
    slot_count: u32,
}

struct DiskPotVectors {
    dir: PathBuf,
    meta: VectorMeta,
    id_to_slot: HashMap<u32, u32>,
    free_slots: Vec<u32>,
    sq8_file: File,
    f32_file: File,
    slots_file: File,
    /// Lazily created read-only mmap of `vectors.sq8`. Always dropped (`None`)
    /// before any write/truncation on `sq8_file`.
    sq8_mmap: Option<Mmap>,
    sq8_byte_len: u64,
    last_used: AtomicU64,
    last_scan_streamed: AtomicBool,
}

impl DiskPotVectors {
    fn open(dir: &Path) -> Result<Self, StoreError> {
        fs::create_dir_all(dir)
            .map_err(|e| StoreError::Internal(format!("create vector dir {}: {e}", dir.display())))?;

        let meta_path = dir.join("vectors.meta.json");
        let meta: VectorMeta = if meta_path.exists() {
            let raw = fs::read(&meta_path)
                .map_err(|e| StoreError::Internal(format!("read vector meta: {e}")))?;
            serde_json::from_slice(&raw)
                .map_err(|e| StoreError::Internal(format!("corrupt vector meta: {e}")))?
        } else {
            VectorMeta::default()
        };

        let mut sq8_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(dir.join("vectors.sq8"))
            .map_err(|e| StoreError::Internal(format!("open vectors.sq8: {e}")))?;
        let f32_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(dir.join("vectors.f32"))
            .map_err(|e| StoreError::Internal(format!("open vectors.f32: {e}")))?;
        let mut slots_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(dir.join("vectors.slots"))
            .map_err(|e| StoreError::Internal(format!("open vectors.slots: {e}")))?;

        let sq8_byte_len = sq8_file
            .metadata()
            .map_err(|e| StoreError::Internal(format!("stat vectors.sq8: {e}")))?
            .len();

        // Reconstruct `id_to_slot` and `free_slots` from `vectors.slots`.
        let mut slots_raw = Vec::new();
        slots_file
            .seek(SeekFrom::Start(0))
            .map_err(|e| StoreError::Internal(format!("seek vectors.slots: {e}")))?;
        slots_file
            .read_to_end(&mut slots_raw)
            .map_err(|e| StoreError::Internal(format!("read vectors.slots: {e}")))?;

        let disk_slots = (slots_raw.len() / 4) as u32;
        let effective_slots = if meta.slot_count > 0 {
            meta.slot_count.min(disk_slots)
        } else {
            disk_slots
        };
        let mut id_to_slot = HashMap::with_capacity(effective_slots as usize);
        let mut free_slots = Vec::new();
        for slot in 0..effective_slots {
            let off = (slot as usize) * 4;
            let id = u32::from_le_bytes([
                slots_raw[off],
                slots_raw[off + 1],
                slots_raw[off + 2],
                slots_raw[off + 3],
            ]);
            if id == FREE_SLOT_SENTINEL {
                free_slots.push(slot);
            } else {
                id_to_slot.insert(id, slot);
            }
        }
        let mut meta = meta;
        meta.slot_count = effective_slots;

        // Ensure sq8_file cursor is reset cleanly.
        let _ = sq8_file.seek(SeekFrom::Start(0));

        Ok(Self {
            dir: dir.to_path_buf(),
            meta,
            id_to_slot,
            free_slots,
            sq8_file,
            f32_file,
            slots_file,
            sq8_mmap: None,
            sq8_byte_len,
            last_used: AtomicU64::new(0),
            last_scan_streamed: AtomicBool::new(false),
        })
    }

    fn persist_meta(&self) -> Result<(), StoreError> {
        let tmp = self.dir.join("vectors.meta.json.tmp");
        let dst = self.dir.join("vectors.meta.json");
        let bytes = serde_json::to_vec(&self.meta)
            .map_err(|e| StoreError::Internal(format!("serialize vector meta: {e}")))?;
        {
            let mut f = File::create(&tmp)
                .map_err(|e| StoreError::Internal(format!("create vector meta tmp: {e}")))?;
            f.write_all(&bytes)
                .map_err(|e| StoreError::Internal(format!("write vector meta tmp: {e}")))?;
            f.sync_all()
                .map_err(|e| StoreError::Internal(format!("sync vector meta tmp: {e}")))?;
        }
        fs::rename(&tmp, &dst)
            .map_err(|e| StoreError::Internal(format!("rename vector meta: {e}")))?;
        Ok(())
    }

    fn check_or_bind_embedder(&mut self, embedder_id: &str, dims: usize) -> Result<(), StoreError> {
        if embedder_id.trim().is_empty() || dims == 0 {
            return Err(StoreError::Validation(
                "embedder_id and dims must be non-empty".into(),
            ));
        }
        if let Some(existing) = &self.meta.embedder_id {
            if existing != embedder_id || (self.meta.dims != 0 && self.meta.dims != dims) {
                return Err(StoreError::EmbedderMismatch {
                    expected: existing.clone(),
                    actual: embedder_id.to_string(),
                });
            }
            return Ok(());
        }
        if self.meta.dims != 0 && self.meta.dims != dims {
            return Err(StoreError::EmbedderMismatch {
                expected: format!("unknown:{}", self.meta.dims),
                actual: embedder_id.to_string(),
            });
        }
        self.meta.embedder_id = Some(embedder_id.to_string());
        self.meta.dims = dims;
        self.persist_meta()
    }

    fn upsert(&mut self, id: u32, vector: &[f32]) -> Result<(), StoreError> {
        if vector.is_empty() {
            return Err(StoreError::Validation("vector cannot be empty".into()));
        }
        if id == FREE_SLOT_SENTINEL {
            return Err(StoreError::Validation(
                "vector id u32::MAX is reserved".into(),
            ));
        }
        if self.meta.dims != 0 && self.meta.dims != vector.len() {
            return Err(StoreError::Validation(format!(
                "vector dimension mismatch: expected {}, got {}",
                self.meta.dims,
                vector.len()
            )));
        }

        let dims_changed = self.meta.dims == 0;
        self.meta.dims = vector.len();
        let dims = self.meta.dims;
        let (unit, q) = normalize_and_quantize_sq8(vector);

        // Drop any active mmap BEFORE writing to `vectors.sq8`.
        self.sq8_mmap = None;

        let (slot, grew) = if let Some(&existing) = self.id_to_slot.get(&id) {
            (existing, false)
        } else if let Some(recycled) = self.free_slots.pop() {
            (recycled, false)
        } else {
            let s = self.meta.slot_count;
            self.meta.slot_count = self
                .meta
                .slot_count
                .checked_add(1)
                .ok_or_else(|| StoreError::Internal("vector slot overflow".into()))?;
            (s, true)
        };

        let sq8_bytes: Vec<u8> = q.iter().map(|&v| v as u8).collect();
        let sq8_offset = (slot as u64) * (dims as u64);
        write_all_at(&mut self.sq8_file, sq8_offset, &sq8_bytes)?;
        let end_sq8 = sq8_offset + (dims as u64);
        if end_sq8 > self.sq8_byte_len {
            self.sq8_byte_len = end_sq8;
        }

        let mut f32_bytes = Vec::with_capacity(dims * 4);
        for &v in &unit {
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let f32_offset = (slot as u64) * (dims as u64) * 4;
        write_all_at(&mut self.f32_file, f32_offset, &f32_bytes)?;

        let slot_offset = (slot as u64) * 4;
        write_all_at(&mut self.slots_file, slot_offset, &id.to_le_bytes())?;

        self.id_to_slot.insert(id, slot);

        if dims_changed || grew {
            self.persist_meta()?;
        }
        Ok(())
    }

    fn remove(&mut self, id: u32) -> Result<(), StoreError> {
        if let Some(slot) = self.id_to_slot.remove(&id) {
            self.sq8_mmap = None;
            let slot_offset = (slot as u64) * 4;
            write_all_at(
                &mut self.slots_file,
                slot_offset,
                &FREE_SLOT_SENTINEL.to_le_bytes(),
            )?;
            self.free_slots.push(slot);
        }
        Ok(())
    }

    fn clear(&mut self) -> Result<(), StoreError> {
        self.sq8_mmap = None;
        self.id_to_slot.clear();
        self.free_slots.clear();
        self.meta = VectorMeta::default();
        self.sq8_byte_len = 0;
        self.sq8_file
            .set_len(0)
            .map_err(|e| StoreError::Internal(format!("truncate vectors.sq8: {e}")))?;
        self.f32_file
            .set_len(0)
            .map_err(|e| StoreError::Internal(format!("truncate vectors.f32: {e}")))?;
        self.slots_file
            .set_len(0)
            .map_err(|e| StoreError::Internal(format!("truncate vectors.slots: {e}")))?;
        self.persist_meta()
    }

    fn search_filtered(
        &mut self,
        query: &[f32],
        candidates: &RoaringBitmap,
        k: usize,
        memory_budget_mb: Option<usize>,
    ) -> Result<Vec<(u32, f32)>, StoreError> {
        if k == 0 || candidates.is_empty() || query.is_empty() || self.id_to_slot.is_empty() {
            return Ok(Vec::new());
        }
        let dims = self.meta.dims;
        if dims != query.len() {
            return Err(StoreError::Validation(format!(
                "query dimension mismatch: expected {dims}, got {}",
                query.len()
            )));
        }

        let (query_unit, query_q) = normalize_and_quantize_sq8(query);
        let oversample = k.max(SQ8_RESCORE_OVERSAMPLE);

        // Decide mmap vs streaming 4 MiB pread scan based on `memory_budget_mb`.
        let use_streaming = match memory_budget_mb {
            Some(0) => true,
            Some(mb) => self.sq8_byte_len > (mb as u64).saturating_mul(1024 * 1024),
            None => false,
        };

        let mut coarse: Vec<(u32, u32, i32)> =
            Vec::with_capacity((candidates.len() as usize).min(4096));

        if use_streaming {
            self.sq8_mmap = None;
            self.last_scan_streamed.store(true, Ordering::Relaxed);

            // Collect (slot, id) sorted by slot for sequential chunked pread.
            let mut slot_ids: Vec<(u32, u32)> =
                Vec::with_capacity((candidates.len() as usize).min(self.id_to_slot.len()));
            for id in candidates.iter() {
                if let Some(&slot) = self.id_to_slot.get(&id) {
                    slot_ids.push((slot, id));
                }
            }
            slot_ids.sort_unstable_by_key(|&(slot, _)| slot);

            if slot_ids.len() <= 256 {
                // Tiny candidate set: direct per-slot pread avoids reading 4 MiB.
                let mut slot_buf = vec![0u8; dims];
                for (slot, id) in slot_ids {
                    let off = (slot as u64) * (dims as u64);
                    if off + (dims as u64) <= self.sq8_byte_len {
                        read_exact_at(&mut self.sq8_file, off, &mut slot_buf)?;
                        coarse.push((id, slot, dot_i8_bytes(&query_q, &slot_buf)));
                    }
                }
            } else {
                // Stream in fixed <= 4 MiB chunks aligned to slot boundaries.
                let slots_per_chunk = (STREAM_CHUNK_BYTES / dims).max(1) as u32;
                let chunk_bytes = (slots_per_chunk as usize) * dims;
                let mut buf = vec![0u8; chunk_bytes];
                let mut idx = 0usize;
                while idx < slot_ids.len() {
                    let chunk_start_slot = (slot_ids[idx].0 / slots_per_chunk) * slots_per_chunk;
                    let chunk_end_slot =
                        (chunk_start_slot + slots_per_chunk).min(self.meta.slot_count);
                    let start_byte = (chunk_start_slot as u64) * (dims as u64);
                    let len_bytes = ((chunk_end_slot - chunk_start_slot) as usize) * dims;
                    if start_byte + (len_bytes as u64) > self.sq8_byte_len {
                        break;
                    }
                    read_exact_at(&mut self.sq8_file, start_byte, &mut buf[..len_bytes])?;
                    while idx < slot_ids.len() && slot_ids[idx].0 < chunk_end_slot {
                        let (slot, id) = slot_ids[idx];
                        let rel = ((slot - chunk_start_slot) as usize) * dims;
                        let score = dot_i8_bytes(&query_q, &buf[rel..rel + dims]);
                        coarse.push((id, slot, score));
                        idx += 1;
                    }
                }
            }
        } else {
            self.last_scan_streamed.store(false, Ordering::Relaxed);
            if self.sq8_mmap.is_none() && self.sq8_byte_len > 0 {
                // SAFETY: `self` is exclusively locked via `Mutex<DiskPotVectors>`,
                // and every mutation drops `sq8_mmap` before writing `sq8_file`.
                let mmap = unsafe { Mmap::map(&self.sq8_file) }
                    .map_err(|e| StoreError::Internal(format!("mmap vectors.sq8: {e}")))?;
                self.sq8_mmap = Some(mmap);
            }
            if let Some(mmap) = &self.sq8_mmap {
                let slice = &mmap[..];
                for id in candidates.iter() {
                    if let Some(&slot) = self.id_to_slot.get(&id) {
                        let off = (slot as usize) * dims;
                        if off + dims <= slice.len() {
                            let score = dot_i8_bytes(&query_q, &slice[off..off + dims]);
                            coarse.push((id, slot, score));
                        }
                    }
                }
            }
        }

        if coarse.len() > oversample {
            coarse.select_nth_unstable_by(oversample, |a, b| {
                b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0))
            });
            coarse.truncate(oversample);
        }

        // Stage 2: Exact f32 cosine rescore via `pread` on top-oversample slots.
        let mut f32_buf = vec![0u8; dims * 4];
        let mut exact: Vec<(u32, f32)> = Vec::with_capacity(coarse.len());
        for (id, slot, _) in coarse {
            let off = (slot as u64) * (dims as u64) * 4;
            read_exact_at(&mut self.f32_file, off, &mut f32_buf)?;
            exact.push((id, dot_f32_le_bytes(&query_unit, &f32_buf)));
        }
        exact.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        exact.truncate(k);
        Ok(exact)
    }
}

#[derive(Debug, Clone, Default)]
struct MemPotVectors {
    embedder_id: Option<String>,
    dims: usize,
    sq8: BTreeMap<u32, Vec<i8>>,
    f32_norm: BTreeMap<u32, Vec<f32>>,
}

struct DiskPool {
    root: PathBuf,
    options: LocalStoreOptions,
    open: Mutex<BTreeMap<String, Arc<Mutex<DiskPotVectors>>>>,
    clock: AtomicU64,
}

impl DiskPool {
    fn new(root: PathBuf, options: LocalStoreOptions) -> Result<Self, StoreError> {
        fs::create_dir_all(&root)
            .map_err(|e| StoreError::Internal(format!("create vector root: {e}")))?;
        Ok(Self {
            root,
            options,
            open: Mutex::new(BTreeMap::new()),
            clock: AtomicU64::new(1),
        })
    }

    fn get_or_open(&self, pot_id: &PotId) -> Result<Arc<Mutex<DiskPotVectors>>, StoreError> {
        let tick = self.clock.fetch_add(1, Ordering::Relaxed);
        let mut guard = self
            .open
            .lock()
            .map_err(|_| StoreError::Internal("poisoned vector pool lock".into()))?;
        if let Some(existing) = guard.get(pot_id.as_str()) {
            if let Ok(pot) = existing.lock() {
                pot.last_used.store(tick, Ordering::Relaxed);
            }
            return Ok(Arc::clone(existing));
        }

        let max_open = self.options.max_open_pots.max(1);
        while guard.len() >= max_open {
            let victim = guard
                .iter()
                .filter(|(_, p)| Arc::strong_count(p) == 1)
                .min_by_key(|(_, p)| {
                    p.lock()
                        .map(|g| g.last_used.load(Ordering::Relaxed))
                        .unwrap_or(0)
                })
                .map(|(k, _)| k.clone());
            match victim {
                Some(key) => {
                    guard.remove(&key);
                }
                None => break,
            }
        }

        let dir = self.root.join(pot_dir_name(pot_id.as_str()));
        let pot = DiskPotVectors::open(&dir)?;
        pot.last_used.store(tick, Ordering::Relaxed);
        let handle = Arc::new(Mutex::new(pot));
        guard.insert(pot_id.0.clone(), Arc::clone(&handle));
        Ok(handle)
    }
}

enum VectorBackend {
    Memory(RwLock<BTreeMap<String, MemPotVectors>>),
    Disk(DiskPool),
}

/// Thread-safe pure-Rust `SQ8` (`i8`) + top-80 `f32` rescore `VectorIndex`.
///
/// Use [`Sq8VectorIndex::open`] for persistent disk-backed storage (with mmap +
/// 4 MiB streaming fallback under `memory_budget_mb`) or [`Sq8VectorIndex::new`]
/// for ephemeral in-memory storage.
pub struct Sq8VectorIndex {
    backend: VectorBackend,
}

impl Default for Sq8VectorIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl Sq8VectorIndex {
    /// Ephemeral in-memory SQ8 index (for tests and memory-only runtimes).
    pub fn new() -> Self {
        Self {
            backend: VectorBackend::Memory(RwLock::new(BTreeMap::new())),
        }
    }

    /// Persistent per-pot disk-backed SQ8 index rooted at `root`.
    pub fn open(
        root: impl Into<PathBuf>,
        options: LocalStoreOptions,
    ) -> Result<Self, StoreError> {
        Ok(Self {
            backend: VectorBackend::Disk(DiskPool::new(root.into(), options)?),
        })
    }

    /// Returns whether the most recent `search_filtered` on `pot_id` used the
    /// bounded 4 MiB `pread` streaming path rather than `mmap`.
    pub fn last_scan_used_streaming(&self, pot_id: &PotId) -> bool {
        match &self.backend {
            VectorBackend::Memory(_) => false,
            VectorBackend::Disk(pool) => pool
                .get_or_open(pot_id)
                .ok()
                .and_then(|h| h.lock().ok().map(|p| p.last_scan_streamed.load(Ordering::Relaxed)))
                .unwrap_or(false),
        }
    }
}

impl VectorIndex for Sq8VectorIndex {
    fn check_or_bind_embedder(
        &self,
        pot_id: &PotId,
        embedder_id: &str,
        dims: usize,
    ) -> Result<(), StoreError> {
        match &self.backend {
            VectorBackend::Memory(pots) => {
                if embedder_id.trim().is_empty() || dims == 0 {
                    return Err(StoreError::Validation(
                        "embedder_id and dims must be non-empty".into(),
                    ));
                }
                let mut guard = pots
                    .write()
                    .map_err(|_| StoreError::Internal("poisoned vector lock".into()))?;
                let pot = guard.entry(pot_id.0.clone()).or_default();
                if let Some(existing) = &pot.embedder_id {
                    if existing != embedder_id || (pot.dims != 0 && pot.dims != dims) {
                        return Err(StoreError::EmbedderMismatch {
                            expected: existing.clone(),
                            actual: embedder_id.to_string(),
                        });
                    }
                    return Ok(());
                }
                if pot.dims != 0 && pot.dims != dims {
                    return Err(StoreError::EmbedderMismatch {
                        expected: format!("unknown:{}", pot.dims),
                        actual: embedder_id.to_string(),
                    });
                }
                pot.embedder_id = Some(embedder_id.to_string());
                pot.dims = dims;
                Ok(())
            }
            VectorBackend::Disk(pool) => {
                let handle = pool.get_or_open(pot_id)?;
                let mut pot = handle
                    .lock()
                    .map_err(|_| StoreError::Internal("poisoned vector pot lock".into()))?;
                pot.check_or_bind_embedder(embedder_id, dims)
            }
        }
    }

    fn bound_embedder(&self, pot_id: &PotId) -> Result<Option<(String, usize)>, StoreError> {
        match &self.backend {
            VectorBackend::Memory(pots) => {
                let guard = pots
                    .read()
                    .map_err(|_| StoreError::Internal("poisoned vector lock".into()))?;
                Ok(guard
                    .get(pot_id.as_str())
                    .and_then(|p| p.embedder_id.as_ref().map(|id| (id.clone(), p.dims))))
            }
            VectorBackend::Disk(pool) => {
                let handle = pool.get_or_open(pot_id)?;
                let pot = handle
                    .lock()
                    .map_err(|_| StoreError::Internal("poisoned vector pot lock".into()))?;
                Ok(pot
                    .meta
                    .embedder_id
                    .as_ref()
                    .map(|id| (id.clone(), pot.meta.dims)))
            }
        }
    }

    fn upsert(&self, pot_id: &PotId, id: u32, vector: &[f32]) -> Result<(), StoreError> {
        match &self.backend {
            VectorBackend::Memory(pots) => {
                if vector.is_empty() {
                    return Err(StoreError::Validation("vector cannot be empty".into()));
                }
                let (unit, q) = normalize_and_quantize_sq8(vector);
                let mut guard = pots
                    .write()
                    .map_err(|_| StoreError::Internal("poisoned vector lock".into()))?;
                let pot = guard.entry(pot_id.0.clone()).or_default();
                if pot.dims != 0 && pot.dims != vector.len() {
                    return Err(StoreError::Validation(format!(
                        "vector dimension mismatch: expected {}, got {}",
                        pot.dims,
                        vector.len()
                    )));
                }
                pot.dims = vector.len();
                pot.sq8.insert(id, q);
                pot.f32_norm.insert(id, unit);
                Ok(())
            }
            VectorBackend::Disk(pool) => {
                let handle = pool.get_or_open(pot_id)?;
                let mut pot = handle
                    .lock()
                    .map_err(|_| StoreError::Internal("poisoned vector pot lock".into()))?;
                pot.upsert(id, vector)
            }
        }
    }

    fn remove(&self, pot_id: &PotId, id: u32) -> Result<(), StoreError> {
        match &self.backend {
            VectorBackend::Memory(pots) => {
                let mut guard = pots
                    .write()
                    .map_err(|_| StoreError::Internal("poisoned vector lock".into()))?;
                if let Some(pot) = guard.get_mut(pot_id.as_str()) {
                    pot.sq8.remove(&id);
                    pot.f32_norm.remove(&id);
                }
                Ok(())
            }
            VectorBackend::Disk(pool) => {
                let handle = pool.get_or_open(pot_id)?;
                let mut pot = handle
                    .lock()
                    .map_err(|_| StoreError::Internal("poisoned vector pot lock".into()))?;
                pot.remove(id)
            }
        }
    }

    fn clear_pot(&self, pot_id: &PotId) -> Result<(), StoreError> {
        match &self.backend {
            VectorBackend::Memory(pots) => {
                let mut guard = pots
                    .write()
                    .map_err(|_| StoreError::Internal("poisoned vector lock".into()))?;
                guard.remove(pot_id.as_str());
                Ok(())
            }
            VectorBackend::Disk(pool) => {
                let handle = pool.get_or_open(pot_id)?;
                let mut pot = handle
                    .lock()
                    .map_err(|_| StoreError::Internal("poisoned vector pot lock".into()))?;
                pot.clear()
            }
        }
    }

    fn search_filtered(
        &self,
        pot_id: &PotId,
        query: &[f32],
        candidates: &RoaringBitmap,
        k: usize,
    ) -> Result<Vec<(u32, f32)>, StoreError> {
        match &self.backend {
            VectorBackend::Memory(pots) => {
                if k == 0 || candidates.is_empty() || query.is_empty() {
                    return Ok(Vec::new());
                }
                let (query_unit, query_q) = normalize_and_quantize_sq8(query);
                let guard = pots
                    .read()
                    .map_err(|_| StoreError::Internal("poisoned vector lock".into()))?;
                let Some(pot) = guard.get(pot_id.as_str()) else {
                    return Ok(Vec::new());
                };
                if pot.sq8.is_empty() {
                    return Ok(Vec::new());
                }
                if pot.dims != query.len() {
                    return Err(StoreError::Validation(format!(
                        "query dimension mismatch: expected {}, got {}",
                        pot.dims,
                        query.len()
                    )));
                }

                let oversample = k.max(SQ8_RESCORE_OVERSAMPLE);
                let mut coarse: Vec<(u32, i32)> =
                    Vec::with_capacity((candidates.len() as usize).min(4096));
                for id in candidates.iter() {
                    if let Some(qv) = pot.sq8.get(&id) {
                        coarse.push((id, dot_i8(&query_q, qv)));
                    }
                }
                if coarse.len() > oversample {
                    coarse.select_nth_unstable_by(oversample, |a, b| {
                        b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                    coarse.truncate(oversample);
                }

                let mut exact: Vec<(u32, f32)> = coarse
                    .into_iter()
                    .filter_map(|(id, _)| {
                        pot.f32_norm
                            .get(&id)
                            .map(|v| (id, dot_f32(&query_unit, v)))
                    })
                    .collect();
                exact.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                exact.truncate(k);
                Ok(exact)
            }
            VectorBackend::Disk(pool) => {
                let handle = pool.get_or_open(pot_id)?;
                let mut pot = handle
                    .lock()
                    .map_err(|_| StoreError::Internal("poisoned vector pot lock".into()))?;
                pot.search_filtered(query, candidates, k, pool.options.memory_budget_mb)
            }
        }
    }
}
