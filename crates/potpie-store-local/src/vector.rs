//! Vectors in files that several processes share (`IDX-3` to `IDX-8`).
//!
//! Each pot has a directory with these files:
//!
//! - `vectors.sq8`: one `i8` vector for each slot, for the coarse scan
//! - `vectors.r8`: signed corrections for rescoring the best SQ8 candidates
//! - `vectors.slots`: the `u32` ID in each slot, or 0 if the slot is free
//! - `vectors.meta.json`: the layout, embedder and its size
//! - `vectors.lock`: the lock of the files, which holds their generation
//! - `vectors.turn`: the turnstile in front of the lock
//!
//! The files never shrink, because another process can have them mapped. With a
//! `memory_budget_mb` that `vectors.sq8` exceeds, a scan reads chunks of 4 MiB
//! and maps nothing.

mod upgrade;
pub use upgrade::{compare_v4, upgrade_v4};

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, RwLock};

use memmap2::Mmap;
use potpie_core::identity::pot_dir_name;
use potpie_store::{DurabilityMode, Embedder, LocalStoreOptions, PotId, StoreError};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

/// Minimum number of coarse candidates to rescore at higher precision.
const RESCORED: usize = 80;

const STREAM_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// The ID in a free slot. A block that a power failure left empty reads as free.
const FREE: u32 = 0;

type Dot = fn(&[i8], &[u8]) -> i32;

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot384(a: &[i8], b: &[u8]) -> i32 {
    use std::arch::aarch64::*;
    assert_eq!(a.len(), 384);
    assert_eq!(b.len(), 384);
    let mut sums = [vdupq_n_s32(0); 4];
    for i in 0..24 {
        // SAFETY: each load ends within the checked 384 bytes.
        let x = unsafe { vld1q_s8(a.as_ptr().add(i * 16)) };
        let y = unsafe { vld1q_s8(b.as_ptr().add(i * 16).cast()) };
        // vdotq_s32 needs Rust 1.98. SAFETY: the caller checked dotprod;
        // SDOT only changes the four accumulator lanes, not memory or flags.
        unsafe {
            std::arch::asm!(
                "sdot {sum:v}.4s, {x:v}.16b, {y:v}.16b",
                sum = inout(vreg) sums[i % 4],
                x = in(vreg) x,
                y = in(vreg) y,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
    }
    vaddvq_s32(vaddq_s32(
        vaddq_s32(sums[0], sums[1]),
        vaddq_s32(sums[2], sums[3]),
    ))
}

fn kernel(_dims: usize) -> Dot {
    #[cfg(target_arch = "aarch64")]
    if _dims == 384 && std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: only called after runtime detection.
        return |a, b| unsafe { dot384(a, b) };
    }
    dot_i8_bytes
}

// The worst retained hit is on top: lowest score, then highest ID.
type Top = BinaryHeap<(Reverse<i32>, u32, u32)>;
#[inline]
fn offer(top: &mut Top, k: usize, id: u32, slot: u32, score: i32) {
    let item = (Reverse(score), id, slot);
    if top.len() < k {
        top.push(item);
    } else if item < *top.peek().unwrap() {
        *top.peek_mut().unwrap() = item;
    }
}

/// Normalize `v` to unit L2 length and quantize to symmetric `i8` (`[-127, 127]`).
fn normalize_and_quantize_sq8(v: &[f32]) -> (Vec<f32>, Vec<i8>) {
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
    let (chunks_a, rem_a) = query_q.as_chunks::<4>();
    let (chunks_b, rem_b) = raw_slot.as_chunks::<4>();
    for (ca, cb) in chunks_a.iter().zip(chunks_b) {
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

// SQ8 rounds to the nearest integer, so the residual is in [-0.5, 0.5].
// Reserve the full symmetric signed byte range for that interval.
fn correction(unit: f32, code: u8) -> u8 {
    ((unit * 127.0 - code as i8 as f32) * 254.0).round_ties_even() as i8 as u8
}

fn dot_r8(query: &[f32], codes: &[u8], corrections: &[u8]) -> f32 {
    query
        .iter()
        .zip(codes)
        .zip(corrections)
        .map(|((&q, &code), &low)| {
            let x = code as i8 as f32 + low as i8 as f32 / 254.0;
            f64::from(q) * f64::from(x / 127.0)
        })
        .sum::<f64>() as f32
}

fn read_exact_at(file: &File, offset: u64, buf: &mut [u8]) -> Result<(), StoreError> {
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
        let mut file = file;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| StoreError::Internal(format!("vector seek: {e}")))?;
        file.read_exact(buf)
            .map_err(|e| StoreError::Internal(format!("vector read: {e}")))
    }
}

fn write_all_at(file: &File, offset: u64, data: &[u8]) -> Result<(), StoreError> {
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
        let mut file = file;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| StoreError::Internal(format!("vector seek: {e}")))?;
        file.write_all(data)
            .map_err(|e| StoreError::Internal(format!("vector write: {e}")))
    }
}

fn io_error(what: &str) -> impl Fn(std::io::Error) -> StoreError + '_ {
    move |error| StoreError::Internal(format!("vector files: {what}: {error}"))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Binding {
    embedder_id: String,
    dims: usize,
}

// Nest the binding so format-4 readers cannot silently ignore the layout tag.
#[derive(Serialize, Deserialize)]
enum Layout {
    #[serde(rename = "r8")]
    R8(Option<Binding>),
}

fn write_binding(dir: &Path, binding: &Option<Binding>) -> Result<(), StoreError> {
    let stored = serde_json::to_vec(&Layout::R8(binding.clone()))
        .map_err(|error| StoreError::Internal(error.to_string()))?;
    let new = dir.join("vectors.meta.json.tmp");
    let mut file = File::create(&new).map_err(io_error("write the embedder"))?;
    file.write_all(&stored)
        .and_then(|()| file.sync_all())
        .and_then(|()| fs::rename(&new, dir.join("vectors.meta.json")))
        .map_err(io_error("write the embedder"))
}

/// A file lock that ends with this value, or with the process.
struct Held(Arc<File>);

impl Held {
    fn alone(file: &Arc<File>) -> Result<Self, StoreError> {
        file.lock().map_err(io_error("lock"))?;
        Ok(Self(file.clone()))
    }

    fn shared(pot: &PotVectors) -> Result<Self, StoreError> {
        // Each concurrent search needs an independent open file description.
        // Unlocking a clone would release the other searches' lock too.
        #[cfg(unix)]
        let file = Arc::new(File::open(pot.dir.join("vectors.lock")).map_err(io_error("lock"))?);
        #[cfg(not(unix))]
        let file = pot.lock.clone();
        file.lock_shared().map_err(io_error("lock"))?;
        Ok(Self(file))
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        // Closing the file releases the lock too.
        let _ = self.0.unlock();
    }
}

/// The vectors of one pot. Its methods need the lock of the files.
pub(crate) struct PotVectors {
    dir: PathBuf,
    binding: Option<Binding>,
    /// The generation that `binding`, `slot_of`, `free` and `slots` are from.
    generation: Option<u64>,
    slot_of: HashMap<u32, u32>,
    free: Vec<u32>,
    slots: u32,
    sq8_file: File,
    r8_file: File,
    slots_file: File,
    lock: Arc<File>,
    turn: Arc<File>,
    map: OnceLock<Mmap>,
    is_changed: bool,
    durability: DurabilityMode,
    memory_budget_mb: Option<usize>,
}

impl PotVectors {
    fn open(dir: &Path, options: LocalStoreOptions) -> Result<Self, StoreError> {
        fs::create_dir_all(dir).map_err(io_error("create"))?;
        let open = |name: &str| {
            let mut options = OpenOptions::new();
            options.create(true).truncate(false).read(true).write(true);
            options.open(dir.join(name)).map_err(io_error(name))
        };
        Ok(Self {
            dir: dir.to_path_buf(),
            binding: None,
            generation: None,
            slot_of: HashMap::new(),
            free: Vec::new(),
            slots: 0,
            sq8_file: open("vectors.sq8")?,
            r8_file: open("vectors.r8")?,
            slots_file: open("vectors.slots")?,
            lock: Arc::new(open("vectors.lock")?),
            turn: Arc::new(open("vectors.turn")?),
            map: OnceLock::new(),
            is_changed: false,
            durability: options.durability,
            memory_budget_mb: options.memory_budget_mb,
        })
    }

    fn file_generation(&self) -> Result<u64, StoreError> {
        let size = self.lock.metadata().map_err(io_error("stat"))?.len();
        let mut generation = [0; 8];
        if size >= 8 {
            read_exact_at(&self.lock, 0, &mut generation)?;
        }
        Ok(u64::from_le_bytes(generation))
    }

    /// Reads the slots again if another process has changed them (`IDX-5`).
    fn refresh(&mut self, generation: u64) -> Result<(), StoreError> {
        if self.generation == Some(generation) {
            return Ok(());
        }
        self.map.take();
        self.binding = match fs::read(self.dir.join("vectors.meta.json")) {
            Ok(stored) => {
                let Layout::R8(binding) = serde_json::from_slice(&stored).map_err(|error| {
                    StoreError::Internal(format!("unsupported or corrupt vector layout: {error}"))
                })?;
                binding
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => return Err(io_error("read the embedder")(error)),
        };
        let size = self.slots_file.metadata().map_err(io_error("stat"))?.len();
        let mut stored = vec![0; size as usize / 4 * 4];
        read_exact_at(&self.slots_file, 0, &mut stored)?;
        self.slot_of.clear();
        self.free.clear();
        self.slots = 0;
        for id in stored.as_chunks::<4>().0 {
            match u32::from_le_bytes(*id) {
                FREE => self.free.push(self.slots),
                id => {
                    self.slot_of.insert(id, self.slots);
                }
            }
            self.slots += 1;
        }
        if self.binding.is_none() && !self.slot_of.is_empty() {
            return Err(StoreError::Internal(
                "missing vector layout for occupied slots".into(),
            ));
        }
        self.generation = Some(generation);
        Ok(())
    }

    /// Raises the generation before the first change, so that a process that
    /// dies halfway leaves nobody with old slots.
    fn begin(&mut self) -> Result<(), StoreError> {
        self.map.take();
        if self.is_changed {
            return Ok(());
        }
        let next = self.generation.unwrap_or(0) + 1;
        write_all_at(&self.lock, 0, &next.to_le_bytes())?;
        self.generation = Some(next);
        self.is_changed = true;
        Ok(())
    }

    /// Refuses the vectors of another embedder (`IDX-8`).
    pub(super) fn check(&self, embedder_id: &str, dims: usize) -> Result<(), StoreError> {
        match &self.binding {
            Some(own) if own.embedder_id != embedder_id || own.dims != dims => {
                Err(StoreError::EmbedderMismatch {
                    expected: format!("{} ({}d)", own.embedder_id, own.dims),
                    actual: format!("{embedder_id} ({dims}d)"),
                })
            }
            _ => Ok(()),
        }
    }

    /// Checks the embedder, and makes it the one of the files if they have none.
    pub fn bind(&mut self, embedder: &dyn Embedder) -> Result<(), StoreError> {
        let (embedder_id, dims) = (embedder.embedder_id(), embedder.dimensions());
        if embedder_id.trim().is_empty() || dims == 0 {
            let message = "an embedder needs an ID and a size".to_owned();
            return Err(StoreError::Validation(message));
        }
        self.check(embedder_id, dims)?;
        if self.binding.is_none() {
            self.begin()?;
            self.binding = Some(Binding {
                embedder_id: embedder_id.to_owned(),
                dims,
            });
            write_binding(&self.dir, &self.binding)?;
        }
        Ok(())
    }

    /// Stores the vector of `id`, which is not 0. The files need an embedder.
    pub fn put(&mut self, id: u32, vector: &[f32]) -> Result<(), StoreError> {
        let dims = self.binding.as_ref().map_or(0, |own| own.dims);
        if id == FREE || dims == 0 || vector.len() != dims {
            let size = vector.len();
            return Err(StoreError::Validation(format!(
                "vector {id} has {size} dimensions, and the index has {dims}"
            )));
        }
        self.begin()?;
        let slot = match self.slot_of.get(&id) {
            Some(&slot) => slot,
            None => self.free.pop().unwrap_or(self.slots),
        };
        let (unit, quantized) = normalize_and_quantize_sq8(vector);
        let quantized: Vec<u8> = quantized.iter().map(|&one| one as u8).collect();
        let low: Vec<u8> = unit
            .iter()
            .zip(&quantized)
            .map(|(&x, &code)| correction(x, code))
            .collect();
        let start = u64::from(slot) * dims as u64;
        write_all_at(&self.sq8_file, start, &quantized)?;
        write_all_at(&self.r8_file, start, &low)?;
        write_all_at(&self.slots_file, u64::from(slot) * 4, &id.to_le_bytes())?;
        self.slots = self.slots.max(slot + 1);
        self.slot_of.insert(id, slot);
        Ok(())
    }

    pub fn remove(&mut self, id: u32) -> Result<(), StoreError> {
        if !self.slot_of.contains_key(&id) {
            return Ok(());
        }
        self.begin()?;
        if let Some(slot) = self.slot_of.remove(&id) {
            write_all_at(&self.slots_file, u64::from(slot) * 4, &FREE.to_le_bytes())?;
            self.free.push(slot);
        }
        Ok(())
    }

    /// Frees every slot and forgets the embedder.
    pub fn clear(&mut self) -> Result<(), StoreError> {
        self.begin()?;
        write_all_at(&self.slots_file, 0, &vec![0; self.slots as usize * 4])?;
        self.slot_of.clear();
        self.free = (0..self.slots).collect();
        self.binding = None;
        write_binding(&self.dir, &self.binding)
    }

    /// Makes the changes safe against a power failure. A caller clears its marks
    /// only after it (`IDX-4`).
    pub fn sync(&self) -> Result<(), StoreError> {
        if self.durability == DurabilityMode::Bulk {
            return Ok(());
        }
        self.sync_always()
    }

    fn sync_always(&self) -> Result<(), StoreError> {
        for file in [&self.sq8_file, &self.r8_file, &self.slots_file] {
            file.sync_data().map_err(io_error("sync"))?;
        }
        Ok(())
    }

    fn mapped(&self) -> Result<&Mmap, StoreError> {
        if let Some(map) = self.map.get() {
            return Ok(map);
        }
        // SAFETY: files never shrink and writers are excluded while scanning.
        let map = unsafe { Mmap::map(&self.sq8_file) }.map_err(io_error("map"))?;
        Ok(self.map.get_or_init(|| map))
    }

    /// Visit eligible IDs in slot order under the generation lock (`IDX-5`).
    fn visit_slots(
        &self,
        range: std::ops::Range<u32>,
        ids: &RoaringBitmap,
        mut visit: impl FnMut(u32, u32),
    ) -> Result<(), StoreError> {
        let mut slot = range.start;
        let mut bytes = vec![0; range.len().min(64 * 1024) * 4];
        while slot < range.end {
            bytes.truncate((range.end - slot) as usize * 4);
            read_exact_at(&self.slots_file, u64::from(slot) * 4, &mut bytes)?;
            for raw in bytes.as_chunks::<4>().0 {
                let id = u32::from_le_bytes(*raw);
                if id != FREE && ids.contains(id) {
                    visit(slot, id);
                }
                slot += 1;
            }
        }
        Ok(())
    }

    /// A separate open description per scan lets competing processes and threads
    /// signal demand without changing the generation lock. This is only a hint:
    /// two simultaneous arrivals can both see an idle pot. Never wait for cores.
    fn scan_workers(&self, bytes: u64) -> (u32, Option<File>) {
        // The seek fallback cannot read disjoint ranges concurrently. Small
        // scans do not amortize spawning threads either.
        if !cfg!(unix) || bytes < 32 * 1024 * 1024 {
            return (1, None);
        }
        let Ok(file) = File::open(self.dir.join("vectors.sq8")) else {
            return (1, None);
        };
        let idle = file.try_lock().is_ok();
        if idle && file.unlock().is_err() {
            return (1, None);
        }
        if file.try_lock_shared().is_err() {
            return (1, None);
        }
        let workers = if idle {
            let limit = if bytes < 128 * 1024 * 1024 { 2 } else { 4 };
            std::thread::available_parallelism().map_or(1, |n| n.get().min(limit) as u32)
        } else {
            1
        };
        (workers, Some(file))
    }

    pub(super) fn search(
        &self,
        embedder_id: &str,
        query: &[f32],
        candidates: &RoaringBitmap,
        k: usize,
    ) -> Result<Vec<(u32, f32)>, StoreError> {
        self.check(embedder_id, query.len())?;
        if k == 0 || candidates.is_empty() || self.slot_of.is_empty() {
            return Ok(Vec::new());
        }
        let dims = query.len();
        let (unit, quantized) = normalize_and_quantize_sq8(query);
        let size = u64::from(self.slots) * dims as u64;
        let stream = self
            .memory_budget_mb
            .is_some_and(|budget| size > budget as u64 * 1024 * 1024);
        let dot = kernel(dims);
        let kept = k.max(RESCORED);
        let sparse = candidates.len() * 8 < u64::from(self.slots);
        // Dense scans ask about every slot. Expand runs once rather than
        // searching among runs for every ID. Sparse scans only iterate IDs.
        let mut plain;
        let candidates = if sparse {
            candidates
        } else {
            plain = candidates.clone();
            plain.remove_run_compression();
            &plain
        };
        if !stream && !sparse && kept < self.slots as usize {
            // Score in place instead of collecting one pair and score per slot.
            let map = self.mapped()?;
            let (workers, _activity) = self.scan_workers(size);
            let scan = |range| -> Result<Top, StoreError> {
                let mut best = Top::new();
                self.visit_slots(range, candidates, |slot, id| {
                    let start = slot as usize * dims;
                    if let Some(row) = map.get(start..start + dims) {
                        offer(&mut best, kept, id, slot, dot(&quantized, row));
                    }
                })?;
                Ok(best)
            };
            let best = if workers == 1 {
                scan(0..self.slots)?
            } else {
                // Every global winner must win its own range. Merge by SQ8
                // score and ID before rescoring or applying any scope filter.
                std::thread::scope(|scope| -> Result<Top, StoreError> {
                    let part = self.slots / workers;
                    let mut jobs = Vec::new();
                    let mut start = 0;
                    for _ in 1..workers {
                        let range = start..start + part;
                        let Ok(job) =
                            std::thread::Builder::new().spawn_scoped(scope, move || scan(range))
                        else {
                            break;
                        };
                        jobs.push(job);
                        start += part;
                    }
                    let mut best = scan(start..self.slots)?;
                    for job in jobs {
                        for (Reverse(score), id, slot) in job.join().unwrap()? {
                            offer(&mut best, kept, id, slot, score);
                        }
                    }
                    Ok(best)
                })?
            };
            return self.rescore(&unit, best.into_iter().map(|(_, id, slot)| (id, slot)), k);
        }
        let mut found = Vec::with_capacity(self.slot_of.len().min(candidates.len() as usize));
        if sparse {
            // A sparse filter can skip most of the slot file.
            found.extend(
                candidates
                    .iter()
                    .filter_map(|id| Some((*self.slot_of.get(&id)?, id))),
            );
            found.sort_unstable();
        } else {
            self.visit_slots(0..self.slots, candidates, |slot, id| found.push((slot, id)))?;
        }
        if found.is_empty() {
            return Ok(Vec::new());
        }
        let mut coarse: Vec<(u32, u32, i32)> = if stream {
            self.scan_chunks(&quantized, &found, dot)?
        } else {
            let map = self.mapped()?;
            let score = |&(slot, id): &(u32, u32)| {
                let start = slot as usize * dims;
                let stored = map.get(start..start + dims)?;
                Some((id, slot, dot(&quantized, stored)))
            };
            found.iter().filter_map(score).collect()
        };
        if coarse.len() > kept {
            let best_first =
                |a: &(u32, u32, i32), b: &(u32, u32, i32)| b.2.cmp(&a.2).then(a.0.cmp(&b.0));
            coarse.select_nth_unstable_by(kept, best_first);
            coarse.truncate(kept);
        }
        self.rescore(&unit, coarse.into_iter().map(|(id, slot, _)| (id, slot)), k)
    }

    fn rescore(
        &self,
        unit: &[f32],
        coarse: impl ExactSizeIterator<Item = (u32, u32)>,
        k: usize,
    ) -> Result<Vec<(u32, f32)>, StoreError> {
        let dims = unit.len();
        let mut codes = vec![0; dims];
        let mut low = vec![0; dims];
        let mut hits = Vec::with_capacity(coarse.len());
        for (id, slot) in coarse {
            let start = u64::from(slot) * dims as u64;
            read_exact_at(&self.sq8_file, start, &mut codes)?;
            read_exact_at(&self.r8_file, start, &mut low)?;
            hits.push((id, dot_r8(unit, &codes, &low)));
        }
        hits.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        hits.truncate(k);
        Ok(hits)
    }

    /// Scores `found`, which is in the order of the slots, chunk by chunk.
    fn scan_chunks(
        &self,
        query: &[i8],
        found: &[(u32, u32)],
        dot: Dot,
    ) -> Result<Vec<(u32, u32, i32)>, StoreError> {
        let dims = query.len();
        let per_chunk = (STREAM_CHUNK_BYTES / dims).max(1) as u32;
        let mut scored = Vec::with_capacity(found.len());
        let mut chunk = Vec::new();
        for wanted in found.chunk_by(|a, b| a.0 / per_chunk == b.0 / per_chunk) {
            // Only the part between the first and the last wanted slot.
            let (first, last) = (wanted[0].0, wanted[wanted.len() - 1].0);
            chunk.resize((last - first + 1) as usize * dims, 0);
            read_exact_at(&self.sq8_file, u64::from(first) * dims as u64, &mut chunk)?;
            for &(slot, id) in wanted {
                let start = (slot - first) as usize * dims;
                let stored = &chunk[start..start + dims];
                scored.push((id, slot, dot(query, stored)));
            }
        }
        Ok(scored)
    }
}

struct Handle {
    // Serialize admission to the file locks, not the scans. This also protects
    // the last-use tick for eviction. Always enter before locking `files`.
    entry: Mutex<u64>,
    files: RwLock<PotVectors>,
}

impl Handle {
    fn enter(&self) -> MutexGuard<'_, u64> {
        self.entry.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The vector files of all pots under one directory.
///
/// Its calls wait for other processes. Never call one inside a transaction of a
/// store (`IDX-6`).
pub(crate) struct VectorFiles {
    root: PathBuf,
    options: LocalStoreOptions,
    open: Mutex<BTreeMap<String, Arc<Handle>>>,
    clock: AtomicU64,
}

impl VectorFiles {
    pub fn new(root: PathBuf, options: LocalStoreOptions) -> Self {
        Self {
            root,
            options,
            open: Mutex::new(BTreeMap::new()),
            clock: AtomicU64::new(1),
        }
    }

    fn pot(&self, pot_id: &PotId) -> Result<Arc<Handle>, StoreError> {
        let mut open = self.open.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(handle) = open.get(pot_id.as_str()) {
            return Ok(handle.clone());
        }
        while open.len() >= self.options.max_open_pots.max(1) {
            // Nobody else can hold a handle that only the pool has.
            let unused = open.iter().filter(|(_, one)| Arc::strong_count(one) == 1);
            let oldest = unused.min_by_key(|(_, one)| *one.enter());
            let Some(key) = oldest.map(|(key, _)| key.clone()) else {
                break;
            };
            open.remove(&key);
        }
        let dir = self.root.join(pot_dir_name(pot_id.as_str()));
        let pot = PotVectors::open(&dir, self.options)?;
        let handle = Arc::new(Handle {
            entry: Mutex::new(0),
            files: RwLock::new(pot),
        });
        open.insert(pot_id.0.clone(), handle.clone());
        Ok(handle)
    }

    /// Runs `change` while no other thread or process uses the files.
    pub fn change<T>(
        &self,
        pot_id: &PotId,
        change: impl FnOnce(&mut PotVectors) -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        let handle = self.pot(pot_id)?;
        let mut last_used = handle.enter();
        let mut pot = handle.files.write().unwrap_or_else(PoisonError::into_inner);
        let turn = Held::alone(&pot.turn)?;
        let _files = Held::alone(&pot.lock)?;
        drop(turn);
        *last_used = self.clock.fetch_add(1, Ordering::Relaxed);
        let generation = pot.file_generation()?;
        pot.refresh(generation)?;
        pot.is_changed = false;
        let changed = change(&mut pot);
        if changed.is_err() {
            // The slots in memory may be ahead of the files.
            pot.generation = None;
        }
        changed
    }

    pub(super) fn read<T>(
        &self,
        pot_id: &PotId,
        read: impl FnOnce(&PotVectors) -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        let handle = self.pot(pot_id)?;
        let mut last_used = handle.enter();
        let mut pot = handle.files.read().unwrap_or_else(PoisonError::into_inner);
        let turn = Held::alone(&pot.turn)?;
        let _files = Held::shared(&pot)?;
        drop(turn);
        *last_used = self.clock.fetch_add(1, Ordering::Relaxed);
        let generation = pot.file_generation()?;
        if pot.generation != Some(generation) {
            // We still hold both the admission mutex and the shared file lock.
            // Neither a local nor an external writer can change the generation.
            drop(pot);
            handle
                .files
                .write()
                .unwrap_or_else(PoisonError::into_inner)
                .refresh(generation)?;
            pot = handle.files.read().unwrap_or_else(PoisonError::into_inner);
        }
        // Only positional reads can share the data files. The seek fallback
        // on other platforms must keep exclusive access to the file offsets.
        #[cfg(unix)]
        drop(last_used);
        read(&pot)
    }

    /// The embedder of the vectors, and its size.
    pub fn embedder(&self, pot_id: &PotId) -> Result<Option<(String, usize)>, StoreError> {
        self.read(pot_id, |pot| {
            let own = pot.binding.as_ref();
            Ok(own.map(|own| (own.embedder_id.clone(), own.dims)))
        })
    }

    /// The `k` candidates that are closest to `query`, best first. One without a
    /// vector is left out.
    pub fn search(
        &self,
        pot_id: &PotId,
        embedder_id: &str,
        query: &[f32],
        candidates: &RoaringBitmap,
        k: usize,
    ) -> Result<Vec<(u32, f32)>, StoreError> {
        self.read(pot_id, |pot| pot.search(embedder_id, query, candidates, k))
    }

    /// Syncs what a store in bulk mode has left unsynced.
    pub fn sync(&self, pot_id: &PotId) -> Result<(), StoreError> {
        self.change(pot_id, |pot| pot.sync_always())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use potpie_store::HashEmbedder;
    use tempfile::TempDir;

    #[test]
    fn signed_products() {
        for d in [383, 384, 385] {
            let q: Vec<i8> = (0..d).map(|i| (i * 73) as i8).collect();
            for seed in 0..256 {
                let row: Vec<u8> = (0..d).map(|i| (i * 17 + seed) as u8).collect();
                let expected: i32 = q
                    .iter()
                    .zip(&row)
                    .map(|(&a, &b)| i32::from(a) * i32::from(b as i8))
                    .sum();
                assert_eq!(kernel(d)(&q, &row), expected);
            }
        }
    }

    fn files(dir: &TempDir, memory_budget_mb: Option<usize>) -> VectorFiles {
        let options = LocalStoreOptions {
            memory_budget_mb,
            ..LocalStoreOptions::default()
        };
        VectorFiles::new(dir.path().to_path_buf(), options)
    }

    fn vector(seed: u32) -> Vec<f32> {
        let wave = |at: u32| ((seed * 37 + at * 13) as f32 * 0.01).sin();
        (0..64).map(|at| wave(at) + wave(at * 7 + seed)).collect()
    }

    fn put(files: &VectorFiles, pot: &PotId, ids: impl IntoIterator<Item = (u32, u32)>) {
        let embedder = HashEmbedder::new(64);
        let put = |pot: &mut PotVectors| {
            pot.bind(&embedder)?;
            for (id, seed) in ids {
                pot.put(id, &vector(seed))?;
            }
            pot.sync()
        };
        files.change(pot, put).unwrap();
    }

    /// Two values of `VectorFiles` share nothing but the files, as two
    /// processes do.
    #[test]
    fn another_process_sees_every_change() {
        let dir = TempDir::new().unwrap();
        let pot = PotId::from("pot");
        let (one, two) = (files(&dir, None), files(&dir, None));
        let embedder = HashEmbedder::new(64).embedder_id().to_owned();
        let best = |files: &VectorFiles, seed: u32, among: &[u32]| {
            let among = among.iter().copied().collect();
            let hits = files.search(&pot, &embedder, &vector(seed), &among, 1);
            hits.unwrap()
                .first()
                .map(|&(id, score)| (id, score > 0.999))
        };

        put(&one, &pot, (1..=9).map(|id| (id, id)));
        assert_eq!(best(&two, 4, &[3, 4, 5]), Some((4, true)));
        // It maps the files now. They grow, and a slot gets another vector.
        put(&one, &pot, [(4, 40), (10, 4)]);
        assert_eq!(best(&two, 40, &[3, 4]), Some((4, true)));
        assert_eq!(best(&two, 4, &[4, 10]), Some((10, true)));
        // A freed slot goes to another claim, in the other process.
        one.change(&pot, |files| files.remove(3)).unwrap();
        put(&two, &pot, [(11, 11)]);
        assert_eq!(best(&one, 11, &[1, 3, 11]), Some((11, true)));
        assert_eq!(best(&one, 3, &[3]), None);
        // The files keep their size when they are emptied, because `two` has
        // them mapped.
        one.change(&pot, PotVectors::clear).unwrap();
        assert_eq!(two.embedder(&pot).unwrap(), None);
        assert_eq!(best(&two, 4, &[4, 10, 11]), None);
        put(&two, &pot, [(12, 12)]);
        assert_eq!(best(&one, 12, &[4, 12]), Some((12, true)));
    }

    #[cfg(unix)]
    #[test]
    fn a_second_search_can_finish_without_unlocking_the_first() {
        let dir = TempDir::new().unwrap();
        let pot = PotId::from("pot");
        let files = files(&dir, None);
        put(&files, &pot, [(1, 1), (2, 2)]);
        let embedder = HashEmbedder::new(64).embedder_id().to_owned();
        let path = dir
            .path()
            .join(pot_dir_name(pot.as_str()))
            .join("vectors.lock");
        let writer = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        let (send, done) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            files
                .read(&pot, |_| {
                    scope.spawn(|| {
                        let ids = [1, 2].into_iter().collect();
                        let result = files.search(&pot, &embedder, &vector(2), &ids, 1);
                        send.send(result).unwrap();
                    });
                    let hits = done
                        .recv_timeout(std::time::Duration::from_secs(2))
                        .unwrap()?;
                    assert_eq!(hits[0].0, 2);
                    assert!(matches!(
                        writer.try_lock(),
                        Err(std::fs::TryLockError::WouldBlock)
                    ));
                    Ok(())
                })
                .unwrap();
        });
        writer.try_lock().unwrap();
    }

    #[test]
    fn tied_hits_keep_id_order_across_free_and_reused_slots() {
        let dir = TempDir::new().unwrap();
        let pot = PotId::from("pot");
        let writer = files(&dir, None);
        let readers = [files(&dir, None), files(&dir, Some(0))];
        let embedder = HashEmbedder::new(64).embedder_id().to_owned();
        put(&writer, &pot, (2..=150).rev().map(|id| (id, 1)));
        let check = |among: RoaringBitmap, expected: &[u32]| {
            for reader in &readers {
                let hits = reader
                    .search(&pot, &embedder, &vector(1), &among, 3)
                    .unwrap();
                assert_eq!(hits.iter().map(|hit| hit.0).collect::<Vec<_>>(), expected);
                assert!(hits.iter().all(|hit| hit.1 > 0.999));
            }
        };
        let mut dense: RoaringBitmap = (0..=150).collect();
        assert!(dense.optimize());
        check(dense, &[2, 3, 4]);
        writer.change(&pot, |files| files.remove(2)).unwrap();
        writer.change(&pot, |files| files.remove(4)).unwrap();
        put(&writer, &pot, [(1, 1)]);
        check((0..=150).filter(|&id| id != 3).collect(), &[1, 5, 6]);
        check([0, 1, 2, 4, 5, 6].into_iter().collect(), &[1, 5, 6]);
    }

    #[test]
    fn upgraded_and_new_vectors_match_the_correction_byte_reference() {
        let home = TempDir::new().unwrap();
        let pot = PotId::from("pot");
        let roots = ["graphs", "documents/_resource_vectors"];
        let meta = br#"{"embedder_id":"hash:v1:8","dims":8}"#;
        for root in roots {
            let root = home.path().join(root);
            let dir = root.join(pot_dir_name(pot.as_str()));
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("vectors.meta.json"), meta).unwrap();
            fs::write(dir.join("vectors.slots"), 7_u32.to_le_bytes()).unwrap();
            fs::write(dir.join("vectors.sq8"), [180, 102, 0, 0, 0, 0, 0, 0]).unwrap();
            let floats = [-0.6_f32, 0.8, 0., 0., 0., 0., 0., 0.];
            let bytes: Vec<_> = floats.into_iter().flat_map(f32::to_le_bytes).collect();
            fs::write(dir.join("vectors.f32"), &bytes[..8]).unwrap();
            assert!(upgrade_v4(home.path()).is_err());
            assert_eq!(fs::read(dir.join("vectors.meta.json")).unwrap(), meta);
            assert_eq!(fs::read(dir.join("vectors.f32")).unwrap(), &bytes[..8]);
            fs::write(dir.join("vectors.f32"), bytes).unwrap();
            let files = VectorFiles::new(root, LocalStoreOptions::default());
            assert!(files.embedder(&pot).is_err());
        }
        let before = TempDir::new().unwrap();
        for root in roots {
            let dir = home.path().join(root).join(pot_dir_name(pot.as_str()));
            let to = before.path().join(root);
            fs::create_dir_all(&to).unwrap();
            for file in fs::read_dir(dir).unwrap().map(Result::unwrap) {
                fs::copy(file.path(), to.join(file.file_name())).unwrap();
            }
        }
        upgrade_v4(home.path()).unwrap();
        upgrade_v4(home.path()).unwrap();
        for root in roots {
            let old = before.path().join(root);
            let root = home.path().join(root);
            let dir = root.join(pot_dir_name(pot.as_str()));
            assert!(!dir.join("vectors.f32").exists());
            for from in [&old, &dir] {
                assert_eq!(compare_v4(from, &dir).unwrap(), None);
            }
            for name in [
                "vectors.slots",
                "vectors.sq8",
                "vectors.r8",
                "vectors.meta.json",
            ] {
                let file = dir.join(name);
                let whole = fs::read(&file).unwrap();
                // Two steps of a number are too far, and so is a file that ends.
                let mut other = whole.clone();
                other[0] = other[0].wrapping_add(2);
                for damaged in [&other[..], &whole[..whole.len() - 1]] {
                    fs::write(&file, damaged).unwrap();
                    assert!(compare_v4(&old, &dir).unwrap().is_some(), "{name}");
                }
                fs::write(&file, whole).unwrap();
            }
            let meta = fs::read(dir.join("vectors.meta.json")).unwrap();
            assert!(serde_json::from_slice::<Option<Binding>>(&meta).is_err());
            let files = VectorFiles::new(root, LocalStoreOptions::default());
            files
                .change(&pot, |p| p.put(8, &[-3., 4., 0., 0., 0., 0., 0., 0.]))
                .unwrap();
            // Reference: round-to-even residuals (-51, -102), reconstructed
            // in f32 and dotted with (0.6, 0.8) using an f64 accumulator.
            let low = [205, 154, 0, 0, 0, 0, 0, 0];
            assert_eq!(fs::read(dir.join("vectors.r8")).unwrap(), low.repeat(2));
            let query = [3., 4., 0., 0., 0., 0., 0., 0.];
            let hits = files
                .search(&pot, "hash:v1:8", &query, &(7..=8).collect(), 2)
                .unwrap();
            let score = f32::from_bits(0x3e8f_5a5f);
            assert_eq!(hits, [(7, score), (8, score)]);
        }
    }

    #[test]
    fn a_scan_in_chunks_finds_the_same_as_a_map() {
        let dir = TempDir::new().unwrap();
        let pot = PotId::from("pot");
        put(&files(&dir, None), &pot, (1..=900).map(|id| (id, id)));
        let embedder = HashEmbedder::new(64).embedder_id().to_owned();
        let even: RoaringBitmap = (1..=900).filter(|id| id % 2 == 0).collect();
        let search = |budget, query: &[f32]| {
            let files = files(&dir, budget);
            let hits = files.search(&pot, &embedder, query, &even, 20).unwrap();
            let mapped = files.read(&pot, |pot| Ok(pot.map.get().is_some())).unwrap();
            assert_eq!(mapped, budget.is_none());
            hits
        };
        for seed in [5, 77, 901] {
            let query = vector(seed);
            let hits = search(None, &query);
            assert_eq!(hits, search(Some(0), &query));
            let all = files(&dir, None)
                .search(&pot, &embedder, &query, &even, usize::MAX)
                .unwrap();
            assert_eq!(hits, all[..20]);
        }
    }
}
