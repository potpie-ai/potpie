use std::fs::{self, File};
use std::io::{BufReader, ErrorKind, Read, Write};
use std::path::Path;

use potpie_store::StoreError;

use crate::upgrade::{same_bytes, Difference};

use super::{correction, io_error, write_binding, Binding, Layout, FREE, STREAM_CHUNK_BYTES};

/// Convert both kinds of vector directory in an offline, staged copy of the
/// format-4 stores. The home upgrade owns exclusion and the final switch.
pub fn upgrade_v4(stores: &Path) -> Result<(), StoreError> {
    for root in ["graphs", "documents/_resource_vectors"] {
        let entries = match fs::read_dir(stores.join(root)) {
            Ok(entries) => entries,
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            Err(e) => return Err(io_error(root)(e)),
        };
        for entry in entries {
            let entry = entry.map_err(io_error(root))?;
            if entry.file_type().map_err(io_error(root))?.is_dir() {
                convert(&entry.path()).map_err(|e| {
                    StoreError::Internal(format!(
                        "upgrade vectors in {}: {e}",
                        entry.path().display()
                    ))
                })?;
            }
        }
    }
    Ok(())
}

/// How many numbers there are up to the last taken slot, of those that both old
/// files hold. A stop can leave the files without their slots, and a power
/// failure a slot without its numbers. The release that wrote them opens such
/// files, so they are not refused.
fn numbers(slots: &[u8], dims: usize, floats: u64, codes: u64) -> usize {
    // Files never shrink on a rebind. Ignore stale data after the last occupied
    // slot, which may have a different dimension.
    let held = usize::try_from(codes.min(floats / 4)).unwrap_or(usize::MAX);
    held.min(occupied(slots).saturating_mul(dims))
}

/// The end of the last taken slot. A part of a slot is none.
fn occupied(slots: &[u8]) -> usize {
    let mut ids = slots.as_chunks::<4>().0.iter();
    let last = ids.rposition(|id| u32::from_le_bytes(*id) != FREE);
    last.map_or(0, |at| at + 1)
}

fn convert(dir: &Path) -> Result<(), StoreError> {
    let old = dir.join("vectors.f32");
    let meta = dir.join("vectors.meta.json");
    let slots = dir.join("vectors.slots");
    let io = io_error("convert");
    let has_old = old.try_exists().map_err(&io)?;
    if !has_old && !meta.try_exists().map_err(&io)? && !slots.try_exists().map_err(&io)? {
        return Ok(());
    }
    let read = |file, missing: &[u8]| match fs::read(file) {
        Ok(bytes) => Ok(bytes),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(missing.to_vec()),
        Err(e) => Err(io_error("convert")(e)),
    };
    let stored = read(meta, b"null")?;
    // A retry can find the new metadata alongside the old floats.
    if serde_json::from_slice::<Layout>(&stored).is_ok() {
        File::open(dir.join("vectors.r8")).map_err(&io)?;
    } else {
        let binding: Option<Binding> = serde_json::from_slice(&stored)
            .map_err(|e| StoreError::Internal(format!("invalid format-4 binding: {e}")))?;
        let slots = read(slots, b"")?;
        let size = |name| fs::metadata(dir.join(name)).map_or(0, |file| file.len());
        let dims = binding.as_ref().map_or(0, |b| b.dims);
        // Nobody can say which embedder made these.
        if occupied(&slots) > 0 && dims == 0 {
            return Err(StoreError::Internal("invalid format-4 vector slots".into()));
        }
        let mut left = numbers(&slots, dims, size("vectors.f32"), size("vectors.sq8"));
        let tmp = dir.join("vectors.r8.tmp");
        let mut out = File::create(&tmp).map_err(&io)?;
        if left > 0 {
            let mut floats = File::open(&old).map_err(&io)?;
            let mut sq8 = File::open(dir.join("vectors.sq8")).map_err(&io)?;
            let mut codes = vec![0; left.min(STREAM_CHUNK_BYTES / 4)];
            let mut bytes = vec![0; codes.len() * 4];
            while left > 0 {
                codes.truncate(left);
                bytes.truncate(codes.len() * 4);
                floats.read_exact(&mut bytes).map_err(&io)?;
                sq8.read_exact(&mut codes).map_err(&io)?;
                for (code, raw) in codes.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *code = correction(f32::from_le_bytes(*raw), *code);
                }
                out.write_all(&codes).map_err(&io)?;
                left -= codes.len();
            }
        }
        out.sync_all().map_err(&io)?;
        drop(out);
        fs::rename(tmp, dir.join("vectors.r8")).map_err(&io)?;
        #[cfg(unix)]
        File::open(dir).and_then(|d| d.sync_all()).map_err(&io)?;
        write_binding(dir, &binding)?;
    }
    if has_old {
        #[cfg(unix)]
        File::open(dir).and_then(|d| d.sync_all()).map_err(&io)?;
        fs::remove_file(old).map_err(&io)?;
    }
    Ok(())
}

/// Compares the vectors that [`upgrade_v4`] wrote to `new` with those in `old`,
/// slot by slot (`UPG-15`). The format does not keep the old numbers, only each
/// one to the nearest of 254 steps between two codes. So a number has to come
/// back within half a step, which is less than 0.000016.
pub fn compare_v4(old: &Path, new: &Path) -> Result<Option<Difference>, StoreError> {
    let io = io_error("compare");
    let read = |dir: &Path, name: &str| match fs::read(dir.join(name)) {
        Ok(bytes) => Ok(bytes),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(io(e)),
    };
    let differs = |key: &dyn std::fmt::Display| Ok(Some(Difference::new("vectors", key)));
    let binding = |stored: &[u8]| -> Option<Option<Binding>> {
        if stored.is_empty() {
            return Some(None);
        }
        let new = serde_json::from_slice(stored).map(|Layout::R8(binding)| binding);
        new.or_else(|_| serde_json::from_slice(stored)).ok()
    };
    let meta = read(old, "vectors.meta.json")?;
    let bound = binding(&meta);
    let read_back = read(new, "vectors.meta.json")?;
    if bound.is_none() || bound != binding(&read_back) {
        return differs(&"vectors.meta.json");
    }
    for name in ["vectors.slots", "vectors.sq8"] {
        if !same_bytes(&old.join(name), &new.join(name)).map_err(&io)? {
            return differs(&name);
        }
    }
    let had_floats = old.join("vectors.f32").exists();
    let dims = bound.flatten().map_or(0, |binding| binding.dims);
    let slots = read(new, "vectors.slots")?;
    let size = |name| fs::metadata(old.join(name)).map_or(0, |file| file.len());
    let (name, width) = match had_floats {
        true => ("vectors.f32", 4),
        false => ("vectors.r8", 1),
    };
    let held = size(name) / width * 4;
    let mut left = numbers(&slots, dims, held, size("vectors.sq8"));
    if left == 0 {
        return Ok(None);
    }
    let open = |dir: &Path, name: &str| {
        File::open(dir.join(name)).map(|file| BufReader::with_capacity(1 << 20, file))
    };
    let mut sq8 = open(new, "vectors.sq8").map_err(&io)?;
    let Ok(mut r8) = open(new, "vectors.r8") else {
        return differs(&"vectors.r8");
    };
    let mut before = open(old, name).map_err(&io)?;
    let mut ids = slots.as_chunks::<4>().0.iter();
    let (mut codes, mut lows) = (vec![0; dims], vec![0; dims]);
    let mut kept = vec![0; dims * width as usize];
    while left > 0 {
        let id = ids.next().map_or(FREE, |id| u32::from_le_bytes(*id));
        let size = left.min(dims);
        left -= size;
        codes.truncate(size);
        lows.truncate(size);
        kept.truncate(size * width as usize);
        before.read_exact(&mut kept).map_err(&io)?;
        sq8.read_exact(&mut codes).map_err(&io)?;
        let is_there = r8.read_exact(&mut lows).is_ok();
        let is_same = if had_floats {
            let floats = kept
                .as_chunks::<4>()
                .0
                .iter()
                .map(|raw| f32::from_le_bytes(*raw));
            let mut parts = codes.iter().zip(&lows).zip(floats);
            parts.all(|((code, low), unit)| is_near(unit, *code, *low))
        } else {
            kept == lows
        };
        // Nothing reads a free slot.
        if !is_there || (id != FREE && !is_same) {
            return differs(&id);
        }
    }
    Ok(None)
}

/// Whether the two bytes of a number give it back as well as they can.
fn is_near(unit: f32, code: u8, low: u8) -> bool {
    let rest = f64::from(unit) * 127.0 - f64::from(code as i8);
    if rest.abs() > 0.5 + 1e-4 {
        // A crash left the old files with a code that is not that of the number.
        // Such a vector is made again (`IDX-4`).
        return low == correction(unit, code);
    }
    // The conversion computes with 32 bits, which adds a little to the half.
    (rest * 254.0 - f64::from(low as i8)).abs() <= 0.51
}
