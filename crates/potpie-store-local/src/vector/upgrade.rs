use std::fs::{self, File};
use std::io::{ErrorKind, Read, Write};
use std::path::Path;

use potpie_store::StoreError;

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

fn convert(dir: &Path) -> Result<(), StoreError> {
    let old = dir.join("vectors.f32");
    let meta = dir.join("vectors.meta.json");
    let slots = dir.join("vectors.slots");
    let io = io_error("convert");
    let has_old = old.try_exists().map_err(&io)?;
    if !has_old && !meta.try_exists().map_err(&io)? && !slots.try_exists().map_err(&io)? {
        return Ok(());
    }
    let stored = match fs::read(meta) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == ErrorKind::NotFound => b"null".to_vec(),
        Err(e) => return Err(io(e)),
    };
    // A retry can find the new metadata alongside the old floats.
    if serde_json::from_slice::<Layout>(&stored).is_ok() {
        File::open(dir.join("vectors.r8")).map_err(&io)?;
    } else {
        let binding: Option<Binding> = serde_json::from_slice(&stored)
            .map_err(|e| StoreError::Internal(format!("invalid format-4 binding: {e}")))?;
        let ids = fs::read(slots).map_err(&io)?;
        let (ids, tail) = ids.as_chunks::<4>();
        let occupied = ids
            .iter()
            .rposition(|id| u32::from_le_bytes(*id) != FREE)
            .map_or(0, |i| i + 1);
        let dims = binding.as_ref().map_or(0, |b| b.dims);
        if !tail.is_empty() || (occupied > 0 && dims == 0) {
            return Err(StoreError::Internal("invalid format-4 vector slots".into()));
        }
        // Files never shrink on a rebind. Ignore stale data after the last
        // occupied slot, which may have a different dimension.
        let mut left = occupied
            .checked_mul(dims)
            .ok_or_else(|| StoreError::Internal("vector size overflow".into()))?;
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
