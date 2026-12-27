//! How the journal tables `commits`, `commit_deltas` and `plan_changes` keep
//! their values (`JRN-9` in `spec/rust-port/core-invariants.md`).
//!
//! The first byte of a value names its encoding: `{` starts the JSON itself, as
//! home format 4 stored it, and [`ZSTD`] comes before a zstd frame of that JSON.
//! Any other first byte is damage, and never read as one of the two.

use std::borrow::Cow;
use std::cell::RefCell;
use std::io::Cursor;

use potpie_store::StoreError;
use serde::de::DeserializeOwned;
use zstd::bulk::{Compressor, Decompressor};
use zstd::zstd_safe::{compress_bound, get_frame_content_size, CParameter};

use crate::decode;

const ZSTD: u8 = 1;
/// Higher levels save few more pages and take several times as long.
const LEVEL: i32 = 1;

thread_local! {
    // Making a context takes longer than a small value does.
    static PACKER: RefCell<Compressor<'static>> = RefCell::default();
    static UNPACKER: RefCell<Decompressor<'static>> = RefCell::default();
}

/// The stored form of `json`.
pub(crate) fn pack(json: &[u8]) -> Result<Vec<u8>, StoreError> {
    let failed = |error| StoreError::Internal(format!("compress a journal value: {error}"));
    let mut packed = Vec::with_capacity(1 + compress_bound(json.len()));
    packed.push(ZSTD);
    let mut packed = Cursor::new(packed);
    packed.set_position(1);
    PACKER
        .with_borrow_mut(|packer| {
            packer.set_parameter(CParameter::CompressionLevel(LEVEL))?;
            packer.set_parameter(CParameter::ChecksumFlag(true))?;
            packer.compress_to_buffer(json, &mut packed)
        })
        .map_err(failed)?;
    Ok(packed.into_inner())
}

/// The JSON of a stored value, in either encoding.
pub(crate) fn unpack(stored: &[u8]) -> Result<Cow<'_, [u8]>, StoreError> {
    let corrupt = |why: String| StoreError::Internal(format!("corrupt journal value: {why}"));
    match stored.split_first() {
        Some((b'{', _)) => Ok(Cow::Borrowed(stored)),
        Some((&ZSTD, frame)) => {
            let size = get_frame_content_size(frame).ok().flatten();
            let size = size.and_then(|size| usize::try_from(size).ok());
            let size = size.ok_or_else(|| corrupt("a frame without its size".to_owned()))?;
            let mut json = Vec::new();
            // A damaged size must not end the process.
            json.try_reserve_exact(size)
                .map_err(|error| corrupt(error.to_string()))?;
            UNPACKER
                .with_borrow_mut(|unpacker| unpacker.decompress_to_buffer(frame, &mut json))
                .map_err(|error| corrupt(error.to_string()))?;
            Ok(Cow::Owned(json))
        }
        Some((first, _)) => Err(corrupt(format!("unknown encoding {first}"))),
        None => Err(corrupt("it is empty".to_owned())),
    }
}

/// Reads a stored value, in either encoding.
pub(crate) fn read<T: DeserializeOwned>(stored: &[u8]) -> Result<T, StoreError> {
    decode(&unpack(stored)?)
}

/// What home format 5 stores for an entry of a pot in format 4. An entry of
/// another table stays as it is.
pub fn upgrade_v4(table: &str, value: &[u8]) -> Result<Vec<u8>, StoreError> {
    match table {
        "commits" | "commit_deltas" | "plan_changes" => pack(&unpack(value)?),
        _ => Ok(value.to_vec()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    #[test]
    fn a_value_names_its_encoding() {
        let value = json!({ "facts": vec!["web calls api"; 100] });
        let old = value.to_string().into_bytes();
        let new = upgrade_v4("commit_deltas", &old).unwrap();
        assert!(new.len() < old.len() / 4, "{} bytes", new.len());
        assert_eq!(read::<Value>(&old).unwrap(), value);
        assert_eq!(read::<Value>(&new).unwrap(), value);
        // A pot that has values of both kinds can go through it again.
        assert_eq!(upgrade_v4("commit_deltas", &new).unwrap(), new);
        assert_eq!(upgrade_v4("receipts", &old).unwrap(), old);
    }

    #[test]
    fn damage_is_never_read_as_a_value() {
        let json = json!({ "facts": vec!["web calls api"; 100] }).to_string();
        let good = pack(json.as_bytes()).unwrap();
        let is_corrupt = |stored: &[u8]| match read::<Value>(stored) {
            Err(StoreError::Internal(message)) => message.starts_with("corrupt journal value"),
            _ => false,
        };
        assert!(is_corrupt(b""));
        // A frame without the byte that names it.
        assert!(is_corrupt(&good[1..]));
        assert!(is_corrupt(&good[..1]));
        assert!(is_corrupt(&good[..good.len() - 1]));
        for at in 0..good.len() * 8 {
            let mut bad = good.clone();
            bad[at / 8] ^= 1 << (at % 8);
            // zstd does not look at every bit of its header.
            let is_same = unpack(&bad).is_ok_and(|read| *read == *json.as_bytes());
            assert!(is_same || is_corrupt(&bad), "bit {at}");
        }
    }
}
