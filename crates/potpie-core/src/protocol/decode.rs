//! Strict payload decoding: one typed pass, and a second look only to name
//! what a refused payload got wrong.

use std::collections::BTreeSet;

use serde_json::Value;

use crate::protocol::wire::WireType;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PayloadError {
    /// Fields the type does not declare, as sorted dotted paths.
    Unsupported(Vec<String>),
    Malformed,
}

/// Decodes `raw`, and refuses every field and value `T` does not declare.
pub(crate) fn strict<T: WireType>(raw: &str) -> Result<T, PayloadError> {
    let mut ignored = false;
    let mut deserializer = serde_json::Deserializer::from_str(raw);
    let decoded = serde_ignored::deserialize(&mut deserializer, |_| ignored = true);
    match decoded {
        Ok(value) if !ignored && !(T::FREE_FORM && has_wide_integer(raw.as_bytes())) => Ok(value),
        _ => Err(explain::<T>(raw)),
    }
}

/// An unknown field is reported before a wrong value, wherever each one is.
#[cold]
fn explain<T: WireType>(raw: &str) -> PayloadError {
    let mut found = BTreeSet::new();
    if let Ok(document) = serde_json::from_str::<Value>(raw) {
        T::unknown_fields(&document, "", &mut found);
    }
    if found.is_empty() {
        PayloadError::Malformed
    } else {
        PayloadError::Unsupported(found.into_iter().collect())
    }
}

/// Whether valid JSON holds an integer that does not fit in 64 bits.
///
/// `serde_json` reads one in free-form data as a rounded float.
pub(crate) fn has_wide_integer(json: &[u8]) -> bool {
    let mut index = 0;
    while index < json.len() {
        match json[index] {
            b'"' => {
                index += 1;
                while let Some(found) = memchr::memchr2(b'"', b'\\', &json[index..]) {
                    index += found + 1;
                    if json[index - 1] == b'"' {
                        break;
                    }
                    index += 1;
                }
            }
            b'-' | b'0'..=b'9' => {
                let start = index;
                index += 1;
                while index < json.len() && json[index].is_ascii_digit() {
                    index += 1;
                }
                let fractional = matches!(json.get(index), Some(b'.' | b'e' | b'E'));
                // Up to 18 characters always fit, sign included.
                if !fractional && index - start > 18 && !fits(&json[start..index]) {
                    return true;
                }
                while matches!(
                    json.get(index),
                    Some(b'.' | b'e' | b'E' | b'+' | b'-' | b'0'..=b'9')
                ) {
                    index += 1;
                }
            }
            _ => index += 1,
        }
    }
    false
}

fn fits(digits: &[u8]) -> bool {
    std::str::from_utf8(digits)
        .is_ok_and(|text| text.parse::<i64>().is_ok() || text.parse::<u64>().is_ok())
}
