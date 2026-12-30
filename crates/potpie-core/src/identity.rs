//! Entity identity, slug grammar, claim keys, and path-safe pot directory names.
//!
//! Enforces invariants `ID-1` through `ID-6` from
//! `spec/rust-port/core-invariants.md`, matching
//! `potpie_context_engine/core/identity.py`, `graph_contract.py`, and
//! `local_resource_store.py`.

use sha1::Sha1;
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::ontology::{EntityLabel, IdentityClass};

/// Maximum readable part of a pot directory name.
pub const POT_DIR_BODY_MAX: usize = 48;
/// Hex digits reserved for the pot directory digest.
pub const POT_DIR_DIGEST_HEX_LEN: usize = 16;
/// Hex digits used in content identities.
pub const CONTENT_DIGEST_HEX_LEN: usize = 12;

/// Reason an input cannot identify an entity.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum IdentityError {
    /// The input contains no usable text.
    #[error("cannot slugify empty value")]
    EmptyInput,
    /// The name cannot form a valid slug.
    #[error("slugified value is empty or invalid: {0:?}")]
    InvalidSlug(String),
    /// The provider ID is blank.
    #[error("external_id is empty")]
    EmptyExternalId,
    /// The content has nothing to hash.
    #[error("content is empty — cannot hash")]
    EmptyContent,
    /// The label requires another form of identity.
    #[error("identity input does not match class {expected:?} for {label:?}")]
    MismatchedInputClass {
        /// Entity type being identified.
        label: EntityLabel,
        /// Identity rule for that type.
        expected: IdentityClass,
    },
}

/// Input payload for deterministic entity key minting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntityKeyInput<'a> {
    /// Human name normalized to a slug.
    Name(&'a str),
    /// Stable identifier assigned by a provider.
    ExternalId(&'a str),
    /// Body whose digest identifies the entity.
    Content(&'a str),
}

/// Normalized tuple identifying a logical edge / claim.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EdgeIdentityKey {
    /// Entity making up the subject of the claim.
    pub subject_key: String,
    /// Relation used in the claim identity.
    pub predicate: String,
    /// Entity at the other end of the relation.
    pub object_key: String,
    /// Deployment context that distinguishes otherwise equal claims.
    pub environment: Option<String>,
}

/// Trim leading and trailing ASCII whitespace without Unicode table lookups.
#[inline]
fn trim_ascii_str(s: &str) -> &str {
    let b = s.as_bytes();
    let mut start = 0;
    while start < b.len() && b[start].is_ascii_whitespace() {
        start += 1;
    }
    let mut end = b.len();
    while end > start && b[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    &s[start..end]
}

/// Byte-level slugification into a caller-provided buffer.
/// Returns `Some(len)` when a valid non-empty slug is written into `out[..len]`.
pub(crate) fn slugify_into_buf(input: &[u8], out: &mut [u8]) -> Option<usize> {
    if input.is_empty() {
        return None;
    }
    let mut len = 0usize;
    let mut prev_hyphen = true;

    for &b in input {
        let lower = b.to_ascii_lowercase();
        if is_lower_alnum(lower) {
            if len < out.len() {
                out[len] = lower;
                len += 1;
            }
            prev_hyphen = false;
        } else if !prev_hyphen {
            if len < out.len() {
                out[len] = b'-';
                len += 1;
            }
            prev_hyphen = true;
        }
    }

    while len > 0 && out[len - 1] == b'-' {
        len -= 1;
    }

    if len == 0 {
        None
    } else {
        Some(len)
    }
}

/// Byte-level `is_valid_slug_body`.
#[inline]
pub fn is_valid_slug_bytes(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    if !is_lower_alnum(bytes[0]) || !is_lower_alnum(bytes[bytes.len() - 1]) {
        return false;
    }
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if !(is_lower_alnum(b) || b == b'-') {
            return false;
        }
        i += 1;
    }
    true
}

/// ID-1: `true` iff `text` is non-empty ASCII matching `^[a-z0-9]([a-z0-9-]*[a-z0-9])?$`
/// with no trailing `\n` or `\r`.
pub fn is_valid_slug_body(text: &str) -> bool {
    is_valid_slug_bytes(text.as_bytes())
}

/// Byte-level `is_external_id_safe`.
#[inline]
pub fn is_external_id_safe_bytes(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if !(is_lower_alnum(b) || matches!(b, b'.' | b'_' | b'/' | b'-')) {
            return false;
        }
        i += 1;
    }
    true
}

/// `true` iff `text` is non-empty ASCII matching `^[a-z0-9._/-]+$`.
pub fn is_external_id_safe(text: &str) -> bool {
    is_external_id_safe_bytes(text.as_bytes())
}

#[inline]
const fn is_lower_alnum(b: u8) -> bool {
    b.is_ascii_lowercase() || b.is_ascii_digit()
}

/// ID-2: Deterministic slug normalization for `SlugAlias` keys.
///
/// Lowercases ASCII, collapses any run of non-`[a-z0-9]` bytes (including
/// multi-byte UTF-8 sequences and whitespace) into a single `-`, and strips
/// leading/trailing hyphens. Exact parity with Python `_slugify`.
pub fn slugify(text: &str) -> Result<String, IdentityError> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return Err(IdentityError::EmptyInput);
    }
    let mut buf = vec![0u8; bytes.len()];
    let len = slugify_into_buf(bytes, &mut buf)
        .ok_or_else(|| IdentityError::InvalidSlug(text.to_string()))?;
    buf.truncate(len);
    let slug = String::from_utf8(buf).expect("ASCII slug is valid UTF-8");
    if !is_valid_slug_body(&slug) {
        return Err(IdentityError::InvalidSlug(text.to_string()));
    }
    Ok(slug)
}

/// Byte-level `normalize_external_id` into a caller-provided buffer.
pub(crate) fn normalize_external_id_into_buf(input: &[u8], out: &mut [u8]) -> Option<usize> {
    let mut start = 0;
    while start < input.len() && input[start].is_ascii_whitespace() {
        start += 1;
    }
    let mut end = input.len();
    while end > start && input[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    if start == end {
        return None;
    }
    let trimmed = &input[start..end];

    let mut all_safe = true;
    let mut len = 0usize;
    for &b in trimmed {
        let lower = if b == b' ' {
            b'-'
        } else {
            b.to_ascii_lowercase()
        };
        if !(is_lower_alnum(lower) || matches!(lower, b'.' | b'_' | b'/' | b'-')) {
            all_safe = false;
            break;
        }
        if len < out.len() {
            out[len] = lower;
            len += 1;
        }
    }
    if all_safe && len > 0 {
        Some(len)
    } else {
        slugify_into_buf(input, out)
    }
}

/// ID-3: Loose normalization for external-id identity (preserves `.`, `_`, `/`, `-`).
pub fn normalize_external_id(text: &str) -> Result<String, IdentityError> {
    let bytes = text.as_bytes();
    if bytes.iter().all(|b| b.is_ascii_whitespace()) {
        return Err(IdentityError::EmptyExternalId);
    }
    let mut buf = vec![0u8; bytes.len()];
    let len = normalize_external_id_into_buf(bytes, &mut buf)
        .ok_or_else(|| IdentityError::InvalidSlug(text.to_string()))?;
    buf.truncate(len);
    Ok(String::from_utf8(buf).expect("ASCII external id is valid UTF-8"))
}

/// Stable 12-hex-char SHA-256 digest of trimmed UTF-8 content.
pub fn content_digest(content: &str) -> Result<String, IdentityError> {
    let body = content.trim();
    if body.is_empty() {
        return Err(IdentityError::EmptyContent);
    }
    Ok(sha256_hex_prefix(body.as_bytes(), CONTENT_DIGEST_HEX_LEN))
}

/// ID-4: Deterministically compute an `entity_key` for `label`.
pub fn mint_entity_key(
    label: EntityLabel,
    input: EntityKeyInput<'_>,
    extra_segments: &[&str],
) -> Result<String, IdentityError> {
    let spec = label.spec();
    let body = match (spec.identity_class, input) {
        (IdentityClass::SlugAlias, EntityKeyInput::Name(name)) => slugify(name)?,
        (IdentityClass::ExternalId, EntityKeyInput::ExternalId(ext)) => normalize_external_id(ext)?,
        (IdentityClass::ContentHash, EntityKeyInput::Content(content)) => content_digest(content)?,
        (expected, _) => {
            return Err(IdentityError::MismatchedInputClass { label, expected });
        }
    };

    let mut segments = Vec::with_capacity(extra_segments.len() + 2);
    segments.push(spec.key_prefix.to_string());
    for seg in extra_segments {
        segments.push(normalize_external_id(seg)?);
    }
    segments.push(body);
    Ok(segments.join(":"))
}

/// ID-4: Confirm `key` matches `label`'s prefix and segment grammar.
pub fn validate_entity_key(label: EntityLabel, key: &str) -> bool {
    if key.is_empty() {
        return false;
    }
    let spec = label.spec();
    let Some(rest) = key
        .strip_prefix(spec.key_prefix)
        .and_then(|s| s.strip_prefix(':'))
    else {
        return false;
    };
    if rest.is_empty() {
        return false;
    }
    for seg in rest.split(':') {
        if is_valid_slug_body(seg) || is_external_id_safe(seg) {
            continue;
        }
        if spec.identity_class == IdentityClass::ContentHash && is_hex_digest(seg, 8, 32) {
            continue;
        }
        return false;
    }
    true
}

fn is_hex_digest(s: &str, min_len: usize, max_len: usize) -> bool {
    let len = s.len();
    len >= min_len
        && len <= max_len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Byte-level canonical prefix extraction before the first `:`.
pub fn entity_key_prefix_bytes(key: &[u8]) -> Option<&[u8]> {
    let mut start = 0;
    while start < key.len() && key[start].is_ascii_whitespace() {
        start += 1;
    }
    let mut end = key.len();
    while end > start && key[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    let trimmed = &key[start..end];
    let mut colon = None;
    let mut i = 0;
    while i < trimmed.len() {
        if trimmed[i] == b':' {
            colon = Some(i);
            break;
        }
        i += 1;
    }
    let idx = colon?;
    let mut p_end = idx;
    while p_end > 0 && trimmed[p_end - 1].is_ascii_whitespace() {
        p_end -= 1;
    }
    if p_end == 0 {
        None
    } else {
        Some(&trimmed[..p_end])
    }
}

/// Return the canonical prefix before the first `:`, or `None` if unprefixed.
pub fn entity_key_prefix(key: &str) -> Option<&str> {
    let bytes = entity_key_prefix_bytes(key.as_bytes())?;
    let k = trim_ascii_str(key);
    Some(&k[..bytes.len()])
}

/// The longest name that every store can use as a key (`MUT-9`). LMDB sets it.
pub const MAX_NAME_BYTES: usize = 511;

/// The start of a text, and the digest that tells it from others (REC-4, REC-5).
pub(crate) fn shortened(text: &str, digest: &str) -> String {
    let cut = (0..=text.len().min(48)).rfind(|&at| text.is_char_boundary(at));
    format!("{}-{digest}", &text[..cut.unwrap_or(0)])
}

/// REC-5: An entity key that fits, with its prefix kept. A text after the last
/// colon is cut, or else everything after the first one.
pub fn short_entity_key(key: &str) -> String {
    if key.len() <= MAX_NAME_BYTES {
        return key.to_owned();
    }
    let cut = |text: &str| shortened(text, &sha256_hex_prefix(text.as_bytes(), 16));
    [key.rsplit_once(':'), key.split_once(':')]
        .into_iter()
        .flatten()
        .map(|(prefix, text)| format!("{prefix}:{}", cut(text)))
        .find(|key| key.len() <= MAX_NAME_BYTES)
        .unwrap_or_else(|| cut(key))
}

/// UPG-13: The name that an upgrade gives to an environment or a subgraph that
/// is too long. Case does not tell two of them apart.
pub fn short_name(name: &str) -> String {
    if name.len() <= MAX_NAME_BYTES {
        return name.to_owned();
    }
    let name = name.trim().to_lowercase();
    shortened(&name, &sha256_hex_prefix(name.as_bytes(), 16))
}

/// ID-7: The key an entity is stored under, in lowercase and with `_` for each
/// run of whitespace.
pub fn canonical_entity_key(key: &str) -> String {
    let key = key.to_lowercase();
    key.split_whitespace().collect::<Vec<_>>().join("_")
}

/// Trim surrounding ASCII whitespace while preserving prefix and body.
pub fn normalize_entity_key(key: &str) -> &str {
    trim_ascii_str(key)
}

/// Byte-level check that `key`'s prefix exactly matches `label`'s canonical `key_prefix`.
pub fn entity_key_bytes_match_label(key: &[u8], label: EntityLabel) -> bool {
    entity_key_prefix_bytes(key) == Some(label.spec().key_prefix.as_bytes())
}

/// `true` iff `key`'s prefix exactly matches `label`'s canonical `key_prefix`.
pub fn entity_key_matches_label(key: &str, label: EntityLabel) -> bool {
    entity_key_bytes_match_label(key.as_bytes(), label)
}

/// Stack-buffered formatter for path-safe pot directory names (max 65 bytes).
/// Zero heap allocations; directly verifiable in Kani.
pub(crate) fn format_pot_dir_name_bytes(pot_id: &[u8], digest_bytes: [u8; 8]) -> ([u8; 65], usize) {
    let mut buf = [0u8; 65];
    let mut len = 0usize;
    let mut prev_hyphen = true;

    for &b in pot_id {
        let lower = b.to_ascii_lowercase();
        if is_lower_alnum(lower) {
            if len < POT_DIR_BODY_MAX {
                buf[len] = lower;
                len += 1;
                prev_hyphen = false;
            }
        } else if !prev_hyphen && len < POT_DIR_BODY_MAX {
            buf[len] = b'-';
            len += 1;
            prev_hyphen = true;
        }
    }

    while len > 0 && buf[len - 1] == b'-' {
        len -= 1;
    }

    if len > 0 {
        buf[len] = b'-';
        len += 1;
    }
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in &digest_bytes {
        buf[len] = HEX[(b >> 4) as usize];
        buf[len + 1] = HEX[(b & 0x0f) as usize];
        len += 2;
    }
    (buf, len)
}

fn format_pot_dir_name(pot_id: &str, digest_bytes: [u8; 8]) -> String {
    let (buf, len) = format_pot_dir_name_bytes(pot_id.as_bytes(), digest_bytes);
    String::from_utf8(buf[..len].to_vec()).expect("ASCII pot dir name is valid UTF-8")
}

/// ID-5: Deterministic, collision-resistant, path-safe directory name for `pot_id`.
///
/// Output contains only `[a-z0-9-]`, never empty, never contains `/`, `\`, `\0`,
/// or `..`, and has length `<= 65` bytes (`48 + 1 + 16`).
pub fn pot_dir_name(pot_id: &str) -> String {
    let hash = Sha256::digest(pot_id.as_bytes());
    let mut prefix = [0u8; 8];
    prefix.copy_from_slice(&hash[..8]);
    format_pot_dir_name(pot_id, prefix)
}

/// Normalized edge identity tuple folding `environment` when non-empty.
pub fn edge_identity_key(
    subject_key: &str,
    predicate: &str,
    object_key: &str,
    environment: Option<&str>,
) -> EdgeIdentityKey {
    let env = environment
        .map(|e| e.trim().to_ascii_lowercase())
        .filter(|e| !e.is_empty());
    EdgeIdentityKey {
        subject_key: normalize_entity_key(subject_key).to_string(),
        predicate: predicate.trim().to_ascii_uppercase(),
        object_key: normalize_entity_key(object_key).to_string(),
        environment: env,
    }
}

/// ID-6: Deterministic claim key matching `graph_contract.make_claim_key`.
///
/// Shape: `claim:<pot>:<subgraph>:<subject>:<PREDICATE>:<object-or-hash>:<disc-or-_>`.
pub fn make_claim_key(
    pot_id: &str,
    subgraph: &str,
    subject_key: &str,
    predicate: &str,
    object_component: &str,
    discriminator: Option<&str>,
    environment: Option<&str>,
) -> String {
    let mut obj = object_component.trim().to_string();
    if let Some(env) = environment
        .map(|e| e.trim().to_ascii_lowercase())
        .filter(|e| !e.is_empty())
    {
        obj.push('@');
        obj.push_str(&env);
    }
    let has_whitespace = obj.chars().any(char::is_whitespace);
    let looks_like_key = obj.contains(':') && !has_whitespace && obj.len() <= 200;
    let obj_token = if looks_like_key {
        normalize_entity_key(&obj).to_string()
    } else {
        sha256_hex_prefix(obj.as_bytes(), CONTENT_DIGEST_HEX_LEN)
    };
    let disc = discriminator.map(str::trim).unwrap_or("");
    let disc_token = if disc.is_empty() {
        "_".to_string()
    } else {
        sha256_hex_prefix(disc.as_bytes(), CONTENT_DIGEST_HEX_LEN)
    };
    format!(
        "claim:{}:{}:{}:{}:{}:{}",
        pot_id.trim(),
        subgraph.trim(),
        normalize_entity_key(subject_key),
        predicate.trim().to_ascii_uppercase(),
        obj_token,
        disc_token,
    )
}

/// Encodes a SHA-256 digest in hexadecimal.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    encode_hex(&digest)
}

/// Returns the requested leading hex digits of a SHA-256 digest.
pub fn sha256_hex_prefix(bytes: &[u8], hex_chars: usize) -> String {
    let full = sha256_hex(bytes);
    full[..hex_chars.min(full.len())].to_string()
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// The ID of the record that a write makes for its claim number `index`.
///
/// It is the version 5 UUID that Potpie 2.1.0 gives the same claim.
pub fn claim_record_id(pot_id: &str, mutation_id: &str, index: usize) -> String {
    url_uuid(&format!("potpie:claim:{pot_id}:{mutation_id}:{index}"))
}

/// The record ID of an entity (`SNP-3`). It has the pot and the key in it, so
/// no two entities of any pots share one.
pub fn entity_record_id(pot_id: &str, entity_key: &str) -> String {
    url_uuid(&format!("potpie:entity:{pot_id}:{entity_key}"))
}

/// The UUID of version 5 for `name` in the namespace of URLs.
pub fn url_uuid(name: &str) -> String {
    const NAMESPACE_URL: u128 = 0x6ba7b811_9dad_11d1_80b4_00c04fd430c8;
    let digest = Sha1::new()
        .chain_update(NAMESPACE_URL.to_be_bytes())
        .chain_update(name)
        .finalize();
    let mut bytes = [0; 16];
    bytes.copy_from_slice(&digest[..16]);
    let id = u128::from_be_bytes(bytes) & !(0xf << 76) & !(0b11 << 62) | 5 << 76 | 0b10 << 62;
    let hex = format!("{id:032x}");
    let (a, b, c, d, e) = (
        &hex[..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..],
    );
    format!("{a}-{b}-{c}-{d}-{e}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn claim_records_have_the_ids_of_the_reference() {
        // uuid.uuid5(uuid.NAMESPACE_URL, "potpie:claim:pot-1:mutation-7:3")
        assert_eq!(
            claim_record_id("pot-1", "mutation-7", 3),
            "4f8d459e-ee92-5756-81c1-e58b17c4888f"
        );
    }
    use proptest::prelude::*;

    #[test]
    fn slug_body_rejects_trailing_newline_and_bad_edges() {
        assert!(is_valid_slug_body("q3-review"));
        assert!(is_valid_slug_body("a"));
        assert!(is_valid_slug_body("0"));
        assert!(!is_valid_slug_body("q3-review\n"));
        assert!(!is_valid_slug_body("q3-review\r"));
        assert!(!is_valid_slug_body(""));
        assert!(!is_valid_slug_body("-abc"));
        assert!(!is_valid_slug_body("abc-"));
        assert!(!is_valid_slug_body("Abc"));
    }

    #[test]
    fn parity_with_python_identity_and_pot_dir_name() {
        assert_eq!(slugify("Auth Service").unwrap(), "auth-service");
        assert_eq!(slugify("  foo__bar!!baz  ").unwrap(), "foo-bar-baz");
        assert!(slugify("!!!").is_err());

        assert_eq!(
            mint_entity_key(
                EntityLabel::Service,
                EntityKeyInput::Name("Auth Service"),
                &[]
            )
            .unwrap(),
            "service:auth-service"
        );
        assert_eq!(
            mint_entity_key(
                EntityLabel::Activity,
                EntityKeyInput::ExternalId("1042"),
                &["acme/api"]
            )
            .unwrap(),
            "activity:acme/api:1042"
        );

        let dir = pot_dir_name("conformance:pot-a");
        assert!(dir.starts_with("conformance-pot-a-"));
        assert_eq!(dir.len(), "conformance-pot-a-".len() + 16);
        assert!(dir
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-'));

        let ck_prod = make_claim_key(
            "pot-1",
            "infra_topology",
            "service:api",
            "deployed_to",
            "environment:prod",
            Some("gh:pr:1"),
            Some("Prod"),
        );
        let ck_staging = make_claim_key(
            "pot-1",
            "infra_topology",
            "service:api",
            "deployed_to",
            "environment:prod",
            Some("gh:pr:1"),
            Some("staging"),
        );
        assert_ne!(ck_prod, ck_staging);
        assert!(ck_prod.starts_with(
            "claim:pot-1:infra_topology:service:api:DEPLOYED_TO:environment:prod@prod:"
        ));
    }

    proptest! {
        #[test]
        fn prop_slugify_valid_and_idempotent(input in "\\PC{0,80}") {
            if let Ok(slug) = slugify(&input) {
                prop_assert!(is_valid_slug_body(&slug));
                prop_assert!(!slug.contains("--"));
                prop_assert!(!slug.starts_with('-'));
                prop_assert!(!slug.ends_with('-'));
                prop_assert_eq!(slugify(&slug).unwrap(), slug);
            }
        }

        #[test]
        fn prop_pot_dir_name_path_safe(pot_id in "\\PC{0,120}") {
            let dir = pot_dir_name(&pot_id);
            prop_assert!(!dir.is_empty());
            prop_assert!(dir.len() <= POT_DIR_BODY_MAX + 1 + POT_DIR_DIGEST_HEX_LEN);
            prop_assert!(!dir.contains('/'));
            prop_assert!(!dir.contains('\\'));
            prop_assert!(!dir.contains('\0'));
            prop_assert!(!dir.contains(".."));
            prop_assert!(dir.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-'));
        }

        #[test]
        fn prop_mint_validate_roundtrip(name in "[A-Za-z0-9 _/.-]{1,40}") {
            for label in EntityLabel::ALL {
                let input = match label.spec().identity_class {
                    IdentityClass::SlugAlias => EntityKeyInput::Name(&name),
                    IdentityClass::ExternalId => EntityKeyInput::ExternalId(&name),
                    IdentityClass::ContentHash => EntityKeyInput::Content(&name),
                };
                if let Ok(key) = mint_entity_key(label, input, &[]) {
                    prop_assert!(validate_entity_key(label, &key));
                    prop_assert!(entity_key_matches_label(&key, label));
                }
            }
        }
    }

    /// REC-5 and UPG-13.
    #[test]
    fn a_long_name_is_cut_to_one_that_fits_and_stays_apart() {
        let long = "\u{e9}".repeat(300);
        for (key, start) in [
            (format!("decision:{long}"), "decision:\u{e9}"),
            (
                format!("activity:verification:{long}"),
                "activity:verification:\u{e9}",
            ),
            // Nothing after the last colon could be cut enough.
            (format!("code:{long}:a"), "code:\u{e9}"),
            (long.clone(), "\u{e9}"),
        ] {
            let short = short_entity_key(&key);
            assert!(
                short.len() <= MAX_NAME_BYTES && short.starts_with(start),
                "{short}"
            );
            assert_eq!(short_entity_key(&short), short);
            assert_ne!(short_entity_key(&format!("{key}b")), short);
        }
        let fits = format!("service:{}", "a".repeat(503));
        assert_eq!(short_entity_key(&fits), fits);
        assert_eq!(
            short_name(&"Prod".repeat(200)),
            short_name(&"prod".repeat(200))
        );
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(10)]
    fn prove_id1_slug_body_rejects_trailing_newline() {
        let len: usize = kani::any();
        kani::assume(len >= 1 && len <= 5);
        let mut buf = [0u8; 6];
        for i in 0..len {
            buf[i] = kani::any();
        }
        buf[len] = b'\n';
        assert!(!is_valid_slug_bytes(&buf[..=len]));
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn prove_id2_slugify_valid_and_idempotent() {
        let len: usize = kani::any();
        kani::assume(len <= 6);
        let mut input = [0u8; 6];
        for i in 0..len {
            input[i] = kani::any();
        }
        let mut out1 = [0u8; 6];
        if let Some(n1) = slugify_into_buf(&input[..len], &mut out1) {
            let s1 = &out1[..n1];
            assert!(is_valid_slug_bytes(s1));
            let mut i = 0;
            while i + 1 < n1 {
                assert!(!(s1[i] == b'-' && s1[i + 1] == b'-'));
                i += 1;
            }
            let mut out2 = [0u8; 6];
            match slugify_into_buf(s1, &mut out2) {
                Some(n2) => {
                    assert!(n2 == n1);
                    let mut j = 0;
                    while j < n1 {
                        assert!(out2[j] == s1[j]);
                        j += 1;
                    }
                }
                None => unreachable!(),
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn prove_id3_normalize_external_id_safe() {
        let len: usize = kani::any();
        kani::assume(len <= 6);
        let mut input = [0u8; 6];
        for i in 0..len {
            input[i] = kani::any();
        }
        let mut out = [0u8; 6];
        if let Some(n) = normalize_external_id_into_buf(&input[..len], &mut out) {
            let norm = &out[..n];
            assert!(n > 0);
            assert!(is_external_id_safe_bytes(norm) || is_valid_slug_bytes(norm));
            let mut i = 0;
            while i < n {
                assert!(!norm[i].is_ascii_whitespace());
                i += 1;
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(26)]
    fn prove_id5_pot_dir_name_path_safe() {
        let len: usize = kani::any();
        kani::assume(len <= 6);
        let mut input = [0u8; 6];
        for i in 0..len {
            input[i] = kani::any();
        }
        let digest: [u8; 8] = kani::any();
        let (buf, n) = format_pot_dir_name_bytes(&input[..len], digest);
        assert!(n >= POT_DIR_DIGEST_HEX_LEN);
        assert!(n <= POT_DIR_BODY_MAX + 1 + POT_DIR_DIGEST_HEX_LEN);
        let mut i = 0;
        while i < n {
            let b = buf[i];
            assert!(b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
            assert!(b != b'/' && b != b'\\' && b != 0 && b != b'.');
            i += 1;
        }
    }
}
