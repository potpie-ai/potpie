//! FTS5 query escaping and UTF-8-safe embedding windows.
//!
//! Guarantees:
//! - FTS-1: `tokenize_fts_query` preserves identifier underscores (`ERR_QUOTA_EXCEEDED`,
//!   `get_user_id`), strips all FTS5 syntax hazards (`"`, `:`, `*`, `-`, `+`, `^`,
//!   parentheses, NUL bytes), and caps token count.
//! - FTS-2: `build_fts5_match_expression` wraps every emitted token in balanced
//!   double quotes with zero internal quotes or NUL bytes, so arbitrary hostile
//!   user input can never produce an FTS5 syntax error or operator injection.
//! - FTS-3: `compute_window_ranges` makes strict forward progress for all
//!   `window > 0` and `overlap < window`, covering every byte without out-of-bounds
//!   indexing or infinite loops.

/// Minimum token byte length that receives an FTS5 prefix wildcard (`"tok"*`).
pub const FTS_PREFIX_MIN_LEN: usize = 4;

/// Maximum tokens emitted into one FTS5 `MATCH` expression.
pub const FTS_MAX_TOKENS: usize = 32;

/// Default character window size for dense chunk embedding (fits MiniLM's 256-token cap).
pub const EMBED_WINDOW_CHARS: usize = 900;

/// Default overlap between adjacent embedding windows.
pub const EMBED_WINDOW_OVERLAP_CHARS: usize = 150;

/// Byte-level classifier for ASCII FTS5 identifier characters matching SQLite
/// `unicode61 tokenchars '_'`.
#[inline]
pub const fn is_ascii_fts_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Extract safe FTS5 token byte ranges from `input` without allocating regexes.
/// Non-ASCII UTF-8 letters/digits are preserved; all ASCII punctuation, spaces,
/// quotes, colons, operators, and control/NUL bytes act as separators.
pub fn tokenize_fts_query(input: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();

    for ch in input.chars() {
        let keep = if ch.is_ascii() {
            is_ascii_fts_token_byte(ch as u8)
        } else {
            ch.is_alphanumeric() || ch == '_'
        };

        if keep {
            current.push(ch);
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
            if tokens.len() >= FTS_MAX_TOKENS {
                break;
            }
        }
    }

    if !current.is_empty() && tokens.len() < FTS_MAX_TOKENS {
        tokens.push(current);
    }
    tokens
}

/// Build a strictly safe SQLite FTS5 `MATCH` expression from arbitrary user text.
///
/// Returns `None` if no searchable tokens exist. Every token is double-quoted
/// (`"token"` or `"token"*` when `token.len() >= FTS_PREFIX_MIN_LEN`) and joined
/// with ` OR `, preventing any FTS5 keyword (`AND`, `OR`, `NOT`, `NEAR`) or
/// punctuation (`:`, `"`, `*`, `^`, `-`) from being interpreted as syntax.
pub fn build_fts5_match_expression(query: &str) -> Option<String> {
    let tokens = tokenize_fts_query(query);
    if tokens.is_empty() {
        return None;
    }
    let mut out = String::with_capacity(query.len().saturating_mul(2) + 16);
    for (idx, tok) in tokens.iter().enumerate() {
        if idx > 0 {
            out.push_str(" OR ");
        }
        out.push('"');
        out.push_str(tok);
        out.push('"');
        if tok.len() >= FTS_PREFIX_MIN_LEN {
            out.push('*');
        }
    }
    Some(out)
}

/// Writes a quoted FTS5 expression for ASCII/raw byte input into `out` and
/// returns the number of bytes written. For text queries, use [`build_fts5_match_expression`].
pub fn sanitize_ascii_fts_into(input: &[u8], out: &mut [u8]) -> usize {
    let mut pos = 0usize;
    let mut emitted_tokens = 0usize;
    let mut in_token = false;
    let mut tok_len = 0usize;
    let mut token_start_pos = 0usize;

    let mut i = 0usize;
    while i < input.len() {
        let b = input[i];
        if is_ascii_fts_token_byte(b) {
            if !in_token {
                if emitted_tokens >= FTS_MAX_TOKENS {
                    break;
                }
                token_start_pos = pos;
                let prefix_len = if emitted_tokens > 0 { 5 } else { 1 };
                // Need room for separator + opening `"` + this byte + closing `"`.
                if pos + prefix_len + 2 > out.len() {
                    break;
                }
                if emitted_tokens > 0 {
                    out[pos] = b' ';
                    out[pos + 1] = b'O';
                    out[pos + 2] = b'R';
                    out[pos + 3] = b' ';
                    pos += 4;
                }
                out[pos] = b'"';
                pos += 1;
                in_token = true;
                tok_len = 0;
            }
            if pos + 2 > out.len() {
                // Roll back incomplete token so quotes remain strictly balanced.
                pos = token_start_pos;
                in_token = false;
                break;
            }
            out[pos] = b;
            pos += 1;
            tok_len += 1;
        } else if in_token {
            out[pos] = b'"';
            pos += 1;
            if tok_len >= FTS_PREFIX_MIN_LEN && pos < out.len() {
                out[pos] = b'*';
                pos += 1;
            }
            in_token = false;
            emitted_tokens += 1;
        }
        i += 1;
    }

    if in_token {
        out[pos] = b'"';
        pos += 1;
        if tok_len >= FTS_PREFIX_MIN_LEN && pos < out.len() {
            out[pos] = b'*';
            pos += 1;
        }
    }

    pos
}

/// Return the exclusive end and the next start. The last window advances
/// straight to the end, even when the overlap covers the entire tail.
fn window_step(start: usize, total: usize, width: usize, overlap: usize) -> (usize, usize) {
    let end = start.saturating_add(width).min(total);
    let next = if end == total {
        total
    } else {
        end - overlap.min(width - 1)
    };
    (end, next)
}

/// Pure index arithmetic for overlapping windows over a sequence of length `total_len`.
/// Returns `(start, end)` pairs satisfying `start < end <= total_len` and strict
/// forward progress (`next_start > prev_start`).
pub fn compute_window_ranges(
    total_len: usize,
    window_len: usize,
    overlap_len: usize,
) -> Vec<(usize, usize)> {
    if total_len == 0 || window_len == 0 {
        return Vec::new();
    }
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start < total_len {
        let (end, next) = window_step(start, total_len, window_len, overlap_len);
        ranges.push((start, end));
        start = next;
    }
    ranges
}

/// Split `text` into overlapping UTF-8-safe windows of up to `window_chars`
/// Unicode scalar values with `overlap_chars` overlap.
pub fn split_embedding_windows(
    text: &str,
    window_chars: usize,
    overlap_chars: usize,
) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let char_offsets: Vec<usize> = trimmed.char_indices().map(|(idx, _)| idx).collect();
    let total_chars = char_offsets.len();
    let ranges = compute_window_ranges(total_chars, window_chars.max(1), overlap_chars);
    ranges
        .into_iter()
        .map(|(cs, ce)| {
            let bs = char_offsets[cs];
            let be = if ce < total_chars {
                char_offsets[ce]
            } else {
                trimmed.len()
            };
            trimmed[bs..be].to_string()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        /// FTS-1 and FTS-2: only complete identifiers, with prefix matching by byte length.
        #[test]
        fn unicode_queries_emit_only_quoted_tokens(query in "(?s:.{0,192})") {
            let tokens: Vec<_> = query.split(|c: char| !c.is_alphanumeric() && c != '_')
                .filter(|part| !part.is_empty()).take(32).collect();
            prop_assert_eq!(tokenize_fts_query(&query), tokens.as_slice());
            let quoted: Vec<_> = tokens.iter().map(|token| {
                let suffix = if token.len() >= 4 { "*" } else { "" };
                format!("\"{token}\"{suffix}")
            }).collect();
            let expected = (!quoted.is_empty()).then(|| quoted.join(" OR "));
            prop_assert_eq!(build_fts5_match_expression(&query), expected);
        }
    }

    #[test]
    fn preserves_underscored_identifiers_and_escapes_fts5_hazards() {
        let expr = build_fts5_match_expression(r#"ERR_QUOTA_EXCEEDED NOT "unclosed:foo* (bar)"#)
            .expect("should emit safe expression");
        assert_eq!(
            expr,
            r#""ERR_QUOTA_EXCEEDED"* OR "NOT" OR "unclosed"* OR "foo" OR "bar""#
        );
        assert!(build_fts5_match_expression("   :::**\"\"\"---\0  ").is_none());
        assert_eq!(tokenize_fts_query(&"é ".repeat(33)), ["é"; 32]);
    }

    #[test]
    fn embedding_windows_cover_utf8_text_without_panicking() {
        let text = "αβγδεζηθικλμνξοπρστυφχψω ".repeat(10);
        let windows = split_embedding_windows(&text, 30, 5);
        assert!(windows.len() > 1);
        assert!(windows.iter().all(|w| w.chars().count() <= 30));
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// FTS-3: at every reachable start, the distance to the end strictly
    /// decreases and no byte is skipped. Includes overflow of start + width.
    #[kani::proof]
    fn every_window_step_progresses_without_a_gap() {
        let (start, total, width, overlap): (usize, usize, usize, usize) = kani::any();
        kani::assume(start < total && width > 0);
        let (end, next) = window_step(start, total, width, overlap);
        assert!(start < next && next <= end && end <= total);
        assert!(end - start == width.min(total - start));
        if end == total {
            assert!(next == total);
        } else {
            assert!(end - next == overlap.min(width - 1));
        }
        kani::cover!(start.checked_add(width).is_none());
    }

    /// Check the complete sequence as well on small inputs.
    #[kani::proof]
    #[kani::unwind(12)]
    fn prove_window_ranges_progress_and_coverage() {
        let total_len: usize = kani::any();
        let window_len: usize = kani::any();
        let overlap_len: usize = kani::any();
        kani::assume(total_len <= 8);
        kani::assume(window_len >= 1 && window_len <= 8);
        kani::assume(overlap_len <= 8);

        let ranges = compute_window_ranges(total_len, window_len, overlap_len);
        if total_len == 0 {
            assert!(ranges.is_empty());
            return;
        }
        assert!(!ranges.is_empty());
        assert_eq!(ranges[0].0, 0);
        assert_eq!(ranges[ranges.len() - 1].1, total_len);

        for i in 0..ranges.len() {
            let (s, e) = ranges[i];
            assert!(s < e && e <= total_len);
            assert!(e - s <= window_len);
            if i > 0 {
                assert!(s > ranges[i - 1].0, "strict forward progress");
                assert!(s <= ranges[i - 1].1, "no uncovered gap between windows");
            }
        }
    }
}
