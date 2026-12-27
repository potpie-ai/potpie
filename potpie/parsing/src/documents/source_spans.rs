use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;

use pdf_inspector::{
    extractor::{extract_text_with_positions_mem_in_frame, PositionFrame},
    types::ItemType,
    TextItem,
};
use serde::Serialize;

use super::{pdf::PageDimensions, ParseError};

pub(crate) const MAX_SOURCE_SPANS: usize = 100_000;
const MAX_PAGE_RUNS: usize = 512;
const MAX_PAGE_TEXT_BYTES: usize = 64 * 1024;
const MAX_CANDIDATES_PER_RUN: usize = 64;

pub(crate) type SourceSpans = BTreeMap<String, Vec<SourceSpan>>;

#[derive(Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum SourceLocation {
    Pdf {
        page: u32,
        bbox: [f32; 4],
    },
    Cell {
        sheet: String,
        row: u64,
        column: u64,
    },
}

pub(crate) struct SourceRange {
    pub bytes: Range<usize>,
    pub location: SourceLocation,
}

impl SourceRange {
    pub(crate) fn in_chunk(&self, chunk: &str, chunk_start: usize) -> SourceSpan {
        let start = self.bytes.start.saturating_sub(chunk_start);
        let end = (self.bytes.end - chunk_start).min(chunk.len());
        SourceSpan {
            start: chunk[..start].chars().count(),
            end: chunk[..end].chars().count(),
            location: self.location.clone(),
        }
    }
}

#[derive(Clone, Serialize)]
pub(crate) struct SourceSpan {
    start: usize,
    end: usize,
    location: SourceLocation,
}

pub(crate) fn pdf_spans(
    bytes: &[u8],
    files: &BTreeMap<String, String>,
    dimensions: &PageDimensions,
) -> Result<SourceSpans, ParseError> {
    let manifest: serde_json::Value =
        serde_json::from_str(&files["meta.json"]).map_err(ParseError::Manifest)?;
    let mut chunks_by_page = BTreeMap::<u32, Vec<(String, &str)>>::new();
    for section in manifest["sections"].as_array().into_iter().flatten() {
        let Some(slug) = section["slug"].as_str() else {
            continue;
        };
        for chunk in section["chunks"].as_array().into_iter().flatten() {
            let Some(page) = chunk["page"]
                .as_u64()
                .and_then(|page| u32::try_from(page).ok())
            else {
                continue;
            };
            let Some(seq) = chunk["seq"].as_u64() else {
                continue;
            };
            let key = format!("{slug}/{seq:04}.txt");
            chunks_by_page
                .entry(page)
                .or_default()
                .push((key.clone(), &files[&key]));
        }
    }
    chunks_by_page.retain(|page, chunks| {
        dimensions.contains_key(page)
            && chunks.iter().map(|(_, text)| text.len()).sum::<usize>() <= MAX_PAGE_TEXT_BYTES
    });
    let mut spans = SourceSpans::new();
    if chunks_by_page.is_empty() {
        return Ok(spans);
    }
    let pages: HashSet<_> = chunks_by_page.keys().copied().collect();
    let Ok(items) =
        extract_text_with_positions_mem_in_frame(bytes, Some(&pages), PositionFrame::Display)
    else {
        return Ok(spans);
    };
    let mut items_by_page = HashMap::<_, Vec<_>>::new();
    for item in items {
        let page_items = items_by_page.entry(item.page).or_default();
        if page_items.len() <= MAX_PAGE_RUNS && matches!(item.item_type, ItemType::Text) {
            page_items.push(item);
        }
    }
    let mut remaining = MAX_SOURCE_SPANS;
    for (page, chunks) in chunks_by_page {
        let Some(items) = items_by_page
            .remove(&page)
            .filter(|items| items.len() <= MAX_PAGE_RUNS)
        else {
            continue;
        };
        let mut counts = HashMap::new();
        for item in &items {
            *counts.entry(item.text.trim()).or_insert(0usize) += 1;
        }
        let mut ranges_by_chunk = BTreeMap::<_, Vec<_>>::new();
        for item in &items {
            let run = item.text.trim();
            if counts.get(run) != Some(&1) || run.chars().take(3).count() < 3 {
                continue;
            }
            let Some(bbox) = exact_box(item, dimensions[&page]) else {
                continue;
            };
            if let Some((key, text, bytes)) = unique_run_match(&chunks, run) {
                let range = SourceRange {
                    bytes,
                    location: SourceLocation::Pdf { page, bbox },
                };
                ranges_by_chunk.entry((key, text)).or_default().push(range);
            }
        }
        for ((key, text), mut ranges) in ranges_by_chunk {
            ranges.sort_by_key(|range| (range.bytes.start, std::cmp::Reverse(range.bytes.end)));
            let mut end = 0;
            let rows: Vec<_> = ranges
                .into_iter()
                .filter(|range| {
                    if range.bytes.start < end {
                        return false;
                    }
                    end = range.bytes.end;
                    true
                })
                .take(remaining)
                .map(|range| range.in_chunk(text, 0))
                .collect();
            remaining -= rows.len();
            if !rows.is_empty() {
                spans.insert(key.clone(), rows);
            }
        }
        if remaining == 0 {
            break;
        }
    }
    Ok(spans)
}

fn exact_box(item: &TextItem, [width, height]: [f32; 2]) -> Option<[f32; 4]> {
    let bounds = [item.x, item.y, item.x + item.width, item.y + item.height];
    (item.advance_known
        && item.x >= 0.0
        && item.y >= 0.0
        && bounds[2] > item.x
        && bounds[3] > item.y
        && bounds[2] <= width
        && bounds[3] <= height)
        .then_some(bounds)
}

fn unique_run_match<'a>(
    chunks: &'a [(String, &str)],
    run: &str,
) -> Option<(&'a String, &'a str, Range<usize>)> {
    let first_char_bytes = run.chars().next()?.len_utf8();
    let mut remaining = MAX_CANDIDATES_PER_RUN;
    let mut found = None;
    for (key, text) in chunks {
        let mut offset = 0;
        while let Some(start) = text[offset..].find(run) {
            // Bound the work even when matches keep failing the word boundary check.
            remaining = remaining.checked_sub(1)?;
            let start = offset + start;
            let bytes = start..start + run.len();
            if word_boundaries(text, &bytes) {
                if found.is_some() {
                    return None;
                }
                found = Some((key, *text, bytes));
            }
            // Advance one character so overlapping occurrences count as ambiguous.
            offset = start + first_char_bytes;
        }
    }
    found
}

fn word_boundaries(text: &str, bytes: &Range<usize>) -> bool {
    let word_char = |value: char| value.is_alphanumeric() || value == '_';
    let mut matched = text[bytes.clone()].chars();
    let first = matched.next();
    let last = matched.next_back();
    !(first.is_some_and(word_char)
        && text[..bytes.start]
            .chars()
            .next_back()
            .is_some_and(word_char)
        || last.is_some_and(word_char) && text[bytes.end..].chars().next().is_some_and(word_char))
}

#[cfg(test)]
mod tests {
    use super::unique_run_match;

    #[test]
    fn overlapping_runs_are_ambiguous() {
        let chunks = [(String::new(), "été été été")];
        assert_eq!(unique_run_match(&chunks, "été été"), None);
    }

    #[test]
    fn matches_require_whole_identifiers_and_respect_utf8_boundaries() {
        let text = "βeta_value, value_δ, value!";
        let key = String::new();
        let chunks = [(key.clone(), text)];
        assert_eq!(
            unique_run_match(&chunks, "value"),
            Some((&key, text, 23..28))
        );
    }

    #[test]
    fn repeated_fragments_have_a_bounded_search() {
        let text = format!("{} standalone", "standalone_".repeat(100));
        let chunks = [(String::new(), text.as_str())];
        assert_eq!(unique_run_match(&chunks, "standalone"), None);
    }

    #[test]
    fn repeated_runs_across_chunks_are_ambiguous() {
        let chunks = [
            (String::new(), "first value"),
            (String::new(), "second value"),
        ];
        assert_eq!(unique_run_match(&chunks, "value"), None);
    }
}
