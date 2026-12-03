//! Reading-order recovery for sparse, geometrically separate PDF text columns.

use std::collections::{HashMap, HashSet};

use lopdf::{content::Content, Document, Object};
use pdf_inspector::{
    extractor::{extract_text_with_positions_mem_pages, group_into_lines_preserving_all_text},
    to_markdown_from_items,
    types::ItemType,
    MarkdownOptions, PageMarkdown, TextItem,
};
use pulldown_cmark::{Event, Options, Parser, Tag, TagEnd};

const MAX_SPARSE_PAGE_BYTES: usize = 3_000;
const MAX_SHORT_PAGE_BYTES: usize = 320;
const MAX_PAGE_RUNS: usize = 192;

pub(crate) fn restore_reading_order(
    bytes: &[u8],
    pages: &mut [PageMarkdown],
    mut document: Option<Document>,
) {
    let candidates: HashSet<_> = pages
        .iter()
        .filter(|page| looks_like_sparse_prose(&page.markdown))
        .map(|page| page.page + 1)
        .collect();
    if candidates.is_empty() {
        return;
    }
    // Decode geometry only for the pages whose Markdown could be sparse prose.
    // The first extraction remains authoritative for OCR and malformed pages.
    let Ok(items) = extract_text_with_positions_mem_pages(bytes, Some(&candidates)) else {
        return;
    };
    let mut by_page: HashMap<u32, Vec<_>> = HashMap::new();
    for item in items {
        by_page.entry(item.page).or_default().push(item);
    }
    let mut source = None;
    for page in pages {
        let number = page.page + 1;
        let Some(items) = by_page.remove(&number) else {
            continue;
        };
        let Some(reordered) = reorder_page(&items, &page.markdown, || {
            source
                .get_or_insert_with(|| ColumnSource::load(bytes, document.take()))
                .as_ref()?
                .text_order(number)
        }) else {
            continue;
        };
        page.markdown = reordered;
    }
}

fn looks_like_sparse_prose(text: &str) -> bool {
    if text.len() > MAX_SPARSE_PAGE_BYTES
        || text.contains("```")
        || text.contains("](")
        || text.contains('<')
    {
        return false;
    }
    if has_table_rows(text) {
        // Real two-column data tables commonly have a label or value in at
        // least one column. Consider only tables with prose on both sides.
        text.lines()
            .filter_map(|line| line.trim().strip_prefix('|')?.strip_suffix('|'))
            .filter_map(|line| line.split_once('|'))
            .filter(|(left, right)| !right.contains('|') && prose_run(left) && prose_run(right))
            .take(2)
            .count()
            == 2
    } else {
        let prose_sentences = text
            .split_inclusive(['.', '!', '?'])
            .filter(|part| prose_run(part))
            .take(3)
            .count();
        prose_sentences == 3
            || text
                .split("\n\n")
                .filter(|part| prose_run(part))
                .take(4)
                .count()
                == 4
            || (prose_sentences <= 1 && text.len() <= MAX_SHORT_PAGE_BYTES && has_words(text, 8))
    }
}

fn has_table_rows(text: &str) -> bool {
    text.lines().any(|line| line.starts_with('|'))
}

fn prose_run(text: &str) -> bool {
    has_words(text, 4)
}

fn has_words(text: &str, count: usize) -> bool {
    text.split_whitespace()
        .filter(|word| word.bytes().filter(u8::is_ascii_alphabetic).take(2).count() == 2)
        .take(count)
        .count()
        == count
}

type TextOrder = HashMap<String, Option<usize>>;

fn reorder_page(
    items: &[TextItem],
    original: &str,
    load_text_order: impl FnOnce() -> Option<TextOrder>,
) -> Option<String> {
    if items.len() > MAX_PAGE_RUNS
        || items.iter().any(|item| {
            !matches!(item.item_type, ItemType::Text)
                || item.mcid.is_some()
                || item.rotation.abs() > 1.0
                || ![item.x, item.y, item.width, item.font_size]
                    .into_iter()
                    .all(f32::is_finite)
                || item.width < 0.0
        })
    {
        return None;
    }
    let short = items
        .iter()
        .filter(|item| prose_run(&item.text))
        .nth(3)
        .is_none();
    if short && original.len() > MAX_SHORT_PAGE_BYTES {
        return None;
    }
    let minimum_words = if short { 2 } else { 4 };
    let mut sizes: Vec<_> = items
        .iter()
        .filter(|item| has_words(&item.text, minimum_words))
        .map(|item| item.font_size)
        .collect();
    sizes.sort_unstable_by(f32::total_cmp);
    let base = *sizes.get(sizes.len() / 2)?;
    if base <= 0.0 {
        return None;
    }
    let options = MarkdownOptions {
        base_font_size: Some(base),
        detect_headers: original.lines().any(|line| line.starts_with('#')),
        strip_headers_footers: false,
        ..MarkdownOptions::default()
    };
    let gutter = find_gutter(items, base, minimum_words)?;
    let text_order = load_text_order()?;
    let plain = Parser::new_ext(original, Options::ENABLE_TABLES).all(|event| {
        matches!(
            event,
            Event::Start(Tag::Paragraph)
                | Event::End(TagEnd::Paragraph)
                | Event::Text(_)
                | Event::SoftBreak
                | Event::HardBreak
        ) || (short
            && matches!(
                event,
                Event::Start(Tag::Heading { .. }) | Event::End(TagEnd::Heading(_))
            ))
    });
    let mut reordered = render_columns(
        items,
        &options,
        &text_order,
        gutter,
        plain,
        minimum_words,
        0,
    )?;
    if options.detect_headers {
        reordered = preserve_headings(original, &reordered, items, gutter, short, base)?;
    }
    // Require the very same text, including duplicates. This guards against
    // folios, hyphenation, or markup changing under a narrower render.
    let old_tokens = words(original);
    let new_tokens = words(&reordered);
    if old_tokens == new_tokens {
        return None;
    }
    let mut old_tokens = old_tokens;
    let mut new_tokens = new_tokens;
    old_tokens.sort_unstable();
    new_tokens.sort_unstable();
    (old_tokens == new_tokens).then_some(reordered)
}

fn heading_text(line: &str) -> Option<&str> {
    let (marker, title) = line.split_once(' ')?;
    (!marker.is_empty() && marker.len() <= 6 && marker.bytes().all(|byte| byte == b'#'))
        .then_some(title)
}

fn preserve_headings(
    original: &str,
    reordered: &str,
    items: &[TextItem],
    gutter: Gutter,
    short: bool,
    em: f32,
) -> Option<String> {
    let mut headings: HashMap<_, Vec<_>> = HashMap::new();
    for line in original.lines() {
        if let Some(title) = heading_text(line) {
            headings.entry(title).or_default().push(line);
        }
    }
    let mut corrected = Vec::new();
    for line in reordered.lines() {
        let title = heading_text(line).unwrap_or(line);
        // The Markdown renderer can promote isolated lines to headings when
        // it sees a single column. Keep only headings from the original page.
        corrected.push(headings.get_mut(title).and_then(Vec::pop).unwrap_or(title));
    }
    headings
        .iter()
        .all(|(title, lines)| {
            lines.is_empty() || (short && heading_crosses_gutter(title, items, gutter, em))
        })
        .then(|| corrected.join("\n"))
}

fn heading_crosses_gutter(title: &str, items: &[TextItem], gutter: Gutter, em: f32) -> bool {
    items
        .iter()
        .filter(|item| item.x + item.width <= gutter.x)
        .any(|left| {
            let Some(right_title) = title
                .strip_prefix(left.text.trim())
                .and_then(|rest| rest.strip_prefix(' '))
            else {
                return false;
            };
            items.iter().any(|right| {
                right.x >= gutter.x
                    && (left.y - right.y).abs() <= em * 0.3
                    && right.text.trim() == right_title
            })
        })
}

fn words(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    for event in Parser::new_ext(text, Options::ENABLE_TABLES) {
        if let Event::Text(value) | Event::Code(value) = event {
            words.extend(value.split_whitespace().map(str::to_owned));
        }
    }
    words
}

fn render_columns(
    items: &[TextItem],
    options: &MarkdownOptions,
    text_order: &TextOrder,
    gutter: Gutter,
    plain: bool,
    minimum_words: usize,
    depth: usize,
) -> Option<String> {
    let em = options.base_font_size?;
    let mut above = Vec::new();
    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut below = Vec::new();
    for item in items {
        let target = if item.y < gutter.bottom - em {
            &mut below
        } else if item.x >= gutter.x {
            &mut right
        } else if item.x + item.width <= gutter.x {
            &mut left
        } else if item.y > gutter.top + em * 0.5 {
            &mut above
        } else {
            // A full-width item inside the columns could change their order.
            return None;
        };
        target.push(item.clone());
    }
    if !independent_columns(&left, &right, &gutter, text_order, em, minimum_words) {
        return None;
    }
    let mut parts = Vec::with_capacity(4);
    for (index, group) in [above, left, right, below].into_iter().enumerate() {
        if group.is_empty() {
            continue;
        }
        let nested = if depth < 2 && (index == 1 || index == 2) {
            find_gutter(&group, em, minimum_words).and_then(|gutter| {
                render_columns(
                    &group,
                    options,
                    text_order,
                    gutter,
                    plain,
                    minimum_words,
                    depth + 1,
                )
            })
        } else {
            None
        };
        parts.push(nested.unwrap_or_else(|| {
            if plain {
                group_into_lines_preserving_all_text(group)
                    .iter()
                    .map(|line| line.text())
                    .collect::<Vec<_>>()
                    .join("\n")
            } else {
                to_markdown_from_items(group, options.clone())
            }
        }));
    }
    Some(parts.join("\n\n"))
}

fn independent_columns(
    left: &[TextItem],
    right: &[TextItem],
    gutter: &Gutter,
    text_order: &TextOrder,
    em: f32,
    minimum_words: usize,
) -> bool {
    // Unpaired baselines suggest separate line flow. For aligned text,
    // look for column-major stream order or unusually wide line spacing.
    let in_band = |item: &TextItem| {
        (gutter.overlap_bottom - em * 0.3..=gutter.top + em * 0.3).contains(&item.y)
    };
    let unmatched = |side: &[TextItem], opposite: &[TextItem]| {
        side.iter().filter(|item| in_band(item)).any(|item| {
            opposite
                .iter()
                .all(|peer| (peer.y - item.y).abs() > em * 0.3)
        })
    };
    if minimum_words == 4 && (unmatched(left, right) || unmatched(right, left)) {
        return true;
    }
    let extent = |column: &[TextItem]| {
        column
            .iter()
            .filter(|item| in_band(item) && has_words(&item.text, minimum_words))
            .try_fold((usize::MAX, 0), |(first, last), item| {
                let index = text_order.get(item.text.trim()).copied().flatten()?;
                Some((first.min(index), last.max(index)))
            })
            .filter(|(first, last)| first < last)
    };
    extent(left).zip(extent(right)).is_some_and(
        |((left_first, left_last), (right_first, right_last))| {
            left_last < right_first || right_last < left_first
        },
    ) || (minimum_words == 4
        && gutter.top - gutter.overlap_bottom > (left.len().max(right.len()) - 1) as f32 * em * 2.5)
}

#[derive(Clone, Copy)]
struct Gutter {
    x: f32,
    top: f32,
    bottom: f32,
    overlap_bottom: f32,
}

fn find_gutter(items: &[TextItem], em: f32, minimum_words: usize) -> Option<Gutter> {
    let mut runs: Vec<_> = items
        .iter()
        .filter(|item| {
            (item.font_size - em).abs() <= em * 0.15 && has_words(&item.text, minimum_words)
        })
        .collect();
    if runs.len() < 4 {
        return None;
    }
    runs.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
    let mut best = None;
    let mut best_width = 2.0 * em;
    for split in 2..=runs.len() - 2 {
        let (left, right) = runs.split_at(split);
        let right_start = right[0].x;
        if right_start - left[left.len() - 1].x < best_width {
            continue;
        }
        let (left_bottom, left_top) = vertical_extent(left);
        let (right_bottom, right_top) = vertical_extent(right);
        if left_top.min(right_top) - left_bottom.max(right_bottom) < em {
            continue;
        }
        let left_edge = left
            .iter()
            .filter(|item| (right_bottom - em..=right_top + em).contains(&item.y))
            .map(|item| item.x + item.width)
            .reduce(f32::max);
        let Some(left_edge) = left_edge else {
            continue;
        };
        let width = right_start - left_edge;
        if width > best_width {
            best_width = width;
            best = Some(Gutter {
                x: left_edge + width * 0.5,
                top: left_top.min(right_top),
                bottom: left_bottom.min(right_bottom),
                overlap_bottom: left_bottom.max(right_bottom),
            });
        }
    }
    best
}

fn vertical_extent(items: &[&TextItem]) -> (f32, f32) {
    items
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(bottom, top), item| {
            (bottom.min(item.y), top.max(item.y))
        })
}

struct ColumnSource {
    document: Document,
    pages: std::collections::BTreeMap<u32, lopdf::ObjectId>,
}

impl ColumnSource {
    fn load(bytes: &[u8], document: Option<Document>) -> Option<Self> {
        let document = document.or_else(|| crate::pdf::load_bounded(bytes).ok())?;
        if document.is_encrypted() || document.catalog().ok()?.has(b"StructTreeRoot") {
            return None;
        }
        let pages = document.get_pages();
        Some(Self { document, pages })
    }

    fn text_order(&self, page: u32) -> Option<TextOrder> {
        let bytes = self
            .document
            .get_page_content_with_limit(*self.pages.get(&page)?, 256 * 1024)
            .ok()?;
        let content = Content::decode(&bytes).ok()?;
        let mut order = HashMap::new();
        for (index, op) in content.operations.iter().enumerate() {
            match op.operator.as_str() {
                // Vector paths and Form XObjects can carry a table grid.
                "re" | "l" | "Do" => return None,
                "Tj" | "TJ" | "'" | "\"" => {
                    if let Some(text) = op.operands.last().and_then(shown_text) {
                        order
                            .entry(text.trim().to_owned())
                            .and_modify(|entry| *entry = None)
                            .or_insert(Some(index));
                    }
                }
                _ => {}
            }
        }
        Some(order)
    }
}

fn shown_text(value: &Object) -> Option<String> {
    match value {
        Object::String(bytes, _) => std::str::from_utf8(bytes).ok().map(str::to_owned),
        Object::Array(values) => values
            .iter()
            .filter(|value| matches!(value, Object::String(_, _)))
            .map(shown_text)
            .collect(),
        _ => None,
    }
}
