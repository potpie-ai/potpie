use std::collections::{BTreeMap, BTreeSet};

use lopdf::xref::XrefEntry;
use lopdf::{Document, LoadOptions, Object, ObjectId};
use pdf_inspector::{detect_pdf_mem, extract_pages_markdown_mem, PdfError, OCR_REASON_NO_TEXT};

use crate::staging::{Citation, StagedDocument};
use crate::{markdown, pdf_columns, ParseError, ParseOptions, MAX_PDF_PAGES};

const MAX_LAYOUT_CACHE_BYTES: usize = 1024 * 1024;
const MAX_LAYOUT_CACHE_OBJECTS: usize = 4_096;
const MAX_BLANK_STREAM_BYTES: usize = 4_096;
pub(crate) type PageDimensions = BTreeMap<u32, [f32; 2]>;

pub(crate) fn stage(
    bytes: &[u8],
    output: &mut StagedDocument,
    options: ParseOptions,
    dimensions: Option<&mut PageDimensions>,
) -> Result<Vec<u32>, ParseError> {
    // Count page-tree entries without doing the OCR classification twice.
    // The inspector still handles encryption and repair when the page tree
    // cannot be read directly.
    let mut layout_source = None;
    let mut tagged = false;
    let mut page_count = 0;
    let mut blank_pages = BTreeSet::new();
    if let Ok(document) = load_bounded(bytes) {
        if !document.is_encrypted() {
            let pages: Vec<_> = document
                .page_iter()
                .take(MAX_PDF_PAGES as usize + 1)
                .collect();
            page_count = pages.len();
            check_page_limit(page_count)?;
            blank_pages.extend(
                (1..)
                    .zip(pages.iter().copied())
                    .filter_map(|(page, id)| page_is_blank(&document, id).then_some(page)),
            );
            tagged = document
                .catalog()
                .is_ok_and(|catalog| catalog.has(b"StructTreeRoot"));
            if let Some(dimensions) = dimensions {
                dimensions.extend(
                    (1..)
                        .zip(pages)
                        .filter_map(|(page, id)| Some((page, display_size(&document, id)?))),
                );
            }
            // Small documents can share the preflight PDF object table with
            // sparse-column recovery. Large inputs release it before extraction.
            if !tagged
                && page_count > 0
                && bytes.len() <= MAX_LAYOUT_CACHE_BYTES
                && document.objects.len() <= MAX_LAYOUT_CACHE_OBJECTS
                && !document
                    .reference_table
                    .entries
                    .values()
                    .any(|entry| matches!(entry, XrefEntry::Compressed { .. }))
            {
                layout_source = Some(document);
            }
        }
    }
    if page_count == 0 {
        check_page_limit(detect_pdf_mem(bytes).map_err(pdf_error)?.page_count as usize)?;
    }
    let result = extract_pages_markdown_mem(bytes, None).map_err(pdf_error)?;
    check_page_limit(result.pages.len())?;
    let mut skipped = BTreeSet::new();
    let mut readable = Vec::new();
    for page in result.pages {
        if page.needs_ocr && page.ocr_reason.as_deref() != Some(OCR_REASON_NO_TEXT) {
            if !blank_pages.contains(&(page.page + 1)) {
                skipped.insert(page.page + 1);
            }
        } else if !page.markdown.trim().is_empty() {
            readable.push(page);
        }
    }
    let skipped: Vec<_> = skipped.into_iter().collect();
    if !skipped.is_empty() {
        if readable.is_empty() {
            return Err(ParseError::NeedsOcr(skipped));
        }
        if !options.allow_degraded {
            return Err(ParseError::Degraded(skipped));
        }
    }
    if !tagged {
        pdf_columns::restore_reading_order(bytes, &mut readable, layout_source);
    }
    for page in readable {
        markdown::stage(&page.markdown, output, Citation::Page(page.page + 1))?;
    }
    Ok(skipped)
}

fn page_is_blank(document: &Document, id: ObjectId) -> bool {
    let Ok(page) = document.get_dictionary(id) else {
        return false;
    };
    // An annotation can have a visible appearance without a page content stream.
    if page.has(b"Annots")
        && !matches!(page.get_deref(b"Annots", document),
            Ok(Object::Array(annotations)) if annotations.is_empty())
    {
        return false;
    }
    if !page.has(b"Contents") {
        return true;
    }
    match page.get_deref(b"Contents", document) {
        Ok(Object::Null) => true,
        Ok(Object::Array(contents)) => contents.iter().all(|entry| {
            matches!(document.dereference(entry), Ok((_, Object::Stream(stream))) if stream_is_empty(stream))
        }),
        Ok(Object::Stream(stream)) => stream_is_empty(stream),
        _ => false,
    }
}

fn stream_is_empty(stream: &lopdf::Stream) -> bool {
    let whitespace = |byte: &u8| matches!(byte, b'\0' | b'\t' | b'\n' | b'\x0c' | b'\r' | b' ');
    if stream.dict.has(b"Filter") {
        stream
            .decompressed_content_with_limit(MAX_BLANK_STREAM_BYTES)
            .is_ok_and(|bytes| bytes.iter().all(whitespace))
    } else {
        stream.content.iter().all(whitespace)
    }
}

fn display_size(document: &Document, page: ObjectId) -> Option<[f32; 2]> {
    let mut media = None;
    let mut crop = None;
    let mut rotation = None;
    let mut ancestor = Some(page);
    // PDF page boxes and rotation can live on any ancestor in the page tree.
    for _ in 0..64 {
        let Some(attributes) = ancestor.and_then(|id| document.get_dictionary(id).ok()) else {
            break;
        };
        if media.is_none() {
            media = attributes
                .get_deref(b"MediaBox", document)
                .ok()
                .and_then(rect);
        }
        if crop.is_none() {
            crop = attributes
                .get_deref(b"CropBox", document)
                .ok()
                .and_then(rect);
        }
        if rotation.is_none() {
            rotation = attributes
                .get_deref(b"Rotate", document)
                .ok()
                .and_then(|value| value.as_float().ok());
        }
        ancestor = attributes
            .get(b"Parent")
            .and_then(Object::as_reference)
            .ok();
    }
    let [x0, y0, x1, y1] = media?;
    let [left, bottom, right, top] = crop
        .map(|[a, b, c, d]| [x0.max(a), y0.max(b), x1.min(c), y1.min(d)])
        .filter(|[left, bottom, right, top]| left < right && bottom < top)
        .unwrap_or([x0, y0, x1, y1]);
    let [width, height] = [right - left, top - bottom];
    if !width.is_finite() || !height.is_finite() {
        return None;
    }
    let degrees = rotation.filter(|value| value.is_finite()).unwrap_or(0.0);
    if ((degrees.rem_euclid(360.0) + 45.0) / 90.0) as u32 % 2 == 1 {
        Some([height, width])
    } else {
        Some([width, height])
    }
}

fn rect(value: &Object) -> Option<[f32; 4]> {
    let [a, b, c, d] = value.as_array().ok()?.as_slice() else {
        return None;
    };
    let [a, b, c, d] = [
        a.as_float().ok()?,
        b.as_float().ok()?,
        c.as_float().ok()?,
        d.as_float().ok()?,
    ];
    (a != c && b != d && [a, b, c, d].into_iter().all(f32::is_finite)).then_some([
        a.min(c),
        b.min(d),
        a.max(c),
        b.max(d),
    ])
}

pub(crate) fn load_bounded(bytes: &[u8]) -> Result<Document, lopdf::Error> {
    Document::load_mem_with_options(
        bytes,
        LoadOptions {
            max_decompressed_size: Some(8 * 1024 * 1024),
            ..LoadOptions::default()
        },
    )
}

fn check_page_limit(count: usize) -> Result<(), ParseError> {
    if count > MAX_PDF_PAGES as usize {
        return Err(ParseError::LimitExceeded("2,000 PDF pages"));
    }
    Ok(())
}

fn pdf_error(error: PdfError) -> ParseError {
    match error {
        PdfError::Encrypted => ParseError::Encrypted,
        _ => ParseError::Malformed,
    }
}
