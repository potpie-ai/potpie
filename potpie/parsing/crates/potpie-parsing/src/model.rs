use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;
use serde_json::Value;

#[cfg(feature = "documents")]
use crate::source_spans::SourceSpans;
use crate::staging::{Citation, StagedDocument};
use crate::{
    parse_bytes_to_directory, read_local_file, ParseError, ParseOptions, ParseReceipt,
    MAX_PDF_PAGES, MAX_SOURCE_BYTES,
};

/// A parsed document and its complete v1 import payload.
pub struct ParsedDocument {
    pub source_kind: String,
    pub skipped_pages: Vec<u32>,
    files: BTreeMap<String, String>,
    #[cfg(feature = "documents")]
    source_spans: SourceSpans,
}

impl ParsedDocument {
    pub fn import_files(&self) -> &BTreeMap<String, String> {
        &self.files
    }

    pub fn to_json(&self) -> Result<String, ParseError> {
        let mut document: Value =
            serde_json::from_str(&self.files["meta.json"]).map_err(ParseError::Manifest)?;
        document["skipped_pages"] = serde_json::json!(self.skipped_pages);
        if let Some(sections) = document["sections"].as_array_mut() {
            for section in sections {
                let slug = section["slug"].as_str().unwrap_or_default().to_owned();
                if let Some(chunks) = section["chunks"].as_array_mut() {
                    for chunk in chunks {
                        let seq = chunk["seq"].as_u64().unwrap_or_default();
                        let key = format!("{slug}/{seq:04}.txt");
                        chunk["text"] = serde_json::json!(self.files[&key]);
                        #[cfg(feature = "documents")]
                        if let Some(spans) = self.source_spans.get(&key) {
                            chunk["source_spans"] =
                                serde_json::to_value(spans).map_err(ParseError::Manifest)?;
                        }
                    }
                }
            }
        }
        serde_json::to_string(&document).map_err(ParseError::Manifest)
    }

    pub fn write_directory(&self, output: &Path) -> Result<(), ParseError> {
        crate::staging::write_file_map(output, &self.files)
    }
}

pub fn parse_path(source: &Path, options: ParseOptions) -> Result<ParsedDocument, ParseError> {
    parse_bytes(source, &read_local_file(source)?, options)
}

/// Parse a local document and include source coordinates in its JSON preview.
#[cfg(feature = "documents")]
pub fn parse_path_with_spans(
    source: &Path,
    options: ParseOptions,
) -> Result<ParsedDocument, ParseError> {
    let bytes = read_local_file(source)?;
    let directory = tempfile::tempdir().map_err(ParseError::Write)?;
    let output = directory.path().join("document");
    let mut prepared = crate::prepare_bytes(source, &bytes, &output, options, true)?;
    let spans = prepared.staging.take_source_spans();
    let dimensions = std::mem::take(&mut prepared.pdf_dimensions);
    let mut parsed = load_generated(&output, prepared.publish(None)?)?;
    parsed.source_spans = spans;
    if parsed.source_kind == "pdf" {
        parsed.source_spans = crate::source_spans::pdf_spans(&bytes, &parsed.files, &dimensions)?;
    }
    Ok(parsed)
}

pub fn parse_bytes(
    filename: &Path,
    bytes: &[u8],
    options: ParseOptions,
) -> Result<ParsedDocument, ParseError> {
    let directory = tempfile::tempdir().map_err(ParseError::Write)?;
    let output = directory.path().join("document");
    let receipt = parse_bytes_to_directory(filename, bytes, &output, options)?;
    load_generated(&output, receipt)
}

/// Turn fetched bytes into the same v1 resource model used for local documents.
pub fn parse_payload(
    data: &[u8],
    media_type: &str,
    source_ref: &str,
) -> Result<ParsedDocument, ParseError> {
    let (source_kind, markup) = crate::connectors::payload_markup(data, media_type)?;
    let directory = tempfile::tempdir().map_err(ParseError::Write)?;
    let output = directory.path().join("document");
    let mut staged = StagedDocument::new(&output, source_kind)?;
    match source_kind {
        "text" => staged.add_section("body", "Body", &markup, Citation::Line(1), &[])?,
        "markdown" => crate::markdown::stage(&markup, &mut staged, Citation::Line(1))?,
        _ => crate::markdown::stage(&markup, &mut staged, Citation::Section)?,
    }
    let receipt = staged.publish(Vec::new(), Some(source_ref.to_owned()))?;
    load_generated(&output, receipt)
}

pub fn parse_plugin_document(source_kind: &str, data: &[u8]) -> Result<ParsedDocument, ParseError> {
    let directory = tempfile::tempdir().map_err(ParseError::Write)?;
    let output = directory.path().join("document");
    let receipt = stage_plugin_document(source_kind, data, &output, None)?;
    load_generated(&output, receipt)
}

fn load_generated(output: &Path, receipt: ParseReceipt) -> Result<ParsedDocument, ParseError> {
    let mut files = BTreeMap::new();
    for entry in fs::read_dir(output).map_err(ParseError::Read)? {
        let entry = entry.map_err(ParseError::Read)?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if entry.path().is_file() {
            files.insert(
                name,
                fs::read_to_string(entry.path()).map_err(ParseError::Read)?,
            );
            continue;
        }
        for file in fs::read_dir(entry.path()).map_err(ParseError::Read)? {
            let file = file.map_err(ParseError::Read)?;
            let key = format!("{name}/{}", file.file_name().to_string_lossy());
            files.insert(
                key,
                fs::read_to_string(file.path()).map_err(ParseError::Read)?,
            );
        }
    }
    Ok(ParsedDocument {
        source_kind: receipt.source_kind,
        skipped_pages: receipt.skipped_pages,
        files,
        #[cfg(feature = "documents")]
        source_spans: SourceSpans::new(),
    })
}

#[derive(Deserialize)]
struct PluginDocument {
    sections: Vec<PluginSection>,
    #[serde(default)]
    skipped_pages: Vec<u32>,
}

#[derive(Deserialize)]
struct PluginSection {
    title: String,
    text: String,
}

pub fn stage_plugin_document(
    kind: &str,
    json: &[u8],
    output: &Path,
    source_ref: Option<String>,
) -> Result<ParseReceipt, ParseError> {
    if json.len() as u64 > MAX_SOURCE_BYTES {
        return Err(ParseError::SourceTooLarge);
    }
    if kind.is_empty()
        || kind.len() > 64
        || !kind
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
    {
        return Err(ParseError::Malformed);
    }
    let mut document: PluginDocument =
        serde_json::from_slice(json).map_err(|_| ParseError::Malformed)?;
    if document.skipped_pages.len() > MAX_PDF_PAGES as usize
        || document
            .skipped_pages
            .iter()
            .any(|&page| !(1..=MAX_PDF_PAGES).contains(&page))
    {
        return Err(ParseError::Malformed);
    }
    document.skipped_pages.sort_unstable();
    if document
        .skipped_pages
        .windows(2)
        .any(|pages| pages[0] == pages[1])
    {
        return Err(ParseError::Malformed);
    }
    let mut staging = StagedDocument::new(output, kind)?;
    for (index, section) in document.sections.into_iter().enumerate() {
        if section.title.trim().is_empty() || section.text.contains('\0') {
            return Err(ParseError::Malformed);
        }
        staging.add_section(
            &format!("section-{}", index + 1),
            section.title.trim(),
            &section.text,
            Citation::Section,
            &[],
        )?;
    }
    staging.publish(document.skipped_pages, source_ref)
}

/// Load a staged resource preview without writing to an engine.
pub fn read_dir(path: &Path) -> Result<ParsedDocument, ParseError> {
    use std::collections::HashSet;

    if !path.symlink_metadata().map_err(ParseError::Read)?.is_dir() {
        return Err(ParseError::Malformed);
    }
    let manifest = crate::read_local_file(&path.join("meta.json"))?;
    let parsed: Value = serde_json::from_slice(&manifest).map_err(ParseError::Manifest)?;
    let sections = parsed["sections"]
        .as_array()
        .filter(|rows| !rows.is_empty())
        .ok_or(ParseError::Malformed)?;
    let mut bytes = manifest.len() as u64;
    let mut files = BTreeMap::new();
    let mut slugs = HashSet::new();
    for section in sections {
        let slug = section["slug"]
            .as_str()
            .filter(|slug| {
                slug.starts_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit())
                    && slug.ends_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit())
                    && slug.bytes().all(|byte| {
                        byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-'
                    })
            })
            .ok_or(ParseError::Malformed)?;
        if !slugs.insert(slug) {
            return Err(ParseError::Malformed);
        }
        let chunks = match section.get("chunks") {
            Some(value) => value.as_array().ok_or(ParseError::Malformed)?.as_slice(),
            None => &[],
        };
        let directory = path.join(slug);
        if !chunks.is_empty()
            && !directory
                .symlink_metadata()
                .map_err(ParseError::Read)?
                .is_dir()
        {
            return Err(ParseError::Malformed);
        }
        for chunk in chunks {
            let seq = chunk["seq"].as_u64().ok_or(ParseError::Malformed)?;
            let name = format!("{slug}/{seq:04}.txt");
            if files.contains_key(&name) {
                return Err(ParseError::Malformed);
            }
            let text = crate::read_local_file(&path.join(&name))?;
            bytes += text.len() as u64;
            if bytes > MAX_SOURCE_BYTES {
                return Err(ParseError::StagingTooLarge);
            }
            let text = String::from_utf8(text).map_err(|_| ParseError::InvalidText)?;
            if text.chars().take(crate::MAX_CHARS + 1).count() > crate::MAX_CHARS {
                return Err(ParseError::LimitExceeded("8,000 characters per chunk"));
            }
            files.insert(name, text);
        }
    }
    files.insert(
        "meta.json".into(),
        String::from_utf8(manifest).map_err(|_| ParseError::InvalidText)?,
    );
    Ok(ParsedDocument {
        source_kind: parsed["source_kind"]
            .as_str()
            .unwrap_or("document")
            .to_owned(),
        skipped_pages: parsed["skipped_pages"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|page| u32::try_from(page.as_u64()?).ok())
            .filter(|&page| page > 0)
            .collect(),
        files,
        #[cfg(feature = "documents")]
        source_spans: SourceSpans::new(),
    })
}
