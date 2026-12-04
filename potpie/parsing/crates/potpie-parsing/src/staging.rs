use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use serde::Serialize;
use sha2::{Digest, Sha256};
use tempfile::TempDir;

use crate::markdown::{Block, Framing};
#[cfg(feature = "documents")]
use crate::source_spans::{SourceRange, SourceSpans, MAX_SOURCE_SPANS};
use crate::{ParseError, ParseReceipt, LABEL_CHARS, MAX_CHARS, TARGET_CHARS};

pub(crate) const MAX_STAGED_BYTES: usize = 64 * 1024 * 1024;

#[derive(Serialize)]
struct Chunk {
    seq: usize,
    label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    offset: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    page: Option<u32>,
}

#[derive(Clone, Copy)]
pub(crate) enum Citation {
    Line(usize),
    #[cfg(feature = "documents")]
    Page(u32),
    #[cfg(feature = "documents")]
    Slide(u32),
    Section,
}

impl Citation {
    pub(crate) fn section_identity(self) -> Option<(&'static str, &'static str, u32)> {
        match self {
            #[cfg(feature = "documents")]
            Self::Page(number) => Some(("page", "Page", number)),
            #[cfg(feature = "documents")]
            Self::Slide(number) => Some(("slide", "Slide", number)),
            _ => None,
        }
    }

    pub(crate) fn after(self, text: &str) -> Self {
        match self {
            Self::Line(line) => {
                Self::Line(line + text.bytes().filter(|byte| *byte == b'\n').count())
            }
            other => other,
        }
    }

    pub(crate) fn page(self) -> Option<u32> {
        match self {
            #[cfg(feature = "documents")]
            Self::Page(page) => Some(page),
            _ => None,
        }
    }

    fn offset(self) -> Option<usize> {
        match self {
            Self::Line(line) => Some(line),
            _ => None,
        }
    }
}

#[derive(Serialize)]
struct Section {
    slug: String,
    title: String,
    summary: &'static str,
    ordinal: usize,
    content_hash: String,
    chunks: Vec<Chunk>,
}

#[derive(Serialize)]
struct Manifest {
    source_kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_ref: Option<String>,
    sections: Vec<Section>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    skipped_pages: Vec<u32>,
}

pub(crate) struct StagedDocument {
    staging: TempDir,
    destination: PathBuf,
    manifest: Manifest,
    bytes: usize,
    manifest_bytes_estimate: usize,
    chunks: usize,
    #[cfg(feature = "documents")]
    source_spans: Option<SourceSpans>,
    #[cfg(feature = "documents")]
    span_count: usize,
}

impl StagedDocument {
    pub(crate) fn new(output: &Path, source_kind: &str) -> Result<Self, ParseError> {
        let name = output.file_name().ok_or_else(|| {
            ParseError::Write(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected a new directory path",
            ))
        })?;
        let parent = output
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let parent = parent.canonicalize().map_err(ParseError::Write)?;
        let destination = parent.join(name);
        match destination.symlink_metadata() {
            Ok(_) => return Err(ParseError::OutputExists),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(ParseError::Write(err)),
        }
        let staging = tempfile::Builder::new()
            .prefix(".potpie-parse-")
            .tempdir_in(parent)
            .map_err(ParseError::Write)?;
        Ok(Self {
            staging,
            destination,
            manifest: Manifest {
                source_kind: source_kind.to_owned(),
                source_ref: None,
                sections: Vec::new(),
                skipped_pages: Vec::new(),
            },
            bytes: 0,
            manifest_bytes_estimate: 0,
            chunks: 0,
            #[cfg(feature = "documents")]
            source_spans: None,
            #[cfg(feature = "documents")]
            span_count: 0,
        })
    }

    #[cfg(feature = "documents")]
    pub(crate) fn capture_source_spans(&mut self) {
        self.source_spans = Some(SourceSpans::new());
    }

    #[cfg(feature = "documents")]
    pub(crate) fn remaining_source_spans(&self) -> usize {
        self.source_spans
            .as_ref()
            .map_or(0, |_| MAX_SOURCE_SPANS - self.span_count)
    }

    #[cfg(feature = "documents")]
    pub(crate) fn take_source_spans(&mut self) -> SourceSpans {
        self.source_spans.take().unwrap_or_default()
    }

    #[cfg(feature = "documents")]
    pub(crate) fn add_section_with_ranges(
        &mut self,
        slug: &str,
        title: &str,
        text: &str,
        ranges: &[SourceRange],
    ) -> Result<(), ParseError> {
        self.add_section(slug, title, text, Citation::Section, &[])?;
        let Some(section) = self
            .manifest
            .sections
            .last()
            .filter(|section| section.slug == slug)
        else {
            return Ok(());
        };
        let Some(spans) = &mut self.source_spans else {
            return Ok(());
        };
        let mut cursor = 0;
        for chunk in &section.chunks {
            if self.span_count == MAX_SOURCE_SPANS {
                break;
            }
            let key = format!("{slug}/{:04}.txt", chunk.seq);
            let body =
                fs::read_to_string(self.staging.path().join(&key)).map_err(ParseError::Read)?;
            // The unframed chunker only skips whitespace between spreadsheet chunks.
            let Some(rest) = text.get(cursor..) else {
                break;
            };
            let Some(start) = rest
                .find(&body)
                .filter(|&start| rest[..start].trim().is_empty())
            else {
                break;
            };
            cursor += start;
            let end = cursor + body.len();
            let first = ranges.partition_point(|range| range.bytes.end <= cursor);
            let chunk_spans: Vec<_> = ranges[first..]
                .iter()
                .take_while(|range| range.bytes.start < end)
                .take(MAX_SOURCE_SPANS - self.span_count)
                .map(|range| range.in_chunk(&body, cursor))
                .collect();
            self.span_count += chunk_spans.len();
            if !chunk_spans.is_empty() {
                spans.insert(key, chunk_spans);
            }
            cursor = end;
        }
        Ok(())
    }

    pub(crate) fn add_section(
        &mut self,
        slug: &str,
        title: &str,
        text: &str,
        citation: Citation,
        blocks: &[Block<'_>],
    ) -> Result<(), ParseError> {
        let title: String = title.chars().take(LABEL_CHARS).collect();
        let mut section = Section {
            slug: slug.to_owned(),
            title,
            summary: "",
            ordinal: self.manifest.sections.len(),
            content_hash: String::new(),
            chunks: Vec::new(),
        };
        fs::create_dir(self.staging.path().join(slug)).map_err(ParseError::Write)?;
        let mut digest = Sha256::new();
        digest.update(section.title.as_bytes());
        // Keep explanations and their examples together when the section fits.
        if text.chars().take(TARGET_CHARS + 1).count() <= TARGET_CHARS {
            self.write_chunk(&mut section, &mut digest, text, citation)?;
        } else {
            self.write_section_chunks(&mut section, &mut digest, text, citation, blocks)?;
        }
        if !section.chunks.is_empty() {
            section.content_hash = format!("sha256:{:x}", digest.finalize());
            self.manifest_bytes_estimate += section.title.len() + section.slug.len() + 140;
            self.check_budget()?;
            self.manifest.sections.push(section);
        }
        Ok(())
    }

    fn write_section_chunks(
        &mut self,
        section: &mut Section,
        digest: &mut Sha256,
        text: &str,
        mut citation: Citation,
        blocks: &[Block<'_>],
    ) -> Result<(), ParseError> {
        let mut cursor = 0;
        for block in blocks {
            let preceding = &text[cursor..block.range.start];
            self.write_lines(section, digest, preceding, citation, None)?;
            citation = citation.after(preceding);
            let body = &text[block.range.clone()];
            if body.chars().take(MAX_CHARS + 1).count() <= MAX_CHARS {
                self.write_chunk(section, digest, body, citation)?;
            } else if let Some(framing) = &block.framing {
                self.write_lines(
                    section,
                    digest,
                    framing.body,
                    citation.after(framing.prefix),
                    Some(framing),
                )?;
            } else {
                self.write_lines(section, digest, body, citation, None)?;
            }
            citation = citation.after(body);
            cursor = block.range.end;
        }
        self.write_lines(section, digest, &text[cursor..], citation, None)
    }

    fn write_lines(
        &mut self,
        section: &mut Section,
        digest: &mut Sha256,
        mut text: &str,
        mut citation: Citation,
        framing: Option<&Framing<'_>>,
    ) -> Result<(), ParseError> {
        let overhead = framing.map_or(0, |frame| {
            frame.prefix.chars().count() + frame.suffix.chars().count() + 1
        });
        if overhead >= MAX_CHARS {
            return Err(ParseError::StagingTooLarge);
        }
        let capacity = MAX_CHARS - overhead;
        // Large table headers and fence delimiters can leave almost no room
        // at the target size. Use more of the hard cap in that case.
        let target = TARGET_CHARS
            .saturating_sub(overhead)
            .max(capacity / 2)
            .max(1);
        let split_words = matches!(
            self.manifest.source_kind.as_str(),
            "csv" | "tsv" | "jsonl" | "xlsx"
        );
        while !text.is_empty() {
            let cut = split_at(text, target, split_words);
            let (piece, rest) = text.split_at(cut);
            if !piece.trim().is_empty() {
                if let Some(frame) = framing {
                    let chunk = format!(
                        "{}{}{}{}",
                        frame.prefix,
                        piece,
                        if piece.ends_with('\n') { "" } else { "\n" },
                        frame.suffix
                    );
                    self.write_chunk(section, digest, &chunk, citation)?;
                } else {
                    self.write_chunk(section, digest, piece, citation)?;
                }
            }
            citation = citation.after(piece);
            text = rest;
        }
        Ok(())
    }

    fn write_chunk(
        &mut self,
        section: &mut Section,
        digest: &mut Sha256,
        text: &str,
        citation: Citation,
    ) -> Result<(), ParseError> {
        let original = text;
        let trimmed = text.trim_start_matches(['\r', '\n']);
        let text = trimmed.trim_end_matches(['\r', '\n']);
        if text.trim().is_empty() {
            return Ok(());
        }
        let offset = citation
            .after(&original[..original.len() - trimmed.len()])
            .offset();
        let label = match offset {
            Some(line) if !section.chunks.is_empty() => format!("Line {line} · {}", section.title),
            _ => section.title.clone(),
        };
        let seq = section.chunks.len();
        let chunk = Chunk {
            seq,
            label: label.chars().take(LABEL_CHARS).collect(),
            offset,
            page: citation.page(),
        };
        let metadata = serde_json::to_vec(&chunk).map_err(ParseError::Manifest)?;
        self.bytes += text.len();
        self.manifest_bytes_estimate += metadata.len();
        self.check_budget()?;
        digest.update((metadata.len() as u64).to_le_bytes());
        digest.update(&metadata);
        digest.update((text.len() as u64).to_le_bytes());
        digest.update(text.as_bytes());
        fs::write(
            self.staging
                .path()
                .join(&section.slug)
                .join(format!("{seq:04}.txt")),
            text,
        )
        .map_err(ParseError::Write)?;
        section.chunks.push(chunk);
        self.chunks += 1;
        Ok(())
    }

    fn check_budget(&self) -> Result<(), ParseError> {
        if self.bytes + self.manifest_bytes_estimate > MAX_STAGED_BYTES {
            return Err(ParseError::StagingTooLarge);
        }
        Ok(())
    }

    pub(crate) fn publish(
        mut self,
        skipped_pages: Vec<u32>,
        source_ref: Option<String>,
    ) -> Result<ParseReceipt, ParseError> {
        if self.manifest.sections.is_empty() {
            return Err(ParseError::EmptyDocument);
        }
        self.manifest.skipped_pages = skipped_pages;
        self.manifest.source_ref = source_ref;
        let file =
            fs::File::create(self.staging.path().join("meta.json")).map_err(ParseError::Write)?;
        let mut writer = BoundedWriter {
            file: BufWriter::new(file),
            remaining: MAX_STAGED_BYTES - self.bytes,
        };
        serde_json::to_writer(&mut writer, &self.manifest).map_err(|err| {
            if err.io_error_kind() == Some(io::ErrorKind::FileTooLarge) {
                ParseError::StagingTooLarge
            } else {
                ParseError::Manifest(err)
            }
        })?;
        writer.flush().map_err(ParseError::Write)?;
        drop(writer);
        publish_directory(self.staging.path(), &self.destination)?;
        Ok(ParseReceipt {
            source_kind: self.manifest.source_kind,
            sections: self.manifest.sections.len(),
            chunks: self.chunks,
            skipped_pages: self.manifest.skipped_pages,
            source_sha256: None,
            source_ref: self.manifest.source_ref,
        })
    }
}

pub(crate) fn write_file_map(
    output: &Path,
    files: &BTreeMap<String, String>,
) -> Result<(), ParseError> {
    let directory = StagedDocument::new(output, "")?;
    for (name, text) in files {
        let path = directory.staging.path().join(name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(ParseError::Write)?;
        }
        fs::write(path, text).map_err(ParseError::Write)?;
    }
    publish_directory(directory.staging.path(), &directory.destination)
}

fn publish_directory(source: &Path, destination: &Path) -> Result<(), ParseError> {
    rename_noreplace(source, destination).map_err(|err| {
        if err.kind() == io::ErrorKind::AlreadyExists {
            ParseError::OutputExists
        } else {
            ParseError::Write(err)
        }
    })
}

struct BoundedWriter {
    file: BufWriter<fs::File>,
    remaining: usize,
}

impl Write for BoundedWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > self.remaining {
            return Err(io::Error::from(io::ErrorKind::FileTooLarge));
        }
        let written = self.file.write(bytes)?;
        self.remaining -= written;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

fn split_at(text: &str, target: usize, prefer_words: bool) -> usize {
    let Some((end, _)) = text.char_indices().nth(target) else {
        return text.len();
    };
    let lower = text
        .char_indices()
        .nth(target / 2)
        .map(|(index, _)| index)
        .unwrap_or(0);
    let tail = &text[lower..end];
    if let Some(index) = tail.rfind('\n') {
        return lower + index + 1;
    }
    if prefer_words {
        if let Some((index, whitespace)) = tail
            .char_indices()
            .rev()
            .find(|(_, character)| character.is_whitespace())
        {
            return lower + index + whitespace.len_utf8();
        }
    }
    end
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn rename_noreplace(source: &Path, destination: &Path) -> io::Result<()> {
    rustix::fs::renameat_with(
        rustix::fs::CWD,
        source,
        rustix::fs::CWD,
        destination,
        rustix::fs::RenameFlags::NOREPLACE,
    )
    .map_err(io::Error::from)
}

#[cfg(windows)]
fn rename_noreplace(source: &Path, destination: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    let source: Vec<_> = source.as_os_str().encode_wide().chain([0]).collect();
    let destination: Vec<_> = destination.as_os_str().encode_wide().chain([0]).collect();
    // Both buffers are nul-terminated and live through the call. MoveFileW
    // refuses an existing destination and both paths share the same parent.
    if unsafe {
        windows_sys::Win32::Storage::FileSystem::MoveFileW(source.as_ptr(), destination.as_ptr())
    } == 0
    {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}
