//! Local document extraction and staging for Potpie resource imports.

mod connectors;
mod formats;
mod html;
mod markdown;
mod model;
#[cfg(feature = "documents")]
mod office;
#[cfg(feature = "documents")]
mod pdf;
#[cfg(feature = "documents")]
mod pdf_columns;
#[cfg(feature = "documents")]
mod presentation;
#[cfg(feature = "documents")]
mod source_spans;
mod spreadsheet;
mod staging;
mod walk;

pub use ignore::Error as WorkspaceWalkError;
pub use walk::workspace_files;

pub use connectors::payload_sections;
use formats::Format;
pub use formats::{formats, is_document_path};
#[cfg(feature = "documents")]
pub use model::parse_path_with_spans;
pub use model::{
    parse_bytes, parse_path, parse_payload, parse_plugin_document, read_dir, stage_plugin_document,
    ParsedDocument,
};
use sha2::{Digest, Sha256};
use staging::Citation;

use std::borrow::Cow;
use std::fmt;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

const MAX_SOURCE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_PDF_PAGES: u32 = 2_000;
const TARGET_CHARS: usize = 4_000;
const MAX_CHARS: usize = 8_000;
const LABEL_CHARS: usize = 200;

#[derive(Debug)]
pub enum ParseError {
    UnsupportedFormat,
    InvalidText,
    Malformed,
    ConflictingFormat,
    Encrypted,
    LimitExceeded(&'static str),
    NeedsOcr(Vec<u32>),
    Degraded(Vec<u32>),
    MissingFormulaCache { sheet: String, cell: String },
    EmptyDocument,
    SourceTooLarge,
    StagingTooLarge,
    OutputExists,
    Read(std::io::Error),
    Write(std::io::Error),
    Manifest(serde_json::Error),
}

impl ParseError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::UnsupportedFormat => "resource_format_unsupported",
            Self::InvalidText | Self::Malformed => "resource_document_invalid",
            Self::ConflictingFormat => "resource_format_conflict",
            Self::Encrypted => "resource_document_encrypted",
            Self::LimitExceeded(_) => "resource_document_too_large",
            Self::NeedsOcr(_) => "resource_document_needs_ocr",
            Self::Degraded(_) => "resource_document_degraded",
            Self::MissingFormulaCache { .. } => "resource_xlsx_missing_formula_cache",
            Self::EmptyDocument => "resource_document_empty",
            Self::SourceTooLarge | Self::StagingTooLarge => "resource_document_too_large",
            Self::OutputExists => "resource_output_exists",
            Self::Read(_) => "resource_document_unreadable",
            Self::Write(_) | Self::Manifest(_) => "resource_staging_failed",
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedFormat => write!(f, "Supported formats: {}.", formats().join(", ")),
            Self::InvalidText => write!(f, "Save the document as UTF-8 text and try again."),
            Self::Malformed => write!(
                f,
                "The document could not be read. Check its format and try a fresh export."
            ),
            Self::ConflictingFormat => {
                write!(f, "The document extension conflicts with its contents.")
            }
            Self::Encrypted => write!(f, "Save an unlocked copy of the document and try again."),
            Self::LimitExceeded(limit) => write!(
                f,
                "The document exceeds the {limit} limit. Split it and try again."
            ),
            Self::NeedsOcr(pages) if pages.is_empty() => {
                write!(f, "Run OCR on the image before importing it.")
            }
            Self::NeedsOcr(pages) => write!(
                f,
                "No usable text was found. Run OCR on pages {pages:?} and try again."
            ),
            Self::Degraded(pages) => write!(
                f,
                "Pages {pages:?} need OCR. Use --allow-degraded to stage only the readable pages."
            ),
            Self::MissingFormulaCache { sheet, cell } => write!(
                f,
                "Worksheet {sheet:?}, cell {cell}, has a formula without a cached result. Recalculate and save the workbook, then try again."
            ),
            Self::EmptyDocument => write!(f, "The document has no usable text."),
            Self::SourceTooLarge => write!(
                f,
                "The source exceeds 64 MiB. Split the document and try again."
            ),
            Self::StagingTooLarge => write!(
                f,
                "The staged output exceeds 64 MiB. Split the document and try again."
            ),
            Self::OutputExists => write!(
                f,
                "The output already exists. Choose a new output directory."
            ),
            Self::Read(error) => write!(f, "Cannot read the source file: {error}"),
            Self::Write(error) => write!(f, "Cannot write staged output: {error}"),
            Self::Manifest(error) => write!(f, "Cannot serialize the staging manifest: {error}"),
        }
    }
}

impl std::error::Error for ParseError {}

impl ParseError {
    pub fn skipped_pages(&self) -> &[u32] {
        match self {
            Self::NeedsOcr(pages) | Self::Degraded(pages) => pages,
            _ => &[],
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct ParseOptions {
    pub allow_degraded: bool,
}

pub struct ParseReceipt {
    pub source_kind: String,
    pub sections: usize,
    pub chunks: usize,
    pub skipped_pages: Vec<u32>,
    pub source_sha256: Option<String>,
    pub source_ref: Option<String>,
}

/// A parsed directory held privately until its source reference is known.
pub struct PreparedDocument {
    staging: staging::StagedDocument,
    skipped_pages: Vec<u32>,
    source_sha256: String,
    #[cfg(feature = "documents")]
    pdf_dimensions: pdf::PageDimensions,
}

impl PreparedDocument {
    pub fn source_sha256(&self) -> &str {
        &self.source_sha256
    }

    pub fn publish(self, source_ref: Option<String>) -> Result<ParseReceipt, ParseError> {
        let mut receipt = self.staging.publish(self.skipped_pages, source_ref)?;
        receipt.source_sha256 = Some(self.source_sha256);
        Ok(receipt)
    }
}

/// Parse a local file and publish a complete v1 staging directory at a new path.
pub fn parse_to_directory(source: &Path, output: &Path) -> Result<ParseReceipt, ParseError> {
    parse_to_directory_with_options(source, output, ParseOptions::default())
}

pub fn parse_to_directory_with_options(
    source: &Path,
    output: &Path,
    options: ParseOptions,
) -> Result<ParseReceipt, ParseError> {
    prepare_to_directory(source, output, options)?.publish(None)
}

pub fn prepare_to_directory(
    source: &Path,
    output: &Path,
    options: ParseOptions,
) -> Result<PreparedDocument, ParseError> {
    let bytes = read_local_file(source)?;
    prepare_bytes_to_directory(source, &bytes, output, options)
}

/// Stage caller-provided bytes using a filename hint. This function performs no fetch.
pub fn parse_bytes_to_directory(
    filename: &Path,
    bytes: &[u8],
    output: &Path,
    options: ParseOptions,
) -> Result<ParseReceipt, ParseError> {
    prepare_bytes_to_directory(filename, bytes, output, options)?.publish(None)
}

pub fn prepare_bytes_to_directory(
    filename: &Path,
    bytes: &[u8],
    output: &Path,
    options: ParseOptions,
) -> Result<PreparedDocument, ParseError> {
    prepare_bytes(filename, bytes, output, options, false)
}

fn prepare_bytes(
    filename: &Path,
    bytes: &[u8],
    output: &Path,
    options: ParseOptions,
    capture_spans: bool,
) -> Result<PreparedDocument, ParseError> {
    if bytes.len() as u64 > MAX_SOURCE_BYTES {
        return Err(ParseError::SourceTooLarge);
    }
    let format = Format::detect(filename, bytes)?;
    let mut staged = staging::StagedDocument::new(output, format.name())?;
    #[cfg(feature = "documents")]
    if capture_spans && format == Format::Xlsx {
        staged.capture_source_spans();
    }
    #[cfg(feature = "documents")]
    let mut pdf_dimensions = pdf::PageDimensions::new();
    let skipped = match format {
        Format::Markdown => {
            markdown::stage(&source_text(bytes)?, &mut staged, Citation::Line(1))?;
            vec![]
        }
        Format::Text => {
            staged.add_section("body", "Body", &source_text(bytes)?, Citation::Line(1), &[])?;
            vec![]
        }
        Format::Html => {
            markdown::stage(
                &html::to_markdown(utf8(bytes)?)?,
                &mut staged,
                Citation::Section,
            )?;
            vec![]
        }
        Format::Csv | Format::Tsv => {
            spreadsheet::stage_delimited(&source_text(bytes)?, format, &mut staged)?;
            vec![]
        }
        Format::Jsonl => {
            spreadsheet::stage_jsonl(utf8(bytes)?, &mut staged)?;
            vec![]
        }
        #[cfg(feature = "documents")]
        Format::Pdf => pdf::stage(
            bytes,
            &mut staged,
            options,
            capture_spans.then_some(&mut pdf_dimensions),
        )?,
        #[cfg(feature = "documents")]
        Format::Docx
        | Format::Pptx
        | Format::Epub
        | Format::Odt
        | Format::Ods
        | Format::Odp
        | Format::Doc
        | Format::Ppt
        | Format::Xls
        | Format::Xlsb
        | Format::Rtf => {
            office::stage(bytes, format, &mut staged)?;
            vec![]
        }
        #[cfg(feature = "documents")]
        Format::Xlsx => {
            spreadsheet::stage_xlsx(bytes, &mut staged)?;
            vec![]
        }
    };
    #[cfg(not(feature = "documents"))]
    let _ = (options, capture_spans);
    Ok(PreparedDocument {
        staging: staged,
        skipped_pages: skipped,
        source_sha256: format!("{:x}", Sha256::digest(bytes)),
        #[cfg(feature = "documents")]
        pdf_dimensions,
    })
}

fn utf8(bytes: &[u8]) -> Result<&str, ParseError> {
    let text = std::str::from_utf8(bytes).map_err(|_| ParseError::InvalidText)?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    if text.contains('\0') {
        return Err(ParseError::InvalidText);
    }
    if text.trim().is_empty() {
        return Err(ParseError::EmptyDocument);
    }
    Ok(text)
}

fn source_text(bytes: &[u8]) -> Result<Cow<'_, str>, ParseError> {
    let text = utf8(bytes)?;
    // Preserve ordinary LF and CRLF input. Use LF when the file has bare CRs
    // so line and row positions agree with the source there too.
    if text
        .match_indices('\r')
        .any(|(index, _)| text.as_bytes().get(index + 1) != Some(&b'\n'))
    {
        return Ok(Cow::Owned(text.replace("\r\n", "\n").replace('\r', "\n")));
    }
    Ok(Cow::Borrowed(text))
}

pub fn read_local_file(path: &Path) -> Result<Vec<u8>, ParseError> {
    let invalid_file = || {
        ParseError::Read(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "expected a regular file",
        ))
    };
    if !fs::symlink_metadata(path)
        .map_err(ParseError::Read)?
        .is_file()
    {
        return Err(invalid_file());
    }
    let file = open_source(path).map_err(ParseError::Read)?;
    let metadata = file.metadata().map_err(ParseError::Read)?;
    if !metadata.is_file() {
        return Err(invalid_file());
    }
    if metadata.len() > MAX_SOURCE_BYTES {
        return Err(ParseError::SourceTooLarge);
    }
    let mut bytes = Vec::new();
    file.take(MAX_SOURCE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(ParseError::Read)?;
    if bytes.len() as u64 > MAX_SOURCE_BYTES {
        return Err(ParseError::SourceTooLarge);
    }
    Ok(bytes)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn open_source(path: &Path) -> std::io::Result<File> {
    use rustix::fs::{open, Mode, OFlags};
    // NONBLOCK also avoids hanging on a FIFO swapped in after the metadata check.
    open(
        path,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map(File::from)
    .map_err(std::io::Error::from)
}

#[cfg(windows)]
fn open_source(path: &Path) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OPEN_REPARSE_POINT;

    fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
}
