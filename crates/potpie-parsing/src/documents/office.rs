use std::io::{self, Cursor, Read};

use anydoc::{ConvertError, Format as OfficeFormat};
use zip::ZipArchive;

use super::staging::{Citation, StagedDocument};
use super::{markdown, Format, ParseError};

const MAX_ZIP_ENTRIES: usize = 10_000;
const MAX_ZIP_EXPANSION: u64 = 256 * 1024 * 1024;
const MAX_ZIP_ENTRY: u64 = 64 * 1024 * 1024;

pub(crate) fn detect_legacy_container(bytes: &[u8]) -> Result<Format, ParseError> {
    let file = cfb::CompoundFile::open(Cursor::new(bytes)).map_err(|_| ParseError::Malformed)?;
    if file.is_stream("/EncryptionInfo") && file.is_stream("/EncryptedPackage") {
        return Err(ParseError::Encrypted);
    }
    match OfficeFormat::from_bytes(bytes) {
        Some(OfficeFormat::Doc) => Ok(Format::Doc),
        Some(OfficeFormat::Ppt) => Ok(Format::Ppt),
        Some(OfficeFormat::Excel) => Ok(Format::Xls),
        _ => Err(ParseError::UnsupportedFormat),
    }
}

pub(crate) fn detect(bytes: &[u8]) -> Result<Format, ParseError> {
    let mut package = ZipArchive::new(Cursor::new(bytes)).map_err(|_| ParseError::Malformed)?;
    if package.len() > MAX_ZIP_ENTRIES {
        return Err(ParseError::LimitExceeded("10,000 document ZIP entries"));
    }
    let mut total = 0_u64;
    for index in 0..package.len() {
        let entry = package
            .by_index_raw(index)
            .map_err(|_| ParseError::Malformed)?;
        if entry.encrypted() {
            return Err(ParseError::Encrypted);
        }
        if entry.enclosed_name().is_none() {
            return Err(ParseError::Malformed);
        }
        total = total.saturating_add(entry.size());
        if entry.size() > MAX_ZIP_ENTRY || total > MAX_ZIP_EXPANSION {
            return Err(ParseError::LimitExceeded("document ZIP expansion"));
        }
    }
    match OfficeFormat::from_bytes(bytes) {
        Some(OfficeFormat::Docx) => Ok(Format::Docx),
        Some(OfficeFormat::Pptx) => Ok(Format::Pptx),
        Some(OfficeFormat::Excel) => {
            if package.index_for_name("xl/workbook.bin").is_some() {
                return Ok(Format::Xlsb);
            }
            check_actual_zip_expansion(&mut package)?;
            Ok(Format::Xlsx)
        }
        Some(OfficeFormat::Epub) => Ok(Format::Epub),
        Some(OfficeFormat::Odt) => Ok(Format::Odt),
        Some(OfficeFormat::Ods) => Ok(Format::Ods),
        Some(OfficeFormat::Odp) => Ok(Format::Odp),
        _ => Err(ParseError::UnsupportedFormat),
    }
}

fn check_actual_zip_expansion(package: &mut ZipArchive<Cursor<&[u8]>>) -> Result<(), ParseError> {
    // AnyDoc enforces actual expanded-byte limits internally. The spreadsheet
    // reader has to preserve sparse coordinates and uses a separate decoder.
    let mut remaining = MAX_ZIP_EXPANSION;
    for index in 0..package.len() {
        let entry = package.by_index(index).map_err(|_| ParseError::Malformed)?;
        let limit = remaining.min(MAX_ZIP_ENTRY);
        let size = io::copy(&mut entry.take(limit + 1), &mut io::sink())
            .map_err(|_| ParseError::Malformed)?;
        if size > limit {
            return Err(ParseError::LimitExceeded("document ZIP expansion"));
        }
        remaining -= size;
    }
    Ok(())
}

pub(crate) fn stage(
    bytes: &[u8],
    format: Format,
    output: &mut StagedDocument,
) -> Result<(), ParseError> {
    let format = match format {
        Format::Docx => OfficeFormat::Docx,
        Format::Pptx => return super::presentation::stage(bytes, output),
        Format::Epub => OfficeFormat::Epub,
        Format::Odt => OfficeFormat::Odt,
        Format::Ods => OfficeFormat::Ods,
        Format::Odp => OfficeFormat::Odp,
        Format::Doc => OfficeFormat::Doc,
        Format::Ppt => OfficeFormat::Ppt,
        Format::Xls | Format::Xlsb => OfficeFormat::Excel,
        Format::Rtf => OfficeFormat::Rtf,
        _ => return Err(ParseError::UnsupportedFormat),
    };
    let text = anydoc::to_markdown_bytes(bytes, format).map_err(convert_error)?;
    markdown::stage(&text, output, Citation::Section)
}

pub(crate) fn convert_error(error: ConvertError) -> ParseError {
    match error {
        ConvertError::Unsupported(_) => ParseError::UnsupportedFormat,
        ConvertError::Encrypted => ParseError::Encrypted,
        ConvertError::ResourceLimit { limit, .. } => ParseError::LimitExceeded(limit),
        _ => ParseError::Malformed,
    }
}
