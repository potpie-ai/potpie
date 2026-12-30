use std::path::Path;

use super::ParseError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Format {
    Markdown,
    Text,
    Html,
    Csv,
    Tsv,
    Jsonl,
    #[cfg(feature = "documents")]
    Pdf,
    #[cfg(feature = "documents")]
    Docx,
    #[cfg(feature = "documents")]
    Pptx,
    #[cfg(feature = "documents")]
    Xlsx,
    #[cfg(feature = "documents")]
    Epub,
    #[cfg(feature = "documents")]
    Odt,
    #[cfg(feature = "documents")]
    Ods,
    #[cfg(feature = "documents")]
    Odp,
    #[cfg(feature = "documents")]
    Doc,
    #[cfg(feature = "documents")]
    Ppt,
    #[cfg(feature = "documents")]
    Xls,
    #[cfg(feature = "documents")]
    Xlsb,
    #[cfg(feature = "documents")]
    Rtf,
}

const FORMATS: &[(&[&str], Format)] = &[
    (&["md", "markdown"], Format::Markdown),
    (&["txt"], Format::Text),
    (&["html", "htm"], Format::Html),
    (&["csv"], Format::Csv),
    (&["tsv"], Format::Tsv),
    (&["jsonl", "ndjson"], Format::Jsonl),
    #[cfg(feature = "documents")]
    (&["pdf"], Format::Pdf),
    #[cfg(feature = "documents")]
    (&["docx"], Format::Docx),
    #[cfg(feature = "documents")]
    (&["pptx"], Format::Pptx),
    #[cfg(feature = "documents")]
    (&["xlsx"], Format::Xlsx),
    #[cfg(feature = "documents")]
    (&["epub"], Format::Epub),
    #[cfg(feature = "documents")]
    (&["odt"], Format::Odt),
    #[cfg(feature = "documents")]
    (&["ods"], Format::Ods),
    #[cfg(feature = "documents")]
    (&["odp"], Format::Odp),
    #[cfg(feature = "documents")]
    (&["doc"], Format::Doc),
    #[cfg(feature = "documents")]
    (&["ppt", "pps", "pot"], Format::Ppt),
    #[cfg(feature = "documents")]
    (&["xls"], Format::Xls),
    #[cfg(feature = "documents")]
    (&["xlsb"], Format::Xlsb),
    #[cfg(feature = "documents")]
    (&["rtf"], Format::Rtf),
];

/// Checks for a recognized extension without opening the file.
pub fn is_document_path(path: &Path) -> bool {
    Format::from_path(path).is_some()
}

/// Lists format names recognized by the document parser.
pub fn formats() -> Vec<&'static str> {
    FORMATS.iter().map(|(_, format)| format.name()).collect()
}

impl Format {
    pub(crate) fn detect(path: &Path, bytes: &[u8]) -> Result<Self, ParseError> {
        let named = Self::from_path(path);
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") || bytes.starts_with(b"\xff\xd8\xff") {
            return Err(ParseError::NeedsOcr(Vec::new()));
        }
        let detected = sniff(bytes)?;
        match (named, detected) {
            (Some(named), Some(actual)) if named != actual => Err(ParseError::ConflictingFormat),
            (_, Some(actual)) => Ok(actual),
            (Some(format), None) if !format.is_container() => Ok(format),
            (Some(_), None) => Err(ParseError::Malformed),
            (None, None) => Err(ParseError::UnsupportedFormat),
        }
    }

    fn from_path(path: &Path) -> Option<Self> {
        let extension = path
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or_default();
        FORMATS.iter().find_map(|(aliases, format)| {
            aliases
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(extension))
                .then_some(*format)
        })
    }

    fn is_container(self) -> bool {
        !matches!(
            self,
            Self::Markdown | Self::Text | Self::Html | Self::Csv | Self::Tsv | Self::Jsonl
        )
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Markdown => "markdown",
            Self::Text => "text",
            Self::Html => "html",
            Self::Csv => "csv",
            Self::Tsv => "tsv",
            Self::Jsonl => "jsonl",
            #[cfg(feature = "documents")]
            Self::Pdf => "pdf",
            #[cfg(feature = "documents")]
            Self::Docx => "docx",
            #[cfg(feature = "documents")]
            Self::Pptx => "pptx",
            #[cfg(feature = "documents")]
            Self::Xlsx => "xlsx",
            #[cfg(feature = "documents")]
            Self::Epub => "epub",
            #[cfg(feature = "documents")]
            Self::Odt => "odt",
            #[cfg(feature = "documents")]
            Self::Ods => "ods",
            #[cfg(feature = "documents")]
            Self::Odp => "odp",
            #[cfg(feature = "documents")]
            Self::Doc => "doc",
            #[cfg(feature = "documents")]
            Self::Ppt => "ppt",
            #[cfg(feature = "documents")]
            Self::Xls => "xls",
            #[cfg(feature = "documents")]
            Self::Xlsb => "xlsb",
            #[cfg(feature = "documents")]
            Self::Rtf => "rtf",
        }
    }
}

fn sniff(bytes: &[u8]) -> Result<Option<Format>, ParseError> {
    let header = &bytes[..bytes.len().min(1024)];
    let header = header.strip_prefix(b"\xef\xbb\xbf").unwrap_or(header);
    let looks_like_pdf = header.trim_ascii_start().starts_with(b"%PDF-");
    let looks_like_zip = bytes.starts_with(b"PK\x03\x04") || bytes.starts_with(b"PK\x05\x06");
    let looks_like_ole = bytes.starts_with(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1");
    if looks_like_ole {
        #[cfg(feature = "documents")]
        return super::office::detect_legacy_container(bytes).map(Some);
        #[cfg(not(feature = "documents"))]
        return Err(ParseError::UnsupportedFormat);
    }
    #[cfg(feature = "documents")]
    {
        if looks_like_pdf {
            return Ok(Some(Format::Pdf));
        }
        if looks_like_zip {
            return super::office::detect(bytes).map(Some);
        }
        if matches!(anydoc::Format::from_bytes(bytes), Some(anydoc::Format::Rtf)) {
            return Ok(Some(Format::Rtf));
        }
    }
    if looks_like_pdf || looks_like_zip {
        return Err(ParseError::UnsupportedFormat);
    }
    Ok(None)
}
