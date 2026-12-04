use std::collections::{BTreeMap, HashSet};
use std::io::{Cursor, Read, Write};

use percent_encoding::percent_decode_str;
use quick_xml::events::Event;
use quick_xml::{Reader, XmlVersion};
use sha2::{Digest, Sha256};
use zip::{write::SimpleFileOptions, CompressionMethod, ZipArchive, ZipWriter};

use crate::staging::{Citation, StagedDocument};
use crate::{markdown, ParseError};

const MAX_SLIDES: usize = 2_000;
const MAX_PART_BYTES: u64 = 64 * 1024 * 1024;

pub(crate) fn stage(bytes: &[u8], output: &mut StagedDocument) -> Result<(), ParseError> {
    let marker = format!("PotpieSlideBoundary{:x}N", Sha256::digest(bytes));
    let (annotated, expected) = annotate(bytes, &marker)?;
    let text = anydoc::to_markdown_bytes(&annotated, anydoc::Format::Pptx)
        .map_err(crate::office::convert_error)?;
    let mut boundaries = Vec::new();
    let mut seen = HashSet::new();
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        let candidate = line.trim();
        let candidate = match candidate.split_once("</a>") {
            Some((anchor, rest)) if anchor.starts_with("<a id=\"") => rest.trim_start(),
            _ => candidate,
        };
        if let Some(id) = candidate
            .strip_prefix(&marker)
            .and_then(|tag| tag.strip_suffix('X'))
        {
            let id: usize = id.parse().map_err(|_| ParseError::Malformed)?;
            if !seen.insert(id) {
                return Err(ParseError::Malformed);
            }
            // AnyDoc puts a link target immediately before its slide's marker.
            // Carry that target forward with the slide when removing the marker.
            let anchor = format!("<a id=\"slide-{}\"></a>", boundaries.len() + 1);
            let preceding = text[..offset].trim_end();
            let start = preceding.strip_suffix(&anchor).map_or(offset, str::len);
            let has_anchor = start < offset || line.trim_start().starts_with(&anchor);
            boundaries.push((start, offset + line.len(), has_anchor.then_some(anchor)));
        }
        offset += line.len();
    }
    if boundaries.len() != expected
        || !text[..boundaries[0].0].lines().all(|line| {
            let line = line.trim();
            line.is_empty() || (line.starts_with("<a id=\"") && line.ends_with("</a>"))
        })
    {
        // A silently unreadable slide must not shift the remaining citations.
        return Err(ParseError::Malformed);
    }
    for (index, (_, start, anchor)) in boundaries.iter().enumerate() {
        let end = boundaries
            .get(index + 1)
            .map_or(text.len(), |(next, _, _)| *next);
        let body = &text[*start..end];
        let citation = Citation::Slide(index as u32 + 1);
        if let Some(anchor) = anchor {
            markdown::stage(&format!("{anchor}\n\n{body}"), output, citation)?;
        } else {
            markdown::stage(body, output, citation)?;
        }
    }
    Ok(())
}

fn annotate(bytes: &[u8], marker: &str) -> Result<(Vec<u8>, usize), ParseError> {
    let mut package = ZipArchive::new(Cursor::new(bytes)).map_err(|_| ParseError::Malformed)?;
    let (presentation, slides) = presentation_parts(&mut package)?;
    let xml = read_part(
        package
            .by_name(&presentation)
            .map_err(|_| ParseError::Malformed)?,
    )?;
    let expected = slide_count(&xml)?;
    let mut annotated = ZipWriter::new(Cursor::new(Vec::new()));
    for index in 0..package.len() {
        let file = package
            .by_index_raw(index)
            .map_err(|_| ParseError::Malformed)?;
        let path = file.name().map_err(|_| ParseError::Malformed)?.into_owned();
        if !slides.contains(&path) {
            annotated
                .raw_copy_file(file)
                .map_err(|_| ParseError::Malformed)?;
            continue;
        }
        // Read the decoded entry only for slide XML. Other parts keep their
        // original compressed representation, including layout and notes.
        drop(file);
        let xml = read_part(package.by_index(index).map_err(|_| ParseError::Malformed)?)?;
        let insert = shape_tree_start(&xml)?;
        annotated
            .start_file(
                path,
                SimpleFileOptions::default().compression_method(CompressionMethod::Deflated),
            )
            .map_err(|_| ParseError::Malformed)?;
        let shape = format!(
            r#"<p:sp xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:nvSpPr><p:cNvPr id="0" name="Potpie boundary"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:pPr><a:buNone/></a:pPr><a:r><a:rPr b="0" i="0" u="none" strike="noStrike"/><a:t>{marker}{index}X</a:t></a:r></a:p></p:txBody></p:sp>"#
        );
        annotated
            .write_all(&xml[..insert])
            .map_err(ParseError::Write)?;
        annotated
            .write_all(shape.as_bytes())
            .map_err(ParseError::Write)?;
        annotated
            .write_all(&xml[insert..])
            .map_err(ParseError::Write)?;
    }
    let patched = annotated
        .finish()
        .map_err(|_| ParseError::Malformed)?
        .into_inner();
    if patched.len() as u64 > crate::MAX_SOURCE_BYTES {
        return Err(ParseError::SourceTooLarge);
    }
    Ok((patched, expected))
}

fn read_part(file: zip::read::ZipFile<'_, Cursor<&[u8]>>) -> Result<Vec<u8>, ParseError> {
    let mut xml = Vec::new();
    file.take(MAX_PART_BYTES + 1)
        .read_to_end(&mut xml)
        .map_err(|_| ParseError::Malformed)?;
    if xml.len() as u64 > MAX_PART_BYTES {
        return Err(ParseError::LimitExceeded("presentation XML part"));
    }
    Ok(xml)
}

fn presentation_parts(
    package: &mut ZipArchive<Cursor<&[u8]>>,
) -> Result<(String, HashSet<String>), ParseError> {
    let presentation = match package.by_name("_rels/.rels") {
        Ok(file) => relationships(&read_part(file)?, "/officeDocument")?
            .into_values()
            .next()
            .map(|target| resolve_part("", &target))
            .transpose()?,
        Err(zip::result::ZipError::FileNotFound) => None,
        Err(_) => return Err(ParseError::Malformed),
    }
    .unwrap_or_else(|| "ppt/presentation.xml".to_owned());
    let (base, filename) = presentation.rsplit_once('/').unwrap_or(("", &presentation));
    let prefix = if base.is_empty() { "" } else { "/" };
    let part = format!("{base}{prefix}_rels/{filename}.rels");
    let xml = read_part(package.by_name(&part).map_err(|_| ParseError::Malformed)?)?;
    let slides = relationships(&xml, "/slide")?
        .into_values()
        .map(|target| resolve_part(base, &target))
        .collect::<Result<HashSet<_>, _>>()?;
    Ok((presentation, slides))
}

fn relationships(xml: &[u8], kind: &str) -> Result<BTreeMap<String, String>, ParseError> {
    let mut reader = Reader::from_reader(xml);
    let mut targets = BTreeMap::new();
    loop {
        match reader.read_event().map_err(|_| ParseError::Malformed)? {
            Event::Start(node) | Event::Empty(node)
                if node.local_name().as_ref() == b"Relationship" =>
            {
                let (mut id, mut target, mut matched, mut external) = (None, None, false, false);
                for attr in node.attributes() {
                    let attr = attr.map_err(|_| ParseError::Malformed)?;
                    match attr.key.as_ref() {
                        b"Id" | b"Target" => {
                            let value = attr
                                .decoded_and_normalized_value(
                                    XmlVersion::Implicit1_0,
                                    reader.decoder(),
                                )
                                .map_err(|_| ParseError::Malformed)?
                                .into_owned();
                            if attr.key.as_ref() == b"Id" {
                                id = Some(value);
                            } else {
                                target = Some(value);
                            }
                        }
                        b"Type" => matched = attr.value.ends_with(kind.as_bytes()),
                        b"TargetMode" => external = attr.value.eq_ignore_ascii_case(b"External"),
                        _ => {}
                    }
                }
                if let (true, false, Some(id), Some(target)) = (matched, external, id, target) {
                    targets.insert(id, target);
                }
            }
            Event::Eof => return Ok(targets),
            _ => {}
        }
    }
}

fn resolve_part(base: &str, target: &str) -> Result<String, ParseError> {
    let path = target
        .split(['?', '#'])
        .next()
        .ok_or(ParseError::Malformed)?;
    let mut parts = Vec::new();
    if !base.is_empty() && !path.starts_with('/') {
        parts.extend(base.split('/').map(str::to_owned));
    }
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            part => {
                let decoded = percent_decode_str(part)
                    .decode_utf8()
                    .map_err(|_| ParseError::Malformed)?;
                if decoded.contains(['/', '\\']) || matches!(decoded.as_ref(), "." | "..") {
                    return Err(ParseError::Malformed);
                }
                parts.push(decoded.into_owned());
            }
        }
    }
    Ok(parts.join("/"))
}

fn slide_count(xml: &[u8]) -> Result<usize, ParseError> {
    let mut reader = Reader::from_reader(xml);
    let mut count = 0;
    let mut inside = false;
    loop {
        match reader.read_event().map_err(|_| ParseError::Malformed)? {
            Event::Start(node) if node.local_name().as_ref() == b"sldIdLst" => inside = true,
            Event::End(node) if node.local_name().as_ref() == b"sldIdLst" => inside = false,
            Event::Start(node) | Event::Empty(node)
                if inside && node.local_name().as_ref() == b"sldId" =>
            {
                count += 1;
                if count > MAX_SLIDES {
                    return Err(ParseError::LimitExceeded("2,000 presentation slides"));
                }
            }
            Event::Eof if count > 0 => return Ok(count),
            Event::Eof => return Err(ParseError::Malformed),
            _ => {}
        }
    }
}

fn shape_tree_start(xml: &[u8]) -> Result<usize, ParseError> {
    let mut reader = Reader::from_reader(xml);
    loop {
        match reader.read_event().map_err(|_| ParseError::Malformed)? {
            Event::Start(node) if node.local_name().as_ref() == b"spTree" => {
                return Ok(reader.buffer_position() as usize)
            }
            Event::Eof => return Err(ParseError::Malformed),
            _ => {}
        }
    }
}
