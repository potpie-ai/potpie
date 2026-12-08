use serde_json::Value;

use super::{html, markdown, staging::Citation, utf8, ParseError};

const MAX_PAYLOAD_BYTES: usize = 8 * 1024 * 1024;
const MAX_BLOCK_DEPTH: usize = 64;

/// Render connector payloads as budgeted, titled sections. Fetching and
/// credentials belong to the caller.
pub fn payload_sections(
    data: &[u8],
    media_type: &str,
    max_chars: usize,
    max_section_chars: usize,
) -> Result<Vec<(String, String)>, ParseError> {
    let (_, markup) = payload_markup(data, media_type)?;
    let mut remaining = max_chars;
    let mut snippets = Vec::new();
    markdown::for_each_section(&markup, Citation::Section, |_, title, body, _, _| {
        let chars = remaining.min(max_section_chars);
        if chars > 0 {
            let snippet: String = body.trim().chars().take(chars).collect();
            if !snippet.is_empty() {
                remaining -= snippet.chars().count();
                snippets.push((title.chars().take(super::LABEL_CHARS).collect(), snippet));
            }
        }
        Ok(())
    })?;
    Ok(snippets)
}

pub(crate) fn payload_markup(
    data: &[u8],
    media_type: &str,
) -> Result<(&'static str, String), ParseError> {
    if data.len() > MAX_PAYLOAD_BYTES {
        return Err(ParseError::LimitExceeded("8 MiB connector payload"));
    }
    let media_type = media_type.split(';').next().unwrap_or_default().trim();
    match media_type.to_ascii_lowercase().as_str() {
        "application/vnd.notion.blocks+json" => Ok(("notion", notion_markdown(data)?)),
        "application/vnd.confluence.storage+xml" => {
            Ok(("confluence", html::to_markdown(utf8(data)?)?))
        }
        "text/html" => Ok(("html", html::to_markdown(utf8(data)?)?)),
        "text/markdown" => Ok(("markdown", super::source_text(data)?.into_owned())),
        "text/plain" => Ok(("text", super::source_text(data)?.into_owned())),
        _ => Err(ParseError::UnsupportedFormat),
    }
}

fn notion_markdown(data: &[u8]) -> Result<String, ParseError> {
    let payload: Value = serde_json::from_slice(data).map_err(|_| ParseError::Malformed)?;
    let blocks = payload
        .get("results")
        .unwrap_or(&payload)
        .as_array()
        .ok_or(ParseError::Malformed)?;
    let mut text = String::new();
    render_blocks(blocks, 0, &mut text)?;
    Ok(text)
}

fn render_blocks(blocks: &[Value], depth: usize, text: &mut String) -> Result<(), ParseError> {
    if depth > MAX_BLOCK_DEPTH {
        return Err(ParseError::LimitExceeded("64 nested Notion blocks"));
    }
    for block in blocks {
        let kind = block
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let Some(body) = block.get(kind) else {
            continue;
        };
        if kind == "table_row" {
            if let Some(cells) = body.get("cells").and_then(Value::as_array) {
                text.push_str("- ");
                for (index, cell) in cells.iter().enumerate() {
                    if index != 0 {
                        text.push_str(" | ");
                    }
                    if let Some(parts) = cell.as_array() {
                        write_rich_text(parts, text);
                    }
                }
                text.push_str("\n\n");
            }
        }
        if let Some(parts) = body.get("rich_text").and_then(Value::as_array) {
            if kind == "code" {
                let mut literal = String::new();
                write_rich_text(parts, &mut literal);
                markdown::write_fenced_code(text, &literal);
            } else {
                let prefix = match kind {
                    "heading_1" => "# ",
                    "heading_2" => "## ",
                    "heading_3" => "### ",
                    "bulleted_list_item" => "- ",
                    "numbered_list_item" => "1. ",
                    "to_do" if body.get("checked").and_then(Value::as_bool) == Some(true) => {
                        "- [x] "
                    }
                    "to_do" => "- [ ] ",
                    "quote" | "callout" => "> ",
                    _ => "",
                };
                text.push_str(prefix);
                write_rich_text(parts, text);
                text.push_str("\n\n");
            }
        }
        if let Some(children) = block
            .get("children")
            .or_else(|| body.get("children"))
            .and_then(Value::as_array)
        {
            render_blocks(children, depth + 1, text)?;
        }
    }
    Ok(())
}

fn write_rich_text(parts: &[Value], text: &mut String) {
    for part in parts {
        let plain = part
            .get("plain_text")
            .and_then(Value::as_str)
            .or_else(|| part.pointer("/text/content").and_then(Value::as_str));
        if let Some(plain) = plain {
            text.push_str(plain);
        }
    }
}
