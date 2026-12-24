use scraper::{ElementRef, Html, Selector};

use super::{markdown, ParseError};

const MAX_HTML_BYTES: usize = 8 * 1024 * 1024;
const MAX_DEPTH: usize = 128;

pub(crate) fn to_markdown(text: &str) -> Result<String, ParseError> {
    if text.len() > MAX_HTML_BYTES {
        return Err(ParseError::LimitExceeded("8 MiB HTML source"));
    }
    let document = Html::parse_document(text);
    let mut output = String::new();
    render(document.root_element(), &mut output, 0)?;
    Ok(output)
}

fn is_hidden_or_ignored(element: ElementRef<'_>) -> bool {
    matches!(
        element.value().name(),
        "head"
            | "script"
            | "style"
            | "nav"
            | "footer"
            | "aside"
            | "noscript"
            | "template"
            | "iframe"
            | "svg"
    ) || element.value().attr("hidden").is_some()
        || element.value().attr("aria-hidden") == Some("true")
}

fn check_depth(depth: usize) -> Result<(), ParseError> {
    if depth > MAX_DEPTH {
        return Err(ParseError::LimitExceeded("128 nested HTML elements"));
    }
    Ok(())
}

fn render(element: ElementRef<'_>, out: &mut String, depth: usize) -> Result<(), ParseError> {
    check_depth(depth)?;
    if is_hidden_or_ignored(element) {
        return Ok(());
    }

    let tag = element.value().name();
    match tag {
        "pre" => {
            let mut literal = String::new();
            render_literal(element, &mut literal, depth)?;
            markdown::write_fenced_code(out, &literal);
            return Ok(());
        }
        "table" => {
            render_table(element, out, depth)?;
            return Ok(());
        }
        "br" => {
            out.push('\n');
            return Ok(());
        }
        "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
            out.push_str("\n\n");
            out.push_str(&"#".repeat((tag.as_bytes()[1] - b'0') as usize));
            out.push(' ');
        }
        "li" => out.push_str("\n- "),
        "p" | "section" | "article" | "div" | "ul" | "ol" | "blockquote" => out.push_str("\n\n"),
        _ => {}
    }
    for node in element.children() {
        if let Some(child) = ElementRef::wrap(node) {
            render(child, out, depth + 1)?;
        } else if let Some(text) = node.value().as_text() {
            if let Some(first) = text.split_whitespace().next() {
                if text.starts_with(char::is_whitespace) && !out.ends_with(char::is_whitespace) {
                    out.push(' ');
                }
                let mut words = text.split_whitespace();
                words.next();
                out.push_str(first);
                for word in words {
                    out.push(' ');
                    out.push_str(word);
                }
                if text.ends_with(char::is_whitespace) {
                    out.push(' ');
                }
            } else if !out.ends_with(char::is_whitespace) {
                out.push(' ');
            }
        }
    }
    if matches!(
        tag,
        "p" | "section"
            | "article"
            | "div"
            | "ul"
            | "ol"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
            | "blockquote"
    ) {
        out.push_str("\n\n");
    }
    Ok(())
}

fn render_literal(
    element: ElementRef<'_>,
    out: &mut String,
    depth: usize,
) -> Result<(), ParseError> {
    check_depth(depth)?;
    if is_hidden_or_ignored(element) {
        return Ok(());
    }
    if element.value().name() == "br" {
        out.push('\n');
        return Ok(());
    }
    for node in element.children() {
        if let Some(child) = ElementRef::wrap(node) {
            render_literal(child, out, depth + 1)?;
        } else if let Some(text) = node.value().as_text() {
            out.push_str(text);
        }
    }
    Ok(())
}

fn render_table(table: ElementRef<'_>, out: &mut String, depth: usize) -> Result<(), ParseError> {
    let selector = Selector::parse("tr").expect("static HTML selector");
    out.push_str("\n\n");
    if let Some(caption) = table
        .child_elements()
        .find(|child| child.value().name() == "caption" && !is_hidden_or_ignored(*child))
    {
        let mut caption_text = String::new();
        render(caption, &mut caption_text, depth + 1)?;
        if !caption_text.trim().is_empty() {
            out.push_str(caption_text.trim());
            out.push_str("\n\n");
        }
    }

    let rows_start = out.len();
    let mut header = None;
    let mut has_spans = false;
    for row in table.select(&selector) {
        let Some(row_depth) = visible_row_depth(row, table, depth) else {
            continue;
        };
        check_depth(row_depth)?;
        let fields = row
            .child_elements()
            .filter(|e| matches!(e.value().name(), "td" | "th"));
        let mut columns = 0;
        for cell in fields {
            has_spans |= !is_hidden_or_ignored(cell)
                && ["colspan", "rowspan"].into_iter().any(|name| {
                    cell.value()
                        .attr(name)
                        .is_some_and(|value| value.trim().parse::<u32>() != Ok(1))
                });
            let mut value = String::new();
            render(cell, &mut value, row_depth + 1)?;
            out.push_str("| ");
            out.push_str(
                &value
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .replace('|', "\\|"),
            );
            out.push(' ');
            columns += 1;
        }
        if columns > 0 {
            out.push_str("|\n");
            if header.is_none() {
                header = Some((out.len(), columns));
            }
        }
    }
    if has_spans {
        // GFM tables cannot represent merged cells and truncate rows wider than the header.
        let rows = out.split_off(rows_start);
        markdown::write_fenced_code(out, rows.trim_end_matches('\n'));
    } else {
        if let Some((header_end, columns)) = header {
            out.insert_str(header_end, &format!("{}|\n", "| --- ".repeat(columns)));
        }
        out.push('\n');
    }
    Ok(())
}

fn visible_row_depth(row: ElementRef<'_>, table: ElementRef<'_>, depth: usize) -> Option<usize> {
    if is_hidden_or_ignored(row) {
        return None;
    }
    for (distance, parent) in row.ancestors().filter_map(ElementRef::wrap).enumerate() {
        if parent.id() == table.id() {
            return Some(depth + distance + 1);
        }
        if parent.value().name() == "table" || is_hidden_or_ignored(parent) {
            return None;
        }
    }
    None
}
