use std::collections::{HashMap, HashSet};

use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};

use super::staging::{Citation, StagedDocument};
use super::ParseError;

pub(crate) struct Block<'a> {
    pub range: std::ops::Range<usize>,
    pub framing: Option<Framing<'a>>,
}

pub(crate) struct Framing<'a> {
    pub prefix: &'a str,
    pub suffix: &'a str,
    pub body: &'a str,
}

struct Section<'a> {
    start: usize,
    title: String,
    blocks: Vec<Block<'a>>,
}

#[derive(Default)]
struct Slugs {
    used: HashSet<String>,
    next_suffix: HashMap<String, usize>,
}

impl Slugs {
    fn reserve(&mut self, base: String) -> String {
        if self.used.insert(base.clone()) {
            return base;
        }
        let next = self.next_suffix.entry(base.clone()).or_insert(2);
        loop {
            let slug = format!("{base}-{next}");
            *next += 1;
            if self.used.insert(slug.clone()) {
                return slug;
            }
        }
    }
}

pub(crate) fn write_fenced_code(out: &mut String, literal: &str) {
    let fence = "`".repeat(
        literal
            .split(|ch| ch != '`')
            .map(str::len)
            .max()
            .unwrap_or(0)
            .max(2)
            + 1,
    );
    out.push_str(&format!("\n\n{fence}\n{literal}\n{fence}\n\n"));
}

pub(crate) fn stage(
    text: &str,
    output: &mut StagedDocument,
    citation: Citation,
) -> Result<(), ParseError> {
    for_each_section(text, citation, |slug, title, body, citation, blocks| {
        output.add_section(slug, title, body, citation, blocks)
    })
}

pub(crate) fn for_each_section(
    text: &str,
    mut citation: Citation,
    mut accept: impl FnMut(&str, &str, &str, Citation, &[Block<'_>]) -> Result<(), ParseError>,
) -> Result<(), ParseError> {
    let mut section = Section {
        start: 0,
        title: "Body".into(),
        blocks: Vec::new(),
    };
    let mut ordinal = 1;
    let mut used_slugs = Slugs::default();
    let mut depth = 0;
    let mut in_heading = false;
    for (event, range) in Parser::new_ext(text, Options::ENABLE_TABLES).into_offset_iter() {
        match event {
            Event::Start(tag) => {
                if depth == 0 {
                    match tag {
                        Tag::Heading { .. } => {
                            let body = &text[section.start..range.start];
                            if !body.trim().is_empty() {
                                stage_section(
                                    &section,
                                    body,
                                    citation,
                                    ordinal,
                                    &mut used_slugs,
                                    &mut accept,
                                )?;
                                ordinal += 1;
                            }
                            citation = citation.after(body);
                            section = Section {
                                start: range.start,
                                title: String::new(),
                                blocks: Vec::new(),
                            };
                            in_heading = true;
                        }
                        Tag::CodeBlock(CodeBlockKind::Fenced(_)) => {
                            let block = &text[range.clone()];
                            section.blocks.push(Block {
                                range: range.start - section.start..range.end - section.start,
                                framing: fence(block),
                            });
                        }
                        Tag::Table(_) => {
                            let block = &text[range.clone()];
                            section.blocks.push(Block {
                                range: range.start - section.start..range.end - section.start,
                                framing: table(block),
                            });
                        }
                        _ => {}
                    }
                }
                depth += 1;
            }
            Event::End(tag) => {
                depth -= 1;
                if matches!(tag, TagEnd::Heading(_)) {
                    in_heading = false;
                }
            }
            Event::Text(value) | Event::Code(value) if in_heading => section.title.push_str(&value),
            Event::SoftBreak | Event::HardBreak if in_heading => section.title.push(' '),
            _ => {}
        }
    }
    let body = &text[section.start..];
    if !body.trim().is_empty() {
        stage_section(
            &section,
            body,
            citation,
            ordinal,
            &mut used_slugs,
            &mut accept,
        )?;
    }
    Ok(())
}

fn stage_section(
    section: &Section,
    body: &str,
    citation: Citation,
    ordinal: usize,
    used: &mut Slugs,
    accept: &mut impl FnMut(&str, &str, &str, Citation, &[Block<'_>]) -> Result<(), ParseError>,
) -> Result<(), ParseError> {
    let mut slug = String::new();
    let mut separator = false;
    for ch in section.title.chars() {
        if slug.len() >= 80 {
            break;
        }
        if ch.is_ascii_alphanumeric() {
            if separator && !slug.is_empty() {
                slug.push('-');
            }
            slug.push(ch.to_ascii_lowercase());
            separator = false;
        } else {
            separator = true;
        }
    }
    if slug.is_empty() {
        slug = "section".into();
    }
    // Prefix DOS device names so these section folders work on Windows.
    if matches!(slug.as_str(), "con" | "prn" | "aux" | "nul")
        || (slug.len() == 4
            && (slug.starts_with("com") || slug.starts_with("lpt"))
            && slug.as_bytes()[3].is_ascii_digit())
    {
        slug.insert_str(0, "section-");
    }
    let slug = match citation.section_identity() {
        Some((kind, _, number)) => format!("{kind}-{number}-{slug}"),
        None => slug,
    };
    let slug = used.reserve(slug);
    let title = section.title.trim();
    let title = if title.is_empty() {
        format!("Section {ordinal}")
    } else {
        title.to_owned()
    };
    let title = match citation.section_identity() {
        Some((_, title_prefix, number)) => format!("{title_prefix} {number} · {title}"),
        None => title,
    };
    accept(&slug, &title, body, citation, &section.blocks)
}

fn fence(block: &str) -> Option<Framing<'_>> {
    let (opening, body) = block.split_once('\n')?;
    let fence = opening.trim_start();
    let marker = fence.as_bytes()[0];
    let width = fence.bytes().take_while(|&byte| byte == marker).count();
    let closing = &fence[..width];
    let end = body.trim_end_matches(['\r', '\n']);
    let last_line = end.rsplit('\n').next()?;
    let fence_line = last_line
        .trim_start_matches(' ')
        .trim_end_matches([' ', '\t', '\r']);
    let indent = last_line.bytes().take_while(|&byte| byte == b' ').count();
    let body = if indent <= 3
        && fence_line.len() >= width
        && fence_line.bytes().all(|byte| byte == marker)
    {
        // Exclude the original closing fence. Repeated chunks supply their own.
        &end[..end.rfind('\n').map_or(0, |index| index + 1)]
    } else {
        body
    };
    Some(Framing {
        prefix: &block[..opening.len() + 1],
        suffix: closing,
        body,
    })
}

fn table(block: &str) -> Option<Framing<'_>> {
    let (_, rest) = block.split_once('\n')?;
    let (_, rows) = rest.split_once('\n')?;
    Some(Framing {
        prefix: &block[..block.len() - rows.len()],
        suffix: "",
        body: rows,
    })
}
