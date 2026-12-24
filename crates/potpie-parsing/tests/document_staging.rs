use std::fs;
use std::path::Path;

use parsing_rs::documents::{parse_to_directory, payload_sections, ParseError};
use pulldown_cmark::{Event, Options, Parser, Tag};
use serde_json::{json, Value};

fn manifest(directory: &Path) -> Value {
    serde_json::from_slice(&fs::read(directory.join("meta.json")).unwrap()).unwrap()
}

#[test]
fn short_sections_keep_explanations_and_examples_in_one_chunk() {
    let workspace = tempfile::tempdir().unwrap();
    let source = workspace.path().join("guide.md");
    let output = workspace.path().join("staged");
    let text = "# File positions\n\n`seekg` moves the read pointer.\n\n```cpp\nfile.seekg(0);\n```\n\nUse zero to return to the start.";
    fs::write(&source, text).unwrap();

    let receipt = parse_to_directory(&source, &output).unwrap();
    assert_eq!(receipt.chunks, 1);
    assert_eq!(
        fs::read_to_string(output.join("file-positions/0000.txt")).unwrap(),
        text
    );
}

#[test]
fn markdown_repeats_fences_and_table_headers_for_continuations() {
    let workspace = tempfile::tempdir().unwrap();
    let source = workspace.path().join("guide.md");
    let output = workspace.path().join("staged");
    let code = "let sample = \"🙂\";\n".repeat(500);
    let row = "| example | value |\n";
    let rows = row.repeat(500);
    let header = "| Item | Value |\n| --- | --- |";
    fs::write(
        &source,
        format!("# Guide\n\n```rust\n{code}```\n\n{header}\n{rows}"),
    )
    .unwrap();

    let receipt = parse_to_directory(&source, &output).unwrap();
    assert_eq!(receipt.sections, 1);
    let manifest = manifest(&output);
    let chunks = manifest["sections"][0]["chunks"].as_array().unwrap();
    let mut code_text = String::new();
    let mut row_count = 0;
    for chunk in chunks {
        let seq = chunk["seq"].as_u64().unwrap();
        let body = fs::read_to_string(output.join(format!("guide/{seq:04}.txt"))).unwrap();
        assert!(body.chars().count() <= 8_000);
        if let Some(code) = body.strip_prefix("```rust\n") {
            code_text.push_str(code.strip_suffix("```").unwrap());
        } else if body.starts_with(header) {
            row_count += body.lines().filter(|line| *line == row.trim_end()).count();
        }
    }
    assert_eq!(code_text, code);
    assert_eq!(row_count, 500);
}

#[test]
fn notion_code_fences_cannot_be_closed_by_their_contents() {
    let code = "let answer = 42;\n   ````\n# This is code";
    let input = json!([
        {"type": "heading_1", "heading_1": {"rich_text": [{"plain_text": "Examples"}]}},
        {"type": "code", "code": {"rich_text": [{"plain_text": code}]}},
        {"type": "heading_2", "heading_2": {"rich_text": [{"plain_text": "Further reading"}]}}
    ]);
    let sections = payload_sections(
        &serde_json::to_vec(&input).unwrap(),
        "application/vnd.notion.blocks+json",
        1_000,
        1_000,
    )
    .unwrap();

    assert_eq!(
        sections
            .iter()
            .map(|(title, _)| title.as_str())
            .collect::<Vec<_>>(),
        ["Examples", "Further reading"]
    );
    assert!(sections[0].1.contains(&format!("`````\n{code}\n`````")));
}

#[test]
fn html_tables_render_visible_captions_before_the_rows() {
    let sections = payload_sections(
        br#"<table>
          <caption>Response time <span>(ms)</span><span hidden>Invisible</span></caption>
          <tr><th>Endpoint</th><th>p95</th></tr><tr><td>Search</td><td>30</td></tr>
        </table>
        <table><caption aria-hidden="true">Hidden caption</caption>
          <tr><th>Endpoint</th></tr><tr><td>Home</td></tr>
        </table>"#,
        "text/html",
        1_000,
        1_000,
    )
    .unwrap();

    let markup = &sections[0].1;
    assert!(markup.starts_with("Response time (ms)\n\n| Endpoint | p95 |\n| --- | --- |"));
    assert!(markup.contains("| Search | 30 |"));
    assert!(markup.contains("| Home |"));
    assert!(!markup.contains("Invisible"));
    assert!(!markup.contains("Hidden caption"));
}

#[test]
fn html_tables_with_spans_keep_all_cells_in_gfm_output() {
    let sections = payload_sections(
        br#"<table>
          <tr><th colspan="2">Measurements</th></tr>
          <tr><td>Latency</td><td>31 ms</td></tr>
          <tr><td>Throughput</td><td>42 requests/s</td></tr>
        </table>"#,
        "text/html",
        1_000,
        1_000,
    )
    .unwrap();

    let mut visible = String::new();
    for event in Parser::new_ext(&sections[0].1, Options::ENABLE_TABLES) {
        match event {
            Event::Start(Tag::Table(_)) => panic!("GFM cannot represent the merged header"),
            Event::Text(text) => visible.push_str(&text),
            _ => {}
        }
    }
    assert!(visible.contains("| Measurements |"));
    assert!(visible.contains("| Latency | 31 ms |"));
    assert!(visible.contains("| Throughput | 42 requests/s |"));
}

#[test]
fn text_uses_unicode_characters_and_rejects_existing_targets() {
    let workspace = tempfile::tempdir().unwrap();
    let source = workspace.path().join("notes.txt");
    let output = workspace.path().join("staged");
    let text = "🙂".repeat(8_001);
    fs::write(&source, format!("\u{feff}{text}")).unwrap();

    let receipt = parse_to_directory(&source, &output).unwrap();
    assert_eq!(receipt.chunks, 3);
    let chunks = (0..receipt.chunks)
        .map(|seq| fs::read_to_string(output.join(format!("body/{seq:04}.txt"))).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(chunks.concat(), text);
    assert_eq!(chunks[0].chars().count(), 4_000);
    assert!(matches!(
        parse_to_directory(&source, &output),
        Err(ParseError::OutputExists)
    ));
    assert_eq!(manifest(&output)["source_kind"], "text");
}

#[test]
fn malformed_inputs_leave_no_published_staging_directory() {
    use parsing_rs::documents::{parse_bytes_to_directory, ParseOptions};

    let workspace = tempfile::tempdir().unwrap();
    let output = workspace.path().join("staged");
    for len in [0, 1, 16, 64, 256, 1024] {
        let bytes: Vec<_> = (0..len).map(|i| (i * 157 + len) as u8).collect();
        let mut pdf = b"%PDF-1.7\n".to_vec();
        pdf.extend(&bytes);
        let mut zip = b"PK\x03\x04".to_vec();
        zip.extend(&bytes);
        for (name, data) in [("invalid.pdf", pdf), ("invalid.docx", zip)] {
            assert!(parse_bytes_to_directory(
                Path::new(name),
                &data,
                &output,
                ParseOptions::default()
            )
            .is_err());
            assert!(!output.exists());
        }
    }
}
