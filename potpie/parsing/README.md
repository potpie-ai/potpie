# Parsing

Extract code graphs from repositories and stage local documents for Potpie.

## Documents

The Rust document parser supports Markdown, UTF-8 plain text, local HTML, CSV,
TSV, JSON Lines (`.jsonl` and `.ndjson`),
PDF, DOC/DOCX, PPT/PPTX, XLS/XLSX/XLSB, OpenDocument (ODT, ODS, ODP), RTF, and EPUB.
The commands below use the standard resource format. PDF chunks carry a
one-based page number. PPTX labels identify the slide's position in the deck.
CSV, TSV, JSON Lines, and XLSX labels identify source row ranges. The other rich document
formats use section-level citations.

Mixed PDFs require explicit `--allow-degraded` to stage the readable pages.
The receipt names the skipped pages. Image-only input needs OCR before import.
For sparse, untagged PDF layouts, the parser recovers column order when the
text positions and source stream distinguish columns from table rows. It
keeps the original extraction when the evidence is ambiguous. Citations
point to the physical page.

```bash
potpie resource parse handbook.md --out handbook-chunks
potpie resource import handbook-chunks --doc handbook
potpie resource import handbook.md --doc handbook
```

```python
from potpie_parsing import document_formats, parse_path, parse_to_directory

print(document_formats())
receipt = parse_to_directory("handbook.md", "handbook-chunks")
print(receipt.sections, receipt.chunks)
document = parse_path("handbook.md")
print(document.to_dict()["sections"][0]["title"])
```

Use `parse_path_with_spans(path).to_dict()` for a local PDF or XLSX preview with
source coordinates. Chunk offsets are half-open Unicode character ranges.
PDF text runs with a unique match carry a one-based page and a bounding box
in rendered-page PDF points (lower-left origin). XLSX values carry a sheet
name and one-based row and column. PDF previews omit runs clipped by the
visible page. Spans may also be omitted when a mapping is ambiguous or the
preview reaches its processing limits. Saved resource
citations continue to use the v1 manifest.

## Rust

```rust
use parsing_rs::extract_graph;

let graph = extract_graph("/path/to/repo");

// Nodes: FILE, CLASS, INTERFACE, FUNCTION
for node in graph.nodes {
    println!("{}: {} @ {}:{}", node.node_type, node.name, node.file, node.line);
}

// Relationships: CONTAINS, REFERENCES
for rel in graph.relationships {
    println!("{} → {}", rel.source_id, rel.target_id);
}
```

## Python code evidence

```python
from potpie_parsing.workspace import build_index, outline

for symbol in outline("src/app.py"):
    print(symbol.name, symbol.line, symbol.end_line)
print(build_index(".").search_content("handler", 5))
```

## Node Types

- `FILE` - Source file
- `CLASS` / `INTERFACE` - Type definitions
- `FUNCTION` - Methods and functions

## Relationship Types

- `CONTAINS` - FILE → CLASS/FUNCTION
- `REFERENCES` - FUNCTION → FUNCTION/CLASS (calls, usage)

## Supported Languages

Python, Rust, JavaScript, TypeScript, Go, Java, C, C++, Ruby, PHP, C#, Elixir, OCaml, Elisp, Elm, QL

## Build

Source builds require Rust 1.89 or later. The parser pins AnyDoc 0.2.5 and
pdf-inspector 1.27.1 under MIT, Calamine 0.39.0 under MIT, and scraper 0.27
under ISC. Calamine preserves sparse spreadsheet rows without materializing
the entire cell grid. The PDF build uses text extraction and no rasterizer.
[Third-party notices](./THIRD_PARTY_NOTICES)

```bash
cd potpie/parsing
maturin develop
```

Use the PyPI workflow's `parsing` scope before releasing either package that
depends on it. The parser release checks native wheels on all target platforms
and CPython 3.12–3.14. The engine and CLI release preflight checks wheel
availability on PyPI before proceeding.

### Local release qualification

The installed-wheel fixture suite covers all 19 document formats, including
strict and relocated PowerPoint decks, encrypted OpenDocument, sparse XLSX
rows, and rotated, mixed, and scanned PDFs. The installed CLI acceptance test
imports each format through a local daemon, searches for its text, resolves
the revision-pinned citation, and verifies deletion. The CLI test also
checks that importing the generated staging directory reuses the revision.
The Linux artifact CI job records parse and stage time, peak process memory,
and first-query and warm SQLite keyword-search latency. The benchmark accepts
`--search-sections 10000` for a larger search corpus.
[Parser fixtures](./tests/test_documents.py) ·
[Installed product acceptance](../../scripts/test_distributions.py)

An Apple Silicon build on CPython 3.13 produced a 9 MiB wheel and a 39 MiB
installed native package. Synthetic extraction runs used a 500-page digital
PDF and a 50,000-row XLSX workbook.

| Fixture | First parse | Second parse | Peak process RSS |
| --- | ---: | ---: | ---: |
| 500-page PDF | 0.122 s | 0.114 s | 36.2 MiB |
| 50,000-row XLSX | 0.163 s | 0.158 s | 26.4 MiB |

The installed CLI smoke test used a two-page PDF and a replacement with one
scanned page. A successful daemon import took about 0.6 seconds, and a lexical
resource search took about 0.4 seconds on the same machine. These samples
include CLI process startup.

In the large-fixture daemon run, the 500-page PDF imported in 3.66 seconds
with a sampled daemon peak of 137 MiB RSS. The XLSX workbook imported in
4.25 seconds with a sampled daemon peak of 237 MiB RSS.

## FFF Workspace Search (Lexical)

The FFF search surface indexes a checked-out workspace folder on demand and provides in-memory path/content search.

```rust
use parsing_rs::{build_workspace_index, search_files};

let index = build_workspace_index("/path/to/workspace").expect("workspace should be indexed");
let files = index.search_files("auth", 5);

assert!(!files.is_empty());
```

```python
from parsing import parsing_rs

index = parsing_rs.build_workspace_index("/path/to/workspace")
print(index.file_count(), index.content_file_count())
print([(r.path, r.score) for r in index.search_files("auth", 5)])
```

This is lexical, in-memory search only. It intentionally does not do semantic matching.
Pre-sandbox `list_files` behavior (`potpie/parsing/src/code/git.rs`) is unchanged.
