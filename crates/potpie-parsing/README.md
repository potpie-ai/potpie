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

The Cargo package is `potpie-parsing`. Import it as `parsing_rs`. The default `documents` feature adds PDF, Office, OpenDocument, RTF, and EPUB support. Without it, `documents::formats()` lists the remaining formats. The `python` feature adds bindings. Use `extension-module` when building a loadable Python module.

Run this example from a checkout. `extract_graph` returns a traversal error if it cannot walk the workspace.

```rust
use parsing_rs::extract_graph;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let graph = extract_graph(".")?;
    println!("{} nodes, {} links", graph.nodes.len(), graph.relationships.len());
    Ok(())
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

Source builds require Rust 1.92 or later. The parser pins AnyDoc 0.2.5 and
pdf-inspector 1.27.1 under MIT, Calamine 0.39.0 under MIT, and scraper 0.27
under ISC. Calamine preserves sparse spreadsheet rows without materializing
the entire cell grid. The PDF build uses text extraction and no rasterizer.
[Third-party notices](https://github.com/potpie-ai/potpie/blob/main/potpie/parsing/THIRD_PARTY_NOTICES)

```bash
cd potpie/parsing
maturin develop
```

The native CLI uses this crate directly. The Python module in `potpie/parsing`
stays for a managed host, which builds it from this repository. It gets no new releases on PyPI.

### Test fixtures and speed

The fixture suite covers all 19 document formats, including
strict and relocated PowerPoint decks, encrypted OpenDocument, sparse XLSX
rows, and rotated, mixed, and scanned PDFs.
[Parser fixtures](https://github.com/potpie-ai/potpie/blob/main/potpie/parsing/tests/test_documents.py)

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

## Search a workspace

Build one in-memory index and reuse it for path and line searches. Matches use text rather than embeddings. The [crate example](https://github.com/potpie-ai/potpie/blob/main/crates/potpie-parsing/src/lib.rs) searches supplied text without walking a checkout.

```rust
use parsing_rs::build_workspace_index;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let index = build_workspace_index(Path::new("."))?;
    for hit in index.search_files("Cargo.toml", 5) {
        println!("{}", hit.path);
    }
    Ok(())
}
```

```python
from parsing import parsing_rs

index = parsing_rs.build_workspace_index("/path/to/workspace")
print(index.file_count(), index.content_file_count())
print([(r.path, r.score) for r in index.search_files("auth", 5)])
```
