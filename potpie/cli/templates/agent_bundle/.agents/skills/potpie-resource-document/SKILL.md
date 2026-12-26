---
name: potpie-resource-document
version: "1"
description: Import a document into Potpie for durable search and revision-pinned citations. Use for local files, exported pages, and repository documents the user wants indexed.
---

# Import documents into Potpie

Use the selected pot throughout. Search for an existing `Document` and reuse its
slug when replacing the same source. Use `potpie resource discover <repo>` to
find local candidates. Import a repository document when its contents need to
be searchable as durable project memory.

## Prepare and review

```bash
potpie resource parse handbook.pdf --out ./handbook-chunks
```

The parser runs locally. Add concise, retrieval-oriented summaries to the
sections in `meta.json`. Keep chunk text in chunk files. Use `--allow-degraded`
only when the caller accepts losing the reported PDF pages in the resulting
revision. An image-only source needs OCR before it can be imported.
Pass the same flag on import when the prepared directory records skipped pages.

Use a custom extractor for a format outside the installed parser's capabilities.
Emit a directory containing `meta.json` and `<section>/<seq:04>.txt` UTF-8 files.
Each section needs a unique slug, title, ordinal, content hash and labelled
chunk references. Keep each label within 200 characters and each chunk within
8,000 characters. Use the original source locations you can substantiate.

## Import, link, and verify

```bash
potpie resource import ./handbook-chunks --doc handbook --pot <pot>
potpie search "rotation checklist" --include resources --pot <pot>
potpie resource list --doc handbook --pot <pot>
potpie resource get 'potpie://res/handbook/<section>/0000@rev<revision>' --pot <pot>
```

For a quick import, pass the file directly to `resource import`. Section
summaries will be pending. Set `--source-ref` to the original URI for an exported
document. Cite a Git commit only after confirming the parsed bytes match it.

To link the document to what it covers, inspect the live graph catalog for the
supported `DOCUMENTS` edge and follow [potpie-graph](../potpie-graph/SKILL.md).
Use revision-pinned chunk IDs as evidence. Re-read the resource and the graph
link before reporting success.
