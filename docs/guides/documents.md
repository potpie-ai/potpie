---
title: Add documents
description: Import PDFs, spreadsheets, and Markdown or HTML pages so coding agents can search and cite them, and build the document search index.
sidebar:
  order: 33
---

Import a long document, such as a spec, runbook, report, or spreadsheet, so that coding agents can search and cite it. Potpie stores a document as chunks of text grouped into sections. `potpie resolve` and `potpie search` return its passages through the `docs` and `resources` evidence families.

## Ask your coding agent

Ask your coding agent to import the file:

> Import docs/oncall-runbook.pdf into Potpie.

The `potpie-resource-document` skill tells the agent how to do this task. The agent parses the file with the local parser, writes section summaries, imports the result, and links the document to the entities it covers. For a format the parser can't read, the agent writes an extraction script that produces a chunk directory.

## Import a document yourself

1. To import a file in one step, pass it to `potpie resource import`. The section summaries stay pending:

   ```bash
   potpie resource import docs/oncall-runbook.pdf --doc oncall-runbook
   ```

   To review the chunks and add section summaries first, parse the file into a chunk directory, edit its `meta.json`, then import the directory:

   ```bash
   potpie resource parse docs/oncall-runbook.pdf --out out/
   potpie resource import out/ --doc oncall-runbook
   ```

   A chunk directory from your own extractor must follow the [document import format](/products/potpie/reference/document-format/). To find documents in a repository, run `potpie resource discover`.

2. List the sections and chunk IDs of the document:

   ```bash
   potpie resource list --doc oncall-runbook
   ```

3. Read one chunk by its ID:

   ```bash
   potpie resource get potpie://res/oncall-runbook/rollback-procedure/0000@rev1
   ```

To update the document, import the new version with the same `--doc` slug. To remove the document, run `potpie resource rm oncall-runbook --confirm`.

## Build the search index

The daemon tries to embed the chunks during import. Check the document store with `potpie resource status` and the search index separately:

- To see the state of the index, run `potpie resource index status`.
- To embed all pending chunks before the next command, such as in CI, run `potpie resource index build --wait`. In CI, run `potpie --json resource index build --wait`, and fail or retry the step when `remaining` is not zero.
- To drop the index and build it again from the stored chunk files, run `potpie resource index rebuild --confirm`. The stored files do not change.

Search combines full-text search with vector search. To use full-text search only, run `potpie config set embedder none`, then `potpie daemon restart`. This also turns off vector search for the rest of the graph.
