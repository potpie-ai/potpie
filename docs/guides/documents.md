---
title: Add documents
description: Import PDFs, spreadsheets, and Markdown or HTML pages so coding agents can search and cite them, and set up vector search.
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

The import command returns before the embeddings exist. The daemon creates them in the background.

- To see the state of the index, run `potpie resource index status`.
- To embed all pending chunks before the next command, such as in CI, run `potpie resource index build --wait`.
- To drop the index and build it again from the stored chunk files, run `potpie resource index rebuild --confirm`. The stored files do not change.

## Turn on vector search with Qdrant

The default document index, `qdrant_hybrid`, combines SQLite full-text search with vectors in a [Qdrant](https://qdrant.tech/) service. Without Qdrant, text search still works, and `potpie resource index status` reports why vector search is unavailable.

To run Qdrant on your machine, start a container. The same command works with `podman`:

```bash
docker run -d --name potpie-qdrant -p 127.0.0.1:6333:6333 \
  -v potpie-qdrant-data:/qdrant/storage qdrant/qdrant:v1.19.2
```

The named volume keeps the vectors when the container restarts. The port accepts connections from this machine only. Potpie connects to `http://127.0.0.1:6333` by default, so no configuration is necessary. To start a stopped container again, run `docker start potpie-qdrant`.

To use another Qdrant service, set its URL and key in the shell that starts the daemon, then restart the daemon:

```bash
export CONTEXT_ENGINE_QDRANT_URL="https://your-qdrant-host.example"
export CONTEXT_ENGINE_QDRANT_API_KEY="your-service-api-key"
potpie daemon restart
```

In PowerShell, set the variables with `$env:CONTEXT_ENGINE_QDRANT_URL = "..."` and `$env:CONTEXT_ENGINE_QDRANT_API_KEY = "..."`.

If Qdrant becomes unreachable, text search keeps working. The daemon sends the pending vectors when Qdrant is reachable again.

## Use text search only

To stop using Qdrant, switch the index to SQLite full-text search and restart the daemon:

```bash
potpie config set resource_index sqlite_fts
potpie daemon restart
```
