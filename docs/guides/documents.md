---
title: Add documents
description: Import PDFs, spreadsheets, and Markdown or HTML pages so coding agents can search and cite them, and configure the document search index.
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
- To embed all pending chunks before the next command, such as in CI, run `potpie resource index build --wait`. The command can still return with chunks pending, for example when Qdrant is unavailable. In CI, run `potpie --json resource index build --wait`, and fail or retry the step when `remaining` is not zero.
- To drop the index and build it again from the stored chunk files, run `potpie resource index rebuild --confirm`. The stored files do not change.

The first time this version opens an index built by an earlier version, it splits the keyword index into one table per pot. An earlier version cannot search the split index, and rebuilding with this version keeps the split. To go back to an earlier version:

1. Stop the daemon with `potpie daemon stop`.
2. Delete `index/resources.sqlite3` in the Potpie home directory: `~/.potpie`, or the directory `CONTEXT_ENGINE_HOME` names. The file holds only the derived index; your documents stay in the home directory.
3. Install the earlier version and start its daemon with `potpie daemon start`. For each pot that `potpie pot list --local` shows, run `potpie resource index rebuild --confirm --pot local:<pot>`. The `local:` prefix rebuilds the local pot even when a managed host is active. The rebuild recomputes the embeddings.
4. In each pot, search for a phrase you know is in one of its documents, with `--pot local:<pot>`, and check that it is found.

## Use an external Qdrant service

The default document index, `qdrant_hybrid`, combines SQLite full-text search with embedded [Qdrant](https://qdrant.tech/) Edge inside the daemon. Potpie stores vectors under `~/.potpie/index/qdrant`, so you need no separate service on macOS, Linux, or Windows `x86_64`.

Use an external Qdrant service on Windows ARM64, where embedded Qdrant has no wheel, or when you want to store vectors outside the Potpie home directory. A service does not share document search between machines, because each Potpie home keeps its own collection and resolves hits against its own SQLite text store.

To run Qdrant on your machine, start a container. The same command works with `podman`:

```bash
docker run -d --name potpie-qdrant -p 127.0.0.1:6333:6333 \
  -v potpie-qdrant-data:/qdrant/storage qdrant/qdrant:v1.19.2
```

The named volume keeps the vectors when the container restarts. The port accepts connections from this machine only. To start a stopped container again, run `docker start potpie-qdrant` or `podman start potpie-qdrant`.

Set the service URL in the shell that starts the daemon, then restart the daemon. Omit `CONTEXT_ENGINE_QDRANT_API_KEY` if the service does not require an API key:

```bash
export CONTEXT_ENGINE_QDRANT_URL="http://127.0.0.1:6333"
export CONTEXT_ENGINE_QDRANT_API_KEY="your-service-api-key"
potpie daemon restart
```

In PowerShell, set `$env:CONTEXT_ENGINE_QDRANT_URL = "http://127.0.0.1:6333"` and `$env:CONTEXT_ENGINE_QDRANT_API_KEY = "your-service-api-key"`, then restart the daemon.

With embedded Qdrant, while documents are being imported, two searches run at a time and the rest wait in arrival order. A Qdrant service does not limit searches.

When you switch between embedded Qdrant and a Qdrant service, Potpie republishes cached embeddings to the active store without computing them again. If Qdrant becomes unavailable, text search keeps working, and the daemon sends pending vectors when Qdrant is available again.

## Use text search only

To stop using Qdrant, switch the index to SQLite full-text search and restart the daemon:

```bash
potpie config set resource_index sqlite_fts
potpie daemon restart
```

If `CONTEXT_ENGINE_RESOURCE_INDEX` is set in the shell that starts the daemon, it overrides this setting. Unset it, or set it to `sqlite_fts`, before you restart the daemon.
