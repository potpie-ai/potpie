---
title: Add documents
description: Import PDFs, spreadsheets, and Markdown or HTML pages so agents can search and cite them.
sidebar:
  order: 33
---

Import a long document, such as a spec, runbook, report, or spreadsheet, so that coding agents can search and cite it. Potpie stores a document as chunks of text grouped into sections. The context graph points at the chunks. The document index makes the chunk text searchable through the `docs` and `resources` families of `resolve` and `search`.

## Ask your coding agent

Ask your coding agent to import the file:

> Import docs/oncall-runbook.pdf into Potpie.

The `potpie-resource-pdf`, `potpie-resource-spreadsheet`, and `potpie-resource-markdown` skills tell the agent how to import a document. The agent writes an extraction script, imports the result, writes section summaries, and links the document to the entities it covers.

## Prepare a chunk directory

`potpie resource import` reads a directory with this layout:

```text
out/
  meta.json
  <section-slug>/0000.txt
  <section-slug>/0001.txt
```

`meta.json` describes the document and its sections:

```json
{
  "source_ref": "https://wiki.example.com/payments/oncall",
  "source_kind": "html",
  "sections": [
    {
      "slug": "rollback-procedure",
      "title": "Rolling back a bad deploy",
      "summary": "",
      "ordinal": 2,
      "chunks": [
        {"seq": 0, "label": "Preconditions and freeze checklist"},
        {"seq": 1, "label": "helm rollback steps and verification"}
      ]
    }
  ]
}
```

The import checks each field against these rules:

| Field | Rule |
| --- | --- |
| Chunk file | UTF-8 text, at most 8,000 characters. Aim for about 4,000. |
| Section | One to five chunks. More than five produces a warning. |
| `label` | Required for every chunk. At most 200 characters. |
| `title` | At most 200 characters. |
| `summary` | At most 2,000 characters. An empty summary marks the section as pending. |
| `slug` | Lowercase letters, digits, and single hyphens. Keep it the same across re-imports. |

## Import and read a document

Use these commands to import, list, read, and remove a document:

```bash
potpie resource import out/ --doc oncall-runbook --source-kind pdf
potpie resource list --doc oncall-runbook
potpie resource get potpie://res/oncall-runbook/rollback-procedure/0000@rev1
potpie resource rm oncall-runbook --confirm
```

A chunk ID has the form `potpie://res/<doc>/<section>/<seq>`. The sequence number has four digits, and an optional `@rev<N>` suffix names a revision. `resource list` and search results print chunk IDs.

If you import the same `--doc` again, the import replaces the whole document in one step. If a section's content did not change and its new `summary` is empty, the section keeps the summary from the previous import.

## Build the search index

The import command returns before the embeddings exist. The daemon creates them in the background. Use these commands to check the index or build it now:

```bash
potpie resource index status
potpie resource index build --wait
potpie resource index rebuild --confirm
```

`build --wait` embeds all pending chunks before it returns. Use it in CI or when you need search to work before the next command. `rebuild` drops the index and builds it again from the stored chunk files. It does not change the stored files.

The default index stores vectors in Qdrant. To set up Qdrant or switch to text-only search, see [Resource search index in the configuration reference](/products/potpie/reference/configuration/#resource-search-index).
