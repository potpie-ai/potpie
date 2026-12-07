---
title: Add documents
description: Import PDFs, spreadsheets, and Markdown or HTML pages so agents can search and cite them.
sidebar:
  order: 33
---

## Overview

Potpie stores long documents, such as specs, runbooks, reports, and
spreadsheets, as **resources**: chunks of text grouped into sections. The graph
points at the chunks, and the resource index makes their text searchable
through the `docs` and `resources` families of `resolve` and `search`.

The easiest path is to ask your agent. The `potpie-resource-pdf`,
`potpie-resource-spreadsheet`, and `potpie-resource-markdown` skills teach it
to write an extraction script, import the result, write section summaries, and
link the document to what it covers:

> Import docs/oncall-runbook.pdf into Potpie.

## Chunk directory format

`potpie resource import` reads a directory:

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

| Field | Rule |
| --- | --- |
| Chunk file | UTF-8 text, at most 8,000 characters; aim for about 4,000. |
| Section | One to five chunks; more produces a warning. |
| `label` | Required for every chunk, at most 200 characters. |
| `title` | At most 200 characters. |
| `summary` | At most 2,000 characters; empty marks the section as pending. |
| `slug` | Lowercase letters, digits, and hyphens. Keep it stable across re-imports. |

## Commands

```bash
potpie resource import out/ --doc oncall-runbook --source-kind pdf
potpie resource list --doc oncall-runbook
potpie resource get potpie://res/oncall-runbook/rollback-procedure/0000@rev1
potpie resource rm oncall-runbook --confirm
```

Chunk IDs have the form `potpie://res/<doc>/<section>/<seq>`, with a
four-digit sequence number and an optional `@rev<N>` revision. `resource list`
and search results print them.

Importing the same `--doc` again replaces the document atomically. Sections
whose content did not change keep their existing summaries.

## Search index

Import returns before embeddings exist; a background worker fills them in.

```bash
potpie resource index status
potpie resource index build --wait
potpie resource index rebuild --confirm
```

`build --wait` embeds pending chunks now, which is useful in CI. `rebuild`
re-derives the index from the stored files and never loses data.

The default index uses Qdrant for vectors. To set it up or switch to text-only
search, see [Resource search index](/products/potpie/reference/configuration/#resource-search-index).
