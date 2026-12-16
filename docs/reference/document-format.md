---
title: Document import format
description: The chunk directory layout, meta.json fields, size limits, and chunk ID format that potpie resource import reads.
sidebar:
  order: 73
---

`potpie resource import <dir>` reads a chunk directory. For the import steps, see [Add documents](/products/potpie/guides/documents/).

## Directory layout

```text
out/
  meta.json
  <section-slug>/0000.txt
  <section-slug>/0001.txt
```

Each section has one directory, named by its slug. Each chunk is one text file in that directory, named by its four-digit sequence number.

## meta.json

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
      "content_hash": "sha256:4f1c9e",
      "chunks": [
        {"seq": 0, "label": "Preconditions and freeze checklist"},
        {"seq": 1, "label": "helm rollback steps and verification"}
      ]
    }
  ]
}
```

## Field rules

| Field | Rule |
| --- | --- |
| Chunk file | UTF-8 text, at most 8,000 characters. Aim for about 4,000. |
| Section | Aim for one to five chunks. A section with no chunks or more than five chunks produces a warning. The import still accepts it. |
| `label` | Required for every chunk. At most 200 characters. |
| `title` | At most 200 characters. |
| `summary` | At most 2,000 characters. An empty summary marks the section as pending. |
| `content_hash` | Optional. At most 200 characters. A hash of the section text that the import compares across re-imports. |
| `slug` | Lowercase letters, digits, and hyphens. It must start and end with a letter or digit. Keep it the same across re-imports. |

## Chunk IDs

A chunk ID has the form `potpie://res/<doc>/<section>/<seq>`, for example `potpie://res/oncall-runbook/rollback-procedure/0000@rev1`. The sequence number has four digits. An optional `@rev<N>` suffix names a revision. `potpie resource list` and search results print chunk IDs.

## Re-import behavior

An import with an existing `--doc` slug replaces the whole document in one step. A section keeps the summary from the previous import when its `content_hash` is not empty, matches the previous import, and its new `summary` is empty. Without a `content_hash`, the import treats the section as changed.
