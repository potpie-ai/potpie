---
title: Resource source spans
description: "Source coordinates in parsing previews and the proposed v2 resource manifest."
---

# Resource source spans

Resource manifests without `format_version` use v1. V1 keeps the existing
Python validator, resource IDs, and revision semantics. PDF chunks store a
one-based `page` value. PPTX uses slide labels, and CSV, TSV, JSON Lines, and
XLSX use row labels. Formats with a coarser mapping use section citations.

The local `potpie_parsing.parse_path_with_spans()` preview adds PDF text-run
boxes and XLSX cell coordinates to the preview JSON where they can be mapped
to exact character ranges. Its import files use the existing v1 contract.

## Proposed v2 contract

A future receiver advertises a positive `resource_manifest_versions`
capability in its handshake. Clients can send `format_version: 2` only when
the selected receiver advertises support. An absent capability or one that
lists only v1 selects the existing import request and v1 staging. A receiver
validates the selected version before any storage or graph mutation. Operation
names in the handshake alone are insufficient to negotiate span support.

Each v2 chunk can carry ordered spans with half-open Unicode-character ranges
over the exact stored text. A location identifies a one-based page with an
optional bounding box in PDF page coordinates, a slide, a sheet with inclusive
source row numbers, or a source line range. Repeated markup added during
chunking can have no source span. Spans share the chunk's revision and are
validated and written with its metadata inside the existing import journal.
Snapshot and index rebuild operations preserve the same versioned metadata.
The resource ID remains the stable key for retrieving the chunk and its locations.

The semantic index records the winning window's start and length in the stored
chunk's coordinate space. Retrieval intersects the window with the spans on
that pinned revision and returns every intersecting location in source order.
A PDF hit across a page boundary can therefore have two page locations.
If redaction or normalization prevents a reliable offset mapping, retrieval
returns the chunk's coarser citation.

## Compatibility checks for v2

| Scenario | Expected result |
| --- | --- |
| V1 caller imports into a v2 host | Existing validation, citations, and revision behavior apply. |
| V2 caller talks to a v1 host or a managed host with no capability field | The caller sends v1 and reports the stored granularity. |
| V2 caller and host advertise v2 | Spans survive import, pinned reads, restart, snapshot restore, and index rebuild. |
| V2 window crosses two PDF pages | Both locations come from the winning chunk's pinned revision. |
| Text normalization invalidates the offset map | Retrieval returns the coarse chunk citation. |
| Invalid offsets or an unsupported manifest version | The host rejects the import before storage, indexing, or graph changes. |
