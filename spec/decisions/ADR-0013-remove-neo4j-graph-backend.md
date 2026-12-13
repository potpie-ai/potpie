---
id: ADR-0013
title: Remove The Neo4j Graph Backend
kind: decision
decision_status: accepted
owners:
  - team:potpie
initiated_by: user:dsantra
decision_makers:
  - user:dsantra
decided_at: 2026-12-13
---

# ADR-0013: Remove The Neo4j Graph Backend

## Context

The ingestion HTTP server selected its graph backend from `GRAPH_DB_BACKEND`
and defaulted to Neo4j. The local CLI and daemon already default to FalkorDB
Lite, or Ladybug where FalkorDB has no graph module. Potpie no longer uses
Neo4j, yet CI and the engine still carried its adapter, settings, and tests.
ADR-0007 requires a separate compatibility decision before the
`GRAPH_DB_BACKEND` default or persistent data visibility changes.

## Decision

The Neo4j graph backend is removed. `GRAPH_DB_BACKEND=neo4j` is an unknown
profile, so building the graph backend fails. The standalone HTTP app builds it
on its first graph request, so that request fails while liveness still passes.

With `GRAPH_DB_BACKEND` unset, the ingestion server selects `falkordb`, in
embedded Lite mode unless a server URL and server mode are configured. On
Windows and Intel macOS it selects `ladybug`, matching the CLI default.
Explicit selections are unchanged.

## Consequences

A deployment that relied on the Neo4j default reads and writes a different
store after upgrading. Its Neo4j data is not deleted, but no Potpie component
reads it. No tool migrates a Neo4j graph. To rebuild a pot, operators first
reset it through `POST /api/v1/context/reset` without `skip_ledger`, which also
clears its ingestion and reconciliation ledgers, and then re-ingest its
sources. Without the reset, the ledgers recognize the old events and nothing
reaches the new graph.
