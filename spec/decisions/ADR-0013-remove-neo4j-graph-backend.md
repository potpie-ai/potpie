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
Explicit selections of a supported profile are unchanged.

## Consequences

A deployment that relied on the Neo4j default reads and writes a different
store after upgrading. Its Neo4j data is not deleted, but no Potpie component
reads it. No tool migrates a Neo4j graph. Re-ingesting alone writes nothing,
because the ledgers recognize the old events. To rebuild, operators:

1. Unset `GRAPH_DB_BACKEND=neo4j` and `CONTEXT_ENGINE_BACKEND=neo4j`, or set
   the same supported profile in both. The CLI and daemon prefer
   `CONTEXT_ENGINE_BACKEND`, but the standalone HTTP server reads only
   `GRAPH_DB_BACKEND`, so different values send the reset and the daemon to
   different graphs. Stop and start the daemon and the standalone server; a
   running server keeps the backend it started with.
2. Keep the same `DATABASE_URL` (or `POSTGRES_URL`), so the reset reaches the
   existing ledgers. Context records written through
   `POST /api/v1/context/record` live only in the graph, with no event row,
   so neither the reset nor re-ingesting brings them back, and the server no
   longer reads the old Neo4j graph. Copy any you still need out of Neo4j
   before you switch, and record them again after step 6.
3. Stop new ingestion for each pot, let its queued events and in-flight
   batches finish, and keep ingestion stopped until step 5 passes. A batch
   still running after the reset writes to the reset graph with no ledger
   event. Then export every event row for the pot. The reset deletes every
   event row for the pot, finished or queued, even when the graph reset then
   fails. Re-ingesting backfills a bounded set of each connected source's
   items, and never restores raw episodes or events you posted to
   `/events/reconcile`, whatever `ingestion_kind` they carry:

   ```sql
   SELECT id, ingestion_kind, source_channel, source_system, event_type,
          action, source_id, source_event_id, provider, provider_host,
          repo_name, occurred_at, payload, idempotency_key, actor_user_id,
          actor_surface, actor_client_name, actor_auth_method
   FROM context_events
   WHERE pot_id = '<pot-id>'
   ORDER BY received_at;
   ```

   `source_channel` tells the rows apart: `webhook` rows came from a connected
   source's webhook, and `cli`, `mcp`, and `http` rows were submitted through
   the API. Re-ingesting does not replay each `webhook` row; it backfills a
   bounded set of the source's items (see step 6). Keep the export, and skip a
   `webhook` row only once the backfill covers it. Rows from any other channel
   came from code calling the engine directly; check `source_system` before
   you skip one.

   After step 6, submit the ones you still need again with the same `pot_id`.
   Raw episodes sent to `POST /api/v1/context/ingest` are stored with
   `ingestion_kind` `raw_episode` and `source_system` `context_engine_raw`,
   but `/events/reconcile` accepts both values from its caller, so they do not
   prove which endpoint a row came through. Replay a row through `/ingest`
   only when you know it was sent there and its `payload` holds the `name`,
   `episode_body`, `source_description`, and `reference_time` that endpoint
   takes; send its `idempotency_key` too. That endpoint takes no event ID, so
   a replayed raw episode gets a new one, and lookups by the old ID return
   404. Every other row maps field for field onto
   `POST /api/v1/context/events/reconcile`, `ingestion_kind`, `provider`,
   and `provider_host` included, except `idempotency_key`: that endpoint does
   not accept it and checks duplicates by `source_id`. Send the row's `id` as
   `event_id` so callers that kept the ID can still look the event up. That
   endpoint records every replayed row with `source_channel` `http` and no
   actor, so the original channel and `actor_*` columns survive only in your
   export. Skip rows that a connected source will deliver again.
4. Reset each pot through `POST /api/v1/context/reset` without `skip_ledger`.
   The reset policy needs an actor-scoped pot resolver; a standalone server
   allows it only with `CONTEXT_ENGINE_ALLOW_NO_AUTH=1`. Set that only for the
   maintenance window, keep `CONTEXT_ENGINE_API_KEY` set, and bind the server
   to loopback so no other client can reach it.
5. Check the reset's response, and keep ingestion stopped until it passes:
   - HTTP 200 with `ledger_rows_deleted` and `reconciliation_rows_deleted`
     passes.
   - HTTP 200 without those counts means the server had no database, and the
     ledgers still hold the old events. Fix the database URL and repeat step 4.
   - HTTP 502 with `journal_capture_active` deleted nothing. Repeat step 4 once
     the pot's graph journal capture has ended.
   - Any other HTTP 502 means the graph reset failed. If the server has a
     database, the ledgers were already cleared; repeat step 4 until it
     returns 200, and the ledger deletes then find nothing left to remove.
     Without a database the ledgers were not touched, so fix the database URL
     before repeating step 4.
6. Restart ingestion and re-ingest each pot's sources. A backfill lists only
   items updated in the last 365 days, at most 300 per list. To rebuild older
   history, raise `CONTEXT_ENGINE_BACKFILL_WINDOW_DAYS` (`0` means all
   history) and `CONTEXT_ENGINE_BACKFILL_MAX_ITEMS` for the re-ingest. A
   GitHub `one_shot_ingest` event also lists only its `count` items per kind,
   50 by default, so set `count` in its payload as high as the ceiling.
