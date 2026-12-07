---
title: CLI reference
description: Main Potpie CLI commands and examples.
---

## Basic CLI user checklist

The main CLI commands are:

| Command | Purpose |
| --- | --- |
| `potpie setup` | Run first-time local setup for config, daemon, default pot, and agent skills. |
| `potpie login` | Sign in to Potpie for account-backed and managed features. |
| `potpie github login` / `potpie linear login` | Connect source integrations you want agents to use. |
| `potpie status` | Show context readiness for the active pot, including daemon, graph, and skill checks. |
| `potpie auth status` | Show configured integration auth status. |
| `potpie auth status --verify` | Verify integration credentials with lightweight API checks. |
| `potpie doctor` | Run local diagnostics for daemon, backend capabilities, and skill drift. |
| `potpie source add repo .` | Register the current repo as a source for the resolved pot. |
| `potpie pot list` / `potpie pot use {id-or-name}` | List pots and choose the active workspace. |
| `potpie resolve "{task}"` | Get the context an agent should read before starting a task. |
| `potpie search "{query}"` | Look up a specific file, workflow, bug, decision, or convention. |
| `potpie record --type {type} --summary "{summary}"` | Save a project decision, fix, or preference. |
| `potpie graph ...` | Use lower-level graph reads, quality checks, proposals, and commits. |
| `potpie ui` | Open the graph explorer served by the local daemon (`--pot managed:{id}` for a managed host). |
| `potpie host set {url} --token -` | Point the CLI at a managed context-graph host; the API key is read from stdin. |
| `potpie host use local` / `potpie host use managed` | Choose which host commands talk to by default. |
| `potpie host list` / `potpie host clear` | Show the configured hosts, or forget the managed one. |
| `potpie --host managed {command}` | Run one command against a host without changing the active one. |
| `potpie skills install --agent {agent}` | Install or refresh Potpie guidance for an agent harness. |

Examples:

```bash
potpie setup --repo . --agent claude
potpie github login
potpie auth status
potpie status
potpie source add repo .
potpie resolve "what should I know before working in this repository?"
potpie search "authentication flow"
potpie record --type decision --summary "Prefer the Potpie CLI for graph work"
```

To search passages in one document, use `potpie search "phrase" --include resources --scope doc:alpha`.
Document scope requires `--include resources` alone because the summary reader does not support it.

### Profile a search

```bash
potpie search "checkout dependencies" --profile
potpie --json search "checkout dependencies" --include infra_topology --scope service:checkout --profile
```

`--profile` runs the normal search once. The first example shows which readers ran;
the service scope in the second makes topology walk outgoing and incoming edges.
Each hop reports its starting frontier, new edges, duplicates, and next frontier.
Compare a statement's `rows_returned` with its parent lookup's `rows_after_filter`
and `rows_kept` (after the limit). These are records delivered, not disk reads.

In JSON, `metadata.search_profile` has a schema `version`, engine wall time,
ordered `spans` linked by `id`/`parent_id`, and parameterized `templates` keyed
by each statement's `template_id`. `start_ms` is relative to the search start.
Statement `duration_ms` includes the driver fetching results; `db_ms` is nested
server-reported time when the driver supplies a positive measurement. Do not
sum parent and child times. Compare a lookup's requested `filters` with its
Cypher statement's `bindings`. Only non-null inputs referenced by the query
appear. The marker `true` means a scalar was supplied, even if its value was
`false`. A number gives the list length. This can show that a filter ran in
Python rather than in the database. The trace includes retrieval modes and
fallback reasons, not bound values, embeddings or result text. The **rest of
the search response still contains evidence**.

The statement count covers instrumented retrieval calls (FalkorDB, Neo4j,
Ladybug snapshot reads, SQLite passage reads and Qdrant search pages), not
connection setup, health checks, or transactions. In-memory lookups aren't DB
statements; custom adapters that don't instrument their calls won't report
them. Ladybug snapshot spans omit row counts because a snapshot can span
multiple pots. At most 128 spans are retained; `dropped_spans` reports truncation
and `statement_count` still includes later calls. The profile is returned to the
caller separately from the evidence byte budget. It isn't persisted. Plain
`--profile` does not run `EXPLAIN` or replay a query.

To inspect one expensive read, find its `#N` in the profile, then repeat the
**same search and options** with `--profile-plan N` (which implies `--profile`):

```bash
potpie search "checkout dependencies" --include infra_topology --scope service:checkout --profile
potpie search "checkout dependencies" --include infra_topology --scope service:checkout --profile-plan 5
```

`5` means the **fifth retrieval statement in this invocation**, not span ID 5
or all uses of the fifth query template. The number can change with the data,
reader or fallback path. Verify the selected operation and its parent in the
returned trace. The diagnostic runs **after** the answer and search timings are
final. Its own `duration_ms` is extra latency, outside the search wall time and
statement count.

- **FalkorDB / FalkorDBLite:** `GRAPH.PROFILE` **executes the selected read again**
  with its original parameters. The operator tree shows records produced and DB
  time per operator (`kind: replayed_actual`). For example, compare traversal
  rows with filter output to see work hidden by a small result set. These are
  replay measurements, not disk reads or timings from the original query;
  caches and concurrent writes can affect them. A costly read can be costly twice.
- **SQLite passage index (including the SQLite part of hybrid search):**
  `EXPLAIN QUERY PLAN` shows access paths such as a virtual-table scan, primary-key
  lookup or temporary sort (`kind: estimated`). It does not execute the read
  again and has no actual operator row counts or timings.
- **Other reads:** no native plan is collected for Neo4j, Ladybug or a Qdrant
  search page. The standard managed-host policy refuses `--profile-plan`:
  DB operators can count rows before a pot filter. Use ordinary `--profile` there.

JSON adds `metadata.search_profile.db_plan` only on request. `statement_number`
is one-based; `span_id` links to the retained statement. An `ok` plan contains
up to 64 operators in tree order (`depth`; `truncated` if more were omitted).
Unknown operator labels are generalized; raw plan text, arguments and bound
values are never returned in the profile. `not_found` means the statement did
not run; `not_retained` means its detail exceeded the trace budget. An
unsupported read, failed read, or failed diagnostic reports `unsupported`,
`statement_failed`, or `unavailable` without dropping the local search answer.

### Managed hosts

A managed host serves the same commands from a hosted graph. Pot refs can name
their host (`managed:{id}`, `local:{id}`); a bare ref is looked up on the active
host only.

```bash
printf '%s\n' "$KEY" | potpie host set https://your-host.example --token -
potpie host use managed
potpie pot list --managed
potpie pot use managed:{id} --also-default-for-current-repo
potpie resolve "what changed in the payment flow?"
potpie --host local status
```

`potpie pot grant`, `revoke` and `grants` share a managed pot with other
people; the local host is single-user. Setup, skills, the daemon and
integration logins always stay on your machine.

See the [docs](https://docs.potpie.ai) for the full command reference and more examples.
