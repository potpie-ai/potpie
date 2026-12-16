---
title: CLI reference
description: Every potpie command group and command, with its purpose and main options.
sidebar:
  order: 70
---

Run `potpie <command> --help` for the full option list of any command.

## Global options

Put global options before the command, as in `potpie --json status`.

| Option | Effect |
| --- | --- |
| `--json` | Print machine-readable JSON, including for errors. |
| `--verbose`, `-v` | Print full tracebacks for errors. |
| `--host local\|managed` | Run this command against one host without changing the active host. |
| `--version` | Print the Potpie, engine, and Python versions, then exit. |
| `--help` | Show help for any command or group. |

Most commands that read or write a graph accept `--pot <ref>`. A `<ref>` is a
pot name or ID. You can qualify it as `local:<ref>` or `managed:<ref>`.
For exit codes, see [Exit codes](#exit-codes).

## Context

| Command | Purpose |
| --- | --- |
| `potpie resolve "<task>"` | Get bounded context for a task. Options: `--intent`, `--include`, `--mode fast\|balanced\|deep\|verify` (default `fast`), `--limit` (default `12`). |
| `potpie search "<query>"` | Look up a known phrase or entity. Options: `--include`, `--intent`, `--scope key:value`, `--limit` (default `12`), `--profile`, `--profile-plan N`. See [Profile a search](#profile-a-search). |
| `potpie record --type <type> --summary "<text>"` | Write a record. Options: `--detail key=value` (repeatable), `--scope key:value`. |
| `potpie status` | Show host, pot, backend, and skill readiness. Options: `--intent` (default `feature`), `--harness` (default `claude`). |
| `potpie timeline recent` | List recent project events. Options: `--window`, `--since`, `--until`, `--service`, `--query`, `--query-threshold`, `--limit`, `--format`, `--detail`, `--relations`. |

For record types, evidence families, and intents, see
[Records, families, and intents](/products/potpie/reference/records-and-families/).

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

The statement count covers instrumented retrieval calls (FalkorDB,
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
- **Other reads:** no native plan is collected for Ladybug or a Qdrant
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

## Setup and diagnostics

| Command | Purpose |
| --- | --- |
| `potpie setup` | Provision config, storage, backend, default pot, daemon, repository source, and skills. Safe to run again. Options: `--repo` (default `.`), `--pot` (default `default`), `--agent` (default `claude`), `--backend`, `--embeddings`, `--embedding-model`, `--daemon/--in-process`, `--dry-run`, `--yes`. |
| `potpie doctor` | Diagnose the daemon, CLI install, backend, Event Ledger, repository default pot, and document index. |
| `potpie ui` | Open the graph explorer. Options: `--pot`, `--no-open`. |
| `potpie config list\|get\|set\|unset\|explain` | Read and write `config.json` and per-pot settings (`--pot`), and explain where a value comes from. See [Config keys in the configuration reference](/products/potpie/reference/configuration/#config-keys). |
| `potpie telemetry status\|enable\|disable` | Show or change the telemetry setting. See [Telemetry and privacy](/products/potpie/reference/telemetry/). |

## Accounts and integrations

| Command | Purpose |
| --- | --- |
| `potpie login` | Sign in to Potpie in the browser. Options: `--api-key` stores a key instead, `--url` sets the API URL for that key. |
| `potpie logout` | Remove Potpie account credentials. |
| `potpie whoami` | Show the identity that the current host sees. |
| `potpie auth status` | Show integration connections. Option: `--verify` makes a read-only API call to each connected provider. |
| `potpie github login\|logout\|repos` | GitHub, with the device flow. |
| `potpie gitlab login\|logout\|ls\|repos\|select` | GitLab, with a personal access token. Supports several instances. Options: `--instance`, `--token` (login), `--project` (select). |
| `potpie gitbucket login\|logout\|repos` | GitBucket, with a personal access token. Options: `--host`, `--token` (login). |
| `potpie linear login\|logout\|ls\|select` | Linear, with browser OAuth. Options: `--add` (login), `--org`, `--key` (select). |
| `potpie jira login\|logout\|ls\|select` | Jira, with an Atlassian API token. Options: `--email`, `--api-token`, `--site-subdomain` (login), `--key` (select). |
| `potpie confluence login\|logout\|ls\|select` | Confluence, with an Atlassian API token. Options: `--email`, `--api-token`, `--site-subdomain` (login), `--key` (select). |

The `gitlab`, `gitbucket`, `linear`, `jira`, and `confluence` `login` commands also accept `--force` to sign in again. See
[Source control](/products/potpie/integrations/source-control/) and
[Project tools](/products/potpie/integrations/project-tools/).

## Pots and sources

| Command | Purpose |
| --- | --- |
| `potpie pot list` | List pots on every configured host. Options: `--local`, `--managed`, `--all`, `--archived`. |
| `potpie pot create <name>` | Create a pot. Options: `--repo`, `--use`, `--no-default`. |
| `potpie pot use <ref>` | Make a pot active. Option: `--also-default-for-current-repo`. |
| `potpie use <ref>` | Same as `pot use`. Options: `--local`, `--managed`, `--also-default-for-current-repo`. |
| `potpie pot info` | Show the resolved pot. |
| `potpie pot linked` | Show pots linked to a repository and its default pot. Options: `--repo`, `--summary`. |
| `potpie pot rename <ref> <new-name>` | Rename a pot. |
| `potpie pot reset <ref> --confirm` | Clear a pot's graph and documents. The pot must be named. |
| `potpie pot archive <ref> --confirm` | Clear a pot and retire it. |
| `potpie pot default show\|set <ref>\|clear` | Manage a repository's default pot. Options: `--repo`, `--with-candidates` (show). |
| `potpie pot grant <ref> <actor-id>` | Give an actor access to a pot on a managed host. Option: `--role reader\|writer\|admin` (default `writer`). Requires admin. |
| `potpie pot revoke <ref> <actor-id>` | Remove an actor's access to a pot on a managed host. Requires admin. |
| `potpie pot grants <ref>` | List who can access a pot on a managed host. Requires admin. |
| `potpie source add <kind> <location>` | Register a source without reading it. Kinds: `repo`, `linear`, `jira`, `confluence`, `notion`, `url`. Options: `--name`, `--default/--no-default` (repo only). |
| `potpie source list` | List the sources in a pot. |
| `potpie source status [<source-id>]` | Show the status of every source, or one source. |
| `potpie source remove <source-id>` | Remove a source. |

The kinds `github`, `gitlab`, and `gitbucket` register as `repo`. See
[Manage pots and sources](/products/potpie/guides/pots-and-sources/).

## Hosts

| Command | Purpose |
| --- | --- |
| `potpie host list` | Show the local and managed hosts and which one is active. |
| `potpie host set <url> --token -` | Configure a managed host. `--token -` reads the API key from standard input. Options: `--no-check`, `--allow-insecure`. |
| `potpie host use local\|managed` | Make a host active. |
| `potpie host clear` | Remove the managed host. The CLI uses the local daemon. |

See [Use a managed host and share a pot](/products/potpie/guides/managed-hosts/).

## Skills

| Command | Purpose |
| --- | --- |
| `potpie skills list` | List the packaged skills and which ones are installed. |
| `potpie skills install [<id>]` | Install the bundle, or one skill. |
| `potpie skills update [<id>\|--all]` | Update installed skills. |
| `potpie skills remove <id>\|--all` | Remove one skill, or every Potpie skill. |
| `potpie skills status` | Show installed, missing, outdated, drifted, and disabled skills. |
| `potpie skills add <source>` | Validate an external skill source. Registration is not implemented, so a valid source returns a not-implemented error. |

Every skills command except `add` accepts `--agent claude|codex|cursor|opencode`
(default `claude`), `--scope global|project` (default `global`), and `--path`.
See [Coding agents](/products/potpie/integrations/coding-agents/).

## Documents

| Command | Purpose |
| --- | --- |
| `potpie resource discover [<dir>]` | List candidate documents in a local workspace. Option: `--limit` (default `200`). |
| `potpie resource parse <file> --out <dir>` | Prepare a chunk directory from a local document for review and summaries. Option: `--allow-degraded`. |
| `potpie resource import <file-or-dir> --doc <slug>` | Import a local document or a chunk directory as one document. Options: `--source-ref`, `--source-kind`, `--allow-degraded`. |
| `potpie resource list --doc <slug>` | List a document's sections and chunk IDs. Options: `--section`, `--limit`, `--full`. |
| `potpie resource get <id>...` | Read chunk text by ID. Options: `--with-neighbors`, `--full`. |
| `potpie resource rm <slug> --confirm` | Remove a document. |
| `potpie resource index status` | Show the index profile, counts, and pending embeddings. |
| `potpie resource index build` | Embed pending chunks now. Options: `--doc`, `--wait`. |
| `potpie resource index rebuild --confirm` | Drop the index and rebuild it from stored files. Option: `--doc`. |

See [Add documents](/products/potpie/guides/documents/).

## Code

| Command | Purpose |
| --- | --- |
| `potpie code outline <file>` | List definitions and their source line ranges in a file. |
| `potpie code symbols <query>` | Find definitions by name in a workspace. Options: `--root`, `--limit` (default `20`). |
| `potpie code search <query>` | Search workspace text, or paths with `--paths`, using the local lexical index. Options: `--root`, `--limit` (default `20`). |

## Daemon and backend

| Command | Purpose |
| --- | --- |
| `potpie daemon start\|stop\|restart` | Control the local daemon. |
| `potpie daemon status` | Exit `0` when the daemon is ready and compatible with this CLI, `2` otherwise. A daemon from another version reports `stale: true` and exits `2` (`daemon_incompatible`) when incompatible. Commands start a missing daemon and replace an incompatible one from an older version. Run `potpie daemon restart` to replace any other. |
| `potpie daemon logs` | Show the end of the daemon log. Options: `--tail` (default `200`), `--follow`, `--since`. |
| `potpie backend list` | List graph backend profiles. `*` marks the active profile. |
| `potpie backend status` | Show the active profile and its capabilities. |
| `potpie backend doctor` | Check backend readiness for the active pot. |
| `potpie backend use <profile>` | Print the `CONTEXT_ENGINE_BACKEND` setting for a profile. It doesn't save the choice. |

See [Graph backends in the configuration reference](/products/potpie/reference/configuration/#graph-backends).

## Graph workbench

Skills use these commands to read and write the graph directly.

| Command | Purpose |
| --- | --- |
| `potpie graph catalog` | Show the graph contract: versions, views, mutation operations, and ontology. |
| `potpie graph describe <subgraph>` | Describe a subgraph or view. Options: `--view`, `--examples`. |
| `potpie graph status` | Show graph counts and readiness for a pot. |
| `potpie graph read --subgraph <s> --view <v>` | Read a named view. Filters include `--query`, `--scope`, `--repo`, `--since`, `--until`, and `--window`. |
| `potpie graph neighborhood --entity <key>` | Show the facts around one entity. |
| `potpie graph search-entities <query>` | Find existing entities and claims before a write. |
| `potpie graph mutation-template` | Print a mutation skeleton for `propose`. Option: `--kind`. |
| `potpie graph propose` | Validate a mutation plan from `--file` or standard input. |
| `potpie graph commit <plan-id>` | Commit a proposed plan. Option: `--verify`. |
| `potpie graph bulk apply --file <file>` | Apply many mutations in propose and commit chunks. |
| `potpie graph history` | Show change history for an entity, claim, subgraph, plan, or mutation. |
| `potpie graph commits` | List commits. |
| `potpie graph commit-show <commit-id>` | Show one commit. |
| `potpie graph revert <commit-id> --expected-head <id> --preview` | Preview a revert of one commit. |
| `potpie graph rollback --to <commit-id> --expected-head <id> --preview` | Preview a rollback of every commit after the target. |
| `potpie graph apply-preview <preview-id>` | Apply a revert or rollback preview. Option: `--yes`. See [Confirm destructive commands](#confirm-destructive-commands). |
| `potpie graph journal-status` | Show change journal coverage and limits. |
| `potpie graph disable-rollback` | Turn off rollback and keep the change journal. Admin only. |
| `potpie graph rebuild-commits` | Rebuild the commit listing index. Admin only. |
| `potpie graph inbox add\|list\|show\|claim\|mark-applied\|mark-rejected\|close` | Manage pending graph work. |
| `potpie graph quality <report>` | Read-only reports: `summary`, `duplicate-candidates`, `stale-facts`, `conflicting-claims`, `orphan-entities`, `low-confidence`, `entity-label-drift`, `projection-drift`. |
| `potpie graph export <file>` | Write a pot snapshot. Options: `--overwrite`, `--graph-only`. `--overwrite` replaces a folder only when it is empty or holds just an earlier snapshot. |
| `potpie graph import <file>` | Merge a snapshot into a pot. Options: `--graph-only`, `--mutation-id`, `--yes`. See [Confirm destructive commands](#confirm-destructive-commands). |
| `potpie graph repair` | Rebuild derived graph data. Options: `--semantic-index`, `--entity-summaries`, `--entity-labels`, `--all`, `--yes`. |
| `potpie graph nudge --event <event> --session <id>` | Decide whether to inject context, prompt a write, or do nothing for a session event. |

## Event Ledger

| Command | Purpose |
| --- | --- |
| `potpie ledger use managed\|self-hosted [<url>]` | Bind an Event Ledger to the local graph. A self-hosted ledger needs `<url>`. Option: `--org`. |
| `potpie ledger status` | Show the binding. |
| `potpie ledger disconnect` | Clear the binding. |
| `potpie ledger query` | Read ledger event history without advancing the cursor. Options: `--source`, `--type`, `--since`, `--until`, `--limit`. |
| `potpie ledger pull --source <id>` | Pull events from a ledger source. |
| `potpie ledger sources list` | List ledger source connectors. |

## Confirm destructive commands

These commands change or remove data. `pot reset`, `pot archive`, and
`resource rm` take `--confirm`. `graph apply-preview`, `graph import`, and
`graph repair` take `--yes`. Without that flag, a command asks for confirmation
only in human output mode when standard input is a terminal. With `--json`, or
when standard input is not a terminal, the command fails with
`destructive_confirmation_required` and exits `1`. In scripts and CI, pass the
flag. An empty `--pot`, such as `--pot "$POT"` with `$POT` unset, fails
instead of using the active pot.

## Exit codes

Every `potpie` command exits with one of these codes:

| Code | Meaning |
| --- | --- |
| `0` | Success. |
| `1` | Validation error, such as a bad argument, an unknown pot, or malformed input. |
| `2` | Unavailable. The daemon, backend, or host cannot serve the request, or the host does not implement the capability. |
| `3` | Degraded. The command finished, but some steps failed, for example a step of `potpie setup`. |
| `4` | Authentication is required or the host rejected the credentials. |

Usage errors are the exception. Without `--json`, an unknown command, an
unknown option, or a bad argument value prints the usage message and exits
`2`. With `--json`, the same error is reported as `usage_error` and exits `1`.

## JSON errors

With `--json`, an error is a JSON object with the keys `code`, `message`, `detail`, and `recommended_next_action`:

```json
{"code": "pot_not_found", "message": "No pot matching 'nosuchpot'.", "detail": null, "recommended_next_action": "run 'potpie pot list'"}
```

## Cloud

`potpie --help` lists `potpie cloud` under "Coming soon". The `cloud login`,
`cloud status`, `cloud push`, `cloud pull`, and `cloud skills sync` commands are
in development.
