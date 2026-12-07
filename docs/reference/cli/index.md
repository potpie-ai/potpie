---
title: CLI reference
description: Every potpie command group and command, with its purpose and main options.
sidebar:
  hidden: true
---

## Global options

Put global options before the command, as in `potpie --json status`.

| Option | Effect |
| --- | --- |
| `--json` | Print machine-readable JSON, including for errors. |
| `--verbose`, `-v` | Print full tracebacks for unexpected errors. |
| `--host local\|managed` | Run this command against one host without changing the active one. |
| `--version` | Print the Potpie, engine, and Python versions. |
| `--help` | Show help for any command or group. |

Most commands that read or write a graph accept `--pot <ref>`, where `<ref>` is
a pot name or ID, optionally qualified as `local:<ref>` or `managed:<ref>`.
Exit codes are listed in [Troubleshooting](../../troubleshooting/#errors-and-exit-codes).

## Context

| Command | Purpose |
| --- | --- |
| `potpie resolve "<task>"` | Pull bounded context for a task. Options: `--intent`, `--include`, `--mode fast\|balanced\|deep\|verify`, `--limit`. |
| `potpie search "<query>"` | Narrow lookup of a known phrase or entity. Options: `--include`, `--intent`, `--limit`. |
| `potpie record --type <type> --summary "<text>"` | Write a durable learning. Options: `--detail key=value` (repeatable), `--scope key:value`. |
| `potpie status` | Host, pot, backend, graph, and skill readiness. Options: `--intent`, `--harness`. |
| `potpie timeline recent` | Recent project events. Options: `--window`, `--since`, `--until`, `--service`, `--query`, `--limit`, `--format`. |

See [Read and record context](../../guides/using-context/) for record types and examples.

## Setup and diagnostics

| Command | Purpose |
| --- | --- |
| `potpie setup` | Idempotent first run: config, storage, backend, default pot, daemon, repository source, skills. Options: `--repo`, `--pot`, `--agent`, `--backend`, `--embeddings`, `--embedding-model`, `--daemon/--in-process`, `--dry-run`, `--yes`. |
| `potpie doctor` | Diagnose the daemon, install, backend, routing, and document index. |
| `potpie ui` | Open the graph explorer. Options: `--pot`, `--no-open`. |
| `potpie config list\|get\|set\|unset` | Read and write `config.json`. See [Configuration](../configuration/#config-keys). |
| `potpie telemetry status\|enable\|disable` | Control telemetry. See [Telemetry and privacy](../telemetry/). |

## Accounts and integrations

| Command | Purpose |
| --- | --- |
| `potpie login` | Sign in to Potpie in the browser, or store a key with `--api-key`. |
| `potpie logout` | Remove Potpie account credentials. |
| `potpie whoami` | Show the identity the current host sees. |
| `potpie auth status [--verify]` | Show integration connections; `--verify` checks each with a read-only API call. |
| `potpie github login\|logout\|repos` | GitHub, via device flow. |
| `potpie gitlab login\|logout\|ls\|repos\|select` | GitLab, via personal access token; supports several instances. |
| `potpie gitbucket login\|logout\|repos` | GitBucket, via personal access token. |
| `potpie linear login\|logout\|ls\|select` | Linear, via browser OAuth; `login --add` connects another workspace. |
| `potpie jira login\|logout\|ls\|select` | Jira, via Atlassian API token. |
| `potpie confluence login\|logout\|ls\|select` | Confluence, via Atlassian API token. |

See [Source control](../../integrations/source-control/) and [Project tools](../../integrations/project-tools/).

## Pots and sources

| Command | Purpose |
| --- | --- |
| `potpie pot list` | List pots on every configured host. Options: `--local`, `--managed`, `--archived`. |
| `potpie pot create <name>` | Create a pot. Options: `--repo`, `--use`, `--no-default`. |
| `potpie pot use <ref>` / `potpie use <ref>` | Make a pot active. Option: `--also-default-for-current-repo`. |
| `potpie pot info` | Show the resolved pot. |
| `potpie pot linked` | Show pots linked to a repository and its default. |
| `potpie pot rename <ref> <new-name>` | Rename a pot. |
| `potpie pot reset [<ref>] --confirm` | Clear a pot's graph and documents. |
| `potpie pot archive <ref> --confirm` | Clear and retire a pot. |
| `potpie pot default show\|set\|clear` | Manage a repository's default pot. Option: `--repo`. |
| `potpie pot grant\|revoke\|grants` | Share a pot on a managed host (admin only). |
| `potpie source add <kind> <location>` | Register a source without ingesting it. Kinds: `repo`, `linear`, `jira`, `confluence`, `notion`, `url`. |
| `potpie source list\|status\|remove` | List, inspect, or remove sources. |

See [Manage pots and sources](../../guides/pots-and-sources/).

## Hosts

| Command | Purpose |
| --- | --- |
| `potpie host list` | Show the local and managed hosts and which is active. |
| `potpie host set <url> --token -` | Configure a managed host; the key is read from stdin. Options: `--no-check`, `--allow-insecure`. |
| `potpie host use local\|managed` | Make a host active. |
| `potpie host clear` | Forget the managed host. |

See [Use a managed host and share a pot](../../guides/managed-hosts/).

## Skills

| Command | Purpose |
| --- | --- |
| `potpie skills list` | List available skills. |
| `potpie skills install [<id>]` | Install the bundle, or one skill. |
| `potpie skills update [<id>]` | Update installed skills. |
| `potpie skills remove [<id>\|--all]` | Remove skills. |
| `potpie skills status` | Show installed, missing, outdated, drifted, and disabled skills. |

All skills commands take `--agent claude|codex|cursor|opencode` (default
`claude`), `--scope global|project` (default `global`), and `--path`. See
[Coding agents](../../integrations/coding-agents/).

## Documents

| Command | Purpose |
| --- | --- |
| `potpie resource import <dir> --doc <slug>` | Import a chunk directory as one document. Options: `--source-ref`, `--source-kind`. |
| `potpie resource list --doc <slug>` | List a document's sections and chunk IDs. |
| `potpie resource get <id>...` | Read chunk text by ID. Option: `--with-neighbors`. |
| `potpie resource rm <slug> --confirm` | Remove a document. |
| `potpie resource index status\|build\|rebuild` | Inspect, fill, or rebuild the search index. |

See [Add documents](../../guides/documents/).

## Daemon and backend

| Command | Purpose |
| --- | --- |
| `potpie daemon start\|stop\|restart` | Control the local daemon. |
| `potpie daemon status` | Exit `0` when the daemon answers, `2` otherwise. |
| `potpie daemon logs` | Show the daemon log. Options: `--tail`, `--follow`, `--since`. |
| `potpie backend list\|status\|doctor` | Show graph backend profiles and health. |

See [Configuration](../configuration/#graph-backends) for backend profiles.

## Graph workbench

Lower-level commands that skills use to read and write the graph directly.

| Command | Purpose |
| --- | --- |
| `potpie graph catalog` | Discover the graph contract: views, mutation operations, and ontology. |
| `potpie graph describe [<subgraph>]` | Describe a subgraph or view. |
| `potpie graph status` | Graph counts and readiness for a pot. |
| `potpie graph read --subgraph <s> --view <v>` | Read a named view, with filters for query, scope, repo, and time. |
| `potpie graph neighborhood --entity <key>` | Show the facts around one entity. |
| `potpie graph search-entities <query>` | Find existing entities before a write. |
| `potpie graph mutation-template` | Print a mutation skeleton for `propose`. |
| `potpie graph propose` | Validate a mutation plan from `--file` or stdin. |
| `potpie graph commit [<plan-id>]` | Commit a proposed plan. Option: `--verify`. |
| `potpie graph bulk apply` | Apply a large mutation set in chunks. |
| `potpie graph history` | Show change history for an entity, claim, or plan. |
| `potpie graph commits` / `commit-show <id>` | List commits or show one. |
| `potpie graph revert <id>` / `rollback` | Preview undoing changes; apply with `apply-preview <id>`. |
| `potpie graph inbox ...` | Pending graph work: `add`, `list`, `show`, `claim`, `mark-applied`, `mark-rejected`, `close`. |
| `potpie graph quality ...` | Read-only reports: `summary`, `duplicate-candidates`, `stale-facts`, `conflicting-claims`, `orphan-entities`, `low-confidence`, and more. |
| `potpie graph export <file>` / `import <file>` | Back up or restore a pot snapshot. |
| `potpie graph repair` | Rebuild derived graph indexes. |
| `potpie graph nudge` | Decide whether to inject context or prompt a write for a session event. |

## Event Ledger

| Command | Purpose |
| --- | --- |
| `potpie ledger use managed\|self-hosted [<url>]` | Bind an Event Ledger to the local graph. |
| `potpie ledger status\|disconnect` | Show or clear the binding. |
| `potpie ledger query` | Read ledger event history. |
| `potpie ledger pull --source <id>` | Pull events from a ledger source. |
| `potpie ledger sources list` | List ledger source connectors. |

`potpie cloud` commands are listed under "Coming soon" in `potpie --help` and
are still in development.
