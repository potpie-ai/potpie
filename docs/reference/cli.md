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
| `--verbose`, `-v` | Print more details. |
| `--host local\|managed` | Run this command against one host without changing the active host. |
| `--home <dir>` | Use another Potpie home directory for this command. |
| `--version` | Print the version, then exit. |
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

`--profile` adds a trace of the search to the answer, and `--profile-plan N` adds the plan of one of its statements. A managed host can support them. The local daemon does not trace its searches, and answers with `profile_unavailable` and exit code `2`.

## Setup and diagnostics

| Command | Purpose |
| --- | --- |
| `potpie setup` | Prepare the settings, embedding model, pot, daemon, repository source, and skills, and convert the data of a Python release. Asks nothing, and is safe to run again. Options: `--repo` (default `.`), `--pot`, `--agent` (default `claude`), `--embeddings auto\|onnx\|local\|none`, `--embedding-model`, `--in-process`, `--dry-run`, `--reader`, `--restore-backup`. |
| `potpie doctor` | Diagnose the daemon, graph storage, active pot, repository default pot, and document parser. |
| `potpie ui` | Open the graph explorer. Options: `--pot`, `--no-open`. |
| `potpie config list\|get\|set\|unset\|explain` | Read and write `config.json` and per-pot settings (`--pot`), and explain where a value comes from. See [Config keys in the configuration reference](/products/potpie/reference/configuration/#config-keys). |
| `potpie telemetry status\|enable\|disable` | Show or change the telemetry setting. See [Telemetry and privacy](/products/potpie/reference/telemetry/). |

## Accounts and integrations

| Command | Purpose |
| --- | --- |
| `potpie login` | Sign in to Potpie by approving this terminal in the browser. Your hosted pots then appear in `potpie pot list` next to local ones, and the current pot stays the same. Options: `--url` sets the Potpie address, `--no-browser` prints the code to approve from another device, `--api-key` stores a key instead. `potpie logout` ends the session or revokes the key where it was issued. |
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
| `potpie daemon status` | Exit `0` when the daemon is ready, `2` otherwise. |
| `potpie daemon logs` | Show the end of the daemon log. Options: `--tail` (default `200`), `--follow`, `--since`. |
| `potpie backend list` | Show the graph storage profiles and the active one. |
| `potpie backend status` | Show whether the graph storage is ready. |
| `potpie backend doctor` | Check backend readiness for the active pot. |
| `potpie backend use <profile>` | Save the graph storage profile. The only one is `lmdb`. |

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
| `potpie graph disable-rollback` | Turn off rollback for good and keep the change journal. Asks first, unless you pass `--yes`. Admin only. |
| `potpie graph rebuild-commits` | Rebuild the commit listing index. Admin only. |
| `potpie graph inbox add\|list\|show\|claim\|mark-applied\|mark-rejected\|close` | Manage pending graph work. |
| `potpie graph quality <report>` | Read-only reports: `summary`, `duplicate-candidates`, `stale-facts`, `conflicting-claims`, `orphan-entities`, `low-confidence`, `entity-label-drift`, `projection-drift`. |
| `potpie graph export <file>` | Write a pot snapshot to a JSON file. Options: `--overwrite`, `--graph-only`. |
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

An unknown command, an unknown option, or a bad argument value prints the usage
message and exits `1`.

## JSON errors

With `--json`, an error is a JSON object with the keys `code`, `message`, `detail`, and `recommended_next_action`:

```json
{"code": "pot_not_found", "message": "No pot matching 'nosuchpot'.", "detail": null, "recommended_next_action": "run 'potpie pot list'"}
```
