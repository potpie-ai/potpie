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
| `--verbose`, `-v` | Accepted for compatibility. The native CLI does not change the output. |
| `--pot <ref>` | Select a pot for a command that uses one. |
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
| `potpie status` | Show host, pot, backend, and skill readiness. `--harness` defaults to `claude`. `--intent` has no effect. For credentials, use `potpie auth status --verify`. |
| `potpie timeline recent` | List recent project events. Options: `--window`, `--since`, `--until`, `--service`, `--query`, `--query-threshold`, `--limit`, `--format`, `--detail`, `--relations`. |

For `search` and `resolve`, `--code` adds matches from the registered checkout. `--no-code` skips the checkout. For record types, evidence families, and intents, see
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
| `potpie ui` | Open the local graph explorer. Options: `--pot`, `--open` (default), `--no-open`. |
| `potpie config list` | List saved settings and known keys. |
| `potpie config get <key>` | Show a stored value. |
| `potpie config set <key> <value>` | Save a [configuration value](/products/potpie/reference/configuration/#config-keys). |
| `potpie config unset <key>` | Remove a stored value. |
| `potpie config explain <key>` | Show the resolved value and its source. Add `--pot <ref>` to include a local pot's settings. |
| `potpie telemetry status\|enable\|disable` | Show or change the telemetry setting. See [Telemetry and privacy](/products/potpie/reference/telemetry/). |

Setup starts the daemon by default (`--daemon`). `--in-process` skips startup until a command needs the daemon. `--backend` accepts `lmdb`. `--scan` and `--yes` have no effect. See [Upgrading a Python home](/products/potpie/installation/#move-from-a-python-release) for `--reader` and `--restore-backup`.

## Accounts and integrations

| Command | Purpose |
| --- | --- |
| `potpie login` | Sign in to Potpie in the browser. Options: `--api-key` stores a key instead, `--url` sets the API URL for that key. `potpie logout` revokes the key at that URL. |
| `potpie logout` | Remove Potpie account credentials. |
| `potpie whoami` | Show the identity that the current host sees. |
| `potpie auth status` | Show integration connections. Option: `--verify` makes a read-only API call to each connected provider. |
| `potpie github login\|logout\|repos` | GitHub, with the device flow. |
| `potpie gitlab login\|logout\|ls\|repos\|select` | GitLab, with a personal access token. Supports several instances. Options: `--instance`, `--token` (login), `--project` (select). |
| `potpie gitbucket login\|logout\|repos` | GitBucket, with a personal access token. Options: `--host`, `--token` (login). |
| `potpie linear login\|logout\|ls\|select` | Linear, with browser OAuth. Options: `--add` (login), `--org`, `--key` (select). |
| `potpie jira login\|logout\|ls\|select` | Jira, with an Atlassian API token. Options: `--email`, `--api-token`, `--site-subdomain` (login), `--key` (select). |
| `potpie confluence login\|logout\|ls\|select` | Confluence, with an Atlassian API token. Options: `--email`, `--api-token`, `--site-subdomain` (login), `--key` (select). |

`ls` lists instances, workspaces, projects, or spaces. `select` fetches issues, merge requests, or pages without registering a source. `repos` lists repositories. Use `--limit` on GitLab `repos` and `select`, GitBucket `repos`, and Linear, Jira, or Confluence `ls` and `select`.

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
| `potpie host set <url> --token -` | Configure a managed host. `--token -` reads the API key from standard input. Options: `--check` (default), `--no-check`, `--allow-insecure`. |
| `potpie host use local\|managed` | Make a host active. |
| `potpie host clear` | Forget the saved managed endpoint and token. Use `potpie host use local` to switch hosts. |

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
| `potpie resource status` | Show document storage readiness, location, and document count. |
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

### Run the daemon in the foreground

`potpie-daemon` serves one home until you interrupt it. Stop any daemon for that home with `potpie daemon stop` first. Use the same home for the CLI and daemon.

| Option | Effect |
| --- | --- |
| `--home <dir>` | Override `CONTEXT_ENGINE_HOME` and the default `~/.potpie`. |
| `--tcp 127.0.0.1:0` | Use a loopback TCP port instead of a Unix socket. Port `0` lets the OS choose. |
| `--ui-port <port>` | Set the local explorer port. The default is `0`. |
| `--ui-dist <dir>` | Serve built explorer files from this directory instead of `ui` beside the executable. |
| `--durability strict\|bulk` | Select LMDB durability. Keep `strict` (default) for normal writes. |

## Graph workbench

Skills use these commands to read and write the graph directly.

| Command | Purpose |
| --- | --- |
| `potpie graph catalog` | List views, mutation operations, and entity types. Use `--profile read` for reads, `--task` to rank views, or `--subgraph` to filter. |
| `potpie graph describe <subgraph>` | Describe a subgraph or view. Options: `--view`, `--examples`. |
| `potpie graph status` | Show graph counts and readiness for a pot. |
| `potpie graph read --subgraph <s> --view <v>` | Read a named view. Filters include `--query`, `--scope`, `--repo`, `--since`, `--until`, and `--window`. |
| `potpie graph neighborhood --entity <key>` | Follow claims up to `--depth` steps (default `2`). Filter by `--predicate` or `--direction in\|out\|both`. |
| `potpie graph search-entities <query>` | Find keys by name. Use `--type`, `--scope`, or `--source-ref` to filter and `--supporting-claims N` to include evidence. |
| `potpie graph mutation-template` | Print a mutation skeleton for `propose`. Option: `--kind`. |
| `potpie graph propose` | Validate JSON from `--file` or standard input and store a plan. `--ttl` defaults to `1h`. |
| `potpie graph commit <plan-id>` | Apply a stored plan. `--approved-by` names the reviewer. `--verify` reads the changes back. `--recover-stale` is the default. Use `--no-recover-stale` to disable recovery. |
| `potpie graph bulk apply` | Read JSON or newline-delimited JSON from `--file` or standard input. Commit up to `--chunk-size` operations per chunk (default `100`). `--dry-run` checks without committing. |
| `potpie graph history` | Filter by `--entity`, `--claim`, `--subgraph`, `--plan`, or `--mutation`. Pass `next_until_plan_id` as `--until-plan` for the next page. |
| `potpie graph commits` | List commits newest first. Filter by `--actor`, `--origin`, or `--entity`. Pass `next_cursor` as `--cursor` to continue. |
| `potpie graph commit-show <commit-id>` | Show one commit. Page through its changes with `--offset` and `--limit`. |
| `potpie graph revert <commit-id> --expected-head <id> --preview` | Preview a revert of one commit. |
| `potpie graph rollback --to <commit-id> --expected-head <id> --preview` | Preview a rollback of every commit after the target. |
| `potpie graph apply-preview <preview-id>` | Apply a revert or rollback preview. Option: `--yes`. See [Confirm destructive commands](#confirm-destructive-commands). |
| `potpie graph journal-status` | Show change journal coverage and limits. |
| `potpie graph disable-rollback` | Turn off rollback for good and keep the change journal. Asks first, unless you pass `--yes`. Admin only. |
| `potpie graph rebuild-commits` | Rebuild the commit listing index. Admin only. |
| `potpie graph quality <report>` | Read-only reports: `summary`, `duplicate-candidates`, `stale-facts`, `conflicting-claims`, `orphan-entities`, `low-confidence`, `entity-label-drift`, `projection-drift`. |
| `potpie graph export <file>` | Write a pot snapshot to a JSON file. Options: `--overwrite`, `--graph-only`. |
| `potpie graph import <file>` | Merge a snapshot, or the export folder of Potpie 2.1, into a pot. Options: `--graph-only`, `--mutation-id`, `--yes`. See [Confirm destructive commands](#confirm-destructive-commands). |
| `potpie graph repair` | Rebuild derived graph data. Options: `--semantic-index`, `--entity-summaries`, `--entity-labels`, `--all`, `--yes`. |
| `potpie graph nudge --event <event> --session <id>` | Decide whether to inject context, prompt a write, or do nothing for a session event. |

### Filters and write options

- `graph read` accepts `--environment` and repeatable `--source-ref` filters. `--current` has no effect. `--time-window` and `--window` are aliases. For timelines, use `--sort auto|score|occurred_at` and `--dedupe auto|none|source_ref|activity`.
- `graph search-entities` accepts `--query` in place of the positional query. Filter by `--predicate`, `--subgraph`, `--truth`, `--source-system`, `--source-family`, `--source-ref`, `--environment`, `--external-id`, `--since`, or `--until`.
- `graph neighborhood --detail full` includes the fields of each entity and claim. `--unbounded` prints all matches found.
- `graph bulk apply` accepts `--ttl`, `--approved-by`, and `--verify`. Use `--manifest` for progress, `--idempotency-key` and `--start-chunk` for retries, and `--continue-on-error` to keep processing after a failure.
- `graph export` and `graph import` accept `--no-resources` as an alias for `--graph-only`.
- For quality reports other than `summary`, `--subgraph` and `--limit` narrow the report. `low-confidence` takes `--threshold` (default `0.5`).
- `graph nudge` accepts `session_start`, `pre_edit`, `pre_deploy`, `test_failed`, `test_passed`, or `stop` as the event. Supply context with `--path`, `--scope`, or `--query`.

See [Review and apply graph changes](/products/potpie/guides/graph-changes/) for examples, retries, and rollback.

### Graph inbox

`graph inbox add` returns the item ID in `result.item.item_id` with `--json`. `--by` also accepts the spelling `--claimed-by` for claims or `--closed-by` for closures. Closing an item records an outcome. It does not commit a plan.

| Command | Purpose |
| --- | --- |
| `potpie graph inbox add --summary <text>` | Queue work. Add `--details`, `--evidence`, `--source-ref`, `--subgraph`, or `--created-by`. |
| `potpie graph inbox list` | Find items by `--status`, `--claimed-by`, `--source-ref`, `--subgraph`, `--since`, or `--until`. |
| `potpie graph inbox show <id>` | Inspect the item and its evidence. |
| `potpie graph inbox claim <id> --by <name>` | Reserve work for one person or agent. |
| `potpie graph inbox mark-applied <id> --by <name> --plan <plan-id>` | Link the completed work. `--mutation <mutation-id>` also works in place of `--plan`. |
| `potpie graph inbox mark-rejected <id> --by <name> --reason <text>` | Give the reason for rejecting the item. |
| `potpie graph inbox close <id> --by <name>` | Supply `--plan` or `--mutation` for applied work, or `--reason` for rejection. |

## Event Ledger

`follow` and `progress` require `POTPIE_LEDGER_URL`, `POTPIE_LEDGER_TOKEN`, an explicit pot, and a source ID such as `github:1234`. Use HTTPS for remote ledgers. `--feed` overrides `POTPIE_LEDGER_FEED_ID`, which defaults to the pot ID.

| Command | Purpose |
| --- | --- |
| `potpie ledger use managed\|self-hosted [<url>]` | Save a binding and optional `--org`. A self-hosted binding needs a URL. This does not start a follower or set its environment. |
| `potpie ledger status` | Show the binding and whether both environment variables are set. This does not check connectivity. |
| `potpie ledger follow --pot <ref> --source <id>` | Record merges until interrupted. `--once` stops when caught up. `--max-idle-seconds` sets the maximum pause between empty reads (30 to 300 seconds). Use `--accept-expired` only if you accept gaps in expired history. |
| `potpie ledger progress --pot <ref> --source <id>` | Compare the feed position with local progress. |
| `potpie ledger disconnect` | Set the saved binding to `none`. Stop any running follower separately. |
| `potpie ledger query`, `potpie ledger pull --source <id> [--filter <text>]` | Both return `not_implemented` and exit `2`. To record available merges once, use `ledger follow --once` with a pot and source. |
| `potpie ledger sources list` | Returns an empty list. Ask the ledger operator for the source ID. |

## Confirm destructive commands

These commands change or remove data. `pot reset`, `pot archive`,
`resource rm`, and `resource index rebuild` take `--confirm`. `graph apply-preview`, `graph import`,
`graph disable-rollback`, and `graph repair` take `--yes`. Without that flag, a command asks for confirmation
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
| `1` | Invalid input, cancellation, or failed verification. `graph commit --verify` can exit `1` after writing the change. |
| `2` | Unavailable. The daemon, backend, or host cannot serve the request, or the host does not implement the capability. |
| `3` | Degraded. The command finished, but some steps failed, for example a step of `potpie setup`. |
| `4` | Authentication is required or the host rejected the credentials. |

An unknown command, an unknown option, or a bad argument value prints the usage
message and exits `1`.

## JSON errors

With `--json`, argument errors return a top-level `code` of `usage_error` even for graph commands. For example, `potpie --json graph read` omits the required `--view` and exits `1` before the graph command runs.

Once a graph command runs, it returns `ok`, `command`, `pot_id`, `result`, `warnings`, `unsupported`, and `recommended_next_action` alongside version information. When `ok` is `false`, read `error.code` and `error.message`. The next action stays at the top level and can be `null`.

`graph commit --verify` checks the write after it commits. Exit `1` with `ok: true` and no `error` can mean the write succeeded but verification failed. Check `result.status` before retrying. Do not repeat a committed write.

If `result.verification_state` is `completed`, read both `result.verification.status` and `result.verification.outcome`. An entity-only write can return `no_claims` and `matching`. The verifier checks that the entities exist. It does not compare their properties.

Check `result.verification.missing_claim_keys` for absent claims and `result.verification.content_readback.differing` for differences. If the state is `deferred`, check `result.verification.detail` for the verifier's explanation or `result.detail` if the request failed.

Other commands report errors at the top level. For example, `potpie --json search queue --pot nosuchpot` returns:

```json
{"code": "pot_not_found", "message": "No pot matching 'nosuchpot'.", "detail": null, "recommended_next_action": "run 'potpie pot list'"}
```
