---
title: Using context
description: Read and write project context with resolve, search, record, the timeline, and the graph explorer.
---

## Overview

Most work uses four commands:

| Command | Use it to |
| --- | --- |
| `potpie resolve "<task>"` | Pull the context to read before starting a task. |
| `potpie search "<query>"` | Look up one known file, workflow, bug, decision, or convention. |
| `potpie record ...` | Save a durable learning after a task. |
| `potpie status` | Check that the daemon, pot, backend, and skills are ready. |

Agents call these through the installed skills. You can run them yourself the
same way. Add `--json` before the command for machine-readable output, for
example `potpie --json resolve "..."`.

## Pull context for a task

```bash
potpie resolve "add retry logic to the payment webhook handler"
```

`resolve` infers the task's intent from its text and searches the families that
intent needs. Override the defaults when needed:

| Option | Effect |
| --- | --- |
| `--intent` | One of `debugging`, `definition`, `docs`, `feature`, `onboarding`, `operations`, `planning`, `refactor`, `review`, `security`, `test`. |
| `--include` | Comma-separated families, such as `decisions,prior_bugs`. |
| `--mode` | Retrieval depth: `fast` (default), `balanced`, `deep`, or `verify`. |
| `--limit` | Maximum results across all families (default 12). |
| `--pot` | Read a specific pot. |

The families are listed in [Core concepts](../getting-started/concepts.md#context-graph).

## Look up something specific

```bash
potpie search "authentication flow"
potpie search "SLA" --include docs
```

`search` is a narrow follow-up for a phrase or entity you already know about.
It takes the same `--include`, `--intent`, `--limit`, and `--pot` options as
`resolve`.

## Record a learning

```bash
potpie record --type <type> --summary "<one-line summary>" [--detail key=value ...]
```

Structured types are validated and read back through their own families. Each
needs specific `--detail` keys:

| Type | Required details |
| --- | --- |
| `decision` | `rationale` |
| `fix` | none |
| `bug_pattern` | `kind` |
| `preference` | `policy_kind` |
| `policy` | `policy_kind` |
| `verification` | `target_ref`, `outcome` |

Free-form types store the summary and any details as a note:
`diagnostic_signal`, `doc_reference`, `feature_note`, `incident_summary`,
`integration_note`, `investigation`, `runbook_note`, `service_note`, `workflow`.

Repeat `--detail` to add more fields; repeat a key to build a list. Use
`--scope key:value` to attach the record to part of the project:

```bash
potpie record --type decision \
  --summary "Webhook handlers must be idempotent" \
  --detail rationale="Stripe retries deliveries for up to three days" \
  --scope service:payments
```

## Recent changes

```bash
potpie timeline recent --window 7d
potpie timeline recent --query "rate limiting" --service api
```

`timeline recent` lists recent events across every repository source in the
pot. Narrow it with `--since`/`--until` (ISO timestamps), `--window` (such as
`24h` or `2w`), `--service`, and `--query`.

## Graph explorer

```bash
potpie ui
```

Opens a browser view of the active pot's graph. Use `--pot <ref>` to open
another pot and `--no-open` to print the URL instead of opening it.

## Lower-level graph commands

`potpie graph` exposes the full graph workbench that skills build on: contract
discovery (`catalog`, `describe`), named-view reads (`read`, `neighborhood`),
identity lookup (`search-entities`), reviewed writes (`propose`, `commit`),
history and rollback (`history`, `commits`, `revert`, `rollback`), quality
reports (`quality`), and snapshots (`export`, `import`). Most users never call
these directly. See the [CLI reference](../reference/cli.md#graph-workbench).
