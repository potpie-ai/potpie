---
title: Read and record context
description: Retrieve evidence for a task, look up a fact, record a decision, and check recent changes.
sidebar:
  order: 30
---

Use four commands to read context from the context graph before a task and record what you learned after it:

| Command | Use it to |
| --- | --- |
| `potpie resolve "<task>"` | Get the context to read before you start a task. |
| `potpie search "<query>"` | Look up one known file, workflow, bug, decision, or convention. |
| `potpie record ...` | Save a durable project learning after a task. |
| `potpie status` | Check that the host, pot, backend, and skills are ready. |

Coding agents run these commands through the installed skills. You can run them yourself with the same arguments. For machine-readable output, put `--json` before the command name:

```bash
potpie --json resolve "add retry logic to the payment webhook handler"
```

## Get context for a task

Pass the task description to `resolve`:

```bash
potpie resolve "add retry logic to the payment webhook handler"
```

`resolve` infers an intent from the task text and searches the evidence families that the intent needs. Use these options to override the defaults:

| Option | Effect |
| --- | --- |
| `--intent` | One of `debugging`, `definition`, `docs`, `feature`, `onboarding`, `operations`, `planning`, `refactor`, `review`, `security`, `test`, or `unknown`. |
| `--include` | Comma-separated families, such as `decisions,prior_bugs`. |
| `--mode` | Retrieval depth: `fast` (default), `balanced`, `deep`, or `verify`. |
| `--limit` | Maximum results across all families. The default is 12. |
| `--pot` | Read a specific pot. |

For the list of families, see [The context graph](/products/potpie/concepts/context-graph/).

## Look up something specific

Use `search` when you already know the phrase or entity:

```bash
potpie search "authentication flow"
potpie search "SLA" --include docs
```

`search` accepts the `--include`, `--intent`, `--limit`, and `--pot` options from `resolve`. It does not accept `--mode`.

## Record a learning

Run `potpie record` with a type and a one-line summary:

```bash
potpie record --type <type> --summary "<one-line summary>" [--detail key=value ...]
```

Potpie checks the required `--detail` keys of a structured type and returns structured records through a dedicated reader. Each structured type needs these keys:

| Type | Required details |
| --- | --- |
| `decision` | `rationale` |
| `fix` | none |
| `bug_pattern` | `kind` |
| `preference` | `policy_kind` |
| `policy` | `policy_kind` |
| `verification` | `target_ref`, `outcome` |

The free-form types store the summary and any details as a note. The free-form types are `diagnostic_signal`, `doc_reference`, `feature_note`, `incident_summary`, `integration_note`, `investigation`, `runbook_note`, `service_note`, and `workflow`.

Repeat `--detail` to add more fields. Repeat a key to build a list. To attach the record to one part of the project, add `--scope key:value`:

```bash
potpie record --type decision \
  --summary "Webhook handlers must be idempotent" \
  --detail rationale="Stripe retries deliveries for up to three days" \
  --scope service:payments
```

## Check recent changes

Run `timeline recent` to list recent events from every repository source in the pot:

```bash
potpie timeline recent --window 7d
potpie timeline recent --query "rate limiting" --service api
```

Use these options to narrow the list:

- `--since` and `--until` take ISO timestamps.
- `--window` takes a lookback such as `24h`, `7d`, or `2w`. The command ignores `--window` when you set `--since`.
- `--service` limits events to one service.
- `--query` matches events by meaning.

To inspect the relationships between results, [open the graph explorer](/products/potpie/guides/graph-explorer/).
