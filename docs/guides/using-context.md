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

`resolve` infers an intent from the task text and searches the evidence families that the intent needs. To choose the families yourself, pass `--include`. To set the intent, pass `--intent`. To search more deeply, pass `--mode balanced` or `--mode deep`:

```bash
potpie resolve "why do webhook retries create duplicate charges?" --include decisions,prior_bugs --mode deep
```

For every intent, family, and mode, see [Records, families, and intents](/products/potpie/reference/records-and-families/).

## Look up something specific

Use `search` when you already know the phrase or entity:

```bash
potpie search "authentication flow"
potpie search "SLA" --include docs
```

`search` accepts the `--include`, `--intent`, `--limit`, and `--pot` options from `resolve`. It does not accept `--mode`.

## Record a decision or fix

Run `potpie record` with a type and a one-line summary:

```bash
potpie record --type <type> --summary "<one-line summary>" [--detail key=value ...]
```

Each record type needs its own `--detail` keys. For example, a `decision` needs `rationale`. For every type and its required keys, see [Record types](/products/potpie/reference/records-and-families/#record-types).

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
