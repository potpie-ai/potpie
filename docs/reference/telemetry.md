---
title: Telemetry and privacy
description: What the Potpie CLI reports, what it never sends, and how to turn telemetry off.
sidebar:
  hidden: true
---

## What is collected

When telemetry is on, the CLI can send two kinds of data:

- **Crash reports** for unexpected failures, sent to Sentry. Expected errors,
  such as a missing pot, bad input, or a failed login, are not reported.
- **Anonymous usage analytics and metrics**, such as which command ran and
  whether it succeeded.

Events carry only stable metadata: the command and subcommand, output mode,
CLI and Python versions, operating system and architecture, an error code, and
an anonymous install ID.

## What is never sent

Telemetry never includes source code or file contents, prompts, graph
contents, terminal output, command arguments, repository names or git remotes,
local paths, URLs with query strings, environment variables, request or
response bodies, headers, API keys, tokens, or personal identifiers such as
your name, email, or user ID.

## Turn it off

```bash
potpie telemetry status
potpie telemetry disable
potpie telemetry enable
```

`disable` also deletes any events that were queued but not yet sent. To disable
telemetry for one environment, such as CI, set:

```bash
export POTPIE_TELEMETRY_DISABLED=1
```

## How delivery works

Commands never wait on the network for telemetry. Events are queued in
`~/.config/potpie/telemetry/spool.jsonl` (capped at 512 KiB, owner-only
permissions), and a short-lived background process sends them after the
command exits. Failed sends are dropped, not retried.

The anonymous install ID lives in `~/.config/potpie/telemetry/identity.json`.
Both paths follow `XDG_CONFIG_HOME`.
