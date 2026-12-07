---
title: Telemetry and privacy
description: What the Potpie CLI reports, what it never sends, and how to turn telemetry off.
sidebar:
  hidden: true
---

## What is collected

Telemetry is on by default. When telemetry is on, the Potpie CLI sends three
kinds of data:

- Crash reports for unexpected errors, sent to Sentry. Expected errors, such as
  a missing pot, bad input, or a failed login, are not reported.
- Usage metrics, sent through Sentry.
- Anonymous usage analytics, sent to PostHog. Events record which command ran
  and whether it succeeded.

Every event carries these fields:

- The command and subcommand.
- The output mode: `human` or `json`.
- The CLI version and the Python version.
- The operating system and CPU architecture.
- An anonymous install ID, a per-invocation ID, and a per-process session ID.

Crash reports also carry an error code and an error kind. Some usage events
carry counts, durations, a provider name, a coding agent name, or a failure
stage.

## What is never sent

Before Potpie sends a crash report, it removes this data:

- Request data, headers, cookies, environment variables, and loaded modules.
- The machine's server name.
- Exception messages, source lines, and local variables from each stack frame.
- Absolute file paths. Only the file name stays.
- HTTP and subprocess breadcrumbs, and the message and data of every other
  breadcrumb.

Analytics events carry only the fields listed in
[What is collected](#what-is-collected). They don't include source code, file
contents, prompts, graph contents, command arguments, or repository names.

## Turn telemetry off

To show the current setting, run this command:

```bash
potpie telemetry status
```

The output shows `enabled`, `disabled`, or `blocked`.

To turn telemetry off, run this command:

```bash
potpie telemetry disable
```

`disable` also deletes events that are queued but not yet sent. To turn
telemetry on again, run `potpie telemetry enable`.

The setting is stored in `~/.config/potpie/telemetry/settings.json`.

To block telemetry in one environment, such as CI, set this variable:

```bash
export POTPIE_TELEMETRY_DISABLED=1
```

`POTPIE_TELEMETRY_DISABLED` overrides `potpie telemetry enable`. While it is
set, `potpie telemetry status` shows `blocked`.

## How delivery works

A command writes analytics events and metrics to a queue file,
`~/.config/potpie/telemetry/spool.jsonl`. Only your user account can read the
file. The file is capped at 512 KiB. When the file is full, Potpie drops new
events.

When the command exits, it starts a separate background process that sends the
queued events. The command doesn't wait for that process. The background
process checks the telemetry setting again before it sends anything, so events
queued before you turned telemetry off are dropped. If a send fails, Potpie
drops those events and doesn't retry them.

A crash report is the one exception. The command waits up to one second to send
it before the command exits.

The anonymous install ID is stored in
`~/.config/potpie/telemetry/identity.json`. All paths on this page follow
`XDG_CONFIG_HOME`.
