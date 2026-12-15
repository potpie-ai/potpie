---
title: Telemetry and privacy
description: What the Potpie CLI reports, what it never sends, and how to turn telemetry off.
sidebar:
  order: 74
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

- The top-level command, such as `pot`. Usage events name the full command,
  such as `pot create`. A `subcommand` field is defined but is currently
  always empty, so it isn't sent.
- The output mode: `human` or `json`, or `ui` for events from the local web UI.
- The environment name. It comes from `POTPIE_ENVIRONMENT` when that variable
  is set.
- The CLI version and the Python version.
- The operating system and CPU architecture.
- An anonymous install ID, a per-invocation ID, and a per-process session ID.

Crash reports also carry an error code and an error kind.

Analytics events can also carry these fields, depending on the event:

- Usage events: `result_kind`, `feature`, `item_count`, `provider`, and
  `had_graph`. Graph commands add `command_family`, `duration_ms`, `result`,
  `error_code`, `backend_profile`, `backend_ready`, `match_mode`, `operation`,
  `report`, `risk`, `status`, `subgraph`, and `view`.
- Setup and onboarding events: `onboarding_phase`, `entrypoint`,
  `setup_run_id`, `mode`, `host_mode`, `backend`, `agent`, `agent_explicit`,
  `scan_requested`, `assume_yes`, `interactive`, `json_output`, `dry_run`,
  `repo_provided`, `repo_explicit`, `repo_location_kind`,
  `planned_step_count`, `hard_step_count`, `step`, `step_state`, `step_hard`,
  `soft_warning_count`, `incomplete_kind`, `missing_piece`, `duration_ms`,
  `failure_stage`, `failure_kind`, and `failure_category`.
- Agent skills events: `scope`, `outcome`, `selection_outcome`,
  `selected_agents`, and `selected_agent_count`.
- Integration and sign-in events: `provider`, `browser_opened`,
  `default_answer`, `available_provider_count`, `selected_providers`, and
  `selected_provider_count`.
- Project and source events: `source_kind`, `source_state`, `skills_state`,
  and `pot_name_source`.
- Context result events: `outcome`, `result_kind`, `item_count`, and
  `confidence`.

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

`disable` also deletes the queue file. It doesn't stop a background send that
is already in progress, so events that the sender took from the queue before
you ran `disable` can still be sent. To turn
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
process checks the telemetry setting again before it sends each batch, so
events still queued when you turn telemetry off are dropped. A batch that the
process already checked and started to send is not stopped. If a send fails,
Potpie drops those events and doesn't retry them.

A crash report is the one exception. The command waits up to one second to send
it before the command exits.

The anonymous install ID is stored in
`~/.config/potpie/telemetry/identity.json`. All paths on this page follow
`XDG_CONFIG_HOME`.
