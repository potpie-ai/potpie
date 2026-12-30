---
title: Telemetry and privacy
description: What the Potpie CLI and daemon report, what they never send, and how to turn telemetry off.
sidebar:
  order: 74
---

## What is collected

Telemetry is on by default in the programs from Potpie's releases. A build from source, such as `cargo install`, has nowhere to send telemetry, so it sends nothing unless you set `POTPIE_SENTRY_DSN` or `POTPIE_POSTHOG_API_KEY`. When telemetry is on, the `potpie` and `potpie-daemon` programs send three kinds of data:

- Crash reports for unexpected errors, sent to Sentry. A crash is a panic in either program, or an internal failure of the daemon. Expected errors, such as a missing pot, bad input, or a failed login, are not reported.
- Usage metrics, sent through Sentry: how many commands ran, how long they took, and how setup and graph commands ended.
- Anonymous usage analytics, sent to PostHog. Events record which command ran and whether it succeeded.

Every event carries these fields:

- The top-level command, such as `pot`. Usage events name the full command, such as `pot create`.
- The output mode: `human` or `json`, or `ui` for events from the graph explorer.
- The environment name. It comes from `POTPIE_ENVIRONMENT` when that variable is set.
- The Potpie version.
- The operating system and CPU architecture.
- An anonymous install ID, a per-invocation ID, and a per-process session ID.

Crash reports also carry an error code and an error kind.

Analytics events can also carry these fields, depending on the event:

- Usage events: `result_kind`, `feature`, `item_count`, `provider`, and `had_graph`. Graph commands add `command_family`, `duration_ms`, `result`, `error_code`, `backend_profile`, `backend_ready`, `match_mode`, `operation`, `report`, `risk`, `status`, `subgraph`, and `view`.
- Setup events: `onboarding_phase`, `entrypoint`, `setup_run_id`, `mode`, `host_mode`, `backend`, `agent`, `agent_explicit`, `scan_requested`, `assume_yes`, `interactive`, `json_output`, `dry_run`, `repo_provided`, `repo_explicit`, `repo_location_kind`, `planned_step_count`, `hard_step_count`, `step`, `step_state`, `step_hard`, `soft_warning_count`, `incomplete_kind`, `duration_ms`, `failure_stage`, and `failure_category`.
- Agent skills events: `agent`, `scope`, `outcome`, and `failure_kind`.
- GitHub sign-in events: `browser_opened`, `failure_stage`, and `failure_kind`.
- Project and source events: `source_kind`, `source_state`, and `skills_state`.
- Context result events: `outcome`, `result_kind`, `item_count`, and `confidence`.

## What is never sent

Before Potpie sends a crash report, it removes this data:

- Request data, the machine's server name, the user, extra data, and loaded modules.
- Panic and error messages, source lines, and local variables from each stack frame.
- Absolute file paths. Only the file name stays.
- Network and subprocess breadcrumbs, and the message and data of every other breadcrumb.

Metrics carry fewer fields than events, and no install, invocation or session ID:

- `ce.cli.invocations_total` and `ce.cli.duration_ms`: the Potpie version, operating system, CPU architecture, output mode, top-level command, the command's `result`, and its `error_code`.
- `ce.graph.<family>_total` and `ce.graph.<family>_ms`: `result`, `error_code`, and those of `operation`, `report`, `subgraph`, `view`, `risk`, `status`, `backend_profile`, `backend_ready`, and `match_mode` that the command has.
- `ce.setup.runs_total`: `result`, `dry_run`, `backend`, `host_mode`, and `scan`.
- `ce.setup.step_total`: `step`, `state`, and `hard`.

Sentry also adds its default attributes to each metric: `sentry.sdk.name`, `sentry.sdk.version`, `sentry.environment`, and `sentry.release`. Metrics never carry a value that looks like a path.

Analytics events carry only the fields listed in [What is collected](#what-is-collected). They don't include source code, file contents, prompts, graph contents, command arguments, or repository names.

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

`disable` also deletes the queue file. To turn telemetry on again, run `potpie telemetry enable`.

The setting is stored in `~/.config/potpie/telemetry/settings.json`. Potpie 2.1 and earlier read the same file, so one choice applies to every release on your machine. If Potpie cannot read the file, telemetry is off.

These environment variables change telemetry for one environment, such as CI:

| Variable | Effect |
| --- | --- |
| `POTPIE_TELEMETRY_DISABLED` | `1` blocks all telemetry, whatever `potpie telemetry enable` says. `potpie telemetry status` then shows `blocked`. |
| `POTPIE_SENTRY_ENABLED` | `0` turns off crash reports and metrics. |
| `POTPIE_PRODUCT_ANALYTICS_ENABLED` | `0` turns off analytics. |
| `POTPIE_SENTRY_DSN`, `POTPIE_SENTRY_RELEASE`, `POTPIE_SENTRY_DIST` | Send crash reports and metrics to another Sentry project, or name the release and build. |
| `POTPIE_POSTHOG_API_KEY`, `POTPIE_POSTHOG_HOST` | Send analytics to another PostHog project or host. The default host is `https://us.i.posthog.com`. |
| `POTPIE_ENVIRONMENT` | The environment name that every event carries. |

`0`, `false`, `no`, and `off` turn a switch off. Any other value turns it on.

## How delivery works

A command writes analytics events and metrics to a queue file, `~/.config/potpie/telemetry/spool.jsonl`. Only your user account can read the file. The file is capped at 512 KiB. When the file is full, Potpie drops new events.

When the command exits, it starts a separate background process that sends the queued events. The command doesn't wait for that process. The background process checks the telemetry setting again before it sends each batch, so events still queued when you turn telemetry off are dropped. If a send fails, Potpie drops those events and doesn't retry them. The daemon sends its own events in the background in the same way.

A crash report is the one exception. The program waits up to one second to send it before it exits.

The anonymous install ID is stored in `~/.config/potpie/telemetry/identity.json`, the file that Potpie 2.1 used. All paths on this page follow `XDG_CONFIG_HOME`.

The Python SDK, `potpie-sdk`, sends no telemetry itself. The daemon that it calls reports its own crashes. When no daemon runs, the SDK starts one with `potpie daemon start`, and that command reports its count and duration like any other command.
