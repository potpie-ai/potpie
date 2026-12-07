---
title: Use a managed host and share a pot
description: Point the CLI at a hosted context graph, switch between hosts, and share pots with your team.
sidebar:
  order: 34
---

## Overview

By default every command runs against the **local** host, the daemon on your
machine. A **managed** host is a hosted context-graph service that serves the
same commands from a shared graph, so a team can read and write the same pots.

Setup, skills, the daemon, and integration logins always stay on your machine,
whichever host is active.

## Connect a managed host

```bash
printf '%s\n' "$POTPIE_KEY" | potpie host set https://your-host.example --token -
```

`--token -` reads the API key from standard input. The CLI refuses a key typed
on the command line, because other processes could see it. The URL and key are
stored in `cli_hosts.json` in the Potpie home directory with owner-only
permissions.

`host set` checks that the endpoint answers before saving; pass `--no-check` to
skip that. Plain `http://` is accepted only for loopback addresses unless you
pass `--allow-insecure`.

To use a managed host for one session without storing it, set
`POTPIE_MANAGED_URL` and `POTPIE_MANAGED_TOKEN`.

## Choose a host

```bash
potpie host list
potpie host use managed
potpie host use local
potpie host clear
```

`host clear` forgets the managed host and falls back to the local daemon.

Each command picks its host in this order:

1. the prefix of a qualified pot reference, `managed:<ref>` or `local:<ref>`,
2. the global `--host local|managed` option,
3. the active host.

A bare pot reference is looked up on the selected host only. When it is not
there, the error names the matching pot on the other host.

```bash
potpie pot list --managed
potpie pot use managed:api --also-default-for-current-repo
potpie --host local status
potpie ui --pot managed:api
```

## Share a pot

These commands work on managed hosts only and require the admin role on the
pot:

```bash
potpie pot grant api <actor-id> --role writer
potpie pot grants api
potpie pot revoke api <actor-id>
```

Roles are `reader`, `writer`, and `admin`. `potpie whoami` shows the identity
the current host sees.

A host older than your CLI answers `not_implemented` (exit code 2) for commands
it does not support; everything else keeps working.
