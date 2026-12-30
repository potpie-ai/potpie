---
title: Use a managed host and share a pot
description: Point the CLI at a hosted context graph, switch between hosts, and share pots with your team.
sidebar:
  order: 34
---

Connect the Potpie CLI to a managed host, switch between hosts, and give teammates access to a pot.

By default, every command runs against the **local host**, which is the daemon on your machine. A **managed host** is a hosted context graph service that accepts the same commands. A team can read and write the same pots on a managed host.

Setup, skills, the daemon, and integration logins stay on your machine when a managed host is active.

## Connect a managed host

1. Pipe the API key to `host set` on standard input:

   ```bash
   printf '%s\n' "$POTPIE_KEY" | potpie host set https://your-host.example --token -
   ```

   `--token -` reads the key from standard input. The CLI refuses a key typed on the command line, because other processes can read the process list.

2. Make the managed host active:

   ```bash
   potpie host use managed
   ```

   `host set` does not change the active host.

`host set` checks that the endpoint answers before it saves anything. To skip the check, add `--no-check`. The CLI accepts plain `http://` only for loopback addresses. To accept `http://` for one other host, add `--allow-insecure`. The API key then travels unencrypted.

The CLI stores the URL and the key in `cli_hosts.json` in the Potpie home directory (`~/.potpie`). Only your user can read or write the file.

To use a managed host without storing it, set `POTPIE_MANAGED_URL` and `POTPIE_MANAGED_TOKEN`, and pass `--host managed` to each command. While `POTPIE_MANAGED_URL` is set, it overrides the URL in `cli_hosts.json`.

## Choose a host

Use these commands to list hosts, switch the active host, and remove the managed host:

```bash
potpie host list
potpie host use managed
potpie host use local
potpie host clear
```

`host clear` removes the managed host from `cli_hosts.json`. It does not change the active host. If `POTPIE_MANAGED_URL` and `POTPIE_MANAGED_TOKEN` are set, the managed host stays configured from the environment, and commands still go to it. To return to the local host, run `potpie host use local` and unset both variables.

Each command selects its host in this order:

1. The prefix of a qualified pot reference, `managed:<ref>` or `local:<ref>`.
2. The global `--host local|managed` option.
3. The active host.

The CLI looks up a bare pot reference on the selected host only. If the pot is not there, the error message names the matching pot on the other host.

These examples target a host for one command:

```bash
potpie pot list --managed
potpie --host local status
potpie search "webhooks" --pot managed:api
```

`potpie pot use` is the exception: `potpie pot use managed:api` switches the active host to `managed` and makes `managed:api` the active pot. Add `--also-default-for-current-repo` to also set it as the default for the current repository; that flag requires a repository with an `origin` remote and fails before changing the pot or host if none is set.

## Share a pot

To share a pot, you need the admin role on that pot. These commands work on managed hosts only:

```bash
potpie pot grant api <actor-id> --role writer
potpie pot grants api
potpie pot revoke api <actor-id>
```

The roles are `reader`, `writer`, and `admin`. `--role` defaults to `writer`. To see the identity that the current host has for you, run `potpie whoami`.

If a managed host is older than your CLI, a command that the host does not support fails with `not_implemented` and exit code `2`. Other commands continue to work.
