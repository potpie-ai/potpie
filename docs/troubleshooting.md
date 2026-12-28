---
title: Troubleshooting
description: Diagnose the daemon, graph backend, skills, and document index, and read CLI errors and exit codes.
sidebar:
  order: 80
---

## Start with doctor

Run these two commands first:

```bash
potpie status
potpie doctor
```

`doctor` reports the daemon, the graph storage, the active pot, the default pot of the current repository, the document parser, and the configured host. Most problems appear in this report with a suggested fix.

## Check which installation runs

If `potpie` is missing or starts the Python CLI, run `type -a potpie` in Bash or `Get-Command potpie -All` in PowerShell. Put the native directory first on `PATH`. Check that `potpie --version` and `potpie-daemon --version` match. Keep the old Python environment until you [verify the upgrade](/products/potpie/installation/#move-from-a-python-release).

If the SDK returns `potpie_not_installed`, check `PATH` in the Python process. Installing `potpie-sdk` alone does not install either program.

## Fix the daemon

Commands that need the daemon start it when it is not running, for example after a reboot.

Use these commands to check, read, and restart the daemon:

```bash
potpie daemon status
potpie daemon logs --tail 100
potpie daemon logs --follow
potpie daemon restart
```

`daemon status` exits with `0` when the daemon is ready, and `2` when it is not running or does not answer. If a daemon does not stop, end the process that `potpie --json daemon status` names in `pid`, or the one in `~/.potpie/daemon.pid`.

After you install another release, run `potpie daemon restart`. The old daemon keeps running its old code until then.

The daemon writes its log to `logs/potpied.log` in the Potpie home directory (`~/.potpie`). `daemon logs` shows the last 200 lines by default. Press Ctrl+C to stop following the log before restarting.

For `home_in_use`, check for a daemon already running under the same home. Stop it before starting another. For `local_state_unreadable`, check the file named in the error. On Unix, only your account should have access to `discovery.json` and `daemon.credential`. Do not delete the stores or post credentials in an issue.

## `home_needs_upgrade`

An older release of Potpie wrote the data in your home directory. Run `potpie setup`, which converts it. Setup then deletes the old data, except for what it cannot convert from a Python release. If you may want to go back to the older release, [copy `~/.potpie` first](/products/potpie/installation/#move-from-a-python-release). If setup says that a daemon or a graph server still uses the data, stop it with `potpie daemon stop`. A daemon of Potpie 2.0.0 does not accept that command, so end its process. For every step, see [Move from a Python release](/products/potpie/installation/#move-from-a-python-release).

If setup cannot read FalkorDB or Ladybug, pass `--reader` with the full path to the Python interpreter that has the old package. For `backup_damaged`, preserve the home and backup. Do not edit `format.json` to force a restore.

## Search returns no matches

Run `potpie host list`, `potpie pot linked`, and `potpie source list` in the checkout. Use `--pot <name>` to test the intended pot. A registered source has no facts until you or an agent [record context](/products/potpie/guides/using-context/). To search the checkout itself, add `--code`.

## Sign-in fails

Run `potpie auth status --verify` to check provider credentials. If a source build reports a missing client ID or login URL, set the [account environment variables](/products/potpie/reference/configuration/#environment-variables) for your service. Local graph commands need no account.

## The explorer shows a placeholder

Check for `ui/index.html` beside `potpie-daemon`. Run `make programs` from the checkout to build the pages and both programs. Restart the daemon from that build. If `potpie ui` reports `not_implemented` on a managed host, run `potpie --host local ui` to view local pots.

## Fix skills that the coding agent does not use

Check and update the skills for your coding agent. Replace `<agent>` with `claude`, `codex`, `cursor`, or `opencode`:

```bash
potpie skills status --agent <agent>
potpie skills update --agent <agent>
```

After you install or update skills, restart the coding agent.

If `skills status` reports a skill as `drifted`, someone edited the installed files. `update` keeps your edited skills. To replace an edited skill with the bundled version, run `potpie skills install <skill-id> --agent <agent>`. `remove` deletes only the files that Potpie wrote, and lists the folders where it left yours.

## Fix document search

Check the document index:

```bash
potpie resource index status
```

- If `pending_embeddings` is not zero, run `potpie resource index build --wait`. If `remaining` is still positive, check `detail` for the cause.
- If `embedder` starts with `hash:`, Potpie uses the built-in hashing embedder, which misses passages that use other words than your query. To download the model, run `potpie setup --embeddings onnx`, then `potpie daemon restart`.
- If chunks are missing, run `potpie resource index rebuild --confirm`. The stored documents do not change.

## Read an error

With `--json`, check `code` for argument errors and `error.code` for failed graph operations. Follow `recommended_next_action` when present. If `graph commit --verify` exits `1`, [check the commit and verification results](/products/potpie/reference/cli/#json-errors) before retrying.

## Get help

Run `potpie <command> --help` for any command. If a problem continues, [open a GitHub issue](https://github.com/potpie-ai/potpie/issues) with the output of `potpie --version` and `potpie doctor`, or ask on the [Potpie Discord server](https://discord.gg/ryk5CMD5v6).
