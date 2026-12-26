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

### `home_needs_upgrade`

A Python release of Potpie wrote the data in your home directory. Run `potpie setup`, which converts it and keeps a backup. If setup says that a daemon or a graph server still uses the data, stop it with `potpie daemon stop`. A daemon of Potpie 2.0.0 does not accept that command, so end its process. For every step, see [Move from a Python release](/products/potpie/installation/#move-from-a-python-release).

The daemon writes its log to `logs/potpied.log` in the Potpie home directory (`~/.potpie`). `daemon logs` shows the last 200 lines by default.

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

- If `pending_embeddings` is not zero, the daemon still embeds new chunks. To wait for it, run `potpie resource index build --wait`.
- If `embedder` starts with `hash:`, Potpie uses the built-in hashing embedder, which misses passages that use other words than your query. To download the model, run `potpie setup --embeddings onnx`, then `potpie daemon restart`.
- If chunks are missing, run `potpie resource index rebuild --confirm`. The stored documents do not change.

## Read an error

With `--json`, every error is a JSON object. Its `recommended_next_action` key names the command to run next. For the meaning of each exit code, see [Exit codes](/products/potpie/reference/cli/#exit-codes).

## Get help

Run `potpie <command> --help` for any command. If a problem continues, [open a GitHub issue](https://github.com/potpie-ai/potpie/issues) with the output of `potpie --version` and `potpie doctor`, or ask on the [Potpie Discord server](https://discord.gg/ryk5CMD5v6).
