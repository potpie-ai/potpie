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

`doctor` reports the daemon, the installed CLI and Python, the graph backend and its capabilities, repository routing, the document store, and the document index. Most problems appear in this report with a suggested fix. On a managed host, the backend, pot, and document rows describe the managed host. The daemon and install rows always describe your machine.

## Fix the daemon

Use these commands to check, read, and restart the daemon:

```bash
potpie daemon status
potpie daemon logs --tail 100
potpie daemon logs --follow
potpie daemon restart
```

`daemon status` exits with `0` only when the daemon is ready and was started by this Potpie version. When the daemon is down, does not answer, or was started by a different version, it exits with `2`. In a script, check `potpie --json daemon status` before calling `potpie daemon start`, because `daemon start` fails if a stale or unresponsive daemon is still running.

If a different Potpie version started the daemon, `daemon status` exits with `2` and reports `stale: true` (error code `daemon_incompatible`). Run `potpie daemon restart` to replace that daemon.

The daemon writes its log to `logs/potpied.log` in the Potpie home directory (`~/.potpie`). `daemon logs` shows the last 200 lines by default.

## Fix skills that the coding agent does not use

Check and update the skills for your coding agent. Replace `<agent>` with `claude`, `codex`, `cursor`, or `opencode`:

```bash
potpie skills status --agent <agent>
potpie skills update --agent <agent>
```

After you install or update skills, restart the coding agent.

If `skills status` reports a skill as `drifted`, someone edited the installed files. `update` keeps your edited skills. To replace an edited skill with the bundled version, run `potpie skills install <skill-id> --agent <agent>`.

## Fix document search

Check the document index:

```bash
potpie resource index status
```

If the status reports Qdrant as unavailable, check the reason in the output:

- On Windows ARM64, embedded Qdrant has no wheel. Connect an external Qdrant service or switch to text-only search.
- If `CONTEXT_ENGINE_QDRANT_URL` is set, check that the Qdrant service is running and reachable.
- If another Potpie process holds the embedded Qdrant lock, only that process can use Qdrant. Every other process, the daemon included, falls back to text search. A command run with `CONTEXT_ENGINE_HOST_MODE=in_process` can hold the lock. Wait for that process to exit, or stop it, and then retry. To avoid the conflict, run commands through the daemon instead of in process.

For external Qdrant setup and text-only search, see [Use an external Qdrant service](/products/potpie/guides/documents/#use-an-external-qdrant-service) and [Document search index in the configuration reference](/products/potpie/reference/configuration/#document-search-index).

## Read an error

With `--json`, every error is a JSON object. Its `recommended_next_action` key names the command to run next. To add debug logging, put `--verbose` before the command name. An unexpected error reports only `unexpected_cli_error`, and `--verbose` does not print its traceback. For the meaning of each exit code, see [Exit codes](/products/potpie/reference/cli/#exit-codes).

## Get help

Run `potpie <command> --help` for any command. If a problem continues, [open a GitHub issue](https://github.com/potpie-ai/potpie/issues) with the output of `potpie --version` and `potpie doctor`, or ask on the [Potpie Discord server](https://discord.gg/ryk5CMD5v6).
