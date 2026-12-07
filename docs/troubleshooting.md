---
title: Troubleshooting
description: Diagnose the daemon, graph backend, skills, and document index, and read CLI errors and exit codes.
sidebar:
  order: 50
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

`daemon status` exits with `0` only when the daemon answers. When the daemon is down or does not answer, it exits with `2`. In a script, `potpie daemon status || potpie daemon start` starts the daemon only when it is not running.

If a different Potpie version started the daemon, `daemon status` reports `stale: true`. Run `potpie daemon restart` to replace that daemon.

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

If the status reports Qdrant as unavailable, start the Qdrant container or switch to text-only search. For both options, see [Resource search index in the configuration reference](/products/potpie/reference/configuration/#resource-search-index).

## Read errors and exit codes

Every command exits with one of these codes:

| Code | Meaning |
| --- | --- |
| `0` | Success. |
| `1` | Validation error, such as a bad argument, an unknown pot, or malformed input. |
| `2` | Unavailable. The daemon, backend, or host cannot serve the request, or the host does not implement the capability. |
| `3` | Degraded. The command finished, but some steps failed, for example a step of `potpie setup`. |
| `4` | Authentication is required or the host rejected the credentials. |

With `--json`, an error is a JSON object with the keys `code`, `message`, `detail`, and `recommended_next_action`:

```json
{"code": "pot_not_found", "message": "No pot matching 'nosuchpot'.", "detail": null, "recommended_next_action": "run 'potpie pot list'"}
```

To print the full traceback of an unexpected error, put `--verbose` before the command name.

## Get help

Run `potpie <command> --help` for any command. If a problem continues, [open a GitHub issue](https://github.com/potpie-ai/potpie/issues) with the output of `potpie --version` and `potpie doctor`, or ask on the [Potpie Discord server](https://discord.gg/ryk5CMD5v6).
