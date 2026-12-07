---
title: Troubleshooting
description: Diagnose the daemon, graph backend, skills, and document index, and read CLI errors and exit codes.
sidebar:
  order: 50
---

## Start with doctor

```bash
potpie status
potpie doctor
```

`doctor` reports the daemon, the installed CLI and Python, the graph backend
and its capabilities, repository routing, the document store, and the document
index. Most problems show up there with a suggested fix.

## Daemon

```bash
potpie daemon status
potpie daemon logs --tail 100
potpie daemon logs --follow
potpie daemon restart
```

`daemon status` exits `0` only when the daemon answers, so
`potpie daemon status || potpie daemon start` works in scripts. A daemon started
by a different Potpie version reports `stale: true`; `potpie daemon restart`
replaces it. Logs are written to `logs/potpied.log` in the Potpie home
directory.

## Skills not used by the agent

```bash
potpie skills status --agent <harness>
potpie skills update --agent <harness>
```

Restart the harness after installing or updating skills. If skills are
`drifted`, they were edited after install; `update` restores them.

## Document search

```bash
potpie resource index status
```

If vector search reports Qdrant as unavailable, start the Qdrant container or
switch to text-only search. See
[Resource search index](/products/potpie/reference/configuration/#resource-search-index).

## Errors and exit codes

Every command exits with one of these codes:

| Code | Meaning |
| --- | --- |
| `0` | Success. |
| `1` | Validation error: a bad argument, an unknown pot, or a malformed input. |
| `2` | Unavailable: the daemon, backend, or host cannot serve the request, or the capability is not implemented. |
| `3` | Degraded: the command finished, but some steps failed, for example a `potpie setup` step. |
| `4` | Authentication required or rejected. |

With `--json`, errors are a JSON object with `code`, `message`, `detail`, and
`recommended_next_action`:

```json
{"code": "pot_not_found", "message": "No pot matching 'nosuchpot'.", "detail": null, "recommended_next_action": "run 'potpie pot list'"}
```

Add `--verbose` before the command to print full tracebacks for unexpected
errors.

## Get help

Run `potpie <command> --help` for any command. If a problem persists,
[open an issue](https://github.com/potpie-ai/potpie/issues) with the output of
`potpie --version` and `potpie doctor`, or ask on
[Discord](https://discord.gg/ryk5CMD5v6).
