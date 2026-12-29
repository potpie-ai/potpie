---
title: Configuration
description: Potpie's home directory, config keys, environment variables, graph storage, and document search index.
sidebar:
  order: 71
---

## Where Potpie keeps data

| Location | Contents |
| --- | --- |
| `~/.potpie/` | The Potpie home directory: `config.json`, graph storage, pots, documents, embedding models, the host registry, and daemon state. Set `CONTEXT_ENGINE_HOME` to use another directory. |
| `~/.config/potpie/` | Account and integration credentials, and telemetry settings. Files are readable by your user account only. Follows `XDG_CONFIG_HOME`. |

## Config keys

`potpie config` reads and writes `config.json` in the Potpie home directory.

```bash
potpie config list
potpie config get backend
potpie config set embedder local
potpie config unset embedder
potpie config explain embedder
```

`set` accepts only the keys in the following table and refuses any other key,
an empty value, and a value the key does not allow. `unset` accepts any key.
`list`, `get` and `explain` redact values whose key names a token, secret,
password, API key, or credential.

A setting resolves through layers, and the first one that sets it wins: the
pot's own value, the setting's environment variable, `config.json`, then its
built-in default. `potpie config explain <key>` shows the value the
configuration resolves to, the layer that supplied it, and every layer's
value. The CLI computes this value from the configuration. A running daemon
keeps the values it read when it started, and the daemon does not read some
keys, as described after the table. A stored value the key does not allow is
an error that names its layer, never a silent fallback to the default.

Keys that allow a per-pot value take `--pot <pot>` on `set`, `get`, `unset`,
`list` and `explain`. Without `--pot`, `explain` uses the pot a search in the
current directory would use. A host without per-pot settings, such as a
managed host, refuses `--pot` as not implemented.

| Key | Purpose |
| --- | --- |
| `profile` | Setup profile. `potpie setup` writes `local`. |
| `backend` | Graph storage. The only value is `lmdb`. |
| `home` | Potpie home directory recorded at setup. |
| `embedder` | Embedding mode: `auto` (default), `onnx`, `local` (the built-in hashing embedder), or `none`. `auto` uses the ONNX model when setup has downloaded it, and the hashing embedder otherwise. |
| `embedding_model` | Embedding model name. Default `all-MiniLM-L6-v2`. |
| `embedding_cache` | Directory for downloaded embedding models. Default `models/onnx` in the Potpie home. |
| `embedding_device` | Where the embedding model runs. It runs on the CPU, so `auto` and `cpu` are the same. |
| `resource_index` | Document index. The only value is `sqlite_fts5`. |
| `storage.memory_budget_mb` | Above this size in MiB, a vector search reads the vectors in blocks instead of mapping the whole file. Not set by default. |
| `search.code` | `on`, `off` (default), or `auto`. Whether `potpie search` and `potpie resolve` also search the local checkout. Allows a per-pot value. |
| `graph.protocols` | `on` or `off` (default). Turns on the optional protocol ontology. |
| `ledger.binding`, `ledger.org`, `ledger.url` | Event Ledger binding. `potpie ledger use` sets these keys. |

The daemon reads its settings when it starts. After you change one, run `potpie daemon restart`.

## Environment variables

An environment variable takes
precedence over the matching key in `config.json`. Set the variable in the shell
that starts the daemon, then restart the daemon.

| Variable | Purpose |
| --- | --- |
| `CONTEXT_ENGINE_HOME` | Potpie home directory. Default `~/.potpie`. The `~/.potpie` paths on this page are defaults. When this variable is set, they move under its directory. |
| `CONTEXT_ENGINE_EMBEDDER` | Embedding mode. Same values as the `embedder` key. |
| `CONTEXT_ENGINE_EMBEDDING_MODEL` | Embedding model name. |
| `CONTEXT_ENGINE_EMBEDDING_CACHE` | Directory for downloaded embedding models. |
| `CONTEXT_ENGINE_MEMORY_BUDGET_MB` | Same value as the `storage.memory_budget_mb` key. |
| `POTPIE_SEARCH_CODE` | Same values as the `search.code` key. |
| `ORT_DYLIB_PATH` | An ONNX Runtime library to load instead of the one that setup downloaded. |
| `POTPIE_MANAGED_URL`, `POTPIE_MANAGED_TOKEN` | Managed host URL and API key. They take precedence over the host saved by `potpie host set`. `POTPIE_MANAGED_TOKEN` applies only when `POTPIE_MANAGED_URL` is set. |
| `POTPIE_ALLOW_INSECURE_HOST` | One `host[:port]` for which `POTPIE_MANAGED_URL` may use plain `http://`. |
| `GITBUCKET_TOKEN`, `POTPIE_GITBUCKET_TOKEN` | GitBucket token for a non-interactive `potpie gitbucket login`. |
| `POTPIE_HARNESS_HOME` | Directory that replaces your home directory as the root for coding agent skill directories. |
| `POTPIE_TELEMETRY_DISABLED` | `1` blocks telemetry, whatever `potpie telemetry enable` says. For the other telemetry variables, see [Telemetry and privacy](/products/potpie/reference/telemetry/). |

## Graph backends

Potpie stores each pot in its own [LMDB](https://www.symas.com/lmdb) database under `stores/graphs` in the Potpie home directory. The vectors for semantic search are in files beside it. Commands and coding agents read and write them through the daemon. To check the store, run `potpie backend status`.

Potpie 2.1 and earlier stored graphs in FalkorDB, Ladybug, or a JSON file. To convert them, see [Move from a Python release](/products/potpie/installation/#move-from-a-python-release).

## Document search index

Document text and its index are in SQLite, under `stores/documents` in the Potpie home directory. A document search combines SQLite full-text search with vector search. If the embedding mode is `none`, it uses full-text search only. To see the state of the index, run `potpie resource index status`.
