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

`get` shows a stored value. `explain` shows the resolved value, its source, the default, the environment variable, and any choices. It checks the named local pot first, then the environment, global settings, and built-in defaults. Without `--pot`, it skips the pot. The CLI does not load `.env` files.

`--pot` on a config command always refers to a local pot. The CLI can store pot overrides for `search.code`, both code share settings, and `search.fusion`. The native checkout search reads global and environment settings only. To override code search for one request, pass `--code` or `--no-code`.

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
| `search.code` | `off` (default) skips the local checkout. Both `on` and `auto` search a registered checkout. |
| `search.code.profile` | `workspace_scan` (default) searches the checkout. `none` disables the scan even with `--code`. |
| `search.code.max_share` | Fraction of the `search` result limit for code. Default `0.33`. A scan allows at least one match. |
| `search.code.resolve_max_share` | Corresponding fraction for `resolve`. Default `0.25`. |
| `search.fusion` | Accepts `score` (default) or `weighted_rrf`. The native CLI stores this choice but does not use it to rank results. |
| `graph.protocols` | Accepts `on` or `off` (default). The native engine does not use this setting. |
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
| `CONTEXT_ENGINE_BACKEND` | Native backend: `lmdb`. During migration, the old backend identifies the graph to read. |
| `CONTEXT_ENGINE_EMBEDDING_DEVICE` | `auto` or `cpu`. |
| `CONTEXT_ENGINE_RESOURCE_INDEX` | Document index: `sqlite_fts5`. |
| `CONTEXT_ENGINE_MEMORY_BUDGET_MB` | Same value as the `storage.memory_budget_mb` key. |
| `POTPIE_SEARCH_CODE` | Same values as the `search.code` key. |
| `ORT_DYLIB_PATH` | An ONNX Runtime library to load instead of the one that setup downloaded. |
| `POTPIE_MANAGED_URL`, `POTPIE_MANAGED_TOKEN` | Managed host URL and API key. They take precedence over the host saved by `potpie host set`. `POTPIE_MANAGED_TOKEN` applies only when `POTPIE_MANAGED_URL` is set. |
| `POTPIE_ALLOW_INSECURE_HOST` | One `host[:port]` for which `POTPIE_MANAGED_URL` may use plain `http://`. |
| `POTPIE_UI_URL`, `POTPIE_API_URL` | Potpie sign-in site and account API. These differ from the managed graph endpoint. |
| `POTPIE_GITHUB_CLIENT_ID`, `LINEAR_CLIENT_ID` | OAuth client IDs for GitHub and Linear sign-in, for example when the build has no default ID. |
| `POTPIE_LEDGER_URL`, `POTPIE_LEDGER_TOKEN` | Feed endpoint and token for [ledger commands](/products/potpie/reference/cli/#event-ledger). |
| `POTPIE_LEDGER_FEED_ID` | Feed ID when `--feed` is absent. Defaults to the pot ID. |
| `LEDGER_POT_ID`, `LEDGER_SOURCE` | Set both with the ledger URL and token to have the daemon follow a feed at startup. |
| `GITBUCKET_TOKEN`, `POTPIE_GITBUCKET_TOKEN` | GitBucket token for a non-interactive `potpie gitbucket login`. |
| `POTPIE_HARNESS_HOME` | Directory that replaces your home directory as the root for coding agent skill directories. |
| `POTPIE_TELEMETRY_DISABLED` | `1` blocks telemetry, whatever `potpie telemetry enable` says. For the other telemetry variables, see [Telemetry and privacy](/products/potpie/reference/telemetry/). |

## Graph backends

Potpie stores each pot in its own [LMDB](https://www.symas.com/lmdb) database under `stores/graphs` in the Potpie home directory. The vectors for semantic search are in files beside it. Commands and coding agents read and write them through the daemon. To check the store, run `potpie backend status`.

Potpie 2.1 and earlier stored graphs in FalkorDB, Ladybug, or a JSON file. To convert them, see [Move from a Python release](/products/potpie/installation/#move-from-a-python-release).

## Document search index

Document text and its index are in SQLite, under `stores/documents` in the Potpie home directory. A document search combines SQLite full-text search with vector search. If the embedding mode is `none`, it uses full-text search only. To see the state of the index, run `potpie resource index status`.
