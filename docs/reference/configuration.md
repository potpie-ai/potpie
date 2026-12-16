---
title: Configuration
description: Potpie's home directory, config keys, environment variables, graph backends, and document search index.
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
potpie config set resource_index sqlite_fts
potpie config unset resource_index
potpie config explain resource_index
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
| `backend` | Graph backend profile, such as `falkordb_lite`, `ladybug`, or `embedded`. Setup saves the one it used. `set` refuses a profile the graph registry does not know. |
| `home` | Potpie home directory recorded at setup. |
| `embedder` | Embedding mode: `auto`, `sentence-transformers`, `local` (hashing embedder, the default), or `none`. |
| `embedding_model` | Embedding model name, from the models `fastembed` supports. Default `all-MiniLM-L6-v2`. |
| `embedding_cache` | Directory for downloaded embedding models. Default `models/onnx` in the Potpie home. |
| `embedding_device` | Where the embedding model runs: `auto` (an NVIDIA GPU when the `embeddings-gpu` extra can use one, otherwise the CPU), `cpu`, or `cuda`. Default `auto`. |
| `resource_index` | Document index profile: `qdrant_hybrid` (default), `sqlite_fts`, or `none`. |
| `graph.protocols` | `on` or `off` (default). Turns on the optional protocol ontology. |
| `ledger.binding`, `ledger.org`, `ledger.url` | Event Ledger binding. `potpie ledger use` sets these keys. |

`set` also accepts three older key names, which the daemon reads when the
current name is not set: `embedding_provider` and `embedding_backend` for
`embedder`, and `sentence_transformer_model` for `embedding_model`. They follow
the rules of the current key, so they can only be set globally. `explain`
reports their values under the current key.

The daemon reads the embedding, document index, and `graph.protocols` keys when it starts. After you change one of them, run `potpie daemon restart`. The `profile` and `home` keys record the choices made at setup, and the daemon does not read them. The daemon takes its graph backend from `CONTEXT_ENGINE_BACKEND` (or the legacy `GRAPH_DB_BACKEND` variable if `CONTEXT_ENGINE_BACKEND` is unset), then from the `backend` key that setup saves, then from the platform default. `potpie daemon restart` keeps the backend of the running daemon. To change the backend, run `potpie daemon stop`, then `potpie setup --backend <profile>`, which saves the new backend and starts the daemon on it.

## Environment variables

For the embedding and document index settings, an environment variable takes
precedence over the matching key in `config.json`. Set the variable in the shell
that starts the daemon, then restart the daemon.

| Variable | Purpose |
| --- | --- |
| `CONTEXT_ENGINE_HOME` | Potpie home directory. Default `~/.potpie`. The `~/.potpie` paths on this page are defaults. When this variable is set, they move under its directory. |
| `CONTEXT_ENGINE_BACKEND` | Graph backend profile for the daemon. |
| `CONTEXT_ENGINE_HOST_MODE` | `daemon` (default) or `in_process`. `in_process` runs the engine inside each CLI process. |
| `CONTEXT_ENGINE_EMBEDDER` | Embedding mode. Same values as the `embedder` key. |
| `CONTEXT_ENGINE_EMBEDDING_MODEL` | Embedding model name. |
| `CONTEXT_ENGINE_EMBEDDING_CACHE` | Directory for downloaded embedding models. |
| `CONTEXT_ENGINE_EMBEDDING_DEVICE` | Where the embedding model runs: `auto`, `cpu`, or `cuda`. |
| `CONTEXT_ENGINE_RESOURCE_INDEX` | Document index profile. Same values as the `resource_index` key. |
| `CONTEXT_ENGINE_QDRANT_URL` | Qdrant HTTP service URL. When unset, Potpie uses embedded Qdrant Edge under `index/qdrant` in the Potpie home directory. |
| `CONTEXT_ENGINE_QDRANT_API_KEY` | Qdrant API key, if the service requires one. |
| `CONTEXT_ENGINE_LOG_LEVEL` | Daemon log level. Default `INFO`. |
| `POTPIE_MANAGED_URL`, `POTPIE_MANAGED_TOKEN` | Managed host URL and API key. They take precedence over the host saved by `potpie host set`. `POTPIE_MANAGED_TOKEN` applies only when `POTPIE_MANAGED_URL` is set. |
| `POTPIE_ALLOW_INSECURE_HOST` | One `host[:port]` for which `POTPIE_MANAGED_URL` may use plain `http://`. |
| `GITBUCKET_TOKEN`, `POTPIE_GITBUCKET_TOKEN` | GitBucket token for a non-interactive `potpie gitbucket login`. |
| `POTPIE_HARNESS_HOME` | Directory that replaces your home directory as the root for coding agent skill directories. |
| `POTPIE_TELEMETRY_DISABLED` | `1` blocks all outbound telemetry. |
| `POTPIE_PLAIN` | `1` turns off rich terminal output and prints plain text. |
| `POTPIE_NO_LIVE` | `1` keeps rich output but stops live terminal repaints. |

## Graph backends

`potpie backend list` shows every profile. `*` marks the active profile.

| Profile | Storage |
| --- | --- |
| `falkordb_lite` | Embedded FalkorDB at `context_graph/falkordb.db` in the Potpie home directory. Set `CONTEXT_ENGINE_FALKORDB_LITE_PATH` to use another file. Default on Linux and Apple Silicon macOS. |
| `ladybug` | Embedded file-backed graph at `context_graph/ladybug.db` in the Potpie home directory. Set `CONTEXT_ENGINE_LADYBUG_PATH` to use another file. Default on Windows and Intel macOS. |
| `falkordb` | A FalkorDB server that you run. |
| `embedded` | A single JSON file, `graph.json` in the Potpie home directory, for small graphs. |
| `in_memory` | In-memory store for tests. Data doesn't persist. |
| `postgres`, `chroma`, `hosted` | Listed but not implemented. Commands against them return a not-implemented error. |

To choose a backend, pass `--backend <profile>` to `potpie setup`. Setup
saves it as the `backend` key in `config.json`, and every later daemon start
uses it unless `CONTEXT_ENGINE_BACKEND` is set. To check the backend, run
`potpie backend status` and `potpie backend doctor`.

The FalkorDB server backend reads `CONTEXT_ENGINE_FALKORDB_MODE=server` and
`CONTEXT_ENGINE_FALKORDB_URL` from the environment. Without `server` mode, the
`falkordb` profile uses the embedded store.

## Document search index

The document index makes imported documents searchable.

| Profile | Search |
| --- | --- |
| `qdrant_hybrid` | SQLite full-text search combined with vector search in embedded Qdrant Edge, or in a Qdrant service when `CONTEXT_ENGINE_QDRANT_URL` is set. The default. |
| `sqlite_fts` | SQLite full-text search only. Needs no other service. |
| `none` | No index. Document search returns no chunks. |

By default, `qdrant_hybrid` runs embedded Qdrant Edge inside the daemon and stores vectors under `index/qdrant` in the Potpie home directory. Only one Potpie process can hold the embedded store open at a time. Another process, such as a CLI command run with `CONTEXT_ENGINE_HOST_MODE=in_process` while the daemon runs, falls back to text search. On Windows ARM64, `qdrant-edge-py` has no wheel, so vector search requires `CONTEXT_ENGINE_QDRANT_URL`.

When `CONTEXT_ENGINE_QDRANT_URL` is set, `qdrant_hybrid` connects to that Qdrant service and sends `CONTEXT_ENGINE_QDRANT_API_KEY` if set. Qdrant stores vectors and pot and document identifiers. SQLite stores the document text, cached embeddings, and pending vector updates and deletions. If Qdrant is unavailable, text search still works. A background worker sends pending vectors when Qdrant is available again, without computing the embeddings again.

To use an external Qdrant service or switch to text search only, see [Add documents](/products/potpie/guides/documents/#use-an-external-qdrant-service).
