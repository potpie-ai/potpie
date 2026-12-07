---
title: Configuration
description: Potpie's home directory, config keys, environment variables, graph backends, and document search index.
sidebar:
  hidden: true
---

## Where Potpie keeps data

| Location | Contents |
| --- | --- |
| `~/.potpie/` | Potpie home: `config.json`, graph storage, pots, documents, daemon state, and logs. Override with `CONTEXT_ENGINE_HOME`. |
| `~/.config/potpie/` | Account and integration credentials, and telemetry identity, with owner-only permissions. Follows `XDG_CONFIG_HOME`. |

## Config keys

`potpie config` reads and writes `config.json` in the Potpie home directory.

```bash
potpie config list
potpie config get backend
potpie config set resource_index sqlite_fts
potpie config unset resource_index
```

`set` accepts only the keys below, so typos are refused. `list` and `get`
redact credentials.

| Key | Purpose |
| --- | --- |
| `profile` | Setup profile; `local` for a local install. |
| `backend` | Graph backend profile chosen at setup. |
| `home` | Potpie home directory recorded at setup. |
| `embedder` | Embedding mode: `auto`, `sentence-transformers`, `local` (hashing), or `none`. |
| `embedding_model` | Sentence-transformer model name, `all-MiniLM-L6-v2` by default. |
| `embedding_cache` | Directory for downloaded embedding models. |
| `resource_index` | Document index: `qdrant_hybrid` (default) or `sqlite_fts`. |
| `graph.protocols` | `on` or `off` (default): enable the optional protocol ontology. |
| `ledger.binding`, `ledger.org`, `ledger.url` | Event Ledger binding, set by `potpie ledger use`. |

The daemon reads configuration when it starts. Run `potpie daemon restart`
after changing a key.

## Environment variables

Environment variables take precedence over `config.json`. Set them in the shell
that starts the daemon, then restart it.

| Variable | Purpose |
| --- | --- |
| `CONTEXT_ENGINE_HOME` | Potpie home directory. Default `~/.potpie`. |
| `CONTEXT_ENGINE_BACKEND` | Graph backend profile for the daemon. |
| `CONTEXT_ENGINE_HOST_MODE` | `daemon` (default) or `in_process`, which runs the engine inside each CLI process. |
| `CONTEXT_ENGINE_EMBEDDER` | Embedding mode; same values as the `embedder` key. |
| `CONTEXT_ENGINE_EMBEDDING_MODEL` | Sentence-transformer model name. |
| `CONTEXT_ENGINE_RESOURCE_INDEX` | Document index profile; same values as the `resource_index` key. |
| `CONTEXT_ENGINE_QDRANT_URL` | Qdrant URL. Default `http://127.0.0.1:6333`. |
| `CONTEXT_ENGINE_QDRANT_API_KEY` | Qdrant API key, when the service requires one. |
| `POTPIE_MANAGED_URL`, `POTPIE_MANAGED_TOKEN` | Managed host URL and API key for this run, overriding `potpie host set`. |
| `POTPIE_HARNESS_HOME` | Root for harness skill directories instead of your home directory. |
| `POTPIE_TELEMETRY_DISABLED` | `1` disables all outbound telemetry. |
| `POTPIE_PLAIN` | `1` turns off the rich setup wizard for plain output. |
| `POTPIE_NO_LIVE` | `1` keeps the rich wizard but stops live terminal repaints. |

## Graph backends

`potpie backend list` shows the available profiles; `*` marks the active one.

| Profile | Storage |
| --- | --- |
| `falkordb_lite` | Embedded FalkorDB in the Potpie home. Default on macOS and Linux. |
| `ladybug` | Embedded file-backed graph. Default on Windows. |
| `falkordb` | A FalkorDB server you run. |
| `neo4j` | A Neo4j server you run. |
| `embedded` | A single JSON file in the Potpie home, for small graphs. |
| `in_memory` | In-memory store for tests; data does not persist. |

Choose a backend at setup with `potpie setup --backend <profile>`, or start the
daemon with `CONTEXT_ENGINE_BACKEND` set. Check it with `potpie backend status`
and `potpie backend doctor`.

Server backends read their connection settings from the environment, for
example `CONTEXT_ENGINE_NEO4J_URI`, `CONTEXT_ENGINE_NEO4J_USERNAME`, and
`CONTEXT_ENGINE_NEO4J_PASSWORD` for Neo4j, or `CONTEXT_ENGINE_FALKORDB_URL` for
FalkorDB.

## Resource search index

The document index makes imported documents searchable.

| Profile | Search |
| --- | --- |
| `qdrant_hybrid` | SQLite full-text search combined with vectors in Qdrant. The default. |
| `sqlite_fts` | SQLite full-text search only. Needs no other service. |

For `qdrant_hybrid`, run Qdrant as described in
[Installation](../../getting-started/installation/#semantic-document-search-with-qdrant),
or point Potpie at another service:

```bash
export CONTEXT_ENGINE_QDRANT_URL="https://your-qdrant-host.example"
export CONTEXT_ENGINE_QDRANT_API_KEY="your-service-api-key"
potpie daemon restart
```

In PowerShell:

```powershell
$env:CONTEXT_ENGINE_QDRANT_URL = "https://your-qdrant-host.example"
$env:CONTEXT_ENGINE_QDRANT_API_KEY = "your-service-api-key"
```

Qdrant stores vectors and pot and document identifiers. Document text, cached
embeddings, and pending updates stay in SQLite. When Qdrant is unreachable,
text search continues, and the background worker retries pending vectors once
it returns.

To use text search only:

```bash
potpie config set resource_index sqlite_fts
potpie daemon restart
```
