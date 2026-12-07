---
title: Configuration
description: Potpie's home directory, config keys, environment variables, graph backends, and document search index.
sidebar:
  hidden: true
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
```

`set` accepts only the keys in the following table and refuses any other key.
`unset` accepts any key. `list` and `get` redact values whose key names a
token, secret, password, API key, or credential.

| Key | Purpose |
| --- | --- |
| `profile` | Setup profile. `potpie setup` writes `local`. |
| `backend` | Graph backend profile chosen at setup. |
| `home` | Potpie home directory recorded at setup. |
| `embedder` | Embedding mode: `auto`, `sentence-transformers`, `local` (hashing embedder), or `none`. |
| `embedding_model` | Sentence-transformer model name. Default `all-MiniLM-L6-v2`. |
| `embedding_cache` | Directory for downloaded embedding models. Default `~/.potpie/models/sentence-transformers`. |
| `resource_index` | Document index profile: `qdrant_hybrid` (default), `sqlite_fts`, or `none`. |
| `graph.protocols` | `on` or `off` (default). Turns on the optional protocol ontology. |
| `ledger.binding`, `ledger.org`, `ledger.url` | Event Ledger binding. `potpie ledger use` sets these keys. |

The daemon reads configuration when it starts. After you change a key, run
`potpie daemon restart`.

## Environment variables

For the embedding and document index settings, an environment variable takes
precedence over the matching key in `config.json`. Set the variable in the shell
that starts the daemon, then restart the daemon.

| Variable | Purpose |
| --- | --- |
| `CONTEXT_ENGINE_HOME` | Potpie home directory. Default `~/.potpie`. |
| `CONTEXT_ENGINE_BACKEND` | Graph backend profile for the daemon. |
| `CONTEXT_ENGINE_HOST_MODE` | `daemon` (default) or `in_process`. `in_process` runs the engine inside each CLI process. |
| `CONTEXT_ENGINE_EMBEDDER` | Embedding mode. Same values as the `embedder` key. |
| `CONTEXT_ENGINE_EMBEDDING_MODEL` | Sentence-transformer model name. |
| `CONTEXT_ENGINE_EMBEDDING_CACHE` | Directory for downloaded embedding models. |
| `CONTEXT_ENGINE_RESOURCE_INDEX` | Document index profile. Same values as the `resource_index` key. |
| `CONTEXT_ENGINE_QDRANT_URL` | Qdrant URL. Default `http://127.0.0.1:6333`. |
| `CONTEXT_ENGINE_QDRANT_API_KEY` | Qdrant API key, if the service requires one. |
| `CONTEXT_ENGINE_LOG_LEVEL` | Daemon log level. Default `INFO`. |
| `POTPIE_MANAGED_URL`, `POTPIE_MANAGED_TOKEN` | Managed host URL and API key. They take precedence over the host saved by `potpie host set`. |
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
| `falkordb_lite` | Embedded FalkorDB at `~/.potpie/context_graph/falkordb.db`. Default on macOS and Linux. |
| `ladybug` | Embedded file-backed graph at `~/.potpie/context_graph/ladybug.db`. Default on Windows. |
| `falkordb` | A FalkorDB server that you run. |
| `neo4j` | A Neo4j server that you run. |
| `embedded` | A single JSON file, `~/.potpie/graph.json`, for small graphs. |
| `in_memory` | In-memory store for tests. Data doesn't persist. |
| `postgres`, `chroma`, `hosted` | Listed but not implemented. Commands against them return a not-implemented error. |

To choose a backend, run `potpie setup --backend <profile>`, or start the
daemon with `CONTEXT_ENGINE_BACKEND` set. To check the backend, run
`potpie backend status` and `potpie backend doctor`.

Server backends read their connection settings from the environment:

- Neo4j: `CONTEXT_ENGINE_NEO4J_URI`, `CONTEXT_ENGINE_NEO4J_USERNAME`, and
  `CONTEXT_ENGINE_NEO4J_PASSWORD`.
- FalkorDB: `CONTEXT_ENGINE_FALKORDB_MODE=server` and
  `CONTEXT_ENGINE_FALKORDB_URL`. Without `server` mode, the `falkordb` profile
  uses the embedded store.

## Resource search index

The document index makes imported documents searchable.

| Profile | Search |
| --- | --- |
| `qdrant_hybrid` | SQLite full-text search combined with vector search in Qdrant. The default. |
| `sqlite_fts` | SQLite full-text search only. Needs no other service. |
| `none` | No index. Document search returns no chunks. |

For `qdrant_hybrid`, run Qdrant as described in
[Semantic document search with Qdrant in Installation](/products/potpie/getting-started/installation/#semantic-document-search-with-qdrant),
or point Potpie at another Qdrant service:

```bash
export CONTEXT_ENGINE_QDRANT_URL="https://your-qdrant-host.example"
export CONTEXT_ENGINE_QDRANT_API_KEY="your-service-api-key"
potpie daemon restart
```

In PowerShell, set the same variables, then run `potpie daemon restart`:

```powershell
$env:CONTEXT_ENGINE_QDRANT_URL = "https://your-qdrant-host.example"
$env:CONTEXT_ENGINE_QDRANT_API_KEY = "your-service-api-key"
```

Qdrant stores vectors and pot and document identifiers. SQLite stores the
document text, cached embeddings, and pending vector updates. If Qdrant is
unreachable, text search still works. A background worker sends the pending
vectors when Qdrant is reachable again, without computing the embeddings again.

To use text search only, run these commands:

```bash
potpie config set resource_index sqlite_fts
potpie daemon restart
```
