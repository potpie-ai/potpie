---
title: Installation
description: Install the Potpie CLI from PyPI, choose optional extras, and set up semantic document search.
sidebar:
  order: 10
---

## Requirements

- Python 3.12, 3.13, or 3.14
- macOS, Linux, or Windows
- [uv](https://docs.astral.sh/uv/) (recommended) or `pip`
- Optional: Docker or Podman, to run Qdrant for semantic document search

## Install the CLI

Install Potpie from [PyPI](https://pypi.org/project/potpie/) as an isolated
tool with `uv`:

```bash
uv tool install potpie
```

Or with `pip`:

```bash
python3 -m pip install --user potpie
```

The install adds two commands to your `PATH`: `potpie` and `potpie-daemon`. You
run `potpie`; it starts and stops `potpie-daemon` for you.

Check the install:

```bash
potpie --version
```

If your shell cannot find `potpie` after a `uv tool install`, run
`uv tool update-shell` and open a new terminal.

## Optional extras

The base install covers the CLI, the local daemon, the embedded graph database,
and integration logins. Extras add heavier features:

| Extra | Adds |
| --- | --- |
| `embeddings` | Sentence-transformer models for semantic search (installs PyTorch). |
| `ingest` | Source ingestion helpers for GitHub and reconciliation. |
| `telemetry` | Crash reporting and metrics delivery. |
| `ui` | The animated logo in the setup wizard. |
| `all` | Every extra above. |

Install extras with the usual syntax:

```bash
uv tool install "potpie[embeddings]"
```

Without `embeddings`, Potpie uses a built-in hashing embedder that needs no
model download. Semantic matches are weaker, but everything works.

## Semantic document search with Qdrant

Potpie can store documents such as PDFs, spreadsheets, and wiki pages for agents
to search (see [Add documents](/products/potpie/guides/documents/)). The default document index,
`qdrant_hybrid`, combines SQLite full-text search with vectors stored in a
[Qdrant](https://qdrant.tech/) service.

Qdrant is optional. When it is not running, document text search keeps working,
and `potpie resource index status` reports why vector search is unavailable.

To run Qdrant locally:

```bash
docker run -d --name potpie-qdrant -p 127.0.0.1:6333:6333 \
  -v potpie-qdrant-data:/qdrant/storage qdrant/qdrant:v1.19.2
```

The same command works with `podman`. The named volume keeps vectors across
container restarts, and the port is bound to this machine only. Start a stopped
container again with `docker start potpie-qdrant`.

Potpie connects to `http://127.0.0.1:6333` by default. To use another Qdrant
service, or to use text search only, see
[Resource search index](/products/potpie/reference/configuration/#resource-search-index).

## Platform notes

- **Windows.** The default graph backend is `ladybug`, a file-backed store,
  because FalkorDBLite has no Windows build. macOS and Linux default to
  `falkordb_lite`.
- **Linux ARM64.** The default graph backend needs
  `potpie-falkordblite==0.10.0.post1` (glibc 2.36 or newer, such as Debian 12).
  If an older environment has the upstream `falkordblite` package installed,
  stop the daemon, uninstall `falkordblite`, then install
  `potpie-falkordblite`. The two packages provide the same module and must not
  be installed together. For a `uv tool` install, reinstall into a fresh tool
  environment instead.

## Upgrade

```bash
uv tool upgrade potpie
potpie daemon restart
```

A daemon started by an older Potpie version keeps running after an upgrade.
The CLI reports it as `stale`, and `potpie daemon restart` replaces it. Run
`potpie skills update --agent <harness>` afterwards to refresh agent skills.

## Uninstall

```bash
potpie daemon stop
uv tool uninstall potpie
```

Uninstalling keeps your data. To delete it, remove the Potpie home directory
(`~/.potpie`, or `$CONTEXT_ENGINE_HOME` if you set it) and the credentials
directory (`~/.config/potpie`). To remove installed agent skills first, run
`potpie skills remove --all --agent <harness>` before uninstalling.

## Next step

Continue with the [quickstart](/products/potpie/quickstart/).
