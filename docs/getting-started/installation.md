---
title: Installation
description: Install the Potpie CLI from PyPI with uv or pip.
---

## Step 1: install the CLI through [PyPI](https://pypi.org/project/potpie/) with `uv` or `pip`

```bash
uv tool install potpie
```

or:

```bash
python3 -m pip install --user potpie
```

> [!NOTE]
> Use `uv tool install potpie` to isolate the CLI from other Python packages.

## Resource semantic search

The default `qdrant_hybrid` resource index combines SQLite text search with
vectors in Qdrant. Potpie runs Qdrant inside its own process (Qdrant Edge) and
stores the vectors under `~/.potpie/index/qdrant`, so no service is needed.

Only one Potpie process can open these vectors at a time, and that process is
normally the daemon. Other processes, such as the CLI with
`CONTEXT_ENGINE_HOST_MODE=in_process` while the daemon runs, fall back to text
search, and `potpie resource index status` says why.

### Use a Qdrant service instead

Use a Qdrant service on Windows ARM64, where Qdrant Edge is not available, or
to keep vectors outside the Potpie home. A service does not share search
between machines: each Potpie home keeps its own collection and resolves hits
against its own resource text. Start a local service with Docker:

```bash
docker run -d --name potpie-qdrant -p 127.0.0.1:6333:6333 -v potpie-qdrant-data:/qdrant/storage qdrant/qdrant:v1.19.2
```

The same command works with `podman` in place of `docker`. The named volume
preserves vectors across container replacements; the port is bound to this
machine only. Start an existing stopped container with
`docker start potpie-qdrant` (or `podman start potpie-qdrant`).

Then set the service URL before starting the Potpie daemon:

```bash
export CONTEXT_ENGINE_QDRANT_URL="http://127.0.0.1:6333"
export CONTEXT_ENGINE_QDRANT_API_KEY="your-service-api-key"
```

In PowerShell:

```powershell
$env:CONTEXT_ENGINE_QDRANT_URL = "http://127.0.0.1:6333"
$env:CONTEXT_ENGINE_QDRANT_API_KEY = "your-service-api-key"
```

Set the API key only when the Qdrant service requires one. These commands apply
to the current shell; restart an already running daemon from that shell with
`potpie daemon restart` to pick up changes. Switching between embedded Qdrant
and a service republishes cached embeddings without re-embedding.

### What Qdrant stores

Qdrant stores vectors and pot/document routing identifiers, including document
slugs. Resource text stays in SQLite, along with cached embeddings and pending
vector updates and deletions. If Qdrant is unavailable, text search continues
and index status reports the reason. The background worker retries pending
work, reusing cached embeddings. Check it with `potpie resource index status`.

For text search alone, select `sqlite_fts`:

```bash
potpie config set resource_index sqlite_fts
potpie daemon restart
```

`CONTEXT_ENGINE_RESOURCE_INDEX=sqlite_fts` is the equivalent environment
override and takes precedence over the config key.

## Semantic embeddings

The `embeddings` extra adds sentence-transformers and the small
`all-MiniLM-L6-v2` model, which runs on the CPU by default. On Linux, PyPI's
torch build includes about 3 GB of CUDA libraries that the CPU does not use.
Install the CPU-only torch build to skip them:

```bash
uv tool install 'potpie[embeddings]' \
  --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
```

or:

```bash
python3 -m pip install --user 'potpie[embeddings]' \
  --extra-index-url https://download.pytorch.org/whl/cpu
```

### Run embeddings on a GPU

A GPU speeds up large indexing runs. Single searches are already fast on the CPU.

1. Install a torch build for your GPU:
   - On Linux with an NVIDIA GPU, install from PyPI without the CPU index:
     `uv tool install 'potpie[embeddings]'`. PyPI's Linux torch targets CUDA 13.
     For an older driver, pick a CUDA index from
     [pytorch.org](https://pytorch.org/get-started/locally/), such as
     `--index https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match`.
   - On Windows with an NVIDIA GPU, add
     `--index https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match`.
   - On Apple Silicon, the default install already supports the GPU (MPS).
2. Tell Potpie to use the GPU, then restart the daemon:

   ```bash
   potpie config set embedding_device auto
   potpie daemon restart
   ```

`auto` uses CUDA or MPS when torch finds one and the CPU otherwise. A torch
device name such as `cuda:1` selects one GPU. The
`CONTEXT_ENGINE_EMBEDDING_DEVICE` environment variable overrides the config key.

## Linux ARM64

Linux ARM64 and x86_64 use the upstream `falkordblite` distribution, version
0.13.1 or newer, like macOS. Its prebuilt Linux wheels need glibc 2.34 or newer,
such as Debian 12, Ubuntu 22.04, or RHEL 9, and no C compiler.

### Replacing a locally built `potpie-falkordblite` wheel

Before upstream published Linux ARM64 wheels, some Linux ARM64 environments
installed a `potpie-falkordblite` wheel built from this checkout. It was never
published to PyPI. It and `falkordblite` both own the `redislite` import, so
they must not coexist. Stop the daemon with `potpie daemon stop`, then in the
Python environment that runs Potpie remove the local wheel before upgrading:

```bash
python -m pip uninstall potpie-falkordblite
python -m pip install --upgrade "potpie[local]"
```

If both packages are already installed, Potpie refuses to open the graph store:
run `python -m pip uninstall potpie-falkordblite`, then
`python -m pip install --force-reinstall --no-deps falkordblite` to restore the
files the uninstall removed. This package migration preserves Potpie's data
directory. For a `uv tool` install, reinstall into a fresh isolated tool
environment instead of mixing packages.

Continue with [First steps](./first-steps.md) to run the setup wizard.
