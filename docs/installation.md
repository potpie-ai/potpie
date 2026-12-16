---
title: Installation
description: Install, upgrade, and uninstall the Potpie CLI, choose optional extras, and run setup without prompts.
sidebar:
  order: 2
---

## Requirements

Potpie needs the following software:

- Python 3.12, 3.13, or 3.14
- macOS, Linux, or Windows
- [uv](https://docs.astral.sh/uv/), which is recommended, or `pip`

## Install the CLI

Install Potpie from [PyPI](https://pypi.org/project/potpie/) as an isolated tool environment with `uv`:

```bash
uv tool install potpie
```

If you use `pip` instead, run this command:

```bash
python3 -m pip install --user potpie
```

The package adds two commands to your `PATH`: `potpie` and `potpie-daemon`. You run `potpie`. The `potpie setup` command starts `potpie-daemon`, and the `potpie daemon` commands start, stop, and restart it.

Check the install:

```bash
potpie --version
```

The output shows the versions of `potpie`, `potpie-context-engine`, and Python.

If your shell cannot find `potpie` after `uv tool install`, run `uv tool update-shell` and open a new terminal.

## Optional extras

The base install includes the CLI, the daemon, the embedded graph database, embedded document vector search, and the integration logins. Extras add the following features:

| Extra | Adds |
| --- | --- |
| `embeddings` | Semantic search with the `all-MiniLM-L6-v2` model on ONNX Runtime, on the CPU. About 60 MB, plus an 87 MB model that setup downloads once. |
| `embeddings-gpu` | The same model on an NVIDIA GPU, on Linux or Windows x64, with CUDA 13 and cuDNN 9 included. About 1.5 GB, and it needs NVIDIA driver 580 or newer. Install it instead of `embeddings`, never on top of it. |
| `ingest` | The GitHub client library and the reconciliation agent dependencies. |
| `telemetry` | Sentry error reporting and OpenTelemetry export. |
| `ui` | The [graph explorer](/products/potpie/guides/graph-explorer/) that `potpie ui` opens, and Pillow, which renders the animated logo in the setup wizard. Up to 8 MB, most of it Pillow. |
| `all` | Every extra in this table except `embeddings-gpu`, plus the Postgres backend and the observability packages of the context engine. |

The `local` extra adds nothing to a standard install, because the base install already includes its packages. The `daemon` extra adds the context engine's own HTTP service, which the local daemon does not need. The `auth` extra installs `keyring`, which only the end-to-end auth tests use.

To install an extra, put its name in brackets:

```bash
uv tool install "potpie[embeddings]"
```

Without `embeddings`, Potpie uses its built-in hashing embedder, `local-hashing-v1`, which downloads no model. Semantic matches are weaker, but every command works.

## Platform notes

The default graph backend and embedded vector store depend on the platform:

- On Linux and Apple Silicon macOS, the default graph backend is `falkordb_lite`, using upstream `falkordblite` 0.13.1 or newer. Its prebuilt Linux wheels for `x86_64` and ARM64 need glibc 2.34 or newer, such as Debian 12, Ubuntu 22.04, or RHEL 9, and need no C compiler.
- On Windows and Intel macOS, the default graph backend is `ladybug`, a file-backed store, because FalkorDBLite has no Windows or Intel macOS build. This also applies when you run `x86_64` Python under Rosetta on macOS. On Intel macOS, Ladybug links Homebrew's OpenSSL 3, so run `brew install openssl@3` before you start Potpie.
- On Windows ARM64, embedded Qdrant (`qdrant-edge-py`) has no wheel. Document text search works without it. For vector search on Windows ARM64, [use an external Qdrant service](/products/potpie/guides/documents/#use-an-external-qdrant-service).

Older Linux ARM64 environments may have a locally built `potpie-falkordblite` wheel installed. That package and `falkordblite` both provide the `redislite` module, so Potpie refuses to open the graph store if both are installed. To replace `potpie-falkordblite`, follow these steps. Run each `pip` command with the `python3` of the environment that runs Potpie.

1. Stop the daemon with `potpie daemon stop`.
2. Remove the old package with `python3 -m pip uninstall potpie-falkordblite`.
3. Upgrade Potpie with `python3 -m pip install --upgrade "potpie[local]"`. If both packages were already installed, run `python3 -m pip install --force-reinstall --no-deps falkordblite` to restore the files that the uninstall removed.
4. Start the daemon with `potpie daemon start`.

This migration keeps your Potpie home directory. For a `uv tool` install, reinstall Potpie into a new tool environment instead.

## Run setup without prompts

In scripts and CI, pass your choices as flags and add `--yes`:

```bash
potpie setup --repo . --agent codex --yes
```

With `--yes`, setup asks no questions. It creates a pot named `default`, or the name you pass with `--pot`. On a rerun in a repository that already uses another pot, pass `--pot <your existing pot>`, or setup makes `default` active and points the repository's default pot at it. It registers the repository from `--repo` and installs skills for the agent from `--agent`. `--agent` accepts `claude`, `codex`, `cursor`, or `opencode`. The default is `claude`. To list the setup steps without running them, add `--dry-run`.

## Upgrade

Upgrade the package:

```bash
uv tool upgrade potpie
```

If you installed with `pip`, run this command instead:

```bash
python3 -m pip install --user --upgrade potpie
```

A daemon from the earlier version keeps running after the upgrade. If the new version cannot use it, the next command that needs it stops it and starts one from the new version with the same backend, which adds a few seconds to that command. If the old daemon still works with the new version, commands keep using it, and it keeps running the old code until you restart it. Run this command after every upgrade:

```bash
potpie daemon restart
```

Then refresh the skills for your coding agent:

```bash
potpie skills update --agent <agent>
```

Replace `<agent>` with `claude`, `codex`, `cursor`, or `opencode`. This command updates the global skills. If you installed skills into a repository, also run it from the repository root with `--scope project --path .`.

## Uninstall

To remove the skills from your coding agent, run this command first:

```bash
potpie skills remove --all --agent <agent>
```

This command removes the global skills. If the agent has an instruction file, it also removes the Potpie block from that file. If you installed skills into a repository, also run it from the repository root with `--scope project --path .`.

Stop the daemon:

```bash
potpie daemon stop
```

Uninstall the package:

```bash
uv tool uninstall potpie
```

If you installed with `pip`, run this command instead:

```bash
python3 -m pip uninstall potpie
```

Uninstalling keeps your data. To delete the data, remove two directories:

- The Potpie home directory. This is `~/.potpie`, or `$CONTEXT_ENGINE_HOME` if you set it.
- The credentials directory. This is `~/.config/potpie`, or `$XDG_CONFIG_HOME/potpie` if you set `XDG_CONFIG_HOME`.

## Next step

To set up your first repository step by step, follow the [quickstart](/products/potpie/quickstart/).
