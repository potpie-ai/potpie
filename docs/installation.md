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
- Docker or Podman, if you want [vector search over imported documents](/products/potpie/guides/documents/#turn-on-vector-search-with-qdrant)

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

The base install includes the CLI, the daemon, the embedded graph database, and the integration logins. Extras add the following features:

| Extra | Adds |
| --- | --- |
| `embeddings` | The `sentence-transformers` package for semantic search. It installs PyTorch. |
| `ingest` | The GitHub client library and the reconciliation agent dependencies. |
| `telemetry` | Sentry error reporting and OpenTelemetry export. |
| `ui` | Pillow, which renders the animated logo in the setup wizard. |
| `all` | Every extra in this table, plus the Neo4j and Postgres backends and the observability packages of the context engine. |

The `daemon` and `local` extras add nothing to a standard install, because the base install already includes their packages. The `auth` extra installs `keyring`, which only the end-to-end auth tests use.

To install an extra, put its name in brackets:

```bash
uv tool install "potpie[embeddings]"
```

Without `embeddings`, Potpie uses its built-in hashing embedder, `local-hashing-v1`, which downloads no model. Semantic matches are weaker, but every command works.

## Platform notes

The default graph backend depends on the platform:

- On macOS and Linux, the default backend is `falkordb_lite`.
- On Windows, the default backend is `ladybug`, a file-backed store, because FalkorDBLite has no Windows build.
- On Linux ARM64, Potpie installs `potpie-falkordblite==0.10.0.post1` in place of the upstream `falkordblite` package. This package needs glibc 2.36 or newer, as in Debian 12.

The `potpie-falkordblite` and `falkordblite` packages provide the same Python module, so they must not be installed together. If an older Linux ARM64 environment has `falkordblite`, follow these steps:

1. Stop the daemon with `potpie daemon stop`.
2. Uninstall `falkordblite`.
3. Install `potpie-falkordblite`.

For a `uv tool` install, reinstall Potpie into a new tool environment instead.

## Run setup without prompts

In scripts and CI, pass your choices as flags and add `--yes`:

```bash
potpie setup --repo . --agent codex --yes
```

With `--yes`, setup asks no questions. It creates a pot named `default`, or the name you pass with `--pot`. It registers the repository from `--repo` and installs skills for the agent from `--agent`. `--agent` accepts `claude`, `codex`, `cursor`, or `opencode`. The default is `claude`. To list the setup steps without running them, add `--dry-run`.

## Upgrade

Upgrade the package:

```bash
uv tool upgrade potpie
```

A daemon from the earlier version keeps running after the upgrade, and the CLI reports it as `stale`. Restart the daemon to replace it:

```bash
potpie daemon restart
```

Then refresh the skills for your coding agent:

```bash
potpie skills update --agent <agent>
```

Replace `<agent>` with `claude`, `codex`, `cursor`, or `opencode`.

## Uninstall

To remove the skills from your coding agent, run this command first:

```bash
potpie skills remove --all --agent <agent>
```

Stop the daemon:

```bash
potpie daemon stop
```

Uninstall the package:

```bash
uv tool uninstall potpie
```

Uninstalling keeps your data. To delete the data, remove two directories:

- The Potpie home directory. This is `~/.potpie`, or `$CONTEXT_ENGINE_HOME` if you set it.
- The credentials directory. This is `~/.config/potpie`, or `$XDG_CONFIG_HOME/potpie` if you set `XDG_CONFIG_HOME`.

## Next step

To set up your first repository step by step, follow the [quickstart](/products/potpie/quickstart/).
