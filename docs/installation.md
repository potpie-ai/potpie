---
title: Installation
description: Install, upgrade, and uninstall the Potpie CLI, move from a Python release, and run setup in scripts.
sidebar:
  order: 2
---

## Requirements

Potpie runs on these systems, on x64 and ARM64. It needs no Python and no database server.

- macOS 13.3 or newer
- Linux with glibc 2.28 or newer, such as Debian 10, Ubuntu 20.04, or RHEL 8
- Windows

## Install the CLI

On macOS and Linux, run the install script:

```bash
curl -fsSL https://github.com/potpie-ai/potpie/releases/latest/download/install.sh | sh
```

On Windows, run this command in PowerShell:

```powershell
irm https://github.com/potpie-ai/potpie/releases/latest/download/install.ps1 | iex
```

The script downloads the release for your system, compares it with the SHA-256 that the release publishes, and installs two programs: `potpie` and `potpie-daemon`. You run `potpie`, which starts `potpie-daemon` when it needs it. To install one release, set `POTPIE_VERSION`, such as `POTPIE_VERSION=2.2.0`, for the shell that runs the script.

Check the install:

```bash
potpie --version
```

If your shell cannot find `potpie`, put the folder that the script printed on your `PATH`, and open a new terminal.

To move from Potpie 2.1 or earlier, follow [Move from a Python release](#move-from-a-python-release).

### Install without the script

Download the archive for your system from the [releases page](https://github.com/potpie-ai/potpie/releases), unpack it, and keep its files in one folder that is on your `PATH`. To check where an archive was built, run `gh attestation verify <archive> --repo potpie-ai/potpie`.

Apple has not notarized the macOS programs. If you download an archive with a browser, macOS refuses to start them. After you check the archive, remove the mark that the browser added:

```bash
xattr -dr com.apple.quarantine <folder>
```

The install script is not affected, because `curl` adds no such mark.

## Embedding model

`potpie setup` downloads ONNX Runtime and the `all-MiniLM-L6-v2` model once, about 110 MB, and stores them in `~/.potpie/models`. The model runs on your machine, on the CPU.

To download nothing, run `potpie setup --embeddings local`. Potpie then uses its built-in hashing embedder. Every command works, but a search finds fewer passages that use other words than your query.

## Run setup without prompts

`potpie setup` asks no questions, so the same command works in a terminal, a script, and CI:

```bash
potpie setup --repo . --agent codex
```

Setup creates a pot named `default`, or the name you pass with `--pot`. It registers the repository from `--repo`, and installs skills for the agent from `--agent`: `claude`, `codex`, `cursor`, `opencode`, or `default` for none. Without `--agent`, it installs them for `claude`. If the repository already has a default pot, setup keeps it. To list the steps without running them, add `--dry-run`.

Setup exits with `3` when one of its steps failed. Correct the problem that it names, and run it again.

## Upgrade

Run the install script again. Then restart the daemon and refresh the skills of your coding agent:

```bash
potpie daemon restart
potpie skills update --all --agent <agent>
```

Replace `<agent>` with `claude`, `codex`, `cursor`, or `opencode`. This command updates the global skills. If you installed skills into a repository, also run it from the repository root with `--scope project --path .`.

## Move from a Python release

Potpie 2.1 and earlier are Python packages, and they store their data in another format. `uv tool upgrade` and `pip` do not install 2.2 or later. `potpie setup` converts that data once. Until then, every other command of the new release refuses with `home_needs_upgrade` and changes nothing.

1. Keep the Python release installed. If its graph is in FalkorDB or Ladybug, which are the defaults, only that release can read it.

2. Stop its daemon:

   ```bash
   potpie daemon stop
   ```

   To stop a daemon of Potpie 2.0.0, end its process.

3. Install the new release with the script. The script leaves the older `potpie` in place and prints the command for the next step.

4. Run that command. On macOS and Linux, it is this one:

   ```bash
   ~/.local/share/potpie/bin/potpie setup
   ```

   If setup cannot find the Python release, name the Python of its environment. For an install with `uv tool`, that is this file:

   ```bash
   ~/.local/share/potpie/bin/potpie setup \
     --reader ~/.local/share/uv/tools/potpie/bin/python
   ```

   If you run your own FalkorDB server, set `CONTEXT_ENGINE_FALKORDB_MODE=server` and `CONTEXT_ENGINE_FALKORDB_URL` for this command. Setup copies the graph from the server and does not change it.

5. Search for something that you know is in the graph:

   ```bash
   ~/.local/share/potpie/bin/potpie search "<phrase>"
   ```

6. Remove the Python release with `uv tool uninstall potpie` or `python3 -m pip uninstall potpie`. Then run the install script again, so that `potpie` starts the new release.

Setup keeps pots, records, history, and documents, and moves the old files to `~/.potpie/backups`. Each pot also keeps the original form of every plan, receipt, and inbox item, and any part of a record that the new format has no place for. Records and documents that belonged to no pot are kept too, and setup names the pot that holds them. A graph plan that was proposed and not committed becomes a conflict, so propose it again. Its original status stays with the plan. If an older Potpie writes during the upgrade, setup converts the home again so that the write is kept.

Setup shortens names over 511 bytes, such as the key of a decision with a long summary, and says how many it changed. The full name stays on the record as `legacy_key`. Commands and writes that use the full name reach the shortened record.

To go back, run `potpie setup --restore-backup`. This works until the new release writes to the graph. After that, Potpie refuses, because the backup does not have the new records. It also refuses if the backup is damaged or the list of pots is incomplete. If you changed pots or settings since the upgrade, the answer names the files in `set_aside` that keep your changes.

## Uninstall

To remove the skills from your coding agent, run this command first:

```bash
potpie skills remove --all --agent <agent>
```

This command removes the global skills. It keeps files that you wrote or changed, and names their folders. If the agent has an instruction file, it also removes the Potpie block from that file. If you installed skills into a repository, also run it from the repository root with `--scope project --path .`.

Stop the daemon, then delete the programs. On macOS and Linux:

```bash
potpie daemon stop
rm -r ~/.local/share/potpie
rm ~/.local/bin/potpie ~/.local/bin/potpie-daemon
```

On Windows, delete `%LOCALAPPDATA%\Programs\potpie` and remove its `bin` folder from your `Path`.

Uninstalling keeps your data. To delete the data, remove two directories:

- The Potpie home directory. This is `~/.potpie`, or `$CONTEXT_ENGINE_HOME` if you set it.
- The credentials directory. This is `~/.config/potpie`, or `$XDG_CONFIG_HOME/potpie` if you set `XDG_CONFIG_HOME`.

## Next step

To set up your first repository step by step, follow the [quickstart](/products/potpie/quickstart/).
