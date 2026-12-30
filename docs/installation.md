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

## Build from source

The native installers and release archives are pending. To use the Rust CLI now, install Git, stable Rust, a C/C++ toolchain, Make, Node.js 22 or later, and npm. Run these commands in a POSIX shell:

```bash
git clone https://github.com/potpie-ai/potpie.git
cd potpie
make programs
export PATH="$PWD/target/release:$PATH"
potpie --version
potpie-daemon --version
```

Both programs should print the same version. Keep the `ui` folder beside `potpie-daemon`. Add the absolute path of `target/release` to your shell profile to keep using this build in new terminals.

For a new installation, open your project and [run setup](./quickstart.md). If you have a Python installation, [convert its data first](#move-from-a-python-release).

## Install a native release

The recommended installers are pending publication on [GitHub Releases](https://github.com/potpie-ai/potpie/releases). Wait until the latest release includes the scripts before using these commands. `pip install potpie` and `uv tool upgrade potpie` stay on the Python CLI.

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

On macOS and Linux, the installer links the programs in `~/.local/bin` if those names are free. On Windows, it uses `%LOCALAPPDATA%\Programs\potpie\bin`. If your shell cannot find `potpie`, add the directory the installer prints to `PATH` and open a new terminal.

To move from Potpie 2.1 or earlier, follow [Move from a Python release](#move-from-a-python-release).

### Install without the script

Choose the archive for your operating system and CPU. For example, Linux on x64 uses `potpie-linux-x86_64.tar.gz`. Compare its SHA-256 digest with the entry in `SHA256SUMS` from the same release. If they differ, discard the archive. To check where the archive was built, run `gh attestation verify <archive> --repo potpie-ai/potpie`.

The 2.2.0 release requires signed and notarized macOS programs and signed Windows programs. If your operating system blocks a download, check the release and archive before proceeding.

Extract both programs and the `ui` folder into one directory on `PATH`. Run `potpie --version` and `potpie-daemon --version` to check that the versions match.

### Install with Cargo or pip

These package commands are pending publication:

| Package | Planned command | What you get |
| --- | --- | --- |
| `potpie` on crates.io | `cargo install potpie --locked` | The Rust CLI and daemon. The planned 2.2.0 crate omits the explorer pages. For `potpie ui`, use the GitHub archive or `make programs`. |
| `potpie-sdk` on PyPI | `python -m pip install potpie-sdk` | The [Python client](./reference/python-sdk.md) only. It connects to an installed daemon or a managed host. |

## Embedding model

`potpie setup` downloads ONNX Runtime and the `all-MiniLM-L6-v2` model once, about 110 MB, and stores them in `~/.potpie/models`. The model runs on your machine, on the CPU.

To download nothing, run `potpie setup --embeddings local`. Potpie then uses its built-in hashing embedder. Every command works, but a search finds fewer passages that use other words than your query.

## Run setup without prompts

`potpie setup` asks no questions, so the same command works in a terminal, a script, and CI:

```bash
potpie setup --repo . --agent codex
```

Setup creates a pot named `default`, or the name you pass with `--pot`. It registers the repository from `--repo`, and installs skills for the agent from `--agent`: `claude`, `codex`, `cursor`, `opencode`, or `default` for none. Without `--agent`, it installs them for `claude`. If the repository already has a default pot, setup keeps it. To list the steps without running them, add `--dry-run`.

Setup exits with `3` if a required step fails. A repository, agent, ONNX runtime, or model that you request explicitly makes that step required. Check the output for optional failures even when setup exits with `0`.

## Upgrade

For a source build, update your checkout and rerun `make programs`. For a native release, rerun the installer. Then restart the daemon and refresh the skills of your coding agent:

```bash
potpie daemon restart
potpie skills update --all --agent <agent>
```

Replace `<agent>` with `claude`, `codex`, `cursor`, or `opencode`. This command updates the global skills. If you installed skills into a repository, also run it from the repository root with `--scope project --path .`.

## Move from an older 2.2 release

A release can store its data in a new format. Until you run `potpie setup`, its other commands refuse such a home with `home_needs_upgrade` and change nothing. Stop the daemon first:

```bash
potpie daemon stop
potpie setup
```

Setup needs free disk space for a second copy of `~/.potpie/stores`, a third copy of `~/.potpie/stores/documents`, and 50 MB more. It deletes the old copy when the conversion is over. If setup stops early, run it again and it finishes.

An older `potpie` refuses the new format, and `potpie setup --restore-backup` cannot bring the old one back. If you may want to go back to the older release, copy `~/.potpie` before you run `potpie setup`.

## Move from a Python release

Potpie 2.0.0 through 2.1.0 store data in a different format. The native `potpie setup` converts the home once. Until then, graph commands return `home_needs_upgrade`. If you set `CONTEXT_ENGINE_HOME`, keep the same value throughout the upgrade.

1. Keep the Python release installed. If its graph is in FalkorDB or Ladybug, which are the defaults, only that release can read it.

2. Stop its daemon:

   ```bash
   potpie daemon stop
   ```

   To stop a daemon of Potpie 2.0.0, end its process.

   If you may want to go back to this release, copy `~/.potpie` now. Setup deletes the old data after the conversion.

   With Potpie 2.0.0, first end the `redis-server` process that its daemon leaves behind. That process saves the latest changes only when it ends, so a copy made before that lacks them.

   The copy has a custom Ladybug or FalkorDB Lite path that is inside the home. Copy a path outside the home separately. Include the adjacent Ladybug `.wal` file or FalkorDB Lite `appendonlydir` directory if present.

   On Unix, copy the targets of symbolic links separately. If `resources` is a symbolic link, setup reads the documents through the link and leaves its target as it is. A copy of the home can hold only the link.

3. [Build from source](#build-from-source) or use the installer once published. Keep agents and scripts stopped until you verify the conversion.

4. Return to your project. For the default macOS or Linux installer, put its directory first in this shell. The installer leaves the Python command in place:

   ```bash
   export PATH="$HOME/.local/share/potpie/bin:$PATH"
   ```

   On Windows, open a new PowerShell session. For a source build, keep the `PATH` from the build step. Run `potpie --version` and check that it reports the native version before running `potpie setup`.

   If setup cannot find the Python release, pass its interpreter with `--reader`. For example, with `uv tool` on Linux:

   ```bash
   potpie setup --reader ~/.local/share/uv/tools/potpie/bin/python
   ```

   If you run your own FalkorDB server, set `CONTEXT_ENGINE_FALKORDB_MODE=server` and `CONTEXT_ENGINE_FALKORDB_URL` for this command. Setup copies the graph from the server and does not change it.

   If the Python release used a graph path of its own, set `CONTEXT_ENGINE_LADYBUG_PATH` or `CONTEXT_ENGINE_FALKORDB_LITE_PATH` to the same value for this command. Without it, setup does not find that graph.

5. With the same native executable, list the pots and search for a known phrase in the original pot:

   ```bash
   potpie pot list
   potpie search "<phrase>" --pot <name>
   ```

6. If the results match, remove the Python release with `uv tool uninstall potpie` or `python3 -m pip uninstall potpie` in its environment. If the installer left the old command on `PATH`, rerun the installer. Check `potpie --version` in a new terminal.

Setup moves standard store directories into the home's `backups` directory with all their contents. For example, `$CONTEXT_ENGINE_HOME/context_graph/custom.db` moves with `context_graph`. If that file is the graph of your settings, setup converts it. If setup did not read it, the backup stays and setup names the file. A custom file outside the standard store locations, such as `$CONTEXT_ENGINE_HOME/graph.db`, stays in place.

Setup keeps pots, records, history, and documents. It compares the converted data with the old data, and then deletes the backup. Each pot also keeps the original form of every plan, receipt, and inbox item, and any part of a record that the new format has no place for. Records and documents that belonged to no pot are kept too, and setup names the pot that holds them. A graph plan that was proposed and not committed becomes a conflict, so propose it again. Its original status stays with the plan. If an older Potpie writes during the upgrade, setup converts the home again so that the write is kept.

If the old home has data that setup cannot convert in full, setup keeps the backup and says what only it contains. Examples are the graph of another backend, a file that no Potpie release wrote, and two entities that share one record ID. Setup stops and changes nothing if it cannot read a record, or if a symbolic link points to something that is not there.

Setup shortens names over 511 bytes, such as the key of a decision with a long summary, and says how many it changed. The full name stays on the record as `legacy_key`. Commands and writes that use the full name reach the shortened record.

To go back to the Python release, use the copy of `~/.potpie` from step 2. If setup kept a backup, you can also go back before any native graph writes: run `potpie daemon stop` and `potpie setup --restore-backup` with the native executable, then switch back to the Python CLI. Potpie refuses to restore after a write or if the backup is damaged or incomplete. `set_aside` lists any files that preserve newer settings or pot changes.

### Update scripts

- Export environment variables before running Potpie. The CLI no longer loads `.env` from the current directory.
- Replace wizard input with `setup --repo . --agent codex`, substituting your agent. `--yes` and `--scan` have no effect. Setup never reads the repository contents.
- Use `potpie auth status --verify` instead of `potpie status --verify`. `potpie linear logout` succeeds even without an account.
- Handle a cancelled prompt as exit `1` instead of `130`.
- Remove calls to the `cloud` placeholders. Use [managed hosts](./guides/managed-hosts.md) for a shared graph. The only local backend is `lmdb`.

## Uninstall

To remove the skills from your coding agent, run this command first:

```bash
potpie skills remove --all --agent <agent>
```

This command removes the global skills. It keeps files that you wrote or changed, and names their folders. If the agent has an instruction file, it also removes the Potpie block from that file. If you installed skills into a repository, also run it from the repository root with `--scope project --path .`.

Run `potpie daemon stop`. Remove the programs according to your installation method:

- For a source build, remove `target/release` from `PATH`. Delete `potpie`, `potpie-daemon`, and the `ui` directory from `target/release`.
- For an extracted archive, remove its directory from `PATH`. Delete the two programs and the bundled `ui` directory. Delete the directory itself only if it contains nothing else.
- For the default macOS or Linux installer, remove only the links in `~/.local/bin` that point into `~/.local/share/potpie`. Then remove `~/.local/share/potpie`.
- For the Windows installer, delete `%LOCALAPPDATA%\Programs\potpie` and remove its `bin` folder from your `Path`.
- For a Cargo installation, run `cargo uninstall potpie`.

Uninstalling keeps your data. To delete the data, remove two directories:

- The Potpie home directory. This is `~/.potpie`, or `$CONTEXT_ENGINE_HOME` if you set it.
- The credentials directory. This is `~/.config/potpie`, or `$XDG_CONFIG_HOME/potpie` if you set `XDG_CONFIG_HOME`.

## Next step

To set up your first repository step by step, follow the [quickstart](./quickstart.md).
