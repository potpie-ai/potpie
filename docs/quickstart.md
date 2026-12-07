---
title: Quickstart
description: Set up Potpie for a repository and a coding harness, then read and record your first context.
sidebar:
  order: 2
---

## Before you start

Open a terminal in the repository you want agents to work on. Install the CLI
with `uv tool install potpie` if you haven't already. See [Installation](/products/potpie/getting-started/installation/)
for prerequisites and other install methods.

## 1. Run setup

```bash
potpie setup
```

In an interactive terminal, the setup wizard asks which coding harness and
integrations to configure. It then:

1. creates the Potpie home directory and `config.json`,
2. provisions the local graph backend,
3. creates and activates a pot named `default`,
4. starts the background daemon,
5. registers the current repository as a source of that pot, and
6. installs Potpie skills into your harness.

![Potpie setup wizard](https://raw.githubusercontent.com/potpie-ai/potpie/main/assets/wiz_screen.png)

To skip the prompts, pass the choices as flags:

```bash
potpie setup --repo . --agent codex --yes
```

`--agent` accepts `claude` (the default), `codex`, `cursor`, or `opencode`. Run
`potpie setup --dry-run` to list the steps without changing anything. Setup is
idempotent, so you can run it again at any time to repair a missing step.

## 2. Check readiness

```bash
potpie status
```

`status` reports whether the daemon is up, which pot is active, whether the
graph backend is ready, how many facts the graph holds, and which skills are
missing or outdated. For a deeper check, run `potpie doctor`.

`status` reports skills for the `claude` harness unless you pass
`--harness <name>`.

## 3. Work in your harness

Open the harness you chose during setup and ask it to use Potpie for the
repository, for example:

> Use Potpie to learn this repository's baseline, then fix the failing login test.

![Potpie in OpenAI Codex](https://raw.githubusercontent.com/potpie-ai/potpie/main/assets/codex_potpie.png)

You do not run a separate ingestion step. The installed skills teach the agent
to pull context before a task, add what it discovers about the repository, and
record decisions, fixes, and preferences when it finishes.

## 4. Try the core commands yourself

Record a decision:

```bash
potpie record --type decision \
  --summary "Use uv for Python dependency management" \
  --detail rationale="One lockfile for every workspace package"
```

Pull context for a task:

```bash
potpie resolve "how do we manage dependencies?"
```

Look up something specific:

```bash
potpie search "dependency management"
```

Each result names the fact, its source, its confidence, and a follow-up command
to explore the facts around it.

## 5. Explore the graph

```bash
potpie ui
```

This opens the graph explorer, served by the local daemon, in your browser.
Pass `--no-open` to print the URL instead.

![Potpie web UI](https://raw.githubusercontent.com/potpie-ai/potpie/main/assets/web_ui.png)

## Next steps

- Learn [what the context graph stores](/products/potpie/concepts/context-graph/).
- Connect [source control](/products/potpie/integrations/source-control/) or [project tools](/products/potpie/integrations/project-tools/).
- Learn how to [read and record context](/products/potpie/guides/using-context/).
