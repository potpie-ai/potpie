---
title: Quickstart
description: Set up Potpie for a repository and a coding agent, then read and record your first context.
sidebar:
  order: 3
---

In this tutorial, you set up Potpie for one repository and one coding agent. You then record a decision and read it back from the context graph.

## Before you start

You need the Potpie CLI. If `potpie --version` fails, install it first. See [Installation](/products/potpie/installation/).

Open a terminal in the repository that you want your coding agent to work on.

## 1. Run setup

Run setup, and name the coding agent that you use: `claude`, `codex`, `cursor`, or `opencode`:

```bash
potpie setup --agent claude
```

Setup asks no questions. It prints one line for each step, with `done`, `skipped`, or `failed`:

- It creates the Potpie home directory (`~/.potpie`) and its `config.json` file.
- It downloads the embedding model, about 110 MB, the first time.
- It creates a pot named `default`, makes it the active pot, and starts the daemon.
- It registers the current repository as a source of that pot.
- It installs the Potpie skills for your coding agent.

You can run `potpie setup` again at any time, for example to repair a step that failed. It does not register a repository twice, and it keeps the default pot of a repository that has one.

To sign in to GitHub, Linear, or Atlassian, see [Source control](/products/potpie/integrations/source-control/) and [Project tools](/products/potpie/integrations/project-tools/).

## 2. Check readiness

Check that the daemon, the pot, and the graph backend are ready:

```bash
potpie status
```

The output starts with these lines:

```text
active_pot: default
backend_ready: true
daemon_up: true
```

The `counts` lines show what the graph holds. The `skills` lines list missing skills and the command that installs them. The `recommended_next_action` line suggests the next command to run.

`potpie status` checks the skills for Claude Code. If you chose another coding agent, pass its name, for example `potpie status --harness codex`. If a check fails, run `potpie doctor` for details.

## 3. Ask your coding agent to learn the repository

Open the coding agent that you chose in step 1, in the same repository. Paste this prompt:

> Use Potpie to build a baseline for this repository.

![Codex running Potpie commands for a repository](https://raw.githubusercontent.com/potpie-ai/potpie/main/assets/codex_potpie.png)

The `potpie-repo-baseline` skill tells the agent how to do this task. The agent reads the repository and its documentation, then writes what it finds to the graph with `potpie` commands. In its answer, the agent lists the `potpie` commands that it ran.

You do not run a separate ingestion command. Registering the repository in step 1 stored only its location. The agent reads the repository and writes the facts.

When the agent finishes, run `potpie status` again. The numbers under `counts` are higher than before.

On later tasks, the skills tell the agent to run `potpie resolve` before non-trivial work. The skills also tell it to record decisions, fixes, and preferences that later tasks can use.

## 4. Record and read a decision

Record a decision. The `decision` type needs a `rationale` detail:

```bash
potpie record --type decision \
  --summary "Use uv for Python dependency management" \
  --detail rationale="One lockfile for every workspace package"
```

The output shows the status of the write, the record ID, and the number of graph changes applied.

Ask for the context that a task needs:

```bash
potpie resolve "how do we manage dependencies?"
```

Each line starts with its evidence family in brackets, such as `[decisions]`, followed by the fact and the ID of its record. Your decision appears in the results.

Look up a specific phrase:

```bash
potpie search "dependency management"
```

The output has the same format as `potpie resolve`.

## 5. Explore the graph

Open the graph explorer:

```bash
potpie ui
```

The CLI prints the explorer URL and opens it in your browser. The daemon serves the explorer. To print the URL without opening a browser, run `potpie ui --no-open`.

![The Potpie graph explorer showing project entities and the links between them](https://raw.githubusercontent.com/potpie-ai/potpie/main/assets/web_ui.png)

## Next steps

- Learn [what the context graph stores](/products/potpie/concepts/context-graph/).
- Connect [source control](/products/potpie/integrations/source-control/) or [project tools](/products/potpie/integrations/project-tools/).
- Learn how to [read and record context](/products/potpie/guides/using-context/).
