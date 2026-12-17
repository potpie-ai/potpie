---
title: Quickstart
description: Set up Potpie for a repository and a coding agent, then read and record your first context.
sidebar:
  order: 3
---

In this tutorial, you set up Potpie for one repository and one coding agent. You then record a decision and read it back from the context graph.

## Before you start

You need the Potpie CLI. If `potpie --version` fails, install the CLI with `uv tool install potpie`. For prerequisites and other install methods, see [Installation](/products/potpie/installation/).

Open a terminal in the repository that you want your coding agent to work on.

## 1. Run setup

Start the setup wizard:

```bash
potpie setup
```

The wizard shows a checklist and marks each step as it completes. It creates the Potpie home directory (`~/.potpie`) and its `config.json` file. It then provisions the local graph backend and the state store, and starts the daemon.

![The Potpie setup wizard with its checklist of setup steps](https://raw.githubusercontent.com/potpie-ai/potpie/main/assets/wiz_screen.png)

After the checklist, the wizard asks four questions in this order:

1. Whether to log in to GitHub now. The wizard skips this question if GitHub is already connected.
2. Which integrations to connect: Linear, Atlassian, or neither.
3. Which coding agents get Potpie skills: Claude, Cursor, OpenCode, or Codex. Claude is selected by default.
4. What to name your first pot. Press Enter to accept the name `default`.

The wizard then creates the pot and makes it the active pot. It also registers the current repository as a source of that pot. When setup is done, the wizard prints that the pot is ready.

You can run `potpie setup` again at any time. A second run does not register the same repository twice, so you can rerun it to repair a step that failed. On every run, the pot question defaults to `default`. Type the name of your existing pot, or the wizard makes `default` the active pot and registers the repository there.

To run setup in a script or CI without questions, see [Run setup without prompts](/products/potpie/installation/#run-setup-without-prompts).

## 2. Check readiness

Check that the daemon, the pot, and the graph backend are ready:

```bash
potpie status
```

The first line of the output names the host, the daemon state, the active pot, and the backend state:

```text
profile=local daemon=up pot=default backend_ready=True
```

More lines follow when there is more to report. A `graph:` line shows the counts of what the graph holds. A `skills:` line lists missing skills and the command that installs them. A `next:` line suggests the next command to run.

`potpie status` checks the skills for Claude Code. If you chose another coding agent, pass its name, for example `potpie status --harness codex`. If a check fails, run `potpie doctor` for details.

## 3. Ask your coding agent to learn the repository

Open the coding agent that you chose in step 1, in the same repository. Paste this prompt:

> Use Potpie to build a baseline for this repository.

![Codex running Potpie commands for a repository](https://raw.githubusercontent.com/potpie-ai/potpie/main/assets/codex_potpie.png)

The `potpie-repo-baseline` skill tells the agent how to do this task. The agent reads the repository and its documentation, then writes what it finds to the graph with `potpie` commands. In its answer, the agent lists the `potpie` commands that it ran.

You do not run a separate ingestion command. Registering the repository in step 1 stored only its location. The agent reads the repository and writes the facts.

When the agent finishes, run `potpie status` again. The counts on the `graph:` line are higher than before.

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

The first line shows the pot, the inferred intent, the overall confidence, and the number of results. Each result line starts with its evidence family in brackets, such as `[decisions]`, followed by the fact and a relevance score. Your decision appears in the results.

Look up a specific phrase:

```bash
potpie search "dependency management"
```

The output has the same format as `potpie resolve`.

## 5. Explore the graph

The graph explorer comes with the `ui` extra. Install it, restart the daemon so it serves the explorer, and open the explorer:

```bash
uv tool install "potpie[ui]"
potpie daemon restart
potpie ui
```

`uv tool install` replaces the extras of an existing install, so list every extra you use, such as `"potpie[ui,embeddings]"`. With `pip`, run `python3 -m pip install --user "potpie[ui]"` instead. See [Explore the graph](/products/potpie/guides/graph-explorer/) for details.

The CLI prints the explorer URL and opens it in your browser. The daemon serves the explorer. To print the URL without opening a browser, run `potpie ui --no-open`.

![The Potpie graph explorer showing project entities and the links between them](https://raw.githubusercontent.com/potpie-ai/potpie/main/assets/web_ui.png)

## Next steps

- Learn [what the context graph stores](/products/potpie/concepts/context-graph/).
- Connect [source control](/products/potpie/integrations/source-control/) or [project tools](/products/potpie/integrations/project-tools/).
- Learn how to [read and record context](/products/potpie/guides/using-context/).
