---
title: Coding agents
description: Install, update, and remove Potpie skills in Claude Code, Codex, Cursor, and OpenCode.
sidebar:
  order: 40
---

Potpie installs skills into your coding agent's host application, also called
a harness. Skills tell the agent how to read and record context with the
Potpie CLI. They don't sign in to providers or register sources in a pot.
For that, see [Source control](/products/potpie/integrations/source-control/) and
[Project tools](/products/potpie/integrations/project-tools/).

## Supported coding agents

| Harness | `--agent` value | Global skills directory | Global instructions |
| --- | --- | --- | --- |
| Claude Code | `claude` | `~/.claude/skills/` | `~/.claude/CLAUDE.md` |
| OpenAI Codex | `codex` | `~/.agents/skills/` | `~/.codex/AGENTS.md` |
| Cursor | `cursor` | `~/.cursor/skills/` | none |
| OpenCode | `opencode` | `~/.config/opencode/skills/` | none |

To request another harness,
[open an issue](https://github.com/potpie-ai/potpie/issues/new/choose).

## Install skills

[Initial setup](/products/potpie/quickstart/) installs skills for the
harness you choose. If Potpie is already set up, you can install skills
separately. For Codex:

```bash
potpie skills install --agent codex
```

By default, skills install globally, once per harness. Where the harness uses
an instruction file, Potpie adds or updates a routing block between
`<!-- potpie-start -->` and `<!-- potpie-end -->` and leaves the rest of the
file intact.

To install into one repository instead:

```bash
potpie skills install --agent claude --scope project --path .
```

Run this from the repository root. This example writes skills to
`.claude/skills/` and updates the Potpie block in the repository's `CLAUDE.md`.
Use the same `--scope project --path .` flags when checking, updating, or
removing a project install.

## The skill bundle

| Skill | Teaches the agent to |
| --- | --- |
| `potpie-cli` | Run and troubleshoot the `potpie` command. |
| `potpie-graph` | Read and write the graph through the workbench commands. |
| `potpie-repo-baseline` | Record a repository's purpose, services, environments, and dependencies. |
| `potpie-project-preferences` | Surface conventions before writing or reviewing code. |
| `potpie-debug-memory` | Use prior bugs, fixes, and failed attempts while debugging. |
| `potpie-change-timeline` | Use recent changes, pull requests, tickets, and incidents. |
| `potpie-infra-architecture` | Use services, environments, deployments, and ownership. |
| `potpie-source-ingestion` | Ingest a repository, pull request, ticket, or document on request. |
| `potpie-resource-markdown` | Import Markdown and HTML documents. |
| `potpie-resource-pdf` | Import PDFs. |
| `potpie-resource-spreadsheet` | Import spreadsheets and CSV files. |

Install a single skill by ID:

```bash
potpie skills install potpie-debug-memory --agent cursor
```

## Check and update

Check the installed skills for your harness:

```bash
potpie skills status --agent codex
```

For a fresh bundle install, check that no skills are missing or outdated.
`status` also flags `drifted` skills (edited since installation) and `disabled`
skills (removed by ID). Then open your coding agent in the repository and ask
it to use Potpie to look up project context.

After upgrading Potpie, refresh the installed skills:

```bash
potpie skills update --agent codex
```

Name a skill ID to update just that skill.

## Remove

```bash
potpie skills remove potpie-resource-pdf --agent claude
potpie skills remove --all --agent claude
```

A skill removed by ID is remembered as disabled, so later bundle installs skip
it until you install it again by ID. `--all` removes every Potpie skill for
that harness in the selected scope and removes its Potpie instruction block
where present.
