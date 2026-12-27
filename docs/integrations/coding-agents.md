---
title: Coding agents
description: Install, update, and remove Potpie skills in Claude Code, Codex, Cursor, and OpenCode.
sidebar:
  order: 40
---

Potpie installs skills into your coding agent. A skill tells the coding agent
how to read and record context with the Potpie CLI. Skills don't sign in to
providers or register sources in a pot. For those tasks, see
[Source control](/products/potpie/integrations/source-control/) and
[Project tools](/products/potpie/integrations/project-tools/).

## Supported coding agents

Potpie writes skills and an instruction file to these paths. Global paths are
relative to your home directory. Project paths are relative to the repository
root.

| Coding agent | `--agent` value | Global skills | Global instruction file | Project skills | Project instruction file |
| --- | --- | --- | --- | --- | --- |
| Claude Code | `claude` | `~/.claude/skills/` | `~/.claude/CLAUDE.md` | `.claude/skills/` | `CLAUDE.md` |
| OpenAI Codex | `codex` | `~/.agents/skills/` | `~/.codex/AGENTS.md` | `.agents/skills/` | `AGENTS.md` |
| Cursor | `cursor` | `~/.cursor/skills/` | none | `.cursor/skills/` | `AGENTS.md` |
| OpenCode | `opencode` | `~/.config/opencode/skills/` | none | `.opencode/skills/` | none |

To request support for another coding agent,
[open an issue on GitHub](https://github.com/potpie-ai/potpie/issues/new/choose).

## Install skills

The [quickstart](/products/potpie/quickstart/) runs `potpie setup`, which
installs skills for the coding agent that you choose. If Potpie is already set
up, you can install skills separately. For Codex, run this command:

```bash
potpie skills install --agent codex
```

By default, skills install globally, once per coding agent. If the coding agent
has an instruction file, a bundle install also writes a routing block to it.
The block sits between `<!-- potpie-start -->` and `<!-- potpie-end -->`.
Potpie replaces only that block and keeps the rest of the file.

To install into one repository instead, run this command from the repository
root:

```bash
potpie skills install --agent claude --scope project --path .
```

This example writes skills to `.claude/skills/` and updates the Potpie block in
the repository's `CLAUDE.md`. If you pass `--path` without `--scope`, Potpie
uses project scope. Pass the same `--scope project --path .` flags when you
check, update, or remove a project install.

## The skill bundle

The bundle contains these skills.

| Skill | Teaches the coding agent to |
| --- | --- |
| `potpie-cli` | Run and troubleshoot the `potpie` command. |
| `potpie-graph` | Read and write the graph with the `potpie graph` commands. |
| `potpie-repo-baseline` | Record a repository's purpose, services, environments, and dependencies. |
| `potpie-project-preferences` | Find project conventions before it writes or reviews code. |
| `potpie-debug-memory` | Use prior bugs, fixes, and failed attempts while it debugs. |
| `potpie-change-timeline` | Use recent changes, pull requests, tickets, and incidents. |
| `potpie-infra-architecture` | Use services, environments, deployments, and ownership. |
| `potpie-source-ingestion` | Add facts from a repository, pull request, ticket, or document when you ask. |
| `potpie-resource-document` | Import documents, summarize their sections, and link them to the graph. |

To install one skill, pass its ID:

```bash
potpie skills install potpie-debug-memory --agent cursor
```

An install by ID doesn't change the instruction file.

## Check and update skills

To check the installed skills for a coding agent, run this command:

```bash
potpie skills status --agent codex
```

After a bundle install, the output lists no `missing` or `outdated` skills.
The output can also list these states:

- `drifted`: the installed files differ from the files in this Potpie
  release. Drifted skills also appear under `outdated`.
- `disabled`: you removed the skill by ID.

Then open your coding agent in the repository and ask it to use Potpie to look
up project context.

After you upgrade Potpie, refresh the installed skills:

```bash
potpie skills update --agent codex
```

To update one skill, pass its ID. `update` skips a skill that you edited
locally. To replace an edited skill with the packaged version, run
`potpie skills install <id>` with the `--agent` value and scope flags of the
existing install, for example
`potpie skills install potpie-debug-memory --agent cursor`. Without `--agent`,
the command installs for Claude Code.

## Remove skills

To remove one skill, pass its ID:

```bash
potpie skills remove potpie-resource-document --agent claude
```

Potpie marks a skill removed by ID as disabled. Later bundle installs skip it.
To enable it again, install it by ID.

To remove every Potpie skill for a coding agent in the selected scope, use
`--all`:

```bash
potpie skills remove --all --agent claude
```

`--all` also removes the Potpie block from the instruction file. If the file
contained only that block, Potpie deletes the file.
