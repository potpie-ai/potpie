---
title: Coding harnesses and skills
description: Install, update, and remove Potpie skills in Claude Code, Codex, Cursor, and OpenCode.
---

## Supported harnesses

| Harness | `--agent` value | Global skills directory | Global instructions |
| --- | --- | --- | --- |
| Claude Code | `claude` | `~/.claude/skills/` | `~/.claude/CLAUDE.md` |
| OpenAI Codex | `codex` | `~/.agents/skills/` | `~/.codex/AGENTS.md` |
| Cursor | `cursor` | `~/.cursor/skills/` | none |
| OpenCode | `opencode` | `~/.config/opencode/skills/` | none |

To request another harness,
[open an issue](https://github.com/potpie-ai/potpie/issues/new/choose).

## Install skills

`potpie setup --agent <harness>` installs skills for you. To install or refresh
them separately:

```bash
potpie skills install --agent codex
```

By default skills install globally, once per harness. Installing the bundle
also adds or updates a short Potpie block in the harness's global instruction
file. Potpie edits only the section between `<!-- potpie-start -->` and
`<!-- potpie-end -->` and keeps everything else in the file.

To install into one repository instead:

```bash
potpie skills install --agent claude --scope project --path .
```

Project installs write skills into the repository (for example
`.claude/skills/`) and merge the Potpie block into the repository's
`AGENTS.md` or `CLAUDE.md`.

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

```bash
potpie skills status --agent codex
potpie skills update --agent codex
```

`status` lists skills as `installed`, `missing`, `outdated`, `drifted`
(installed, but edited since), or `disabled`. `update` refreshes everything
installed, or one skill when you name its ID. Run it after upgrading Potpie.

## Remove

```bash
potpie skills remove potpie-resource-pdf --agent claude
potpie skills remove --all --agent claude
```

A skill removed by ID is remembered as disabled, so later bundle installs skip
it until you install it again by ID. `--all` removes every Potpie skill for
that harness and takes the Potpie block back out of its instruction file. Add
`--scope project --path .` to clean up a repository install.
