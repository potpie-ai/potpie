---
title: Potpie
description: Give AI coding agents durable, project-specific context from a local context graph.
---

## What Potpie does

[Potpie](https://potpie.ai) keeps a **context graph** of your project for AI
coding agents. The graph stores sourced facts about your code and the way your
team works on it: decisions and their reasons, prior bugs and fixes, coding
preferences, owners, services and infrastructure, features, and recent changes.

Coding agents such as Claude Code, Codex, Cursor, and OpenCode read that context
before they plan, debug, review, or write code, and record what they learn when
they finish. Every later task starts from what earlier tasks found instead of
re-reading the same code, pull requests, and tickets.

![Potpie context graph demo](https://raw.githubusercontent.com/potpie-ai/potpie/main/assets/context_graph.gif)

## How it works

- **One CLI for people and agents.** Everything goes through the `potpie`
  command. Agents call the same commands you do, usually with `--json`.
- **Local by default.** A background daemon on your machine serves an embedded
  graph database under `~/.potpie`. You need no account and no server.
- **Agents do the reasoning.** Potpie installs skills into your coding harness
  that teach the agent when to read context and what to record. Potpie stores,
  validates, and ranks the facts; it does not call a model for you.
- **Evidence, not answers.** Reads return ranked, sourced evidence. Your agent
  decides what it means.

## Start here

1. [Install Potpie](./getting-started/installation.md).
2. Follow the [quickstart](./getting-started/quickstart.md) to set up your
   first repository and harness.
3. Read [core concepts](./getting-started/concepts.md) to learn the vocabulary:
   pots, sources, hosts, skills, and records.

## Guides

- [Using context](./guides/using-context.md): `resolve`, `search`, `record`,
  the timeline, and the graph explorer.
- [Coding harnesses and skills](./guides/coding-harnesses.md): install and
  maintain Potpie in Claude Code, Codex, Cursor, and OpenCode.
- [Integrations](./guides/integrations.md): connect GitHub, GitLab, GitBucket,
  Linear, Jira, and Confluence.
- [Pots and sources](./guides/pots-and-sources.md): organize projects, route
  repositories, back up and restore a graph.
- [Documents](./guides/documents.md): make PDFs, spreadsheets, and wiki pages
  searchable.
- [Managed hosts](./guides/managed-hosts.md): use a hosted context graph and
  share pots with your team.
- [Troubleshooting](./guides/troubleshooting.md): diagnose the daemon, the
  backend, and skills.

## Reference

- [CLI reference](./reference/cli.md)
- [Configuration](./reference/configuration.md)
- [Telemetry and privacy](./reference/telemetry.md)

## Community and support

- [GitHub Issues](https://github.com/potpie-ai/potpie/issues): bugs and feature
  requests
- [Discord](https://discord.gg/ryk5CMD5v6): community discussion and support
- [Contributing guide](https://github.com/potpie-ai/potpie/blob/main/.github/CONTRIBUTING.md):
  set up a development environment and open a pull request

Potpie is licensed under the
[Apache 2.0 License](https://github.com/potpie-ai/potpie/blob/main/LICENSE).
