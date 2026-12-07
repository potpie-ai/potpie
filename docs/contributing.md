---
title: Contributing
description: Set up a Potpie development checkout, run the relevant tests, and report issues or propose changes.
sidebar:
  order: 60
---

## Development setup

Fork and clone [potpie-ai/potpie](https://github.com/potpie-ai/potpie). Follow the [development setup instructions](https://github.com/potpie-ai/potpie/blob/main/.github/CONTRIBUTING.md#getting-started) for prerequisites, workspace dependencies, and the graph explorer build. Run the CLI from your checkout with `uv run potpie --help`.

## Running tests

From the repository root, run `make test-root` for the CLI, daemon, integrations, parser, UI, and docs. Run `make test-context-engine` for changes to the engine itself. The [testing guide](https://github.com/potpie-ai/potpie/blob/main/.github/CONTRIBUTING.md#testing) lists focused checks and the services required by recovery tests.

## Reporting issues and proposing changes

[Open an issue](https://github.com/potpie-ai/potpie/issues/new/choose) with the affected command, the steps to reproduce the problem, and what you expected to happen. Discuss changes to public behavior or multiple packages before starting a large implementation. When submitting a fix, follow the [pull request guidelines](https://github.com/potpie-ai/potpie/blob/main/.github/CONTRIBUTING.md#submitting-pull-requests) and describe how you tested it.
