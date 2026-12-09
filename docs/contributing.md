---
title: Contributing
description: Set up a Potpie development checkout, run the relevant tests, and report issues or propose changes.
sidebar:
  order: 90
---

## Set up a development checkout

1. Fork and clone [the potpie-ai/potpie repository](https://github.com/potpie-ai/potpie).
2. Install the prerequisites and dependencies, and build the graph explorer. Follow [Getting started in the contributing guide](https://github.com/potpie-ai/potpie/blob/main/.github/CONTRIBUTING.md#getting-started).
3. Run the Potpie CLI from your checkout:

   ```bash
   uv run potpie --help
   ```

## Run the tests

From the repository root, run `make test-root` to test the CLI, authentication, daemon, UI, documentation, parsing, and integrations. If you change the context engine, also run `make test-context-engine`. For focused test targets and the services that the recovery tests need, see [Testing in the contributing guide](https://github.com/potpie-ai/potpie/blob/main/.github/CONTRIBUTING.md#testing).

## Report an issue or propose a change

To report a problem, [open a GitHub issue](https://github.com/potpie-ai/potpie/issues/new/choose). Include the affected command, the steps to reproduce the problem, and the result you expected.

Before you start a large change to public behavior or to more than one package, discuss it in an issue. When you submit a fix, follow [Submitting pull requests in the contributing guide](https://github.com/potpie-ai/potpie/blob/main/.github/CONTRIBUTING.md#submitting-pull-requests), and describe how you tested the change.
