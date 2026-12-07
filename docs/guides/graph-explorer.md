---
title: Explore the graph
description: Open the graph explorer for the active pot or choose a different pot to inspect.
sidebar:
  order: 31
---

## Open the explorer

From your repository, run:

```bash
potpie ui
```

The local daemon opens a browser view of the resolved pot. Use it to inspect the entities in your project and the relationships between them. If you just completed setup, the graph can be empty: registering the repository does not add facts. Ask your coding agent to use Potpie to learn the repository, then open the explorer again.

## Inspect a different pot

Run `potpie pot list` to find its name or ID, then pass it explicitly:

```bash
potpie ui --pot payments
```

Use `--no-open` to print the explorer URL without launching a browser.
