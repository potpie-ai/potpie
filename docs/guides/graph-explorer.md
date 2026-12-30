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

The explorer shows the active local pot in your browser. If the repository has a different default pot, [name it explicitly](#inspect-a-different-pot). When a managed host is active, use `potpie --host local ui` for local pots. For a managed pot, open the managed host's website.

Right after setup, the graph can be empty, because registering a repository does not add facts. Ask your coding agent to use Potpie to learn the repository, and then open the explorer again.

## Inspect a different pot

1. Find the name or ID of the pot:

   ```bash
   potpie pot list
   ```

2. Open the explorer for that pot:

   ```bash
   potpie ui --pot payments
   ```

To print the explorer URL without opening a browser, add `--no-open`. The URL contains a single-use sign-in code, so open it once and do not share it.
