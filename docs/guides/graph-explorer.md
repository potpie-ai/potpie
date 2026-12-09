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

The command opens the graph explorer for the active pot in your browser. It does not use the repository's default pot. The local daemon serves the explorer, even when the pot is on a managed host. The explorer shows the entities in the context graph and the relationships between them.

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
