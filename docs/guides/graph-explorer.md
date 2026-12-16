---
title: Explore the graph
description: Open the graph explorer for the active pot or choose a different pot to inspect.
sidebar:
  order: 31
---

## Open the explorer

The explorer comes with the `ui` extra. If you installed Potpie without it, add it and restart the daemon, which serves the explorer:

```bash
uv tool install "potpie[ui]"
potpie daemon restart
```

`uv tool install` replaces the extras of an existing install, so list every extra you use, such as `"potpie[ui,embeddings]"`. With `pip`, run `python3 -m pip install --user "potpie[ui]"`. Without the extra, `potpie ui` exits with these steps.

From your repository, run:

```bash
potpie ui
```

The command opens the graph explorer in your browser. Without `--pot`, the command does not name a pot, and the explorer shows the active pot. It does not use the repository's default pot, so if lookups in this repository use a different pot, open it with `--pot` as shown in [Inspect a different pot](#inspect-a-different-pot). The local daemon serves the explorer, even when the pot is on a managed host. The explorer shows the entities in the context graph and the relationships between them.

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
