---
title: Back up and restore a pot
description: Export a portable snapshot and merge it into a destination pot.
sidebar:
  order: 35
---

## Export a snapshot

Run `potpie pot info` to confirm which pot you are backing up, then export it:

```bash
potpie graph export backup.json
```

The snapshot includes the graph and imported document text. Use `--graph-only` to omit document text. Store the snapshot somewhere suitable for the project data it contains.

## Restore into another pot

Use `potpie pot list` to confirm the destination name. For example, to restore into an existing pot named `payments`:

```bash
potpie graph import backup.json --pot payments --yes
```

Import merges the snapshot into the destination; it does not replace the destination with an exact copy. To inspect the result, open `potpie ui --pot payments`.
