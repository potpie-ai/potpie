---
title: Back up and restore a pot
description: Export a portable snapshot and merge it into a destination pot.
sidebar:
  order: 35
---

## Export a snapshot

1. Confirm which pot you are backing up:

   ```bash
   potpie pot info
   ```

2. Export the pot to a JSON file. Name the pot with `--pot`. Without it, the command exports the repository's default pot when one is set, which can differ from the active pot:

   ```bash
   potpie graph export backup.json --pot <name>
   ```

The snapshot contains the context graph and the text of imported documents. To leave out the document text, add `--graph-only`. To replace an existing file, add `--overwrite`. The file holds your project's data, so store it where only people with access to the project can read it.

## Restore into another pot

1. Find the name of the destination pot:

   ```bash
   potpie pot list
   ```

2. Import the snapshot into that pot. This example uses an existing pot named `payments`:

   ```bash
   potpie graph import backup.json --pot payments --yes
   ```

`graph import` also reads the export folder that Potpie 2.1 wrote. Pass the folder instead of the file.

The import merges the snapshot into the destination pot. It does not make the destination an exact copy of the snapshot. `--yes` confirms the import without a prompt.

To inspect the result, run `potpie ui --pot payments`.
