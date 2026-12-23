---
title: Manage pots and sources
description: Create and switch pots, route repositories to pots, and register sources.
sidebar:
  order: 32
---

Create pots, choose which pot each repository uses, and register the sources that a pot draws context from. For what a pot is and when to split one, see [Pots and sources](/products/potpie/concepts/pots-and-sources/).

## Create and switch pots

Use these commands to list, create, select, inspect, and rename pots:

```bash
potpie pot list
potpie pot create payments --repo . --use
potpie pot use payments
potpie pot info
potpie pot rename payments billing
```

`pot create --repo <path>` registers the repository as a source of the new pot and makes the new pot the repository's default. To skip the default, add `--no-default`. `--use` makes the new pot the active pot. `potpie use <ref>` does the same as `potpie pot use <ref>`.

## Route a repository to a pot

An explicit `--pot <ref>` overrides repository routing. For how repository defaults, links, and the active pot decide the destination, see [Pots and sources](/products/potpie/concepts/pots-and-sources/).

Use these commands to inspect and change repository routing:

```bash
potpie pot linked
potpie pot default show
potpie pot default set payments
potpie pot default clear
```

The three `default` commands act on the current repository. To act on another repository, add `--repo <path>`.

If `potpie resolve` or `potpie search` returns results from another project, run `potpie pot linked` and `potpie pot default show` in the checkout. Fix the routing before you change the search terms.

## Register sources

Use these commands to register, list, check, and remove sources:

```bash
potpie source add <kind> <location>
potpie source list
potpie source status
potpie source remove <source-id>
```

On a local host, if the source isn't registered in the selected pot, the command succeeds and reports that nothing was removed (`"removed": null` in JSON).

Each source kind takes a different location:

| Kind | Location |
| --- | --- |
| `repo` | A path, a clone URL, or `host/owner/repo`. `.` or `current` registers the current repository. GitHub, GitLab, and GitBucket repositories all use `repo`. |
| `linear` | A Linear workspace, team, or issue. |
| `jira` | A Jira project or issue. |
| `confluence` | A Confluence space or page. |
| `notion` | A Notion workspace, database, or page. |
| `url` | A web page. |

Registering a source does not read it. Coding agents read a source and add facts from it when a task needs them, or when you ask them to.

When you register a repository source, Potpie makes the pot that repository's default. To skip the default, add `--no-default`. Registration uses the active pot. To register the source in another pot, add `--pot <ref>`.

## Reset or archive a pot

Both commands need `--confirm`:

```bash
potpie pot reset payments --confirm
potpie pot archive payments --confirm
```

`reset` deletes the pot's graph and stored documents and keeps the pot. `archive` deletes the same data and retires the pot. You cannot use an archived pot. `pot list` hides archived pots unless you add `--archived`.

You cannot undo either command. If you may need the data, [back up the pot](/products/potpie/guides/backup-and-restore/) first.
