---
title: Pots and sources
description: Create and switch pots, route repositories to pots, register sources, and back up a graph.
---

## Pots

A pot is an isolated graph. Use one per project, or one per team when several
repositories share context.

```bash
potpie pot list
potpie pot create payments --repo . --use
potpie pot use payments
potpie pot info
potpie pot rename payments billing
```

`pot create --repo <path>` registers a repository source and makes the new pot
that repository's default. `--use` also makes it the active pot. `potpie use
<ref>` is a shortcut for `potpie pot use <ref>`.

## How commands choose a pot

1. `--pot <ref>` on the command.
2. The default pot of the repository you are in.
3. The active pot.

Inspect and change repository routing with:

```bash
potpie pot linked
potpie pot default show
potpie pot default set payments
potpie pot default clear
```

All three `default` commands accept `--repo <path>`; they use the current
repository otherwise.

## Sources

```bash
potpie source add <kind> <location>
potpie source list
potpie source status
potpie source remove <source-id>
```

| Kind | Location |
| --- | --- |
| `repo` | A path, `owner/repo`, or a URL. `.` or `current` registers the current repository. GitHub, GitLab, and GitBucket repositories all use `repo`. |
| `linear` | A Linear workspace, team, or issue. |
| `jira` | A Jira project or issue. |
| `confluence` | A Confluence space or page. |
| `notion` | A Notion workspace, database, or page. |
| `url` | A web page. |

Registering a source does not scan or ingest it. Agents add facts from it as
tasks need them, or when you ask them to ingest it.

Repository sources set the pot as that repository's default. Pass
`--no-default` to skip that, and `--pot <ref>` to register into a pot other
than the resolved one.

## Back up and restore

```bash
potpie graph export backup.json
potpie graph export backup/ --overwrite
potpie graph import backup.json --pot payments --yes
```

`export` writes a portable snapshot of a pot, including the text of imported
documents unless you pass `--graph-only`. `import` merges a snapshot into a pot.

## Reset and archive

```bash
potpie pot reset payments --confirm
potpie pot archive payments --confirm
```

`reset` clears a pot's graph and stored documents and keeps the pot.
`archive` clears them and retires the pot; archived pots cannot be used and are hidden from `pot list` unless
you pass `--archived`. Both are permanent, so export first if you may need the
data.
