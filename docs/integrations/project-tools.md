---
title: Project tools
description: Connect Linear, Jira, or Confluence, verify read access, and register sources with a pot.
sidebar:
  order: 42
---

Connect a project tool so the Potpie CLI can read issues or pages. Signing in
stores local credentials; it doesn't register a source in a pot or ingest
anything. You can also connect providers during
[interactive setup](/products/potpie/quickstart/).

## Linear

```bash
potpie linear login
potpie linear ls
potpie linear select --org my-workspace --key ENG
```

Authorize access in your browser, then use `ls` to find the connected workspace.
Replace `my-workspace` with its URL key or name, and `ENG` with your team key.
`select` fetches issues for that team so you can check access. Run
`potpie linear login --add` to connect another workspace.

## Jira and Confluence

Both use your Atlassian account email and an
[Atlassian API token](https://id.atlassian.com/manage-profile/security/api-tokens).
Connect each product separately. At the login prompts, enter your email,
token, and site subdomain (for example, `myteam` for `myteam.atlassian.net`).

### Jira

```bash
potpie jira login
potpie jira ls
potpie jira select --key PROJ
```

Use `ls` to find an accessible project. Replace `PROJ` with its key to fetch
issues and verify access to that project.

### Confluence

```bash
potpie confluence login
potpie confluence ls
potpie confluence select --key SPACE
```

Use `ls` to find an accessible space. Replace `SPACE` with its key to fetch
pages and verify access to that space.

## Check or disconnect a provider

```bash
potpie auth status
potpie auth status --verify
```

`status` shows which providers have local credentials. `--verify` also makes
a read-only API check for authenticated providers. The `select` examples above
check access to a particular team, project, or space without registering it.

Credentials are stored in owner-only files under `~/.config/potpie/` (or
`$XDG_CONFIG_HOME/potpie/`). Use `potpie linear logout`, `potpie jira logout`,
or `potpie confluence logout` to disconnect.

## Register sources with a pot

After setting up Potpie, register the sources that belong in your pot. Replace
the example keys and pot name as needed:

```bash
potpie source add linear ENG --pot default
potpie source add jira PROJ --pot default
potpie source add confluence SPACE --pot default
potpie source list --pot default
```

`source list` confirms registration in the named pot, not provider access.
Registration records source metadata without ingesting issues or pages. See
[Manage pots and sources](/products/potpie/guides/pots-and-sources/) for supported source
locations and how agents add facts from them.
