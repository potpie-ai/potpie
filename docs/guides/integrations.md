---
title: Integrations
description: Connect GitHub, GitLab, GitBucket, Linear, Jira, and Confluence so agents can use their context.
---

## Overview

Integrations give agents read access to the systems where your team works.
Credentials stay on your machine, in owner-only files under
`~/.config/potpie/` (or `$XDG_CONFIG_HOME/potpie/`).

| Integration | Sign in | Authentication |
| --- | --- | --- |
| GitHub | `potpie github login` | Browser device flow |
| GitLab | `potpie gitlab login` | Personal access token |
| GitBucket | `potpie gitbucket login` | Personal access token |
| Linear | `potpie linear login` | Browser OAuth |
| Jira | `potpie jira login` | Atlassian API token |
| Confluence | `potpie confluence login` | Atlassian API token |

The setup wizard can connect integrations for you. Each integration also has a
`logout` command.

## Check connections

```bash
potpie auth status
potpie auth status --verify
```

`--verify` makes a lightweight read-only API call for each connected provider.

## GitHub

```bash
potpie github login
potpie github repos
```

`login` prints a code to enter at github.com. `repos` lists repositories you
can access.

## GitLab

```bash
potpie gitlab login --instance https://gitlab.example.com
potpie gitlab repos
potpie gitlab select --project group/repo
```

Without options, `login` prompts for the instance URL and token. Connect more
than one instance by logging in to each; `potpie gitlab ls` lists them, and
`logout --instance <host>` disconnects one.

## GitBucket

```bash
potpie gitbucket login --host https://gitbucket.example.com
potpie gitbucket repos
```

For non-interactive login, provide the token through `GITBUCKET_TOKEN` or pipe
it on standard input.

## Linear

```bash
potpie linear login
potpie linear ls
potpie linear select --org <workspace> --key <team>
```

`login --add` connects another Linear workspace.

## Jira and Confluence

```bash
potpie jira login --site-subdomain myteam
potpie jira ls
potpie jira select --key PROJ

potpie confluence login --site-subdomain myteam
potpie confluence ls
potpie confluence select --key SPACE
```

Both use an [Atlassian API token](https://id.atlassian.com/manage-profile/security/api-tokens)
and your account email. Jira and Confluence are connected separately.

## Register integration sources

Connecting an integration authorizes access. To tell a pot which project,
team, or space it draws from, register a source:

```bash
potpie source add repo owner/repo
potpie source add linear <team>
potpie source add jira <project-key>
potpie source add confluence <space-key>
```

See [Pots and sources](./pots-and-sources.md).
