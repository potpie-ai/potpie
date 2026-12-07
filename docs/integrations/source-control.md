---
title: Source control
description: Connect GitHub, GitLab, or GitBucket, verify repository access, and register repositories with a pot.
sidebar:
  order: 41
---

Sign in to let the Potpie CLI read from your source-control provider. Sign-in
is separate from [installing coding agent skills](/products/potpie/integrations/coding-agents/) and from
registering a repository in a pot. You can also connect providers during
[interactive setup](/products/potpie/quickstart/).

## GitHub

```bash
potpie github login
potpie github repos
```

Enter the displayed device code in your browser and authorize access on
GitHub. Then check that `repos` lists the repository you want to use.

## GitLab

```bash
potpie gitlab login --instance https://gitlab.example.com
potpie gitlab repos --instance gitlab.example.com
potpie gitlab select --instance gitlab.example.com --project group/repo
```

Replace the example URL and host with your GitLab instance. At the login
prompts, confirm the instance URL and enter a personal access token with the
`read_api` scope. `repos` lists accessible projects; `select` fetches open
merge requests and issues for the named project.

To connect multiple instances, log in to each one. Use `potpie gitlab ls` to
list connections and `potpie gitlab logout --instance gitlab.example.com` to
disconnect one. Read commands use the active instance if you omit `--instance`.

## GitBucket

```bash
potpie gitbucket login --host https://gitbucket.example.com
potpie gitbucket repos
```

Replace the example URL with your GitBucket host and enter a personal access
token when prompted. Check that `repos` lists the repository you want to use.
For non-interactive login, use `--host` and supply the token through
`GITBUCKET_TOKEN` or standard input.

## Check or disconnect a provider

```bash
potpie auth status
potpie auth status --verify
```

`status` shows which providers have local credentials. `--verify` also makes
a read-only API check for authenticated providers. Use the repository or project
listing above to verify access to a specific target.

Credentials are stored in owner-only files under `~/.config/potpie/` (or
`$XDG_CONFIG_HOME/potpie/`). Use `potpie github logout`, `potpie gitlab logout`,
or `potpie gitbucket logout` to disconnect.

## Register a repository with a pot

After setting up Potpie, register a
repository as a `repo` source, regardless of which provider hosts it:

```bash
potpie source add repo . --pot default
potpie source list --pot default
```

Run this inside the repository and replace `default` with your pot name if
needed. To register a repository without a local checkout, supply its clone
URL instead of `.`. For GitHub, `owner/repo` also works; use the full URL for
a self-hosted provider to include its host.

`source list` confirms registration in the named pot, not provider access.
Registration records the source without scanning or ingesting it. See
[Manage pots and sources](/products/potpie/guides/pots-and-sources/) for repository defaults
and how agents add facts from sources.
