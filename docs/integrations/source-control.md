---
title: Source control
description: Connect GitHub, GitLab, or GitBucket, verify repository access, and register repositories with a pot.
sidebar:
  order: 41
---

Sign in to a source-control provider so the Potpie CLI can read from it.
Sign-in is separate from
[installing skills for your coding agent](/products/potpie/integrations/coding-agents/)
and from registering a repository in a pot. You can also sign in during
[interactive setup in the quickstart](/products/potpie/quickstart/).

## GitHub

GitHub sign-in uses the GitHub device flow.

1. Run the login command:

   ```bash
   potpie github login
   ```

   The CLI prints a one-time code and opens the GitHub verification page in
   your browser.

2. Enter the code on GitHub and authorize access.
3. List the repositories that your GitHub account owns:

   ```bash
   potpie github repos
   ```

   Check that the output includes the repository that you want to use. The
   list includes only repositories that your account owns. Organization
   repositories and repositories where you are a collaborator can be missing,
   and the CLI has no command to check access to them. For those, confirm
   access on GitHub, then register the repository by its remote URL as
   described in [Register a repository with a pot](#register-a-repository-with-a-pot).

## GitLab

GitLab sign-in uses a personal access token with the `read_api` scope.

1. Run the login command. Replace the URL with your GitLab instance:

   ```bash
   potpie gitlab login --instance https://gitlab.example.com
   ```

2. At the prompt, confirm the instance URL. The CLI opens the token page for
   that instance in your browser.
3. Create a token with the `read_api` scope and paste it at the prompt.
   The CLI refuses a token that lacks `read_api`.
4. List the projects that you can access:

   ```bash
   potpie gitlab repos --instance gitlab.example.com
   ```

5. Fetch open merge requests and issues for one project:

   ```bash
   potpie gitlab select --instance gitlab.example.com --project group/repo
   ```

If you omit `--instance` from `login`, the prompt suggests `gitlab.com` or the
GitLab host in the current repository's `origin` remote. For a
non-interactive login, pass both `--instance` and `--token`.

You can connect more than one GitLab instance. Run `login` once for each
instance. To list the connected instances and see which one is active, run
`potpie gitlab ls`. If you omit `--instance` from `repos` or `select`, the CLI
uses the active instance.

To disconnect one instance, run
`potpie gitlab logout --instance gitlab.example.com`. Without `--instance`,
`logout` removes every GitLab instance.

## GitBucket

GitBucket sign-in uses a personal access token.

1. Run the login command. Replace the URL with your GitBucket host:

   ```bash
   potpie gitbucket login --host https://gitbucket.example.com
   ```

2. Press Enter, then enter your GitBucket username. The CLI opens the token
   page for that account in your browser.
3. Create a personal access token and paste it at the prompt.
4. List the repositories that you can access:

   ```bash
   potpie gitbucket repos
   ```

   Check that the output includes the repository that you want to use.

For a non-interactive login, pass `--host` and supply the token in one of these
ways:

- Set `GITBUCKET_TOKEN` or `POTPIE_GITBUCKET_TOKEN`.
- Pipe the token on standard input.
- Pass `--token`.

## Check or disconnect a provider

To show which providers have stored credentials, run this command:

```bash
potpie auth status
```

To also make a read-only API call to each connected provider, add `--verify`:

```bash
potpie auth status --verify
```

To check access to a named GitLab project, run
`potpie gitlab select --project group/repo`. For GitBucket,
`potpie gitbucket repos` returns one page (default 30, maximum 100 via
`--limit`) and has no `select` command, so an accessible repository past the
first page can be omitted. For GitHub, `potpie github repos` lists owned
repositories only; confirm access to organization or collaborator repositories
on GitHub.

The CLI stores credentials in `~/.config/potpie/`, or in
`$XDG_CONFIG_HOME/potpie/` when `XDG_CONFIG_HOME` is set. Only your user
account can read the credential files.

To disconnect a provider, run `potpie github logout`, `potpie gitlab logout`,
or `potpie gitbucket logout`.

## Register a repository with a pot

Register a repository as a `repo` source. The kind is `repo` for every
provider. Run these commands inside the repository after you set up Potpie:

```bash
potpie source add repo . --pot default
potpie source list --pot default
```

Replace `default` with the name of your pot. For `.`, the CLI stores the
repository's `origin` remote, or the absolute path if the repository has no
remote. A managed host does not accept a local path. If the active host is
managed, add an `origin` remote first, or pass the remote as described below.
Registration also makes the pot the default for this repository. To skip that,
add `--no-default`.

To register a repository without a local checkout, pass its git remote instead
of `.`. Use the clone URL or the `host/owner/repo` form, such as
`github.com/acme/shop`.

`source list` shows the sources registered in the pot. It doesn't check
provider access. Registration stores the source and doesn't scan or read the
repository. To learn how a coding agent adds facts from a source, see
[Manage pots and sources](/products/potpie/guides/pots-and-sources/).
