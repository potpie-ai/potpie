---
title: Project tools
description: Connect Linear, Jira, or Confluence, verify read access, and register sources with a pot.
sidebar:
  order: 42
---

Sign in to a project tool so the Potpie CLI can read issues or pages. Sign-in
stores credentials on your computer. It doesn't register a source in a pot and
doesn't read any issues or pages into the graph. You can also sign in during
[interactive setup in the quickstart](/products/potpie/quickstart/).

## Linear

Linear sign-in uses OAuth in your browser.

1. Run the login command:

   ```bash
   potpie linear login
   ```

2. Authorize access in your browser.
3. List the connected workspaces:

   ```bash
   potpie linear ls
   ```

4. Fetch issues for one team to check access. Replace `my-workspace` with the
   workspace URL key or name, and `ENG` with the team key:

   ```bash
   potpie linear select --org my-workspace --key ENG
   ```

To connect another workspace, run `potpie linear login --add`.

## Jira and Confluence

Jira and Confluence use your Atlassian account email and an
[Atlassian API token from your Atlassian account settings](https://id.atlassian.com/manage-profile/security/api-tokens).
One token works for both products, but you sign in to each product separately.

The login command prompts for these values in this order:

1. The API token.
2. Your Atlassian account email.
3. The site subdomain, such as `myteam` for `myteam.atlassian.net`.

For a non-interactive login, pass all three values with `--api-token`,
`--email`, and `--site-subdomain`.

### Jira

1. Run the login command and answer the prompts:

   ```bash
   potpie jira login
   ```

2. List the projects that you can access:

   ```bash
   potpie jira ls
   ```

3. Fetch issues for one project to check access. Replace `PROJ` with the
   project key:

   ```bash
   potpie jira select --key PROJ
   ```

### Confluence

1. Run the login command and answer the prompts:

   ```bash
   potpie confluence login
   ```

2. List the spaces that you can access:

   ```bash
   potpie confluence ls
   ```

3. Fetch pages for one space to check access. Replace `SPACE` with the space
   key:

   ```bash
   potpie confluence select --key SPACE
   ```

## Check or disconnect a provider

To show which providers have stored credentials, run this command:

```bash
potpie auth status
```

To also make a read-only API call to each connected provider, add `--verify`:

```bash
potpie auth status --verify
```

To check access to one team, project, or space, use the `select` commands
above. `select` doesn't register anything.

The CLI stores credentials in `~/.config/potpie/`, or in
`$XDG_CONFIG_HOME/potpie/` when `XDG_CONFIG_HOME` is set. Only your user
account can read the credential files.

To disconnect a provider, run `potpie linear logout`, `potpie jira logout`, or
`potpie confluence logout`.

## Register sources with a pot

After you set up Potpie, register the sources that belong in your pot. Replace
the example keys and the pot name:

```bash
potpie source add linear ENG --pot default
potpie source add jira PROJ --pot default
potpie source add confluence SPACE --pot default
potpie source list --pot default
```

`source list` shows the sources registered in the pot. It doesn't check
provider access. Registration stores the source and doesn't read issues or
pages. To learn which source kinds you can register and how a coding agent adds
facts from them, see
[Manage pots and sources](/products/potpie/guides/pots-and-sources/).
