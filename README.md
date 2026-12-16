<p align="center">
  <a href="https://potpie.ai?utm_source=github">
    <img src="https://raw.githubusercontent.com/potpie-ai/potpie/main/assets/readme_logo_light.svg" alt="Potpie AI logo" />
  </a>
</p>

<p align="center">
  <a href="https://docs.potpie.ai"><img src="https://img.shields.io/badge/Docs-potpie.ai-111827?style=for-the-badge&logo=readthedocs&logoColor=white&labelColor=22c55e" alt="Docs"></a>
  <a href="https://github.com/potpie-ai/potpie/actions/workflows/test.yml"><img src="https://img.shields.io/github/actions/workflow/status/potpie-ai/potpie/test.yml?branch=main&style=for-the-badge&label=Tests&logo=githubactions&logoColor=white&labelColor=111827" alt="Tests"></a>
  <a href="https://pypi.org/project/potpie/"><img src="https://img.shields.io/pypi/v/potpie?style=for-the-badge&label=PyPI&logo=pypi&logoColor=white&labelColor=111827&color=3775A9" alt="PyPI"></a>
  <a href="https://discord.gg/ryk5CMD5v6"><img src="https://img.shields.io/badge/Discord-Join-5865F2?style=for-the-badge&logo=discord&logoColor=white&labelColor=111827" alt="Discord"></a>
  <a href="https://github.com/potpie-ai/potpie/blob/main/LICENSE"><img src="https://img.shields.io/github/license/potpie-ai/potpie?style=for-the-badge&label=License&color=64748b&labelColor=111827" alt="Apache 2.0"></a>
</p>

[Potpie](https://potpie.ai) is a CLI that stores a context graph for each project on your machine. The graph links code to the decisions, past fixes, owners, and conventions behind it, and each fact keeps a reference to its source. Coding agents such as Claude Code, Codex, Cursor, and OpenCode read the graph before a task and record what they learn after it.

![Animation of a Potpie context graph with linked project entities](https://raw.githubusercontent.com/potpie-ai/potpie/main/assets/context_graph.gif)

## Get started

Potpie needs Python 3.12, 3.13, or 3.14. Install the CLI from [PyPI](https://pypi.org/project/potpie/) with `uv`:

```bash
uv tool install potpie
```

If you use `pip` instead, run `python3 -m pip install --user potpie`. The `uv tool` install keeps Potpie and its dependencies out of your system Python packages.

In the repository that you want your coding agent to work on, run the setup wizard:

```bash
potpie setup
```

The wizard creates the Potpie home directory (`~/.potpie`), provisions the local graph database, and starts the daemon. It then asks which integrations to connect and which coding agents get Potpie skills. Last, it creates your first pot and registers the current repository as a source of that pot.

![The Potpie setup wizard with its checklist of setup steps](https://raw.githubusercontent.com/potpie-ai/potpie/main/assets/wiz_screen.png)

Open your coding agent in the same repository and ask it to use Potpie, for example "Use Potpie to build a baseline for this repository." The installed skills tell the agent which `potpie` commands to run. You do not run a separate ingestion command. Registering a source stores only its location, and the agent reads the source and records the facts.

![Codex running Potpie commands for a repository](https://raw.githubusercontent.com/potpie-ai/potpie/main/assets/codex_potpie.png)

To browse the graph, install the `ui` extra and open the graph explorer that the daemon serves:

```bash
uv tool install "potpie[ui]"
potpie daemon restart
potpie ui
```

`uv tool install` replaces the extras of an existing install, so list every extra you use, such as `"potpie[ui,embeddings]"`. With `pip`, run `python3 -m pip install --user "potpie[ui]"` instead.

![The Potpie graph explorer showing project entities and the links between them](https://raw.githubusercontent.com/potpie-ai/potpie/main/assets/web_ui.png)

The quickstart in the [Potpie documentation](https://docs.potpie.ai) walks through each step and shows the expected output.

## Common commands

| Command | Purpose |
| --- | --- |
| `potpie setup` | Create the config, graph database, daemon, first pot, and agent skills. Safe to run again. |
| `potpie status` | Show the daemon state, the active pot, backend readiness, graph counts, and missing skills. |
| `potpie doctor` | Diagnose the daemon and the graph backend. To check skill drift, run `potpie skills status`. |
| `potpie login` | Sign in to a Potpie account. Local use needs no account. |
| `potpie github login` / `potpie linear login` | Sign in to GitHub or Linear so that agents can read those sources. |
| `potpie auth status --verify` | Show which integrations are signed in, and check each credential with a read-only API call. |
| `potpie source add repo .` | Register the current repository as a source of the active pot. This does not read the repository. |
| `potpie pot list` / `potpie pot use <name-or-id>` | List pots, or select the active pot. |
| `potpie resolve "<task>"` | Return the context that an agent reads before a task. |
| `potpie search "<query>"` | Look up a specific phrase or entity. |
| `potpie record --type <type> --summary "<summary>"` | Record a decision, fix, preference, or other fact. |
| `potpie graph <command>` | Read named views, propose and commit graph changes, and export or import snapshots. |
| `potpie ui` | Open the graph explorer that the daemon serves. |
| `potpie skills install --agent <agent>` | Install or refresh Potpie skills for a coding agent. |

Examples:

```bash
potpie setup --repo . --agent codex --yes
potpie status
potpie resolve "what should I know before working in this repository?"
potpie search "authentication flow"
potpie record --type decision \
  --summary "Prefer the Potpie CLI for graph work" \
  --detail rationale="Agents and people use the same commands"
```

On a rerun in a repository that already uses another pot, pass `--pot <your existing pot>` to `potpie setup --yes`, or setup switches the repository's default pot to `default`.

For every command and option, see the [Potpie documentation](https://docs.potpie.ai).

## Integrations and coding agents

Potpie signs in to the following project tools and installs skills into the following coding agents. To request another integration or coding agent, [open an issue](https://github.com/potpie-ai/potpie/issues/new/choose).

### Integrations

| Tool | Description |
| --- | --- |
| ![GitHub][github-badge] | Agents read repositories, pull requests, issues, reviews, and source history. |
| ![Linear][linear-badge] | Agents read teams, issues, projects, and documents. |
| ![Jira][jira-badge] | Agents read projects, issues, status, and changelogs. |
| ![Confluence][confluence-badge] | Agents read spaces and pages, such as runbooks and decision records. |

### Coding agents

| Tool | Description |
| --- | --- |
| ![Claude Code][claude-badge] | Installs skills in `~/.claude/skills` and a Potpie block in `~/.claude/CLAUDE.md`. |
| ![OpenAI Codex][codex-badge] | Installs skills in `~/.agents/skills` and a Potpie block in `~/.codex/AGENTS.md`. |
| ![Cursor][cursor-badge] | Installs skills in `~/.cursor/skills`. |
| ![OpenCode][opencode-badge] | Installs skills in `~/.config/opencode/skills`. |

[github-badge]: https://img.shields.io/badge/GitHub-111827?style=flat-square&logo=github&logoColor=white
[linear-badge]: https://img.shields.io/badge/Linear-111827?style=flat-square&logo=linear&logoColor=white
[jira-badge]: https://img.shields.io/badge/Jira-111827?style=flat-square&logo=jira&logoColor=white
[confluence-badge]: https://img.shields.io/badge/Confluence-111827?style=flat-square&logo=confluence&logoColor=white
[claude-badge]: https://img.shields.io/badge/Claude%20Code-111827?style=flat-square&logo=anthropic&logoColor=white
[codex-badge]: https://img.shields.io/badge/OpenAI%20Codex-111827?style=flat-square&logo=openai&logoColor=white
[cursor-badge]: https://img.shields.io/badge/Cursor-111827?style=flat-square&logo=cursor&logoColor=white
[opencode-badge]: https://img.shields.io/badge/OpenCode-111827?style=flat-square&logo=opencode&logoColor=white

## Architecture

People and coding agents use the same `potpie` commands. The CLI sends graph reads and writes to the local daemon (`potpie-daemon`), which stores the graph in an embedded database under `~/.potpie`. To share a graph with a team, you save a managed host with `potpie host set <url>`, then select it with `potpie host use managed`.

The documentation source is in [`docs/`](https://github.com/potpie-ai/potpie/tree/main/docs) and is published at [docs.potpie.ai](https://docs.potpie.ai).

## License

Potpie is licensed under the Apache 2.0 License. See [LICENSE](https://github.com/potpie-ai/potpie/blob/main/LICENSE).

## Community and support

Use these channels for help and feedback:

- [GitHub Issues](https://github.com/potpie-ai/potpie/issues) for bug reports and feature requests
- [Discord](https://discord.gg/ryk5CMD5v6) for questions and discussion
- [Potpie documentation](https://docs.potpie.ai) for setup, guides, and integration details

To contribute, read the [contributing guide](https://github.com/potpie-ai/potpie/blob/main/.github/CONTRIBUTING.md). It explains how to set up a development environment, run the tests, and open a pull request.

<a href="https://github.com/potpie-ai/potpie/graphs/contributors">
  <img src="https://contributors-img.web.app/image?repo=potpie-ai/potpie" alt="Contributors" />
</a>
