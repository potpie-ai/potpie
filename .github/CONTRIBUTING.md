# Contributing to Potpie

This guide covers development of the Potpie CLI, the local daemon, the Python
SDK, and the Python packages that a managed host still uses. Run the commands from the repository root unless a step changes
directories.

## Table of contents

1. [Code of conduct](#code-of-conduct)
2. [How to contribute](#how-to-contribute)
3. [Getting started](#getting-started)
4. [Development workflow](#development-workflow)
5. [Testing](#testing)
6. [Submitting pull requests](#submitting-pull-requests)
7. [Documentation](#documentation)
8. [Community and support](#community-and-support)

## Code of conduct

Follow the [code of conduct](./CODE_OF_CONDUCT.md) when participating in the
project.

## How to contribute

Open an issue for a bug or proposed feature, improve documentation, review a pull
request, or contribute a fix. Include reproduction steps and the affected command
when reporting a bug. Discuss changes that affect multiple packages or public
behavior in an issue before starting a large implementation.

## Getting started

### Prerequisites

Install these tools for a full development checkout:

- [Git](https://git-scm.com/).
- [Rust](https://rustup.rs/) and system C/C++ build tools. `Cargo.toml` names the
  oldest supported version, and CI uses 1.100.1.
- [uv](https://docs.astral.sh/uv/) to run the Python tests and `pre-commit`.
- Node.js 22 or newer and npm to build and test the graph explorer.
- Java 17 or newer, only to check the TLA+ models.

Docker is needed only for the [database tests](#database-tests).

### Fork and clone the repository

Fork the repository on GitHub, then clone your fork and add the upstream remote:

```bash
git clone https://github.com/your-username/potpie.git
cd potpie
git remote add upstream https://github.com/potpie-ai/potpie.git
```

### Build and run

Build both programs, and run the CLI from the checkout:

```bash
uvx pre-commit install
cargo build -p potpie-cli -p potpie-daemon
target/debug/potpie --help
```

The CLI starts the `potpie-daemon` that is in its own folder, so build both. To
work with the graph explorer and the embedding model too, build a release:

```bash
make programs
target/release/potpie setup
```

Local state defaults to `~/.potpie`. Set `CONTEXT_ENGINE_HOME` to use a separate
directory for development. The local CLI needs no account.

## Development workflow

Create a branch for your change:

```bash
git switch -c feature/your-feature-name
```

Restart a running daemon after changing daemon or runtime code:

```bash
target/debug/potpie daemon restart
```

Keep related behavior and its tests in the same change. The main development
locations are:

| Area | Location |
| --- | --- |
| CLI and local daemon | [`crates/potpie-cli/`](../crates/potpie-cli/) and [`crates/potpie-daemon/`](../crates/potpie-daemon/) |
| Engine, rules, protocol, and stores | [`crates/`](../crates/) |
| Specifications and models | [`spec/rust-port/`](../spec/rust-port/) |
| Agent skills | [`crates/potpie-cli/templates/`](../crates/potpie-cli/templates/) |
| Native parser | [`potpie/parsing/`](../potpie/parsing/) |
| Graph explorer | [`potpie/daemon/http/ui/frontend/`](../potpie/daemon/http/ui/frontend/) |
| Python SDK | [`sdk/python/`](../sdk/python/) |
| Python that a managed host imports | [`potpie/runtime/`](../potpie/runtime/) and [`potpie/context-engine/`](../potpie/context-engine/) |

Do not add features to the Python runtime and engine. They stay only until the
managed host runs the native engine.

Run the relevant tests below, then run the repository checks:

```bash
uvx pre-commit run --all-files --show-diff-on-failure
```

The hooks run Ruff linting and formatting, validate the lockfile and configuration
files, and check workflows. For Rust, also run `cargo fmt --all` and
`cargo clippy --workspace --all-targets`. If a hook edits a file, review the edit
and rerun the checks.

Update the lockfile when changing dependency manifests.

## Testing

Start with the native programs and the SDK:

```bash
make test
```

Then run the suites that your change can affect:

```bash
make check-specs          # TLA+ models, after a change to spec/ or a protocol
make test-python          # Python contracts, the parser, and the hosted ledger
make test-context-engine  # the Python engine
```

A rule in `spec/rust-port/core-invariants.md` has a name, such as `SCP-5`. If you
change what a rule says, change the rule, its proof or model, and its test
together. The Kani proofs run in CI. To run them yourself, install
[Kani](https://model-checking.github.io/kani/) and run
`cargo kani -p potpie-core -p potpie-protocol`.

CI also builds the programs for each platform, installs them on a machine without
Python, and upgrades the home of each released Python version with
`scripts/test_upgrades.py`.

### Database tests

Tests of the Python engine and of the hosted ledger use FalkorDB, PostgreSQL,
Qdrant, and an SQS emulator, and are skipped without them. The
[test workflow](workflows/test.yml) shows the containers and the environment
variables. Some of these tests stop and restart their container, so never point
them at one that you need.

### Graph explorer UI

```bash
(
  cd potpie/daemon/http/ui/frontend
  npm ci
  npm test
  npm run build
)
```

### Documentation tooling

```bash
(
  cd tests/docs
  npm ci
  npm test
)
```

The documentation content checks cover the published `docs/` tree and its
configuration. Check links and commands in other Markdown files yourself.

## Submitting pull requests

Commit your changes and push your branch to your fork:

```bash
git add path/to/changed-file
git commit -m "Describe the change"
git push origin feature/your-feature-name
```

Open a pull request against `potpie-ai/potpie` with `main` as the base branch.
Describe the problem, the resulting behavior, and the tests you ran. Note any
relevant checks you could not run, including tests skipped for missing services
or credentials. Link related issues with text such as `Closes #123`.

Keep unrelated edits out of the pull request. Address review feedback and wait
for a maintainer to approve and merge it.

## Documentation

User-facing docs live under [`docs/`](../docs/) and are published to
[docs.potpie.ai](https://docs.potpie.ai). Update the matching page when a
change affects a command, setup step, or integration. Keep examples consistent
with the implemented behavior and check any commands you change.

## Community and support

Open a [GitHub issue](https://github.com/potpie-ai/potpie/issues) to ask questions,
report bugs, or propose changes.
