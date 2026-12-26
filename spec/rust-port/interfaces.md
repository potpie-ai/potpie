# Potpie Interfaces

What people, programs and stores can rely on. `README.md` lists the decisions behind it.

## 1. CLI Contract (`potpie`, `potpie-daemon`)

### Global Options & Exit Codes

- Global flags: `--json`, `--verbose` / `-v`, `--pot`, `--host local|managed`, `--home`, `--version`.
- Exit codes (unchanged from the Python CLI):
  - `0` (`EXIT_OK`): success
  - `1` (`EXIT_VALIDATION`): validation, usage, or cancellation error
  - `2` (`EXIT_UNAVAILABLE`): daemon, backend, or host unavailable
  - `3` (`EXIT_DEGRADED`): partial/degraded answer
  - `4` (`EXIT_AUTH`): authentication or authorization failure

| Rule | What holds |
| --- | --- |
| CLI-1 | Every command and flag in `tests/contracts/cli_surface.json` exists. A script for the Python CLI finds it, also when the flag does nothing here. |
| CLI-2 | With `--json`, stdout has exactly one JSON value. An error outside `graph` is `{code, message, detail, recommended_next_action}`, without a wrapper. Prompts, progress and warnings go to stderr. No output repeats a stored or typed address with its user, query or fragment, which can hold a key. |
| CLI-3 | Each `graph` command answers with one envelope: `ok`, `command`, `graph_contract_version`, `pot_id`, `result`, `warnings`, `unsupported`, `recommended_next_action`, and `error` only when `ok` is false. |
| CLI-4 | `graph bulk apply` cuts its input into the same chunks each time. With `--idempotency-key`, each chunk gets a key of its own from it, so the same command after a failure writes nothing twice. A chunk whose plan conflicts gets a new plan, at most twice, because a conflict wrote nothing. A dry run commits nothing and sends no key, so it cannot take the key of the real run. Its plans stay in the history of the pot and end after a second. The manifest is replaced as a whole and is never the input file. The command chooses its pot before it reads its input, and stays in it. |
| CLI-5 | Only this machine reads the code of a checkout, and it sends none of it to a host. An answer without code still counts when the code cannot be read. |
| CLI-6 | `telemetry` keeps the choice in the file that the Python release reads. An unreadable file counts as a refusal. This CLI sends nothing itself, so its sinks report `disabled`. |
| CLI-7 | `setup` can run again at any time. It asks nothing, keeps a default pot that the user chose, and exits 3 if a hard step fails. A step is also hard if the user asked for what it does: `onnx` or a model by name, a repository, an agent. A value that does not exist is refused before the first step. The model loads before the settings change, and settings that do not load are not stored. Setup says if a running daemon still uses the old ones. Its first step upgrades a home of a Python release (UPG-1 to UPG-13 in `core-invariants.md`): `--reader` names the Python that reads a FalkorDB or Ladybug graph, and `--restore-backup` goes back. If that step fails, setup writes nothing more. `--dry-run` writes nothing at all, and cannot be combined with `--restore-backup`. |
| CLI-8 | A file of a skill belongs to the user unless an install recorded what is in it now, or this build carries the same text. `skills` replaces such a file only when the user names the skill, and never removes one. It removes only empty folders. In the instructions of an agent it changes only its own note. |

These differ from the Python CLI on purpose: `setup` has no wizard, a cancelled prompt exits 1 and not 130, `linear logout` without an account succeeds, and no command loads a `.env` file from the working directory.

### Hosts

| Rule | What holds |
| --- | --- |
| HOST-1 | The pot reference `managed:api` names the host. Without a prefix, `--host` does, and then the host that `host use` saved. |
| HOST-2 | A managed host that is configured and cannot be used is an error. The command never falls back to the local host, because a write would reach a graph that nobody chose. |
| HOST-3 | A managed host gets the remote of a checkout, without credentials, and never a local path. |
| HOST-4 | A key goes only to the address it was stored for, over HTTPS or to loopback. Plain HTTP elsewhere needs an opt-in that names that host. The client follows no redirect. |
| HOST-5 | `host set` stores an address and its key together, after the host answered. Nothing writes over a `cli_hosts.json` that cannot be read. |
| HOST-6 | `potpie login` links the hosted graph of its site as the managed host after it answered, unless a host set with `host set` is there. It never changes the host that commands use. Signing out, or signing in with an API key, removes only a host that a sign-in linked. |

### Accounts

| Rule | What holds |
| --- | --- |
| ACC-1 | Accounts are in `credentials.json` and `integration_secrets.json`, which the Python release also reads. A change holds a lock, writes the token first, keeps unknown fields and never replaces a file that cannot be read. |
| ACC-2 | A token goes only to HTTPS or loopback, and no redirect is followed. The addresses of Potpie come from the environment or from the build. A build without them refuses to sign in and guesses none. |
| ACC-3 | A Potpie sign-in approves this terminal in the browser with a device code, and the terminal asks only the site it started at for the session. Other browser sign-ins return to a loopback address, and only the right path with the right state ends them. |
| ACC-4 | A token is stored only after the service accepted it. |
| ACC-5 | A sign-out removes every token of the service here. A Potpie API key is first revoked, and a Potpie session first ended, on the server that it was stored with, whatever the environment says now. A new Potpie sign-in removes the secrets and the address of the last one. |

### Supported Command Groups

- Agent door: `resolve`, `search`, `record`, `status`
- Bootstrap & config: `setup`, `doctor`, `whoami`, `use`, `config list|get|set|unset|explain`
- Graph workbench: `graph catalog|describe|read|search-entities|neighborhood|propose|commit|bulk apply|history|quality|inbox|export|import|repair|nudge|status|commits|commit-show|revert|rollback|apply-preview|journal-status|disable-rollback|rebuild-commits`
- Timeline: `timeline recent`
- Resources & code: `resource discover|parse|import|get|list|rm|index status|build|rebuild`, `code outline|symbols|search`
- Control plane: `pot`, `source`, `host`, `daemon`, `backend` (implemented profiles only), `skills`, `ledger`, `ui`, `telemetry`
- Auth: `login`, `logout`, `auth`, `github`, `gitlab`, `linear`, `jira`, `confluence`, `gitbucket`
- Left out: the unimplemented `cloud` placeholder group and stub backend profiles (`postgres`, `chroma`, `hosted`).

## 2. Wire Protocol & Local HTTP Surfaces

### Typed Operation Endpoint (`POST /v1/operations`)

- Transport: local private Unix domain socket (`<home>/daemon.sock`, `0600`) or loopback TCP on Windows; HTTPS for managed hosts.
- Auth: `Authorization: Bearer <token>` (256-bit per-boot local secret in `<home>/daemon.credential`).
- Payload limit: `DEFAULT_MAX_REQUEST_BYTES = 64 MiB`; the endpoint and its HTTP server share this limit, and oversized payloads return 413 with `request_too_large`. The clients refuse them before they send anything.
- Handshake: `daemon.handshake` exchanges `protocol_min..=protocol_max`, `instance_id`, `lifecycle_state`, `capabilities`, `operation_catalog_fingerprint` and `compatibility_ticket` (PRO-11 and PRO-13 in `protocol.md`).
- Evolution rules (matching `potpie/runtime/codec.py` and `tests/contracts/operation_schema_baseline.json`):
  - Requests omit default-valued fields recursively.
  - Servers reject unknown request fields with `request_fields_unsupported` naming each dotted path and reject unknown operations with `operation_unknown`.
  - Clients decode responses leniently (unknown fields ignored, missing fields take defaults).
  - Server-only journal/restore types (`RestorePlan`, `RestoreRecord`) MUST NOT implement `serde::Deserialize`. A request names commits and previews by ID only.

### Local Explorer UI API (`/ui/api/*`)

- The routes are frozen, with the names and parameters of the Python daemon:
  `GET /ui/api/pots`, `POST /ui/api/handoff`, `GET /ui/api/catalog`, `GET /ui/api/status`, `GET /ui/api/search`, `GET /ui/api/graph`, `GET /ui/api/neighborhood`, `GET /ui/api/read`, `GET /ui/api/commits`, `GET /ui/api/commit`, `GET /ui/api/journal`, `GET /ui/api/mutation-history`, `POST /ui/api/rollback/preview` and `POST /ui/api/telemetry/session`.
- The UI can preview a rollback and cannot apply one. The preview names the command that does.
- Protected at the router level by `require_ui_credential` + `require_same_origin`. Serves prebuilt Vite static assets from `ui/dist/`.

### What Each Host Serves

| Operations | Embedded engine | Local daemon | Managed host |
| --- | --- | --- | --- |
| The 46 engine operations that read or write a pot | Yes | Yes | Yes |
| `submit_event`, `submit_artifact`, `processing_status` | Refused as `unavailable` | Refused as `unavailable` | If it processes events |
| The 13 `host.*` operations | None, because the caller is the host | Refused as `operation_unknown` | Yes |
| `daemon.handshake`, `daemon.status`, `daemon.shutdown` | None | Yes | Only `daemon.handshake` |
| `ext.*` | None | Refused as `operation_unknown` | Its own |

A refusal never looks like an outage: it has a code, and the same request gets it again. The CLI keeps the pots of this machine in the home, so it needs no `host.*` from the local daemon.

## 3. Home Directory & On-Disk Compatibility (`$CONTEXT_ENGINE_HOME` / `~/.potpie`)

- Preserved JSON files (atomic temp-file + `fsync` + rename, `0600` on sensitive files, fail-closed on unreadable/corrupt JSON):
  - `config.json` (17 typed settings in `SETTINGS`, 5-layer precedence `request > pot > env > global > default`)
  - `cli_hosts.json` (active origin `local|managed`, managed endpoint + token + insecure opt-in, `.corrupt` quarantine on `host clear`)
  - `discovery.json` (`schema_version: 1`), `daemon.credential`, `daemon.pid`, `daemon.runtime.lock`, `daemon.start.lock`
  - `skill_manifest_<agent>_<scope>.json`
  - `format.json` (home data format version + backup metadata)
- **HOME-1 (Private files).** Only the owner can open these files, on Windows through an access list of their own. A client and the SDK refuse a `discovery.json` or a `daemon.credential` that belongs to another user, or that others can open on Unix, and one that names another machine. A linked file stays a link, and the permissions of the folder that it leads to do not change.
- **HOME-2 (One start).** A client holds `daemon.start.lock` while it starts a daemon, and looks again for a running one first. So one stop ends what any number of starts began. The client reports why a daemon ended early, and `home_in_use` if a daemon that `discovery.json` does not lead to has the stores.
- **HOME-3 (Bounded waits).** A daemon that does not answer a handshake or a control within 5 seconds is `daemon_unresponsive`. An operation has 15 minutes, and a change that got no answer is unknown (PRO-14).
- **HOME-4 (Readable state).** A daemon is ready only after it read `config.json` and `pots.json`. A default is for a setting that is absent. In `pots.json`, each key equals the ID in its record.
- **HOME-5 (Local listeners).** The daemon listens only on loopback addresses. It resolves its home first, so its socket has the same path for every client. A path that is too long for a socket is replaced by one in a private temporary folder.
- Portable snapshot format: **Snapshot v2** (`format_version: "2"`, deterministic sorted entities and claims with physical `record_id` incarnation identities).

## 4. Engine (`potpie-engine`)

```rust
let engine = Engine::new(stores);
let pot = engine.pot(pot_id, actor).only(allowed);
let answer = pot.resolve(request).await?;
```

- The host authenticates the caller, chooses the pot and names the allowed sources. The engine knows no current user and no active pot.
- `only` can only take sources away (`VIS-3`).
- `resolve`, `search`, `record`, `status` and `call` are async. A call waits for the locks of its operation, then for one of a fixed number of slots, and then runs on a blocking thread.
- A call that has started runs to its end, also if its caller goes away. A drain refuses new calls with `daemon_draining` and waits for the started ones.
- The daemon calls the same `ScopedPot` for each request that it decodes, so a direct call and a request get the same answer.

## 5. Stores (`potpie-store`)

The traits in `crates/potpie-store/src/lib.rs` are the contract, and `conformance.rs` is its test. These rules hold for every store:

- **A write is one transaction.** `compare_and_apply` looks for a receipt, then compares the revision, then writes the records, the receipt and the journal entry together (`GraphWrite.tla`).
- **A read takes a `Reader`.** The store leaves out what the reader does not see before it applies a limit, follows a step or counts (`VIS-4`).
- **A read is one batch with a bound.** It takes all its keys, or one filter or walk with a limit, in one call. The engine never reads record by record, so a remote store needs one round trip for each call.
- **The traits are synchronous.** LMDB and SQLite block, and the engine already runs each operation on a blocking thread with a bounded number of slots. A store with an async client waits for it on that thread. This keeps one version of each operation, which the memory store can test without an async runtime.
