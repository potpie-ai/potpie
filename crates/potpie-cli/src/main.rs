//! Native Rust `potpie` CLI binary.
//!
//! Preserves the live people-facing CLI surface, global flags (`--json`,
//! `--verbose`, `--pot`, `--home`, `--version`), exit codes (`0` ok, `1`
//! validation, `2` unavailable, `3` degraded, `4` auth), and the structured
//! `--json` error envelope (`code`, `message`, `detail`, `recommended_next_action`).

// Windows needs one call that is not in the standard library.
#![cfg_attr(not(windows), forbid(unsafe_code))]
#![cfg_attr(windows, deny(unsafe_code))]

mod accounts;
mod admin;
mod answer;
mod bulk;
mod catalog;
mod client;
mod documents;
mod graph;
mod hosts;
mod ledger;
mod model;
mod pots;
mod reading;
mod resources;
mod session;
mod setup;
mod skills;
mod telemetry;

use std::ffi::OsString;
use std::io::{ErrorKind, IsTerminal, Write};
use std::path::{Path, PathBuf};

use clap::{ArgMatches, Args, CommandFactory, FromArgMatches, Parser, Subcommand};
use potpie_cli::runtime::config::default_home;
use potpie_cli::runtime::telemetry::{self as reporting, events};
use potpie_core::protocol::requests::RecordRequest;
use potpie_core::protocol::{JsonMap, Operation, OperationResult, Payload};

use crate::accounts::AccountCmd;
use crate::admin::{BackendCmd, ConfigCmd, DaemonCmd};
use crate::answer::{render, Answer, Notes};
use crate::client::{wrong_answer, ClientError};
use crate::documents::CodeCmd;
use crate::graph::GraphCmd;
use crate::hosts::{HostCmd, Origin, Registry};
use crate::ledger::LedgerCmd;
use crate::pots::{PotCmd, SourceCmd};
use crate::reading::TimelineCmd;
use crate::resources::ResourceCmd;
use crate::session::Session;
use crate::setup::SetupArgs;
use crate::skills::SkillsCmd;
use crate::telemetry::TelemetryCmd;

/// The command completed successfully.
pub const EXIT_OK: i32 = 0;
/// Invalid input, cancellation, or a failed post-commit check.
pub const EXIT_VALIDATION: i32 = 1;
/// A required service or capability was unavailable.
pub const EXIT_UNAVAILABLE: i32 = 2;
/// The command returned a partial result.
pub const EXIT_DEGRADED: i32 = 3;
/// The caller lacks valid credentials or permission.
pub const EXIT_AUTH: i32 = 4;

#[derive(Debug, Parser)]
#[command(
    name = "potpie",
    version,
    about = "Potpie context graph CLI (native Rust)"
)]
struct Cli {
    /// Emit machine-readable JSON output.
    #[arg(long, global = true)]
    json: bool,

    /// Verbose output.
    #[arg(long, short = 'v', global = true)]
    verbose: bool,

    /// Target pot name or ID (overrides active pot).
    #[arg(long, global = true)]
    pot: Option<String>,

    /// Run this command against `local` or `managed`.
    #[arg(long)]
    host: Option<Origin>,

    /// Override $CONTEXT_ENGINE_HOME directory.
    #[arg(long, global = true)]
    home: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

/// What `search` and `resolve` read, and how much of it.
#[derive(Debug, Args)]
struct Reading {
    /// The families to read, such as decisions,timeline. The intent chooses
    /// them when none are named.
    #[arg(long, value_delimiter = ',')]
    include: Vec<String>,
    /// What you are about to do, such as debugging or review.
    #[arg(long)]
    intent: Option<String>,
    #[arg(long, default_value_t = 12, value_parser = clap::value_parser!(i64).range(1..))]
    limit: i64,
    /// Search the code of this checkout too, if the pot has its repository.
    /// Without a flag, the setting `search.code` decides.
    #[arg(long, overrides_with = "no_code")]
    code: bool,
    #[arg(long)]
    no_code: bool,
}

impl Reading {
    fn payload(&self) -> serde_json::Value {
        serde_json::json!({
            "include": self.include,
            "intent": self.intent,
            "max_items": self.limit,
        })
    }

    /// Adds the code of this checkout to an answer, if someone asked for it.
    async fn finish(
        &self,
        session: &Session,
        text: &str,
        answer: serde_json::Value,
        share: &str,
    ) -> Result<serde_json::Value, ClientError> {
        let asked = match (self.code, self.no_code) {
            (true, _) => Some(true),
            (_, true) => Some(false),
            _ => None,
        };
        let named = self.include.iter().any(|family| family.trim() == "code");
        let asked = asked.or(named.then_some(true));
        documents::add_code(session, text, self.limit, asked, share, answer).await
    }
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Prepare this machine: the settings, a pot, the daemon and the skills.
    Setup(SetupArgs),
    /// An account belongs to the user, and not to a home or a host.
    #[command(flatten)]
    Account(AccountCmd),
    /// Follow a feed of merges into a pot.
    Ledger {
        #[command(subcommand)]
        action: LedgerCmd,
    },
    /// Whether this machine may send telemetry.
    Telemetry {
        #[command(subcommand)]
        action: TelemetryCmd,
    },
    /// Show active pot and daemon data-plane status.
    Status {
        /// Moved to `potpie auth status --verify`.
        #[arg(long, hide = true)]
        verify: bool,
        /// The kind of work to report readiness for.
        #[arg(long, default_value = "feature")]
        intent: String,
        /// The coding agent whose skills to check.
        #[arg(long, default_value = "claude")]
        harness: String,
    },
    /// Check local state, daemon health, and storage readiness.
    Doctor,
    /// Look up a known phrase or entity.
    Search {
        query: String,
        #[command(flatten)]
        reading: Reading,
        /// What it is about, as key:value pairs, such as service:checkout.
        #[arg(long)]
        scope: Option<String>,
        /// Show how the search ran, if the host can tell.
        #[arg(long)]
        profile: bool,
        /// Show the plan of one statement of the profile.
        #[arg(long, value_name = "N", value_parser = clap::value_parser!(i64).range(1..))]
        profile_plan: Option<i64>,
    },
    /// Pull the context for a task.
    Resolve {
        task: String,
        #[command(flatten)]
        reading: Reading,
        #[arg(long, default_value = "fast")]
        mode: String,
    },
    /// Record a claim or semantic mutation batch in the active pot.
    Record {
        /// The kind of learning, such as `fix`, `decision` or `preference`.
        #[arg(long = "type")]
        record_type: String,
        #[arg(long)]
        summary: String,
        /// A field of the record type, as key=value. Repeat a key for a list.
        #[arg(long)]
        detail: Vec<String>,
        /// What it is about, as key:value pairs, such as service:checkout.
        #[arg(long)]
        scope: Option<String>,
    },
    /// Manage local pots (`list`, `create`, `use`, `info`, `archive`, `reset`).
    Pot {
        #[command(subcommand)]
        action: PotCmd,
    },
    /// Manage local configuration settings (`list`, `get`, `set`, `unset`, `explain`).
    Config {
        #[command(subcommand)]
        action: ConfigCmd,
    },
    /// The sources of a pot. Registering one reads nothing.
    Source {
        #[command(subcommand)]
        action: SourceCmd,
    },
    /// The hosts that this CLI knows: the local daemon and a managed one.
    Host {
        #[command(subcommand)]
        action: HostCmd,
    },
    /// Make a pot the active one, on its host.
    Use {
        pot_ref: String,
        #[arg(long, conflicts_with = "managed")]
        local: bool,
        #[arg(long)]
        managed: bool,
        #[arg(long)]
        also_default_for_current_repo: bool,
    },
    /// Show who the current host thinks you are.
    Whoami,
    /// The storage profile of the local daemon.
    Backend {
        #[command(subcommand)]
        action: BackendCmd,
    },
    /// Manage the local Potpie daemon (`start`, `status`, `stop`, `restart`).
    Daemon {
        #[command(subcommand)]
        action: DaemonCmd,
    },
    /// Graph workbench commands (`catalog`, `describe`, `read`, `propose`, `commit`, ...).
    Graph {
        #[command(subcommand)]
        action: Box<GraphCmd>,
    },
    /// The timeline of the project.
    Timeline {
        #[command(subcommand)]
        action: TimelineCmd,
    },
    /// Stored document resource & hybrid FTS5+SQ8 index commands (`import`, `get`, `list`, `rm`, `status`, `index`).
    Resource {
        #[command(subcommand)]
        action: ResourceCmd,
    },
    /// The recipes that a coding agent reads.
    Skills {
        #[command(subcommand)]
        action: SkillsCmd,
    },
    /// Find code symbols, paths, and text in a local workspace.
    Code {
        #[command(subcommand)]
        action: CodeCmd,
    },
    /// Print or open an authenticated one-time URL for the local graph explorer UI.
    Ui {
        /// Open the page in a browser. This is the default.
        #[arg(long, overrides_with = "no_open")]
        open: bool,
        #[arg(long)]
        no_open: bool,
    },
}

#[tokio::main]
async fn main() {
    if std::env::args_os()
        .nth(1)
        .is_some_and(|first| first == reporting::SENDER_ARGUMENT)
    {
        reporting::send().await;
        return;
    }
    let arguments = host_first(std::env::args_os().collect());
    let json = arguments.iter().any(|argument| argument == "--json");
    let parsed = Cli::command()
        .try_get_matches_from(arguments)
        .and_then(|matches| Ok((Cli::from_arg_matches(&matches)?, command_name(&matches))));
    let (cli, command) = match parsed {
        Ok(parsed) => parsed,
        // Help and the version are answers. Everything else is a usage error.
        Err(error) if error.use_stderr() && json => {
            let message = error.to_string();
            let message = message.trim_start_matches("error: ").trim_end();
            let error = ClientError::validation("usage_error", message)
                .next("run the command with --help for usage");
            say(error.to_json());
            std::process::exit(EXIT_VALIDATION);
        }
        Err(error) if error.use_stderr() => {
            eprint!("{}", error.render().ansi());
            std::process::exit(EXIT_VALIDATION);
        }
        Err(error) => error.exit(),
    };
    reporting::start_cli(&command, json);
    let started = std::time::Instant::now();
    let graph = matches!(cli.command, Commands::Graph { .. });
    let answer = run(cli, command.clone()).await;
    let error = answer.as_ref().err().map(|error| error.code.clone());
    let answer = answer.unwrap_or_else(|error| {
        if graph {
            let notes = Notes {
                command: command.clone(),
                ..Notes::default()
            };
            return notes.refuse(error);
        }
        Answer {
            json: error.to_json(),
            shown: Some(serde_json::Value::Null),
            notes: error.lines(),
            exit: error.exit_code,
        }
    });
    print(json, &answer);
    report(&command, &answer, error.as_deref(), started);
    std::process::exit(answer.exit);
}

/// Sends the usage events of a command that 2.1.0 sent, and the metrics of
/// every command. `error` is the code of the error that it answered with.
fn report(command: &str, answer: &Answer, error: Option<&str>, started: std::time::Instant) {
    let json = &answer.json;
    let is_graph = command.starts_with("graph.");
    let graph_error =
        (json["ok"] == false).then(|| json["error"]["code"].as_str().unwrap_or("error"));
    // A refused record, a commit whose check failed and a degraded setup
    // answer without an error, but they did not succeed.
    let refused = (answer.exit != EXIT_OK).then_some(match command {
        _ if is_graph => "verification_failed",
        "record" => "record_refused",
        _ => "degraded",
    });
    let outcome = error.or(graph_error).or(refused);
    let count = |name: &str| json[name].as_array().map_or(0, Vec::len);
    match command {
        "search" | "resolve" | "status" => events::activation(command, started, error),
        _ => {}
    }
    match (command, outcome) {
        _ if is_graph => events::graph(command, &json["result"], started, outcome),
        (_, Some(_)) => {}
        ("search" | "resolve", None) => {
            let confidence = json["overall_confidence"].as_str().unwrap_or("unknown");
            events::context_result(command, count("items"), confidence);
        }
        ("record", None) => {
            let mutations = json["mutations_applied"].as_u64().unwrap_or(0);
            events::record_succeeded(usize::try_from(mutations).unwrap_or(usize::MAX));
        }
        ("pot.create", None) => {
            events::usage("pot create", "pot_result", None, None, Default::default())
        }
        ("pot.use" | "use", None) => {
            events::usage("pot use", "pot_result", None, None, Default::default())
        }
        (command, None) => events::account_usage(command, json),
    }
    reporting::finish_cli(started, outcome);
}

/// The name of a command, such as `graph.inbox.add`.
fn command_name(matches: &ArgMatches) -> String {
    let mut names = Vec::new();
    let mut next = matches.subcommand();
    while let Some((name, matches)) = next {
        names.push(name);
        next = matches.subcommand();
    }
    names.join(".")
}

/// Prints a line. `false` if nobody reads the output any more, as after
/// `| head -1`. That is no failure of the command.
pub fn say(line: impl std::fmt::Display) -> bool {
    match writeln!(std::io::stdout(), "{line}") {
        Ok(()) => true,
        Err(error) if error.kind() == ErrorKind::BrokenPipe => false,
        Err(error) => {
            eprintln!("cannot write the output: {error}");
            std::process::exit(EXIT_UNAVAILABLE);
        }
    }
}

/// Prints an answer: one JSON document, or lines for a person.
fn print(json: bool, answer: &Answer) {
    if json {
        // A command that printed its answer itself has none left.
        if !answer.json.is_null() {
            say(&answer.json);
        }
        return;
    }
    match answer.shown.as_ref().unwrap_or(&answer.json) {
        serde_json::Value::Null => {}
        shown if answer.is_machine() => drop(say(shown)),
        serde_json::Value::Array(rows) => drop(rows.iter().all(say)),
        shown => drop(say(render(shown))),
    }
    for note in &answer.notes {
        eprintln!("{note}");
    }
}

/// Moves `--host <name>` in front of the command, where clap expects it.
/// `gitbucket login` has a `--host` of its own.
fn host_first(mut arguments: Vec<OsString>) -> Vec<OsString> {
    if arguments.iter().any(|argument| argument == "gitbucket") {
        return arguments;
    }
    let end = arguments.iter().position(|argument| argument == "--");
    let end = end.unwrap_or(arguments.len());
    let is_host = |argument: &OsString| {
        let text = argument.to_string_lossy();
        text == "--host" || text.starts_with("--host=")
    };
    let mut found = (1..end).filter(|at| is_host(&arguments[*at]));
    if let (Some(at), None) = (found.next(), found.next()) {
        let words = if arguments[at] == "--host" { 2 } else { 1 };
        if at + words <= end {
            arguments[1..at + words].rotate_right(words);
        }
    }
    arguments
}

async fn run(cli: Cli, name: String) -> Result<Answer, ClientError> {
    let home = cli.home.unwrap_or_else(default_home);
    // These two repair the choice of the host, so they do not depend on it.
    let command = match cli.command {
        Commands::Host { action } => {
            let answer = hosts::run_host(&Registry::new(&home), action).await;
            return answer.map(Answer::from);
        }
        Commands::Code { action } => return documents::run_code(action).map(Answer::from),
        Commands::Skills { action } => {
            return skills::run_reported(&home, action).map(Answer::from);
        }
        Commands::Telemetry { action } => return telemetry::run(action).map(Answer::from),
        Commands::Account(action) => {
            return accounts::run(action, cli.json).await.map(Answer::from);
        }
        command => command,
    };
    let host = match &command {
        Commands::Use {
            pot_ref,
            local,
            managed,
            ..
        } => pots::named_host(pot_ref, *local, *managed)?.or(cli.host),
        // The daemon and the settings are always those of this machine.
        Commands::Daemon { .. } | Commands::Config { .. } | Commands::Setup(_) => {
            Some(Origin::Local)
        }
        _ => cli.host,
    };
    let session = Session::new(home, host, cli.pot.as_deref(), cli.json)?;
    let session = &session;
    // These two say more than one value.
    let command = match command {
        Commands::Graph { action } => return Ok(graph::run_graph(session, *action, name).await),
        Commands::Timeline { action } => {
            let TimelineCmd::Recent(args) = action;
            return Ok(reading::recent(session, args).await);
        }
        Commands::Setup(arguments) => return setup::run(session, arguments).await,
        Commands::Resource { action } => return resources::run_resource(session, action).await,
        Commands::Daemon { action } => {
            let is_log = matches!(action, DaemonCmd::Logs { .. });
            let mut answer = Answer::from(admin::run_daemon(session, action).await?);
            // A person reads the log as it is, one line under the other.
            let lines = answer.json["lines"].as_array().filter(|_| is_log);
            let lines: Vec<_> = lines
                .into_iter()
                .flatten()
                .filter_map(|one| one.as_str())
                .collect();
            if !lines.is_empty() {
                answer.shown = Some(lines.join("\n").into());
            }
            return Ok(answer);
        }
        command => command,
    };
    let is_reading = matches!(command, Commands::Search { .. } | Commands::Resolve { .. });
    let json = answer(session, command).await?;
    Ok(match is_reading {
        true => answer::found(json),
        false => json.into(),
    })
}

async fn answer(session: &Session, command: Commands) -> Result<serde_json::Value, ClientError> {
    match command {
        Commands::Host { .. }
        | Commands::Code { .. }
        | Commands::Skills { .. }
        | Commands::Graph { .. }
        | Commands::Timeline { .. }
        | Commands::Setup(_)
        | Commands::Resource { .. }
        | Commands::Daemon { .. }
        | Commands::Account(_)
        | Commands::Telemetry { .. } => Err(wrong_answer()),
        Commands::Ledger { action } => ledger::run(session, action).await,
        Commands::Status { verify: true, .. } => Err(ClientError::validation(
            "validation_error",
            "`--verify` moved to `potpie auth status --verify`.",
        )
        .next("run `potpie auth status --verify` for the state of your accounts")),
        Commands::Status { harness, .. } => admin::status(session, &harness).await,
        Commands::Doctor => admin::doctor(session).await,
        Commands::Search {
            query,
            reading,
            scope,
            profile,
            profile_plan,
        } => {
            let mut payload = reading.payload();
            payload["query"] = query.clone().into();
            payload["scope"] = parse_scope(scope.as_deref())?.into();
            let profile = profile || profile_plan.is_some();
            if profile {
                payload["profile"] = true.into();
                payload["profile_plan"] = profile_plan.into();
            }
            let answer = session.call(Operation::Search, payload).await?;
            if profile && answer["metadata"]["search_profile"].is_null() {
                return Err(ClientError::unavailable(
                    "profile_unavailable",
                    "This host does not trace its searches.",
                    Some("run the search without --profile".to_owned()),
                ));
            }
            let share = "search.code.max_share";
            reading.finish(session, &query, answer, share).await
        }
        Commands::Resolve {
            task,
            reading,
            mode,
        } => {
            let mut payload = reading.payload();
            payload["task"] = task.clone().into();
            payload["mode"] = mode.into();
            let answer = session.call(Operation::Resolve, payload).await?;
            let share = "search.code.resolve_max_share";
            reading.finish(session, &task, answer, share).await
        }
        Commands::Record {
            record_type,
            summary,
            detail,
            scope,
        } => {
            let payload = Payload::Record(RecordRequest {
                record_type,
                summary,
                details: parse_details(&detail)?,
                scope: parse_scope(scope.as_deref())?,
                ..Default::default()
            });
            match session.run(payload).await? {
                OperationResult::Record(receipt) => Ok(serde_json::json!({
                    "accepted": receipt.accepted,
                    "status": receipt.status,
                    "record_id": receipt.record_id,
                    "mutations_applied": receipt.mutations_applied,
                    "detail": receipt.detail,
                })),
                _ => Err(wrong_answer()),
            }
        }
        Commands::Pot { action } => pots::run_pot(session.again()?, action).await,
        Commands::Use {
            pot_ref,
            also_default_for_current_repo,
            ..
        } => pots::use_pot(session.again()?, &pot_ref, also_default_for_current_repo).await,
        Commands::Source { action } => pots::run_source(session, action).await,
        Commands::Whoami => pots::whoami(session).await,
        Commands::Config { action } => admin::run_config(session, action),
        Commands::Backend { action } => admin::run_backend(session, action).await,
        Commands::Ui { open: _, no_open } => admin::open_ui(session, !no_open).await,
    }
}

/// Asks before a change that nobody can undo. A program cannot answer, so it
/// must pass the flag.
fn confirm(session: &Session, given: bool, flag: &str, effect: &str) -> Result<(), ClientError> {
    if given {
        return Ok(());
    }
    if session.json || !std::io::stdin().is_terminal() {
        return Err(ClientError::validation(
            "destructive_confirmation_required",
            format!("{effect}; pass {flag} to confirm"),
        ));
    }
    eprint!("{effect}. Continue? [y/N] ");
    let mut line = String::new();
    let read = std::io::stdin().read_line(&mut line);
    if read.is_ok() && matches!(line.trim().to_lowercase().as_str(), "y" | "yes") {
        return Ok(());
    }
    Err(ClientError::validation(
        "destructive_confirmation_declined",
        "Destructive operation was not confirmed.",
    ))
}

/// Puts a whole file in its place at once, so that a failure leaves what was
/// there. Without `replace`, a file that is there stays and this fails.
fn publish(path: &Path, bytes: &[u8], replace: bool) -> std::io::Result<()> {
    let found = path.metadata().ok();
    if replace && found.as_ref().is_some_and(|found| !found.is_file()) {
        // A pipe or a device has no content to keep.
        return std::fs::write(path, bytes);
    }
    // A link stays a link.
    let target = path.canonicalize().unwrap_or_else(|_| path.to_owned());
    let folder = target.parent().filter(|one| !one.as_os_str().is_empty());
    let mut file = tempfile::NamedTempFile::new_in(folder.unwrap_or(Path::new(".")))?;
    file.write_all(bytes)?;
    if let Some(found) = found {
        file.as_file().set_permissions(found.permissions())?;
    }
    file.as_file().sync_all()?;
    let placed = match replace {
        true => file.persist(&target),
        false => file.persist_noclobber(&target),
    };
    placed.map(drop).map_err(|failed| failed.error)
}

/// Reads `key=value` entries. A repeated key becomes a list.
fn parse_details(entries: &[String]) -> Result<JsonMap, ClientError> {
    let mut details = JsonMap::new();
    for entry in entries.iter().map(|entry| entry.trim()) {
        if entry.is_empty() {
            continue;
        }
        let (key, value) = parse_pair(entry, '=', "--detail", "key=value")?;
        match details.get_mut(key) {
            None => {
                details.insert(key.to_owned(), value.into());
            }
            Some(serde_json::Value::Array(values)) => values.push(value.into()),
            Some(first) => *first = serde_json::json!([first, value]),
        }
    }
    Ok(details)
}

/// Reads `key:value[,key:value]`.
fn parse_scope(text: Option<&str>) -> Result<JsonMap, ClientError> {
    text.unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .map(|entry| {
            let (key, value) = parse_pair(entry, ':', "--scope", "key:value")?;
            Ok((key.to_owned(), value.into()))
        })
        .collect()
}

fn parse_pair<'a>(
    entry: &'a str,
    separator: char,
    flag: &str,
    form: &str,
) -> Result<(&'a str, &'a str), ClientError> {
    entry
        .split_once(separator)
        .map(|(key, value)| (key.trim(), value.trim()))
        .filter(|(key, value)| !key.is_empty() && !value.is_empty())
        .ok_or_else(|| {
            ClientError::validation(
                "validation_error",
                format!("invalid {flag} entry '{entry}'; expected {form} pairs"),
            )
        })
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;

    /// Commands of the Python CLI that this one does not have yet.
    const MISSING: [&str; 0] = [];

    #[derive(serde::Deserialize)]
    struct Surface {
        arguments: Vec<String>,
        flags: Vec<String>,
    }

    /// The flags of a command, and how many arguments it takes.
    fn surface(
        command: &clap::Command,
        path: &str,
        found: &mut BTreeMap<String, (BTreeSet<String>, usize)>,
    ) {
        let mut flags = BTreeSet::new();
        for argument in command.get_arguments().filter(|one| !one.is_positional()) {
            let long = argument.get_long_and_visible_aliases().unwrap_or_default();
            flags.extend(long.iter().map(|name| format!("--{name}")));
            let short = argument.get_short_and_visible_aliases().unwrap_or_default();
            flags.extend(short.iter().map(|name| format!("-{name}")));
        }
        found.insert(path.to_owned(), (flags, command.get_positionals().count()));
        for child in command.get_subcommands() {
            let path = format!("{path} {}", child.get_name());
            surface(child, path.trim_start(), found);
        }
    }

    /// CLI-1: scripts for the Python CLI find every command and flag.
    #[test]
    fn every_command_and_flag_of_the_python_cli_is_here() {
        // The contract is in the repository, outside the published crate, so the
        // test runs only where this crate sits in a Potpie checkout.
        let here = Path::new(env!("CARGO_MANIFEST_DIR"))
            .canonicalize()
            .unwrap();
        let root = here.join("../..");
        let in_checkout = here.ends_with("crates/potpie-cli")
            && root.join("crates/potpie-core/Cargo.toml").is_file();
        if !in_checkout {
            return;
        }
        let contract = root.join("tests/contracts/cli_surface.json");
        let python = std::fs::read_to_string(&contract)
            .unwrap_or_else(|error| panic!("{}: {error}", contract.display()));
        let python: BTreeMap<String, Surface> = serde_json::from_str(&python).unwrap();
        let mut rust = BTreeMap::new();
        let mut cli = Cli::command();
        cli.build();
        surface(&cli, "", &mut rust);
        let mut gaps = Vec::new();
        for (name, wanted) in python {
            // The group was a placeholder that did nothing.
            if name.starts_with("cloud") {
                continue;
            }
            let Some((flags, arguments)) = rust.get(&name) else {
                gaps.push(name);
                continue;
            };
            let absent = wanted.flags.iter().filter(|flag| !flags.contains(*flag));
            gaps.extend(absent.map(|flag| format!("{name} {flag}")));
            if wanted.arguments.len() > *arguments {
                gaps.push(format!("{name} arguments"));
            }
        }
        assert_eq!(gaps, MISSING);
    }
}
