//! Native Rust `potpie` CLI binary.
//!
//! Preserves the live people-facing CLI surface, global flags (`--json`,
//! `--verbose`, `--pot`, `--home`, `--version`), exit codes (`0` ok, `1`
//! validation, `2` unavailable, `3` degraded, `4` auth), and the structured
//! `--json` error envelope (`code`, `message`, `detail`, `recommended_next_action`).

#![forbid(unsafe_code)]

mod client;
mod documents;

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use clap::{Args, Parser, Subcommand};
use potpie_protocol::requests::{
    ExportSnapshotRequest, InboxAddRequest, InboxClaimRequest, InboxCloseRequest, InboxListRequest,
    InboxMarkAppliedRequest, InboxMarkRejectedRequest, InboxShowRequest, RecordRequest,
};
use potpie_protocol::{JsonMap, Operation, OperationResult, Payload, Timestamp};
use potpie_runtime::config::{default_home, ConfigStore, LocalPotCatalog, LocalStateError};

use crate::client::{spawn_daemon_process, wrong_answer, ClientError, DaemonClient};
use crate::documents::{limit, CodeCmd};

pub const EXIT_OK: i32 = 0;
pub const EXIT_VALIDATION: i32 = 1;
pub const EXIT_UNAVAILABLE: i32 = 2;
pub const EXIT_DEGRADED: i32 = 3;
pub const EXIT_AUTH: i32 = 4;
/// The most text that one `resource import` sends.
const MAX_IMPORT_BYTES: u64 = 64 * 1024 * 1024;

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
    #[arg(long, default_value_t = 12)]
    limit: i64,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Show active pot and daemon data-plane status.
    Status,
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
    /// Stored document resource & hybrid FTS5+SQ8 index commands (`import`, `get`, `list`, `rm`, `status`, `index`).
    Resource {
        #[command(subcommand)]
        action: ResourceCmd,
    },
    /// Find code symbols, paths, and text in a local workspace.
    Code {
        #[command(subcommand)]
        action: CodeCmd,
    },
    /// Print or open an authenticated one-time URL for the local graph explorer UI.
    Ui {
        #[arg(long)]
        no_open: bool,
    },
}

#[derive(Debug, Subcommand)]
enum InboxCmd {
    /// Add graph work for an agent to process later.
    Add {
        #[arg(long)]
        summary: String,
        #[arg(long)]
        details: Option<String>,
        #[arg(long = "evidence")]
        evidence: Vec<String>,
        #[arg(long = "source-ref")]
        source_refs: Vec<String>,
        #[arg(long = "subgraph")]
        suspected_subgraphs: Vec<String>,
        /// A name, or a JSON object.
        #[arg(long)]
        created_by: Option<String>,
    },
    /// List items, the last changed first.
    List {
        #[arg(long)]
        status: Vec<String>,
        #[arg(long)]
        claimed_by: Option<String>,
        #[arg(long)]
        subgraph: Option<String>,
        #[arg(long)]
        source_ref: Option<String>,
        #[arg(long, value_parser = parse_timestamp)]
        since: Option<Timestamp>,
        #[arg(long, value_parser = parse_timestamp)]
        until: Option<Timestamp>,
        #[arg(long, default_value_t = 50)]
        limit: i64,
    },
    Show {
        item_id: String,
    },
    /// Keep other agents off an item while you work on it.
    Claim {
        item_id: String,
        #[arg(long, visible_alias = "claimed-by")]
        by: Option<String>,
    },
    MarkApplied {
        item_id: String,
        #[arg(long)]
        plan: Option<String>,
        #[arg(long)]
        mutation: Option<String>,
        #[arg(long, visible_alias = "closed-by")]
        by: Option<String>,
    },
    MarkRejected {
        item_id: String,
        #[arg(long)]
        reason: Option<String>,
        #[arg(long, visible_alias = "closed-by")]
        by: Option<String>,
    },
    /// Close an item with a plan, a mutation or a reason.
    Close {
        item_id: String,
        #[arg(long)]
        plan: Option<String>,
        #[arg(long)]
        mutation: Option<String>,
        #[arg(long)]
        reason: Option<String>,
        #[arg(long, visible_alias = "closed-by")]
        by: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum ResourceCmd {
    /// List candidate documents in a local workspace.
    Discover {
        #[arg(default_value = ".")]
        root: PathBuf,
        #[arg(long, default_value_t = 200, value_parser = limit(2_000))]
        limit: u64,
    },
    /// Prepare a chunk directory for review, summaries, and later import.
    Parse {
        source: PathBuf,
        /// A new directory for the chunks.
        #[arg(long)]
        out: PathBuf,
        /// Parse only the readable pages if others need OCR.
        #[arg(long)]
        allow_degraded: bool,
    },
    /// Import a document or chunk directory as one resource.
    Import {
        /// A document, or a directory with `meta.json` and `<section>/<seq>.txt`.
        source: PathBuf,
        /// The document slug, such as q3-review.
        #[arg(long)]
        doc: String,
        /// Where the document came from; overrides meta.json.
        #[arg(long)]
        source_ref: Option<String>,
        /// The format, such as pdf or spreadsheet.
        #[arg(long)]
        source_kind: Option<String>,
        /// Import a document although some of its pages need OCR.
        #[arg(long)]
        allow_degraded: bool,
    },
    /// Read chunks by their `potpie://res/...` IDs.
    Get {
        #[arg(required = true)]
        resource_ids: Vec<String>,
        /// Also read the chunk before and after each one.
        #[arg(long)]
        with_neighbors: bool,
    },
    /// List the sections of a document.
    List {
        #[arg(long)]
        doc: String,
        #[arg(long)]
        section: Option<String>,
    },
    /// Delete a document.
    Rm {
        doc: String,
        #[arg(long)]
        confirm: bool,
    },
    Status,
    Index {
        #[command(subcommand)]
        action: ResourceIndexCmd,
    },
}

#[derive(Debug, Subcommand)]
enum ResourceIndexCmd {
    Status,
    /// Embed the passages that still wait for it.
    Build {
        #[arg(long)]
        doc: Option<String>,
        /// Embed all of them before the command returns.
        #[arg(long)]
        wait: bool,
    },
    /// Make the index again from the stored text.
    Rebuild {
        #[arg(long)]
        doc: Option<String>,
        #[arg(long)]
        confirm: bool,
    },
}

#[derive(Debug, Subcommand)]
enum PotCmd {
    List,
    Create {
        name: String,
        #[arg(long)]
        no_use: bool,
    },
    Use {
        pot_ref: String,
    },
    Info {
        pot_ref: Option<String>,
    },
    Archive {
        pot_ref: String,
    },
    /// Remove all claims and documents of a pot.
    Reset {
        /// The pot. Reset never falls back to the active one.
        pot_ref: String,
        #[arg(long)]
        confirm: bool,
    },
}

#[derive(Debug, Subcommand)]
enum ConfigCmd {
    List,
    Get { key: String },
    Set { key: String, value: String },
    Unset { key: String },
    Explain { key: String },
}

#[derive(Debug, Subcommand)]
enum DaemonCmd {
    Start,
    Status,
    Stop,
    Restart,
}

#[derive(Debug, Subcommand)]
enum GraphCmd {
    /// Graph work that waits for an agent.
    Inbox {
        #[command(subcommand)]
        action: InboxCmd,
    },
    /// The views, types and writes that the graph offers.
    Catalog {
        #[arg(long)]
        subgraph: Option<String>,
    },
    Status,
    /// The contract of one subgraph, or of one of its views.
    Describe {
        subgraph: String,
        #[arg(long)]
        view: Option<String>,
        #[arg(long)]
        examples: bool,
    },
    Read {
        /// A subgraph, such as `debugging`.
        #[arg(long, default_value = "")]
        subgraph: String,
        /// A view of the subgraph, such as `prior_occurrences`.
        #[arg(long)]
        view: String,
        #[arg(long)]
        query: Option<String>,
        /// The least similarity to the query, from 0 to 1.
        #[arg(long)]
        query_threshold: Option<f64>,
        /// `key:value[,key:value]`, such as `service:web`.
        #[arg(long)]
        scope: Option<String>,
        /// Only claims that start at or after this ISO time.
        #[arg(long)]
        since: Option<String>,
        #[arg(long)]
        until: Option<String>,
        #[arg(long)]
        environment: Option<String>,
        /// Only claims that cite this source. Repeat it for more.
        #[arg(long = "source-ref")]
        source_refs: Vec<String>,
        /// How many claims away from the scope to look.
        #[arg(long)]
        depth: Option<i64>,
        /// `out`, `in` or `both`.
        #[arg(long)]
        direction: Option<String>,
        #[arg(long, default_value_t = 12)]
        limit: i64,
    },
    /// Find the key of an entity before a write.
    SearchEntities {
        query: String,
        /// An entity type, such as `Service`.
        #[arg(long = "type")]
        entity_type: Option<String>,
        #[arg(long)]
        predicate: Option<String>,
        #[arg(long)]
        subgraph: Option<String>,
        /// `key:value[,key:value]`, such as `repo:acme/web`.
        #[arg(long)]
        scope: Option<String>,
        #[arg(long)]
        truth: Option<String>,
        #[arg(long)]
        source_system: Option<String>,
        #[arg(long)]
        source_family: Option<String>,
        /// Only claims that start at or after this ISO time.
        #[arg(long)]
        since: Option<String>,
        /// Only claims that start at or before this ISO time.
        #[arg(long)]
        until: Option<String>,
        #[arg(long)]
        environment: Option<String>,
        #[arg(long)]
        external_id: Option<String>,
        /// Only claims with this exact source ref. May be repeated.
        #[arg(long = "source-ref")]
        source_refs: Vec<String>,
        #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(i64).range(1..))]
        limit: i64,
        /// How many claims to return with each entity.
        #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(i64).range(0..))]
        supporting_claims: i64,
    },
    /// The entities and claims around one entity.
    Neighborhood {
        key: String,
        #[arg(long, default_value_t = 2)]
        depth: i64,
        /// Which way to follow claims: `out`, `in` or `both`.
        #[arg(long, default_value = "both", value_parser = ["out", "in", "both"])]
        direction: String,
        /// Follow only claims with this predicate. May be repeated.
        #[arg(long = "predicate")]
        predicates: Vec<String>,
        #[arg(long, default_value_t = 50)]
        limit: i64,
    },
    /// Check a mutation and store its plan. Nothing is written yet.
    Propose {
        /// The mutation as JSON. Without it, the command reads stdin.
        #[arg(long)]
        file: Option<PathBuf>,
        /// How long the plan stays valid, such as `30m`, `1h` or `2d`.
        #[arg(long, default_value = "1h", value_parser = parse_duration)]
        ttl: i64,
        /// Approve operations of medium or high risk in advance.
        #[arg(long)]
        approved_by: Option<String>,
    },
    /// Write a stored plan.
    Commit {
        plan_id: String,
        /// Who approves operations of medium or high risk.
        #[arg(long)]
        approved_by: Option<String>,
        /// Read the written claims back.
        #[arg(long)]
        verify: bool,
        /// Finish a plan that another caller started. This is the default.
        #[arg(long, overrides_with = "no_recover_stale")]
        recover_stale: bool,
        #[arg(long)]
        no_recover_stale: bool,
    },
    /// What changed in the pot, newest first.
    History {
        /// The key of an entity, such as `service:web`.
        #[arg(long)]
        entity: Option<String>,
        #[arg(long)]
        claim: Option<String>,
        #[arg(long)]
        subgraph: Option<String>,
        #[arg(long)]
        plan: Option<String>,
        #[arg(long)]
        mutation: Option<String>,
        /// Only changes at or after this ISO time.
        #[arg(long)]
        since: Option<String>,
        #[arg(long)]
        until: Option<String>,
        #[arg(long, default_value_t = 50)]
        limit: i64,
    },
    /// Write a snapshot of the pot to a JSON file.
    Export {
        file: PathBuf,
        /// Replace the file when it exists.
        #[arg(long)]
        overwrite: bool,
        /// Leave the text of documents out.
        #[arg(long, visible_alias = "no-resources")]
        graph_only: bool,
    },
    /// Merge a snapshot from a JSON file into the pot.
    Import {
        file: PathBuf,
        /// Leave the documents of the snapshot out.
        #[arg(long, visible_alias = "no-resources")]
        graph_only: bool,
        /// The identity of this import. Reuse it only to retry the import.
        #[arg(long)]
        mutation_id: Option<String>,
        #[arg(long, short = 'y')]
        yes: bool,
    },
    JournalStatus,
    /// List the commits of the graph, newest first.
    Commits {
        /// The `next_cursor` of the page before.
        #[arg(long)]
        cursor: Option<String>,
        #[arg(long, default_value_t = 50, value_parser = clap::value_parser!(i64).range(1..=200))]
        limit: i64,
        #[arg(long)]
        actor: Option<String>,
        #[arg(long)]
        origin: Option<String>,
        /// Only commits that changed the record with this key.
        #[arg(long)]
        entity: Option<String>,
    },
    /// Show what a commit changed.
    CommitShow {
        commit_id: String,
        #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(i64).range(0..))]
        offset: i64,
        #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(i64).range(1..=200))]
        limit: i64,
    },
    /// Preview undoing one commit. `apply-preview` writes it.
    Revert {
        commit_id: String,
        #[arg(long)]
        expected_head: String,
        #[arg(long, required = true)]
        preview: bool,
    },
    /// Preview undoing every commit after another. `apply-preview` writes it.
    Rollback {
        #[arg(long)]
        to: String,
        #[arg(long)]
        expected_head: String,
        #[arg(long, required = true)]
        preview: bool,
    },
    /// Write the change that a preview showed.
    ApplyPreview {
        preview_id: String,
        #[arg(long, short)]
        yes: bool,
    },
    /// Turn rollback off for good. The journal still records every commit.
    DisableRollback,
    /// Find claims and entities that need attention.
    Quality {
        /// `summary`, `integrity`, `duplicate-candidates`, `stale-facts`,
        /// `conflicting-claims`, `orphan-entities`, `low-confidence`,
        /// `projection-drift` or `entity-label-drift`.
        #[arg(default_value = "summary")]
        report: String,
        #[arg(long)]
        subgraph: Option<String>,
        #[arg(long, default_value_t = 50)]
        limit: i64,
        /// Report claims below this confidence in `low-confidence`.
        #[arg(long, default_value_t = 0.5)]
        confidence_threshold: f64,
    },
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let json_mode = cli.json;
    let home = cli.home.clone().unwrap_or_else(default_home);

    let graph = matches!(cli.command, Commands::Graph { .. });

    match run(cli, &home).await {
        Ok(value) => {
            emit_ok(json_mode, &value);
            // The change was refused, and the result says why.
            let refused = (graph && value["ok"] == false) || value["accepted"] == false;
            std::process::exit(if refused { EXIT_VALIDATION } else { EXIT_OK });
        }
        Err(err) => {
            emit_err(json_mode, &err);
            std::process::exit(err.exit_code);
        }
    }
}

async fn run(cli: Cli, home: &Path) -> Result<serde_json::Value, ClientError> {
    let pot_ref = cli.pot.as_deref();
    match cli.command {
        Commands::Status => {
            let client = DaemonClient::connect(home, true).await?;
            let daemon = client.daemon_status().await?;
            let dp = client
                .call(Operation::DataPlaneStatus, pot_ref, serde_json::json!({}))
                .await?;
            Ok(serde_json::json!({
                "daemon": daemon,
                "data_plane": dp,
            }))
        }
        Commands::Doctor => {
            let pots = LocalPotCatalog::new(home);
            let listed = pots.list_pots().map_err(local_err)?;
            let daemon_state = match DaemonClient::connect(home, false).await {
                Ok(c) => match c.daemon_status().await {
                    Ok(st) => serde_json::json!({ "reachable": true, "status": st }),
                    Err(e) => serde_json::json!({ "reachable": false, "error": e.message }),
                },
                Err(e) => serde_json::json!({ "reachable": false, "error": e.message }),
            };
            let warnings = check_home_filesystem_warnings(home);
            Ok(serde_json::json!({
                "ok": warnings.is_empty(),
                "home": home.display().to_string(),
                "pot_count": listed.len(),
                "daemon": daemon_state,
                "warnings": warnings,
            }))
        }
        Commands::Search {
            query,
            reading,
            scope,
        } => {
            let payload = serde_json::json!({
                "query": query,
                "include": reading.include,
                "intent": reading.intent,
                "max_items": reading.limit,
                "scope": parse_scope(scope.as_deref())?,
            });
            let client = DaemonClient::connect(home, true).await?;
            client.call(Operation::Search, pot_ref, payload).await
        }
        Commands::Resolve {
            task,
            reading,
            mode,
        } => {
            let payload = serde_json::json!({
                "task": task,
                "include": reading.include,
                "intent": reading.intent,
                "max_items": reading.limit,
                "mode": mode,
            });
            let client = DaemonClient::connect(home, true).await?;
            client.call(Operation::Resolve, pot_ref, payload).await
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
            let client = DaemonClient::connect(home, true).await?;
            match client.run(pot_ref, payload).await? {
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
        Commands::Pot { action } => run_pot(home, pot_ref, action).await,
        Commands::Config { action } => run_config(home, pot_ref, action),
        Commands::Daemon { action } => run_daemon(home, action).await,
        Commands::Graph { action } => run_graph(home, pot_ref, *action).await.map(document),
        Commands::Resource { action } => run_resource(home, pot_ref, action).await,
        Commands::Code { action } => documents::run_code(action),
        Commands::Ui { no_open: _ } => {
            let client = DaemonClient::connect(home, true).await?;
            let status = client.daemon_status().await?;
            let ui_url = status.ui_url.as_str();
            let (code, expires_in) = client.mint_ui_handoff(ui_url).await?;
            Ok(serde_json::json!({
                "ui_url": ui_url,
                "handoff_url": format!("{ui_url}?k={code}"),
                "expires_in": expires_in,
            }))
        }
    }
}

async fn run_pot(
    home: &Path,
    pot_ref: Option<&str>,
    action: PotCmd,
) -> Result<serde_json::Value, ClientError> {
    let pots = LocalPotCatalog::new(home);
    match action {
        PotCmd::List => {
            let list = pots.list_pots().map_err(local_err)?;
            Ok(serde_json::json!({ "pots": list }))
        }
        PotCmd::Create { name, no_use } => {
            let (summary, created) = pots.create(&name, !no_use).map_err(local_err)?;
            Ok(serde_json::json!({ "pot": summary, "created": created }))
        }
        PotCmd::Use { pot_ref } => {
            let summary = pots.use_pot(&pot_ref).map_err(local_err)?;
            Ok(serde_json::json!({ "active": summary }))
        }
        PotCmd::Info { pot_ref: arg_ref } => {
            let target = arg_ref.as_deref().or(pot_ref);
            let rec = pots.resolve_live_pot(target).map_err(local_err)?;
            Ok(serde_json::to_value(rec).unwrap_or_default())
        }
        PotCmd::Archive { pot_ref } => {
            let summary = pots.archive(&pot_ref).map_err(local_err)?;
            Ok(serde_json::json!({ "archived": summary }))
        }
        PotCmd::Reset { pot_ref, confirm } => {
            require(
                confirm,
                "--confirm",
                "pot reset removes all claims and documents",
            )?;
            let client = DaemonClient::connect(home, true).await?;
            client
                .call_confirmed(
                    Operation::ResetContext,
                    Some(&pot_ref),
                    serde_json::json!({}),
                )
                .await
        }
    }
}

fn require_yes(yes: bool, effect: &str) -> Result<(), ClientError> {
    require(yes, "--yes", effect)
}

fn require(given: bool, flag: &str, effect: &str) -> Result<(), ClientError> {
    if given {
        return Ok(());
    }
    Err(ClientError::validation(
        "destructive_confirmation_required",
        format!("{effect}; pass {flag} to confirm"),
    ))
}

fn run_config(
    home: &Path,
    pot_ref: Option<&str>,
    action: ConfigCmd,
) -> Result<serde_json::Value, ClientError> {
    let store = ConfigStore::new(home);
    let pot_id = if let Some(r) = pot_ref {
        Some(
            LocalPotCatalog::new(home)
                .resolve_live_pot(Some(r))
                .map_err(local_err)?
                .pot_id,
        )
    } else {
        None
    };

    match action {
        ConfigCmd::List => {
            let items = store.list_resolved(pot_id.as_deref()).map_err(local_err)?;
            Ok(serde_json::json!({ "settings": items }))
        }
        ConfigCmd::Get { key } => {
            let item = store
                .resolve(&key, pot_id.as_deref(), None)
                .map_err(local_err)?;
            Ok(serde_json::to_value(item).unwrap_or_default())
        }
        ConfigCmd::Set { key, value } => {
            store
                .set(&key, &value, pot_id.as_deref())
                .map_err(local_err)?;
            let item = store
                .resolve(&key, pot_id.as_deref(), None)
                .map_err(local_err)?;
            Ok(serde_json::to_value(item).unwrap_or_default())
        }
        ConfigCmd::Unset { key } => {
            let removed = store.unset(&key, pot_id.as_deref()).map_err(local_err)?;
            Ok(serde_json::json!({ "key": key, "removed": removed }))
        }
        ConfigCmd::Explain { key } => {
            let item = store
                .resolve(&key, pot_id.as_deref(), None)
                .map_err(local_err)?;
            Ok(serde_json::to_value(item).unwrap_or_default())
        }
    }
}

fn to_json(value: impl serde::Serialize) -> Result<serde_json::Value, ClientError> {
    serde_json::to_value(value)
        .map_err(|e| ClientError::unavailable("encode_error", e.to_string(), None))
}

async fn run_daemon(home: &Path, action: DaemonCmd) -> Result<serde_json::Value, ClientError> {
    match action {
        DaemonCmd::Start => {
            let client = DaemonClient::connect(home, true).await?;
            to_json(client.daemon_status().await?)
        }
        DaemonCmd::Status => {
            let client = DaemonClient::connect(home, false).await?;
            to_json(client.daemon_status().await?)
        }
        DaemonCmd::Stop => {
            let client = DaemonClient::connect(home, false).await?;
            to_json(client.daemon_shutdown("cli_stop").await?)
        }
        DaemonCmd::Restart => {
            if let Ok(client) = DaemonClient::connect(home, false).await {
                let _ = client.daemon_shutdown("cli_restart").await;
                tokio::time::sleep(std::time::Duration::from_millis(150)).await;
            }
            spawn_daemon_process(home)?;
            let client = DaemonClient::connect(home, true).await?;
            to_json(client.daemon_status().await?)
        }
    }
}

/// `describe` and the journal answer with a document. Scripts read its fields.
fn document(mut answer: serde_json::Value) -> serde_json::Value {
    match answer.get_mut("document") {
        Some(document) => document.take(),
        None => answer,
    }
}

async fn run_graph(
    home: &Path,
    pot_ref: Option<&str>,
    action: GraphCmd,
) -> Result<serde_json::Value, ClientError> {
    let client = DaemonClient::connect(home, true).await?;
    match action {
        GraphCmd::Inbox { action } => run_inbox(&client, pot_ref, action).await,
        GraphCmd::Catalog { subgraph } => {
            client
                .call(
                    Operation::Catalog,
                    pot_ref,
                    serde_json::json!({ "subgraph": subgraph }),
                )
                .await
        }
        GraphCmd::Status => {
            client
                .call(Operation::DataPlaneStatus, pot_ref, serde_json::json!({}))
                .await
        }
        GraphCmd::Describe {
            subgraph,
            view,
            examples,
        } => {
            client
                .call(
                    Operation::Describe,
                    pot_ref,
                    serde_json::json!({
                        "subgraph": subgraph,
                        "view": view,
                        "include_examples": examples,
                    }),
                )
                .await
        }
        GraphCmd::Read {
            subgraph,
            view,
            query,
            query_threshold,
            scope,
            since,
            until,
            environment,
            source_refs,
            depth,
            direction,
            limit,
        } => {
            client
                .call(
                    Operation::Read,
                    pot_ref,
                    serde_json::json!({
                        "subgraph": subgraph,
                        "view": view,
                        "query": query,
                        "query_threshold": query_threshold,
                        "scope": parse_scope(scope.as_deref())?,
                        "since": since,
                        "until": until,
                        "environment": environment,
                        "source_refs": source_refs,
                        "depth": depth,
                        "direction": direction,
                        "limit": limit,
                    }),
                )
                .await
        }
        GraphCmd::SearchEntities {
            query,
            entity_type,
            predicate,
            subgraph,
            scope,
            truth,
            source_system,
            source_family,
            since,
            until,
            environment,
            external_id,
            source_refs,
            limit,
            supporting_claims,
        } => {
            client
                .call(
                    Operation::SearchEntities,
                    pot_ref,
                    serde_json::json!({
                        "query": query,
                        "type": entity_type,
                        "predicate": predicate,
                        "subgraph": subgraph,
                        "scope": parse_scope(scope.as_deref())?,
                        "truth": truth,
                        "source_system": source_system,
                        "source_family": source_family,
                        "since": since,
                        "until": until,
                        "environment": environment,
                        "external_id": external_id,
                        "source_refs": source_refs,
                        "limit": limit,
                        "supporting_claims": supporting_claims,
                    }),
                )
                .await
        }
        GraphCmd::Neighborhood {
            key,
            depth,
            direction,
            predicates,
            limit,
        } => {
            client
                .call(
                    Operation::Neighborhood,
                    pot_ref,
                    serde_json::json!({
                        "entity_key": key,
                        "depth": depth,
                        "direction": direction,
                        "predicates": predicates,
                        "limit": limit,
                    }),
                )
                .await
        }
        GraphCmd::Propose {
            file,
            ttl,
            approved_by,
        } => {
            let payload = serde_json::json!({
                "mutation": read_json(file.as_deref())?,
                "ttl_seconds": ttl,
                "approved_by": approved_by,
            });
            client.call(Operation::Propose, pot_ref, payload).await
        }
        GraphCmd::Commit {
            plan_id,
            approved_by,
            verify,
            recover_stale: _,
            no_recover_stale,
        } => {
            let payload = serde_json::json!({
                "plan_id": plan_id,
                "approved_by": approved_by,
                "verify": verify,
                "recover_stale": !no_recover_stale,
            });
            client.call(Operation::Commit, pot_ref, payload).await
        }
        GraphCmd::History {
            entity,
            claim,
            subgraph,
            plan,
            mutation,
            since,
            until,
            limit,
        } => {
            client
                .call(
                    Operation::History,
                    pot_ref,
                    serde_json::json!({
                        "entity_key": entity,
                        "claim_key": claim,
                        "subgraph": subgraph,
                        "plan_id": plan,
                        "mutation_id": mutation,
                        "since": since,
                        "until": until,
                        "limit": limit,
                    }),
                )
                .await
        }
        GraphCmd::Export {
            file,
            overwrite,
            graph_only,
        } => {
            if file.exists() && !overwrite {
                return Err(ClientError::validation(
                    "validation_error",
                    format!("{} exists; pass --overwrite to replace it", file.display()),
                ));
            }
            let request = Payload::ExportSnapshot(ExportSnapshotRequest {
                version: 2,
                include_resources: !graph_only,
                ..Default::default()
            });
            let OperationResult::ExportSnapshot(snapshot) = client.run(pot_ref, request).await?
            else {
                return Err(wrong_answer());
            };
            let bytes = serde_json::to_vec_pretty(&snapshot.payload)
                .map_err(|e| ClientError::validation("encode_error", e.to_string()))?;
            // A failure leaves the file from before as it was.
            let partial = PathBuf::from(format!("{}.partial", file.display()));
            std::fs::write(&partial, bytes)
                .and_then(|()| std::fs::rename(&partial, &file))
                .map_err(|e| ClientError::validation("io_error", e.to_string()))?;
            Ok(snapshot_answer(
                &file,
                &snapshot.format_version,
                snapshot.entity_count,
                snapshot.claim_count,
                snapshot.metadata,
            ))
        }
        GraphCmd::Import {
            file,
            graph_only,
            mutation_id,
            yes,
        } => {
            require_yes(yes, "importing a snapshot changes the graph")?;
            let mut snapshot = read_json(Some(&file))?;
            if graph_only {
                if let Some(snapshot) = snapshot.as_object_mut() {
                    snapshot.remove("resources");
                }
            }
            let manifest = client
                .call_confirmed(
                    Operation::ImportSnapshot,
                    pot_ref,
                    serde_json::json!({
                        "version": 2,
                        "payload": snapshot,
                        "mutation_id": mutation_id,
                    }),
                )
                .await?;
            let count = |name: &str| manifest[name].as_i64().unwrap_or_default();
            let metadata = manifest["metadata"].as_object().cloned();
            Ok(snapshot_answer(
                &file,
                manifest["format_version"].as_str().unwrap_or_default(),
                count("entity_count"),
                count("claim_count"),
                metadata.unwrap_or_default(),
            ))
        }
        GraphCmd::JournalStatus => {
            client
                .call(Operation::JournalStatus, pot_ref, serde_json::json!({}))
                .await
        }
        GraphCmd::Commits {
            cursor,
            limit,
            actor,
            origin,
            entity,
        } => {
            client
                .call(
                    Operation::Commits,
                    pot_ref,
                    serde_json::json!({
                        "cursor": cursor,
                        "limit": limit,
                        "actor": actor,
                        "origin": origin,
                        "logical_key": entity,
                    }),
                )
                .await
        }
        GraphCmd::CommitShow {
            commit_id,
            offset,
            limit,
        } => {
            client
                .call(
                    Operation::CommitShow,
                    pot_ref,
                    serde_json::json!({
                        "commit_id": commit_id,
                        "offset": offset,
                        "limit": limit,
                    }),
                )
                .await
        }
        GraphCmd::Revert {
            commit_id,
            expected_head,
            preview: _,
        } => {
            client
                .call(
                    Operation::RevertPreview,
                    pot_ref,
                    serde_json::json!({
                        "commit_id": commit_id,
                        "expected_head": expected_head,
                    }),
                )
                .await
        }
        GraphCmd::Rollback {
            to,
            expected_head,
            preview: _,
        } => {
            client
                .call(
                    Operation::RollbackPreview,
                    pot_ref,
                    serde_json::json!({
                        "target_commit_id": to,
                        "expected_head": expected_head,
                    }),
                )
                .await
        }
        GraphCmd::ApplyPreview { preview_id, yes } => {
            require_yes(yes, "applying a preview rewrites the graph")?;
            client
                .call_confirmed(
                    Operation::ApplyPreview,
                    pot_ref,
                    serde_json::json!({ "preview_id": preview_id }),
                )
                .await
        }
        GraphCmd::DisableRollback => {
            client
                .call(Operation::DisableRollback, pot_ref, serde_json::json!({}))
                .await
        }
        GraphCmd::Quality {
            report,
            subgraph,
            limit,
            confidence_threshold,
        } => {
            client
                .call(
                    Operation::Quality,
                    pot_ref,
                    serde_json::json!({
                        "report": report,
                        "subgraph": subgraph,
                        "limit": limit,
                        "confidence_threshold": confidence_threshold,
                    }),
                )
                .await
        }
    }
}

async fn run_inbox(
    client: &DaemonClient,
    pot_ref: Option<&str>,
    action: InboxCmd,
) -> Result<serde_json::Value, ClientError> {
    let payload = match action {
        InboxCmd::Add {
            summary,
            details,
            evidence,
            source_refs,
            suspected_subgraphs,
            created_by,
        } => Payload::InboxAdd(InboxAddRequest {
            summary,
            details,
            evidence,
            source_refs,
            suspected_subgraphs,
            created_by: parse_created_by(created_by.as_deref())?,
        }),
        InboxCmd::List {
            status,
            claimed_by,
            subgraph,
            source_ref,
            since,
            until,
            limit,
        } => Payload::InboxList(InboxListRequest {
            status,
            claimed_by,
            suspected_subgraph: subgraph,
            source_ref,
            since,
            until,
            limit,
        }),
        InboxCmd::Show { item_id } => Payload::InboxShow(InboxShowRequest { item_id }),
        InboxCmd::Claim { item_id, by } => Payload::InboxClaim(InboxClaimRequest {
            item_id,
            claimed_by: by,
        }),
        InboxCmd::MarkApplied {
            item_id,
            plan,
            mutation,
            by,
        } => Payload::InboxMarkApplied(InboxMarkAppliedRequest {
            item_id,
            closed_by: by,
            linked_plan_id: plan,
            linked_mutation_id: mutation,
        }),
        InboxCmd::MarkRejected {
            item_id,
            reason,
            by,
        } => Payload::InboxMarkRejected(InboxMarkRejectedRequest {
            item_id,
            closed_by: by,
            rejection_reason: reason,
        }),
        InboxCmd::Close {
            item_id,
            plan,
            mutation,
            reason,
            by,
        } => Payload::InboxClose(InboxCloseRequest {
            item_id,
            closed_by: by,
            linked_plan_id: plan,
            linked_mutation_id: mutation,
            rejection_reason: reason,
        }),
    };
    let result = client.run(pot_ref, payload).await?;
    serde_json::to_value(result).map_err(|e| ClientError::validation("encode_error", e.to_string()))
}

fn parse_timestamp(text: &str) -> Result<Timestamp, String> {
    Timestamp::parse(text).ok_or_else(|| "expected an ISO 8601 date or time".to_owned())
}

fn parse_created_by(value: Option<&str>) -> Result<JsonMap, ClientError> {
    let text = value.unwrap_or_default().trim();
    let mut created_by = if text.starts_with('{') {
        serde_json::from_str(text).map_err(|e| {
            ClientError::validation(
                "validation_error",
                format!("invalid --created-by JSON: {e}"),
            )
        })?
    } else {
        let mut named = JsonMap::new();
        if !text.is_empty() {
            named.insert("actor".to_owned(), text.into());
        }
        named
    };
    created_by.entry("surface").or_insert_with(|| "cli".into());
    Ok(created_by)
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

/// What `graph export` and `graph import` print.
fn snapshot_answer(
    file: &Path,
    format_version: &str,
    entities: i64,
    claims: i64,
    metadata: JsonMap,
) -> serde_json::Value {
    let mut answer = serde_json::json!({
        "path": file.display().to_string(),
        "location": file.display().to_string(),
        "format_version": format_version,
        "entities": entities,
        "claims": claims,
    });
    for name in ["documents", "warnings"] {
        if let Some(value) = metadata.get(name) {
            answer[name] = value.clone();
        }
    }
    answer
}

async fn run_resource(
    home: &Path,
    pot_ref: Option<&str>,
    action: ResourceCmd,
) -> Result<serde_json::Value, ClientError> {
    let (operation, payload) = match action {
        ResourceCmd::Discover { root, limit } => {
            return documents::discover(&root, limit as usize);
        }
        ResourceCmd::Parse {
            source,
            out,
            allow_degraded,
        } => {
            let mut report = documents::parse(&source, &out, allow_degraded, true).await?;
            report["output"] = serde_json::json!(out);
            return Ok(report);
        }
        ResourceCmd::Import {
            source,
            doc,
            source_ref,
            source_kind,
            allow_degraded,
        } => {
            let staging = tempfile::tempdir();
            let staging =
                staging.map_err(|e| ClientError::validation("io_error", e.to_string()))?;
            let (folder, report) = match source.is_file() {
                true => {
                    let folder = staging.path().join("document");
                    let report =
                        documents::parse(&source, &folder, allow_degraded, source_ref.is_none());
                    let report = report.await?;
                    (folder, Some(report))
                }
                false => (source, None),
            };
            let payload = serde_json::json!({
                "doc": doc,
                "files": read_import_files(&folder)?,
                "source_ref": source_ref,
                "source_kind": source_kind,
                "allow_degraded": allow_degraded,
            });
            let client = DaemonClient::connect(home, true).await?;
            let operation = Operation::ResourceImport;
            let mut imported = client.call(operation, pot_ref, payload).await?;
            if let Some(report) = report {
                imported["parsing"] = report;
            }
            return Ok(imported);
        }
        ResourceCmd::Get {
            resource_ids,
            with_neighbors,
        } => (
            Operation::ResourceGet,
            serde_json::json!({
                "resource_ids": resource_ids,
                "with_neighbors": with_neighbors,
            }),
        ),
        ResourceCmd::List { doc, section } => (
            Operation::ResourceList,
            serde_json::json!({ "doc": doc, "section": section }),
        ),
        ResourceCmd::Rm { doc, confirm } => {
            require(confirm, "--confirm", "removing a document deletes its text")?;
            let client = DaemonClient::connect(home, true).await?;
            let payload = serde_json::json!({ "doc": doc });
            return client
                .call_confirmed(Operation::ResourceRm, pot_ref, payload)
                .await;
        }
        ResourceCmd::Status => (Operation::ResourceStatus, serde_json::json!({})),
        ResourceCmd::Index { action } => match action {
            ResourceIndexCmd::Status => (Operation::ResourceIndexStatus, serde_json::json!({})),
            ResourceIndexCmd::Build { doc, wait } => (
                Operation::ResourceIndexBuild,
                serde_json::json!({ "doc": doc, "wait": wait }),
            ),
            ResourceIndexCmd::Rebuild { doc, confirm } => {
                require(confirm, "--confirm", "a rebuild replaces the index")?;
                (
                    Operation::ResourceIndexRebuild,
                    serde_json::json!({ "doc": doc }),
                )
            }
        },
    };
    let client = DaemonClient::connect(home, true).await?;
    client.call(operation, pot_ref, payload).await
}

/// The files of a chunk directory, by their path in it. They travel with the
/// call, because the host may see another file system. Hidden files stay out,
/// and so does a link that leads out of the directory.
fn read_import_files(root: &Path) -> Result<BTreeMap<String, String>, ClientError> {
    let refuse = |message: String| ClientError::validation("resource_import_invalid", message);
    let base = root.canonicalize().ok().filter(|base| base.is_dir());
    let base = base.ok_or_else(|| {
        let message = format!("import directory not found: {}", root.display());
        ClientError {
            next_action: Some(
                "point 'resource import' at a directory with meta.json and <section>/<seq>.txt"
                    .to_owned(),
            ),
            ..ClientError::validation("resource_manifest_invalid", message)
        }
    })?;
    let mut files = BTreeMap::new();
    let mut left = MAX_IMPORT_BYTES;
    let mut folders = vec![(base.clone(), String::new())];
    while let Some((folder, prefix)) = folders.pop() {
        let failed = |e: std::io::Error| refuse(format!("cannot read {}: {e}", folder.display()));
        for entry in std::fs::read_dir(&folder).map_err(failed)? {
            let entry = entry.map_err(failed)?;
            let name = entry.file_name();
            let name = name
                .to_str()
                .ok_or_else(|| refuse(format!("import file name is not UTF-8: {name:?}")))?;
            if name.starts_with('.') {
                continue;
            }
            let name = format!("{prefix}{name}");
            // Only a real folder is entered, so a link cannot make a cycle.
            if entry.file_type().map_err(failed)?.is_dir() {
                folders.push((entry.path(), format!("{name}/")));
                continue;
            }
            let path = entry.path().canonicalize().map_err(failed)?;
            if !path.is_file() {
                continue;
            }
            if !path.starts_with(&base) {
                return Err(refuse(format!(
                    "{name} points outside the import directory"
                )));
            }
            let mut bytes = Vec::new();
            let file = std::fs::File::open(&path).map_err(failed)?;
            file.take(left + 1)
                .read_to_end(&mut bytes)
                .map_err(failed)?;
            left = left.checked_sub(bytes.len() as u64).ok_or_else(|| {
                refuse(format!(
                    "import directory exceeds {MAX_IMPORT_BYTES} bytes; split the document"
                ))
            })?;
            let text = String::from_utf8(bytes)
                .map_err(|_| refuse(format!("{name} is not UTF-8 text")))?;
            files.insert(name, text);
        }
    }
    Ok(files)
}

/// Reads a JSON file, or stdin without a path or with `-`.
fn read_json(path: Option<&Path>) -> Result<serde_json::Value, ClientError> {
    let text = match path.filter(|path| *path != Path::new("-")) {
        Some(path) => std::fs::read_to_string(path),
        None => std::io::read_to_string(std::io::stdin()),
    };
    let text = text.map_err(|e| ClientError::validation("io_error", e.to_string()))?;
    serde_json::from_str(&text).map_err(|e| ClientError::validation("invalid_json", e.to_string()))
}

/// Seconds, or a number with one of the units `s`, `m`, `h` and `d`.
fn parse_duration(text: &str) -> Result<i64, String> {
    let units = [("s", 1), ("m", 60), ("h", 3_600), ("d", 86_400)];
    let text = text.trim();
    let unit = units.iter().find(|(name, _)| text.ends_with(name));
    let (number, seconds) = match unit {
        Some((name, seconds)) => (text.trim_end_matches(name), *seconds),
        None => (text, 1),
    };
    let number = number.parse::<i64>().ok().filter(|&number| number > 0);
    number
        .and_then(|number| number.checked_mul(seconds))
        .ok_or_else(|| "expected a duration such as 30m, 1h or 2d".to_owned())
}

/// Warn on WSL2 / Linux if `$CONTEXT_ENGINE_HOME` lives on a Windows 9P/drvfs mount
/// (`/mnt/c`, etc.) or `tmpfs`, where LMDB mmap/fsync semantics or durability degrade.
fn check_home_filesystem_warnings(home: &Path) -> Vec<String> {
    let mut warnings = Vec::new();
    let canonical = std::fs::canonicalize(home).unwrap_or_else(|_| home.to_path_buf());
    let path_str = canonical.to_string_lossy();

    #[cfg(target_os = "linux")]
    {
        if let Ok(mounts) = std::fs::read_to_string("/proc/mounts") {
            let mut best_len = 0usize;
            let mut best_fstype: Option<&str> = None;
            for line in mounts.lines() {
                let mut parts = line.split_whitespace();
                let _dev = parts.next();
                let Some(mnt) = parts.next() else { continue };
                let Some(fstype) = parts.next() else { continue };
                let matches = if mnt == "/" {
                    path_str.starts_with('/')
                } else {
                    path_str == mnt
                        || (path_str.starts_with(mnt)
                            && path_str.as_bytes().get(mnt.len()) == Some(&b'/'))
                };
                if matches && mnt.len() >= best_len {
                    best_len = mnt.len();
                    best_fstype = Some(fstype);
                }
            }
            if let Some(fs) = best_fstype {
                if fs == "9p" || fs == "drvfs" {
                    warnings.push(format!(
                        "$CONTEXT_ENGINE_HOME ({}) is on a Windows {} mount; move it to a Linux ext4 path (e.g. ~/.potpie) for safe LMDB mmap and fast I/O",
                        canonical.display(),
                        fs
                    ));
                } else if fs == "tmpfs" {
                    warnings.push(format!(
                        "$CONTEXT_ENGINE_HOME ({}) is on tmpfs (volatile RAM); data will not survive reboot",
                        canonical.display()
                    ));
                }
            }
        }
    }

    if path_str.starts_with("/mnt/") && warnings.is_empty() {
        warnings.push(format!(
            "$CONTEXT_ENGINE_HOME ({}) appears to be under /mnt/; prefer a native filesystem path for LMDB performance and durability",
            canonical.display()
        ));
    }
    warnings
}

fn local_err(e: LocalStateError) -> ClientError {
    match e {
        LocalStateError::CorruptJson { .. } | LocalStateError::Io { .. } => {
            ClientError::unavailable("local_state_unreadable", e.to_string(), None)
        }
        LocalStateError::Discovery(_) => ClientError::unavailable(
            "daemon_not_running",
            e.to_string(),
            Some("run 'potpie daemon start'".to_string()),
        ),
        LocalStateError::PotArchived(_) => ClientError::validation("pot_archived", e.to_string()),
        LocalStateError::PotNotFound(_) => ClientError::validation("pot_not_found", e.to_string()),
        LocalStateError::NoActivePot => ClientError::validation("no_active_pot", e.to_string()),
        other => ClientError::validation("validation_error", other.to_string()),
    }
}

fn emit_ok(json_mode: bool, value: &serde_json::Value) {
    if json_mode {
        println!(
            "{}",
            serde_json::to_string(value).unwrap_or_else(|_| "{}".to_string())
        );
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(value).unwrap_or_else(|_| "{}".to_string())
        );
    }
}

fn emit_err(json_mode: bool, err: &ClientError) {
    if json_mode {
        let payload = serde_json::json!({
            "code": err.code,
            "message": err.message,
            "detail": err.detail,
            "recommended_next_action": err.next_action,
        });
        println!(
            "{}",
            serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string())
        );
    } else {
        eprintln!("error [{}]: {}", err.code, err.message);
        if let Some(ref next) = err.next_action {
            eprintln!("next: {next}");
        }
    }
}
