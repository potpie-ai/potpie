//! Native Rust `potpie` CLI binary (C1).
//!
//! Preserves the live people-facing CLI surface, global flags (`--json`,
//! `--verbose`, `--pot`, `--home`, `--version`), exit codes (`0` ok, `1`
//! validation, `2` unavailable, `3` degraded, `4` auth), and the structured
//! `--json` error envelope (`code`, `message`, `detail`, `recommended_next_action`).

#![forbid(unsafe_code)]

mod client;

use std::io::Read;
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};
use potpie_runtime::config::{default_home, ConfigStore, LocalPotCatalog, LocalStateError};
use potpie_runtime::protocol::EngineOperation;

use crate::client::{spawn_daemon_process, ClientError, DaemonClient};

pub const EXIT_OK: i32 = 0;
pub const EXIT_VALIDATION: i32 = 1;
pub const EXIT_UNAVAILABLE: i32 = 2;
pub const EXIT_DEGRADED: i32 = 3;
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

    /// Override $CONTEXT_ENGINE_HOME directory.
    #[arg(long, global = true)]
    home: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Show active pot and daemon data-plane status.
    Status,
    /// Check local state, daemon health, and storage readiness.
    Doctor,
    /// Search claims in the context graph.
    Search {
        query: String,
        #[arg(long, default_value_t = 10)]
        limit: u64,
        #[arg(long, default_value = "default")]
        freshness: String,
        #[arg(long)]
        environment: Option<String>,
        #[arg(long)]
        subgraph: Option<String>,
        #[arg(long)]
        include_invalidated: bool,
    },
    /// Resolve entities and supporting claims for a query.
    Resolve {
        query: String,
        #[arg(long, default_value_t = 10)]
        limit: u64,
    },
    /// Record a claim or semantic mutation batch in the active pot.
    Record {
        #[arg(long)]
        subject: Option<String>,
        #[arg(long)]
        predicate: Option<String>,
        #[arg(long)]
        object: Option<String>,
        #[arg(long)]
        summary: Option<String>,
        #[arg(long, default_value = "agent_claim")]
        truth: String,
        #[arg(long)]
        environment: Option<String>,
        #[arg(long)]
        idempotency_key: Option<String>,
        /// Read a full JSON mutation request from file (or `-` for stdin).
        #[arg(long)]
        file: Option<String>,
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
        action: GraphCmd,
    },
    /// Staging inbox commands (`add`, `list`, `show`, `claim`, `mark-applied`, `mark-rejected`, `close`).
    Inbox {
        #[command(subcommand)]
        action: InboxCmd,
    },
    /// Stored document resource & hybrid FTS5+SQ8 index commands (`import`, `get`, `list`, `rm`, `status`, `index`).
    Resource {
        #[command(subcommand)]
        action: ResourceCmd,
    },
    /// Print or open an authenticated one-time URL for the local graph explorer UI.
    Ui {
        #[arg(long)]
        no_open: bool,
    },
}

#[derive(Debug, Subcommand)]
enum InboxCmd {
    Add {
        summary: String,
        #[arg(long)]
        details: Option<String>,
        #[arg(long = "evidence")]
        evidence: Vec<String>,
        #[arg(long = "source-ref")]
        source_refs: Vec<String>,
        #[arg(long = "subgraph")]
        suspected_subgraphs: Vec<String>,
    },
    List {
        #[arg(long)]
        status: Option<String>,
        #[arg(long, default_value_t = 50)]
        limit: u64,
    },
    Show {
        item_id: String,
    },
    Claim {
        item_id: String,
        #[arg(long)]
        actor: Option<String>,
        #[arg(long, default_value_t = 300)]
        lease_secs: i64,
    },
    MarkApplied {
        item_id: String,
        #[arg(long)]
        actor: Option<String>,
        #[arg(long)]
        plan_id: Option<String>,
        #[arg(long)]
        mutation_id: Option<String>,
    },
    MarkRejected {
        item_id: String,
        #[arg(long)]
        reason: String,
        #[arg(long)]
        actor: Option<String>,
    },
    Close {
        item_id: String,
        #[arg(long)]
        actor: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum ResourceCmd {
    Import {
        slug: String,
        #[arg(long)]
        title: Option<String>,
        /// Path to a markdown/text file (or `-` for stdin).
        #[arg(long)]
        file: Option<String>,
        /// Inline body text when `--file` is omitted.
        #[arg(long)]
        body: Option<String>,
        #[arg(long, default_value = "markdown")]
        source_kind: String,
        #[arg(long)]
        source_ref: Option<String>,
    },
    Get {
        slug: String,
    },
    List,
    Rm {
        slug: String,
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
    Build,
    Rebuild,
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
    Reset {
        #[arg(long)]
        yes: bool,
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
    Catalog,
    Status,
    Describe {
        key: String,
    },
    Read {
        #[arg(long)]
        subgraph: Option<String>,
        #[arg(long, default_value = "all")]
        view: String,
        #[arg(long)]
        environment: Option<String>,
        #[arg(long)]
        limit: Option<u64>,
    },
    SearchEntities {
        query: String,
        #[arg(long = "type")]
        entity_type: Option<String>,
        #[arg(long)]
        predicate: Option<String>,
        #[arg(long, default_value_t = 15)]
        limit: u64,
    },
    Neighborhood {
        key: String,
        #[arg(long, default_value_t = 1)]
        depth: u8,
        #[arg(long)]
        limit: Option<u64>,
    },
    Propose {
        #[arg(long)]
        subject: Option<String>,
        #[arg(long)]
        predicate: Option<String>,
        #[arg(long)]
        object: Option<String>,
        #[arg(long)]
        summary: Option<String>,
        #[arg(long)]
        idempotency_key: Option<String>,
        #[arg(long)]
        file: Option<String>,
    },
    Commit {
        plan_id: String,
    },
    History {
        #[arg(long, default_value_t = 50)]
        limit: u64,
    },
    Export {
        #[arg(long)]
        output: Option<PathBuf>,
    },
    Import {
        file: PathBuf,
    },
    JournalStatus,
    Commits {
        #[arg(long, default_value_t = 50)]
        limit: u64,
    },
    CommitShow {
        commit_id: String,
    },
    Revert {
        commit_id: String,
    },
    Rollback {
        target_commit_id: String,
    },
    ApplyPreview {
        preview_id: String,
    },
    DisableRollback {
        #[arg(long)]
        yes: bool,
    },
    Quality,
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let json_mode = cli.json;
    let home = cli.home.clone().unwrap_or_else(default_home);

    match run(cli, &home).await {
        Ok(value) => {
            emit_ok(json_mode, &value);
            std::process::exit(EXIT_OK);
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
                .call(
                    EngineOperation::DataPlaneStatus,
                    pot_ref,
                    serde_json::json!({}),
                )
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
            limit,
            freshness,
            environment,
            subgraph,
            include_invalidated,
        } => {
            let client = DaemonClient::connect(home, true).await?;
            client
                .call(
                    EngineOperation::Search,
                    pot_ref,
                    serde_json::json!({
                        "query": query,
                        "limit": limit,
                        "freshness": freshness,
                        "environment": environment,
                        "subgraph": subgraph,
                        "include_invalidated": include_invalidated,
                    }),
                )
                .await
        }
        Commands::Resolve { query, limit } => {
            let client = DaemonClient::connect(home, true).await?;
            client
                .call(
                    EngineOperation::Resolve,
                    pot_ref,
                    serde_json::json!({ "query": query, "limit": limit }),
                )
                .await
        }
        Commands::Record {
            subject,
            predicate,
            object,
            summary,
            truth,
            environment,
            idempotency_key,
            file,
        } => {
            let payload = build_mutation_payload(
                file.as_deref(),
                subject,
                predicate,
                object,
                summary,
                Some(truth),
                environment,
                idempotency_key,
            )?;
            let client = DaemonClient::connect(home, true).await?;
            client.call(EngineOperation::Record, pot_ref, payload).await
        }
        Commands::Pot { action } => run_pot(home, pot_ref, action).await,
        Commands::Config { action } => run_config(home, pot_ref, action),
        Commands::Daemon { action } => run_daemon(home, action).await,
        Commands::Graph { action } => run_graph(home, pot_ref, action).await,
        Commands::Inbox { action } => run_inbox(home, pot_ref, action).await,
        Commands::Resource { action } => run_resource(home, pot_ref, action).await,
        Commands::Ui { no_open: _ } => {
            let client = DaemonClient::connect(home, true).await?;
            let status = client.daemon_status().await?;
            let ui_url = status["ui_url"].as_str().ok_or_else(|| {
                ClientError::unavailable("ui_unavailable", "daemon has no ui_url", None)
            })?;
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
        PotCmd::Reset { yes } => {
            if !yes {
                return Err(ClientError::validation(
                    "confirmation_required",
                    "pot reset wipes all live entities and claims; pass --yes to confirm",
                ));
            }
            let client = DaemonClient::connect(home, true).await?;
            client
                .call(
                    EngineOperation::ResetContext,
                    pot_ref,
                    serde_json::json!({}),
                )
                .await
        }
    }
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

async fn run_daemon(home: &Path, action: DaemonCmd) -> Result<serde_json::Value, ClientError> {
    match action {
        DaemonCmd::Start => {
            let client = DaemonClient::connect(home, true).await?;
            client.daemon_status().await
        }
        DaemonCmd::Status => {
            let client = DaemonClient::connect(home, false).await?;
            client.daemon_status().await
        }
        DaemonCmd::Stop => {
            let client = DaemonClient::connect(home, false).await?;
            let res = client.daemon_shutdown("cli_stop").await?;
            Ok(res)
        }
        DaemonCmd::Restart => {
            if let Ok(client) = DaemonClient::connect(home, false).await {
                let _ = client.daemon_shutdown("cli_restart").await;
                tokio::time::sleep(std::time::Duration::from_millis(150)).await;
            }
            spawn_daemon_process(home)?;
            let client = DaemonClient::connect(home, true).await?;
            client.daemon_status().await
        }
    }
}

async fn run_graph(
    home: &Path,
    pot_ref: Option<&str>,
    action: GraphCmd,
) -> Result<serde_json::Value, ClientError> {
    let client = DaemonClient::connect(home, true).await?;
    match action {
        GraphCmd::Catalog => {
            client
                .call(EngineOperation::Catalog, pot_ref, serde_json::json!({}))
                .await
        }
        GraphCmd::Status => {
            client
                .call(
                    EngineOperation::DataPlaneStatus,
                    pot_ref,
                    serde_json::json!({}),
                )
                .await
        }
        GraphCmd::Describe { key } => {
            client
                .call(
                    EngineOperation::Describe,
                    pot_ref,
                    serde_json::json!({ "key": key }),
                )
                .await
        }
        GraphCmd::Read {
            subgraph,
            view,
            environment,
            limit,
        } => {
            client
                .call(
                    EngineOperation::Read,
                    pot_ref,
                    serde_json::json!({
                        "subgraph": subgraph,
                        "view": view,
                        "environment": environment,
                        "limit": limit,
                    }),
                )
                .await
        }
        GraphCmd::SearchEntities {
            query,
            entity_type,
            predicate,
            limit,
        } => {
            client
                .call(
                    EngineOperation::SearchEntities,
                    pot_ref,
                    serde_json::json!({
                        "query": query,
                        "type": entity_type,
                        "predicate": predicate,
                        "limit": limit,
                    }),
                )
                .await
        }
        GraphCmd::Neighborhood { key, depth, limit } => {
            client
                .call(
                    EngineOperation::Neighborhood,
                    pot_ref,
                    serde_json::json!({ "key": key, "depth": depth, "limit": limit }),
                )
                .await
        }
        GraphCmd::Propose {
            subject,
            predicate,
            object,
            summary,
            idempotency_key,
            file,
        } => {
            let payload = build_mutation_payload(
                file.as_deref(),
                subject,
                predicate,
                object,
                summary,
                None,
                None,
                idempotency_key,
            )?;
            client
                .call(EngineOperation::Propose, pot_ref, payload)
                .await
        }
        GraphCmd::Commit { plan_id } => {
            client
                .call(
                    EngineOperation::Commit,
                    pot_ref,
                    serde_json::json!({ "plan_id": plan_id }),
                )
                .await
        }
        GraphCmd::History { limit } => {
            client
                .call(
                    EngineOperation::History,
                    pot_ref,
                    serde_json::json!({ "limit": limit }),
                )
                .await
        }
        GraphCmd::Export { output } => {
            let snap = client
                .call(
                    EngineOperation::ExportSnapshot,
                    pot_ref,
                    serde_json::json!({}),
                )
                .await?;
            if let Some(path) = output {
                let bytes = serde_json::to_vec_pretty(&snap)
                    .map_err(|e| ClientError::validation("encode_error", e.to_string()))?;
                std::fs::write(&path, bytes)
                    .map_err(|e| ClientError::validation("io_error", e.to_string()))?;
                Ok(serde_json::json!({ "exported_to": path.display().to_string() }))
            } else {
                Ok(snap)
            }
        }
        GraphCmd::Import { file } => {
            let text = std::fs::read_to_string(&file)
                .map_err(|e| ClientError::validation("io_error", e.to_string()))?;
            let snap: serde_json::Value = serde_json::from_str(&text)
                .map_err(|e| ClientError::validation("invalid_json", e.to_string()))?;
            client
                .call(
                    EngineOperation::ImportSnapshot,
                    pot_ref,
                    serde_json::json!({ "snapshot": snap }),
                )
                .await
        }
        GraphCmd::JournalStatus => {
            client
                .call(
                    EngineOperation::JournalStatus,
                    pot_ref,
                    serde_json::json!({}),
                )
                .await
        }
        GraphCmd::Commits { limit } => {
            client
                .call(
                    EngineOperation::Commits,
                    pot_ref,
                    serde_json::json!({ "limit": limit }),
                )
                .await
        }
        GraphCmd::CommitShow { commit_id } => {
            client
                .call(
                    EngineOperation::CommitShow,
                    pot_ref,
                    serde_json::json!({ "commit_id": commit_id }),
                )
                .await
        }
        GraphCmd::Revert { commit_id } => {
            client
                .call(
                    EngineOperation::RevertPreview,
                    pot_ref,
                    serde_json::json!({ "target_commit_id": commit_id }),
                )
                .await
        }
        GraphCmd::Rollback { target_commit_id } => {
            client
                .call(
                    EngineOperation::RollbackPreview,
                    pot_ref,
                    serde_json::json!({ "target_commit_id": target_commit_id }),
                )
                .await
        }
        GraphCmd::ApplyPreview { preview_id } => {
            client
                .call(
                    EngineOperation::ApplyPreview,
                    pot_ref,
                    serde_json::json!({ "preview_id": preview_id }),
                )
                .await
        }
        GraphCmd::DisableRollback { yes } => {
            if !yes {
                return Err(ClientError::validation(
                    "confirmation_required",
                    "disabling rollback is irreversible; pass --yes to confirm",
                ));
            }
            client
                .call(
                    EngineOperation::DisableRollback,
                    pot_ref,
                    serde_json::json!({}),
                )
                .await
        }
        GraphCmd::Quality => {
            client
                .call(EngineOperation::Quality, pot_ref, serde_json::json!({}))
                .await
        }
    }
}

async fn run_inbox(
    home: &Path,
    pot_ref: Option<&str>,
    action: InboxCmd,
) -> Result<serde_json::Value, ClientError> {
    let client = DaemonClient::connect(home, true).await?;
    match action {
        InboxCmd::Add {
            summary,
            details,
            evidence,
            source_refs,
            suspected_subgraphs,
        } => {
            client
                .call(
                    EngineOperation::InboxAdd,
                    pot_ref,
                    serde_json::json!({
                        "summary": summary,
                        "details": details,
                        "evidence": evidence,
                        "source_refs": source_refs,
                        "suspected_subgraphs": suspected_subgraphs,
                    }),
                )
                .await
        }
        InboxCmd::List { status, limit } => {
            client
                .call(
                    EngineOperation::InboxList,
                    pot_ref,
                    serde_json::json!({ "status": status, "limit": limit }),
                )
                .await
        }
        InboxCmd::Show { item_id } => {
            client
                .call(
                    EngineOperation::InboxShow,
                    pot_ref,
                    serde_json::json!({ "item_id": item_id }),
                )
                .await
        }
        InboxCmd::Claim {
            item_id,
            actor,
            lease_secs,
        } => {
            client
                .call(
                    EngineOperation::InboxClaim,
                    pot_ref,
                    serde_json::json!({
                        "item_id": item_id,
                        "actor": actor,
                        "lease_secs": lease_secs,
                    }),
                )
                .await
        }
        InboxCmd::MarkApplied {
            item_id,
            actor,
            plan_id,
            mutation_id,
        } => {
            client
                .call(
                    EngineOperation::InboxMarkApplied,
                    pot_ref,
                    serde_json::json!({
                        "item_id": item_id,
                        "actor": actor,
                        "plan_id": plan_id,
                        "mutation_id": mutation_id,
                    }),
                )
                .await
        }
        InboxCmd::MarkRejected {
            item_id,
            reason,
            actor,
        } => {
            client
                .call(
                    EngineOperation::InboxMarkRejected,
                    pot_ref,
                    serde_json::json!({
                        "item_id": item_id,
                        "reason": reason,
                        "actor": actor,
                    }),
                )
                .await
        }
        InboxCmd::Close { item_id, actor } => {
            client
                .call(
                    EngineOperation::InboxClose,
                    pot_ref,
                    serde_json::json!({ "item_id": item_id, "actor": actor }),
                )
                .await
        }
    }
}

async fn run_resource(
    home: &Path,
    pot_ref: Option<&str>,
    action: ResourceCmd,
) -> Result<serde_json::Value, ClientError> {
    let client = DaemonClient::connect(home, true).await?;
    match action {
        ResourceCmd::Import {
            slug,
            title,
            file,
            body,
            source_kind,
            source_ref,
        } => {
            let content = match (file, body) {
                (Some(path), _) => read_text_or_stdin(&path)?,
                (None, Some(text)) => text,
                (None, None) => {
                    return Err(ClientError::validation(
                        "validation_error",
                        "pass --file <path|-> or --body <text> to import a resource",
                    ));
                }
            };
            client
                .call(
                    EngineOperation::ResourceImport,
                    pot_ref,
                    serde_json::json!({
                        "slug": slug,
                        "title": title,
                        "body": content,
                        "source_kind": source_kind,
                        "source_ref": source_ref,
                    }),
                )
                .await
        }
        ResourceCmd::Get { slug } => {
            client
                .call(
                    EngineOperation::ResourceGet,
                    pot_ref,
                    serde_json::json!({ "slug": slug }),
                )
                .await
        }
        ResourceCmd::List => {
            client
                .call(
                    EngineOperation::ResourceList,
                    pot_ref,
                    serde_json::json!({}),
                )
                .await
        }
        ResourceCmd::Rm { slug } => {
            client
                .call(
                    EngineOperation::ResourceRm,
                    pot_ref,
                    serde_json::json!({ "slug": slug }),
                )
                .await
        }
        ResourceCmd::Status => {
            client
                .call(
                    EngineOperation::ResourceStatus,
                    pot_ref,
                    serde_json::json!({}),
                )
                .await
        }
        ResourceCmd::Index { action } => match action {
            ResourceIndexCmd::Status => {
                client
                    .call(
                        EngineOperation::ResourceIndexStatus,
                        pot_ref,
                        serde_json::json!({}),
                    )
                    .await
            }
            ResourceIndexCmd::Build => {
                client
                    .call(
                        EngineOperation::ResourceIndexBuild,
                        pot_ref,
                        serde_json::json!({}),
                    )
                    .await
            }
            ResourceIndexCmd::Rebuild => {
                client
                    .call(
                        EngineOperation::ResourceIndexRebuild,
                        pot_ref,
                        serde_json::json!({}),
                    )
                    .await
            }
        },
    }
}

fn read_text_or_stdin(path: &str) -> Result<String, ClientError> {
    if path == "-" {
        let mut buf = String::new();
        std::io::stdin().read_to_string(&mut buf).map_err(|e| {
            ClientError::validation("io_error", format!("failed reading stdin: {e}"))
        })?;
        Ok(buf)
    } else {
        std::fs::read_to_string(path).map_err(|e| {
            ClientError::validation("io_error", format!("failed reading '{path}': {e}"))
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn build_mutation_payload(
    file: Option<&str>,
    subject: Option<String>,
    predicate: Option<String>,
    object: Option<String>,
    summary: Option<String>,
    truth: Option<String>,
    environment: Option<String>,
    idempotency_key: Option<String>,
) -> Result<serde_json::Value, ClientError> {
    if let Some(path) = file {
        let raw = if path == "-" {
            let mut buf = String::new();
            std::io::stdin()
                .read_to_string(&mut buf)
                .map_err(|e| ClientError::validation("io_error", e.to_string()))?;
            buf
        } else {
            std::fs::read_to_string(path)
                .map_err(|e| ClientError::validation("io_error", e.to_string()))?
        };
        let mut val: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| ClientError::validation("invalid_json", e.to_string()))?;
        if let Some(k) = idempotency_key {
            val["idempotency_key"] = serde_json::json!(k);
        }
        return Ok(val);
    }

    let mut obj = serde_json::Map::new();
    if let Some(s) = subject {
        obj.insert("subject".into(), serde_json::json!(s));
    }
    if let Some(p) = predicate {
        obj.insert("predicate".into(), serde_json::json!(p));
    }
    if let Some(o) = object {
        obj.insert("object".into(), serde_json::json!(o));
    }
    if let Some(sum) = summary {
        obj.insert("summary".into(), serde_json::json!(sum));
    }
    if let Some(t) = truth {
        obj.insert("truth".into(), serde_json::json!(t));
    }
    if let Some(env) = environment {
        obj.insert("environment".into(), serde_json::json!(env));
    }
    if let Some(k) = idempotency_key {
        obj.insert("idempotency_key".into(), serde_json::json!(k));
    }
    Ok(serde_json::Value::Object(obj))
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
