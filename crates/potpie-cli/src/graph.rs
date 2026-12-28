//! `potpie graph`: the workbench of the context graph.

use std::path::{Path, PathBuf};
use std::time::Duration;

use clap::{Args, Subcommand};
use potpie_core::protocol::requests::{
    CommitRequest, CommitStatusRequest, DataPlaneStatusRequest, ExportSnapshotRequest,
    InboxAddRequest, InboxClaimRequest, InboxCloseRequest, InboxListRequest,
    InboxMarkAppliedRequest, InboxMarkRejectedRequest, InboxShowRequest, NeighborhoodRequest,
    PotStatusRequest, QualityRequest, VerifyCommitRequest,
};
use potpie_core::protocol::results::{
    GraphEdge, GraphIngestionVerificationResult, GraphMutationCommitResult,
};
use potpie_core::protocol::{JsonMap, Operation, OperationResult, Payload, Selector, Timestamp};

use crate::answer::{time_bounds, Answer, Notes};
use crate::bulk::BulkCmd;
use crate::client::{wrong_answer, ClientError};
use crate::hosts::Origin;
use crate::reading::{self, ReadArgs};
use crate::session::{to_json, Session};
use crate::{confirm, parse_scope};

const RECEIPT_READS: usize = 3;
const RECEIPT_INTERVAL: Duration = Duration::from_millis(500);
/// The states in which the outcome of a plan is known.
const SETTLED: [&str; 6] = [
    "committed",
    "conflict",
    "invalid",
    "expired",
    "abandoned",
    "undone",
];

#[derive(Debug, Subcommand)]
pub enum InboxCmd {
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
pub enum GraphCmd {
    /// Graph work that waits for an agent.
    Inbox {
        #[command(subcommand)]
        action: InboxCmd,
    },
    /// The views, types and writes that the graph offers.
    Catalog {
        /// Put the views that fit this task first.
        #[arg(long)]
        task: Option<String>,
        #[arg(long)]
        subgraph: Option<String>,
        /// `read` leaves out what only a write needs.
        #[arg(long, default_value = "full", value_parser = ["full", "read"], ignore_case = true)]
        profile: String,
        /// `json` is the envelope of `--json`.
        #[arg(long, default_value = "auto", value_parser = ["auto", "table", "json"], ignore_case = true)]
        format: String,
    },
    /// The pot, its store and the health of its graph.
    Status,
    /// The contract of one subgraph, or of one of its views.
    Describe {
        subgraph: String,
        #[arg(long)]
        view: Option<String>,
        #[arg(long)]
        examples: bool,
    },
    /// Read one view of the graph.
    Read(Box<ReadArgs>),
    /// Find the key of an entity before a write.
    SearchEntities {
        #[arg(required_unless_present = "query_flag")]
        query: Option<String>,
        /// The same as the argument. It wins when both are given.
        #[arg(long = "query", id = "query_flag", value_name = "QUERY")]
        query_flag: Option<String>,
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
        /// The key of the entity, such as `service:web`.
        #[arg(long)]
        entity: String,
        #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(i64).range(1..))]
        depth: i64,
        /// Which way to follow claims: `out`, `in` or `both`.
        #[arg(long, default_value = "both", value_parser = ["out", "in", "both"], ignore_case = true)]
        direction: String,
        /// Follow only claims with these predicates, as `A,B`.
        #[arg(long = "predicate", value_delimiter = ',')]
        predicates: Vec<String>,
        #[arg(long, default_value_t = 50, value_parser = clap::value_parser!(i64).range(1..))]
        limit: i64,
        /// `full` adds each entity and claim with its fields.
        #[arg(long, default_value = "summary", value_parser = ["summary", "full", "compact"], ignore_case = true)]
        detail: String,
        /// Print everything that was found, however long it is.
        #[arg(long)]
        unbounded: bool,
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
    /// Write many operations, in chunks that can be resumed.
    Bulk {
        #[command(subcommand)]
        action: BulkCmd,
    },
    /// Print a mutation to fill in for `propose`.
    MutationTemplate {
        #[arg(long, default_value = "repo-baseline")]
        kind: String,
    },
    /// What an event of a coding session calls for: context, a write or
    /// nothing.
    Nudge {
        /// `session_start`, `pre_edit`, `pre_deploy`, `test_failed`,
        /// `test_passed` or `stop`.
        #[arg(long)]
        event: String,
        /// The session, which hears each thing once.
        #[arg(long = "session")]
        session_id: String,
        /// The file that the session is about to change.
        #[arg(long)]
        path: Option<String>,
        #[arg(long)]
        scope: Option<String>,
        /// What went wrong, or what the session is about.
        #[arg(long)]
        query: Option<String>,
        #[arg(long, default_value_t = 5)]
        limit: i64,
    },
    /// Repair what the store derives from claims.
    Repair {
        #[arg(long)]
        semantic_index: bool,
        #[arg(long)]
        entity_summaries: bool,
        #[arg(long)]
        entity_labels: bool,
        /// Repair everything. This is the default.
        #[arg(long)]
        all: bool,
        #[arg(long, short)]
        yes: bool,
    },
    /// Build the list of commits again from the journal.
    RebuildCommits,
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
        /// Continue after this plan, the `next_until_plan_id` of the page
        /// before.
        #[arg(long)]
        until_plan: Option<String>,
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
    /// Merge a snapshot into the pot, from a JSON file or from a folder that
    /// Potpie 2.1 or earlier exported.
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
    DisableRollback {
        #[arg(long, short)]
        yes: bool,
    },
    /// Find claims and entities that need attention.
    Quality {
        #[command(subcommand)]
        report: QualityCmd,
    },
}

#[derive(Debug, Args)]
pub struct QualityArgs {
    #[arg(long)]
    subgraph: Option<String>,
    #[arg(long, default_value_t = 50)]
    limit: i64,
}

#[derive(Debug, Subcommand)]
pub enum QualityCmd {
    /// The counts of all reports.
    Summary,
    DuplicateCandidates(QualityArgs),
    StaleFacts(QualityArgs),
    ConflictingClaims(QualityArgs),
    OrphanEntities(QualityArgs),
    LowConfidence {
        #[command(flatten)]
        args: QualityArgs,
        /// Report claims below this confidence.
        #[arg(long, default_value_t = 0.5)]
        threshold: f64,
    },
    ProjectionDrift(QualityArgs),
    EntityLabelDrift(QualityArgs),
}

impl QualityCmd {
    fn request(self) -> QualityRequest {
        let mut request = QualityRequest::default();
        let (report, args) = match self {
            Self::Summary => return request,
            Self::DuplicateCandidates(args) => ("duplicate-candidates", args),
            Self::StaleFacts(args) => ("stale-facts", args),
            Self::ConflictingClaims(args) => ("conflicting-claims", args),
            Self::OrphanEntities(args) => ("orphan-entities", args),
            Self::LowConfidence { args, threshold } => {
                request.confidence_threshold = threshold;
                ("low-confidence", args)
            }
            Self::ProjectionDrift(args) => ("projection-drift", args),
            Self::EntityLabelDrift(args) => ("entity-label-drift", args),
        };
        request.report = report.to_owned();
        request.subgraph = args.subgraph;
        request.limit = args.limit;
        request
    }
}

/// `describe` and the journal answer with a document. Scripts read its fields.
fn document(mut answer: serde_json::Value) -> serde_json::Value {
    match answer.get_mut("document") {
        Some(document) => document.take(),
        None => answer,
    }
}

/// Runs a `graph` command and wraps what it says (CLI-3).
pub async fn run_graph(session: &Session, action: GraphCmd, command: String) -> Answer {
    let mut notes = Notes {
        command,
        pot_id: named_pot(session).await,
        ..Notes::default()
    };
    // Each step of the command must mean the pot that the answer names, also if
    // someone activates another one meanwhile.
    let pinned = match (&notes.pot_id, session.origin) {
        (Some(pot), Origin::Local) => session.pinned(pot.clone()).ok(),
        _ => None,
    };
    let session = pinned.as_ref().unwrap_or(session);
    match run(session, action, &mut notes).await.map(document) {
        Ok(mut result) => {
            // A managed host names the pot in its answer.
            if let Some(pot) = result.get("pot_id").and_then(|pot| pot.as_str()) {
                notes.pot_id = Some(pot.to_owned());
            }
            if let Some(next) = preview_command(&result, notes.pot_id.as_deref()) {
                notes.next = Some(next);
            }
            if let Some(rows) = notes.rows.take().filter(|_| !session.json) {
                let mut answer = notes.wrap(result.take());
                answer.shown = Some(rows.into());
                return answer;
            }
            let json = notes.json;
            let mut answer = notes.wrap(result);
            if json {
                answer.shown = Some(answer.json.clone());
            }
            answer
        }
        Err(error) => notes.refuse(error),
    }
}

/// The ID of the pot that a command is about, as far as this machine knows it.
async fn named_pot(session: &Session) -> Option<String> {
    match session.origin {
        Origin::Managed => session.pot.clone(),
        Origin::Local => {
            let Ok(Selector::Explicit(pot)) = session.selector().await else {
                return None;
            };
            let known = session.pots().resolve_live_pot(Some(&pot));
            known.ok().map(|known| known.pot_id)
        }
    }
}

/// The command that writes what a preview shows.
fn preview_command(result: &serde_json::Value, pot: Option<&str>) -> Option<String> {
    let preview = result["preview"]["preview_id"].as_str()?;
    Some(format!(
        "potpie graph apply-preview {} --pot {} --yes",
        quote(preview),
        quote(pot.unwrap_or_default())
    ))
}

/// Quotes a word for a shell, when it needs it.
pub fn quote(word: &str) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || "@%+=:,./-_".contains(c);
    match !word.is_empty() && word.chars().all(plain) {
        true => word.to_owned(),
        false => format!("'{}'", word.replace('\'', "'\"'\"'")),
    }
}

/// Commits a plan once. After a lost reply, or while another caller holds the
/// plan, it only reads the receipt (PRO-14).
pub async fn commit(
    session: &Session,
    request: CommitRequest,
) -> Result<GraphMutationCommitResult, ClientError> {
    // Each step must mean the same pot.
    let selector = session.selector().await?;
    let (plan_id, verify) = (request.plan_id.clone(), request.verify);
    let sent = session.run_in(selector.clone(), Payload::Commit(request), false);
    let mut result = match sent.await {
        Ok(OperationResult::Commit(result)) => result,
        Ok(_) => return Err(wrong_answer()),
        Err(error) if error.outcome_unknown => receipt(session, &selector, &plan_id)
            .await
            .ok_or_else(|| ClientError {
                message: "The commit's response was lost and its receipt could not be read \
                          back; it may or may not have been applied."
                    .to_owned(),
                ..error.next(format!(
                    "check whether it landed with 'potpie graph history --plan {plan_id}' \
                     before proposing the change again"
                ))
            })?,
        Err(error) => return Err(error),
    };
    if result.status == "committing" {
        if let Some(settled) = receipt(session, &selector, &plan_id).await {
            result = settled;
        }
    }
    if result.ok && verify {
        let request = Payload::VerifyCommit(VerifyCommitRequest {
            plan_id: plan_id.clone(),
        });
        // The write landed, so a check that fails is a note and not an error.
        let checked = async { session.again()?.run_in(selector, request, false).await };
        match checked.await {
            Ok(OperationResult::VerifyCommit(checked)) => {
                result.verification_state.clone_from(&checked.state);
                result.verification = Some(checked);
            }
            Ok(_) => return Err(wrong_answer()),
            Err(error) => {
                result.verification_state = "deferred".to_owned();
                result.detail = Some(format!(
                    "The commit is durable; verification did not complete: {}",
                    error.message
                ));
            }
        }
    }
    Ok(result)
}

/// The final receipt of a plan, if it can be read soon. Each try opens a new
/// connection, because the daemon may have stopped or restarted.
async fn receipt(
    session: &Session,
    selector: &Selector,
    plan_id: &str,
) -> Option<GraphMutationCommitResult> {
    for attempt in 0..RECEIPT_READS {
        if attempt > 0 {
            tokio::time::sleep(RECEIPT_INTERVAL).await;
        }
        let request = Payload::CommitStatus(CommitStatusRequest {
            plan_id: plan_id.to_owned(),
        });
        let read = async {
            session
                .again()?
                .run_in(selector.clone(), request, false)
                .await
        };
        // A host that does not answer proves nothing about the write.
        if let Ok(OperationResult::CommitStatus(receipt)) = read.await {
            if receipt.plan_id == plan_id && SETTLED.contains(&receipt.status.as_str()) {
                return Some(receipt);
            }
        }
    }
    None
}

/// Whether the check of a landed commit failed. A graph that only got worse
/// is a warning, because a script must not repeat a write that landed.
pub fn check_failed(checked: Option<&GraphIngestionVerificationResult>) -> bool {
    let Some(checked) = checked else {
        return true;
    };
    let lost = checked.content_readback.get("mismatches");
    let lost = lost.and_then(|lost| lost.as_array());
    let only_quality = !checked.quality_regressions.is_empty()
        && checked.missing_claim_keys.is_empty()
        && lost.is_none_or(Vec::is_empty)
        && !["error", "unknown_completion"].contains(&checked.status.as_str());
    !checked.ok && !only_quality
}

async fn run(
    session: &Session,
    action: GraphCmd,
    notes: &mut Notes,
) -> Result<serde_json::Value, ClientError> {
    match action {
        GraphCmd::Inbox { action } => run_inbox(session, action).await,
        GraphCmd::Catalog {
            task,
            subgraph,
            profile,
            format,
        } => {
            if format.eq_ignore_ascii_case("json") {
                reading::machine_format(&format, notes);
            }
            let payload = serde_json::json!({ "subgraph": subgraph });
            let catalog = session.call(Operation::Catalog, payload).await?;
            Ok(crate::catalog::present(
                catalog,
                task.as_deref(),
                profile.eq_ignore_ascii_case("read"),
                notes.pot_id.as_deref(),
            ))
        }
        GraphCmd::Status => status(session, notes).await,
        GraphCmd::Describe {
            subgraph,
            view,
            examples,
        } => {
            let (subgraph, view) = match view {
                Some(view) => {
                    let (subgraph, view, _) = reading::selector(&subgraph, &view, notes);
                    (subgraph, Some(view))
                }
                None => (subgraph, None),
            };
            session
                .call(
                    Operation::Describe,
                    serde_json::json!({
                        "subgraph": subgraph,
                        "view": view,
                        "include_examples": examples,
                    }),
                )
                .await
        }
        GraphCmd::Read(args) => reading::read(session, *args, notes).await,
        GraphCmd::SearchEntities {
            query,
            query_flag,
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
            let (since, until) = time_bounds(since.as_deref(), until.as_deref(), None, notes)?;
            session
                .call(
                    Operation::SearchEntities,
                    serde_json::json!({
                        "query": query_flag.or(query),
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
            entity,
            depth,
            direction,
            predicates,
            limit,
            detail,
            unbounded,
        } => {
            let mut detail = detail.to_lowercase();
            if detail == "compact" {
                let message = "--detail compact is spelled summary here; returned the summary";
                notes.adjust("detail", detail, "summary", "canonical_alias", message);
                detail = "summary".to_owned();
            }
            let predicates = predicates.iter().map(|one| one.trim().to_uppercase());
            let request = NeighborhoodRequest {
                entity_key: entity,
                depth,
                direction: direction.to_lowercase(),
                predicates: predicates.filter(|one| !one.is_empty()).collect(),
                limit,
            };
            neighborhood(session, request, detail == "full", unbounded, notes).await
        }
        GraphCmd::Propose {
            file,
            ttl,
            approved_by,
        } => {
            let payload = serde_json::json!({
                "mutation": bound_mutation(read_json(file.as_deref())?)?,
                "ttl_seconds": ttl,
                "approved_by": approved_by,
            });
            session.call(Operation::Propose, payload).await
        }
        GraphCmd::Commit {
            plan_id,
            approved_by,
            verify,
            recover_stale: _,
            no_recover_stale,
        } => {
            let request = CommitRequest {
                plan_id,
                approved_by,
                verify,
                // A slow check must not hide a write that landed.
                defer_verification: verify,
                recover_stale: !no_recover_stale,
            };
            let result = commit(session, request).await?;
            let checked = result.verification.as_ref();
            notes.failed = verify && result.ok && check_failed(checked);
            if let Some(checked) = checked.filter(|one| !one.ok && !notes.failed) {
                let detail = checked.detail.as_deref().unwrap_or_default();
                let warning = format!("post-commit verification {}: {detail}", checked.status);
                notes.warnings.push(warning);
            }
            to_json(result)
        }
        GraphCmd::Bulk { action } => crate::bulk::run(session, action, notes).await,
        GraphCmd::MutationTemplate { kind } => mutation_template(&kind, notes),
        GraphCmd::Nudge {
            event,
            session_id,
            path,
            scope,
            query,
            limit,
        } => {
            let payload = serde_json::json!({
                "event": event,
                "session_id": session_id,
                "scope": parse_scope(scope.as_deref())?,
                "path": path,
                "query": query,
                "limit": limit,
            });
            session.call(Operation::Nudge, payload).await
        }
        GraphCmd::Repair {
            semantic_index,
            entity_summaries,
            entity_labels,
            all,
            yes,
        } => {
            confirm(session, yes, "--yes", "a repair changes stored data")?;
            let named = [
                (semantic_index, "semantic_index"),
                (entity_summaries, "entity_summaries"),
                (entity_labels, "entity_labels"),
            ];
            let targets = named.into_iter().filter(|(named, _)| *named && !all);
            let targets: Vec<_> = targets.map(|(_, target)| target).collect();
            let payload = serde_json::json!({ "targets": targets });
            session.call_confirmed(Operation::Repair, payload).await
        }
        GraphCmd::RebuildCommits => {
            session
                .call(Operation::RebuildCommits, serde_json::json!({}))
                .await
        }
        GraphCmd::History {
            entity,
            claim,
            subgraph,
            plan,
            mutation,
            since,
            until,
            until_plan,
            limit,
        } => {
            let (since, until) = time_bounds(since.as_deref(), until.as_deref(), None, notes)?;
            session
                .call(
                    Operation::History,
                    serde_json::json!({
                        "entity_key": entity,
                        "claim_key": claim,
                        "subgraph": subgraph,
                        "plan_id": plan,
                        "mutation_id": mutation,
                        "since": since,
                        "until": until,
                        "until_plan_id": until_plan,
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
            let OperationResult::ExportSnapshot(snapshot) = session.run(request).await? else {
                return Err(wrong_answer());
            };
            let bytes = serde_json::to_vec_pretty(&snapshot.payload)
                .map_err(|e| ClientError::validation("encode_error", e.to_string()))?;
            // Another program can have made the file during the export.
            crate::publish(&file, &bytes, overwrite).map_err(|e| {
                let message = format!("cannot write {}: {e}", file.display());
                ClientError::validation("io_error", message)
            })?;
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
            confirm(
                session,
                yes,
                "--yes",
                "importing a snapshot changes the graph",
            )?;
            let mut snapshot = read_snapshot(&file)?;
            if graph_only {
                if let Some(snapshot) = snapshot.as_object_mut() {
                    snapshot.remove("resources");
                }
            }
            let manifest = session
                .call_confirmed(
                    Operation::ImportSnapshot,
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
            session
                .call(Operation::JournalStatus, serde_json::json!({}))
                .await
        }
        GraphCmd::Commits {
            cursor,
            limit,
            actor,
            origin,
            entity,
        } => {
            session
                .call(
                    Operation::Commits,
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
            session
                .call(
                    Operation::CommitShow,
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
            session
                .call(
                    Operation::RevertPreview,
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
            session
                .call(
                    Operation::RollbackPreview,
                    serde_json::json!({
                        "target_commit_id": to,
                        "expected_head": expected_head,
                    }),
                )
                .await
        }
        GraphCmd::ApplyPreview { preview_id, yes } => {
            confirm(
                session,
                yes,
                "--yes",
                "applying a preview rewrites the graph",
            )?;
            session
                .call_confirmed(
                    Operation::ApplyPreview,
                    serde_json::json!({ "preview_id": preview_id }),
                )
                .await
        }
        GraphCmd::DisableRollback { yes } => {
            let pot = crate::pots::pot_id(session, session.selector().await?).await?;
            let what = format!("nobody can roll back a commit of the pot {pot} after this");
            confirm(session, yes, "--yes", &what)?;
            let session = &session.pinned(pot)?;
            session
                .call(Operation::DisableRollback, serde_json::json!({}))
                .await
        }
        GraphCmd::Quality { report } => {
            to_json(session.run(Payload::Quality(report.request())).await?)
        }
    }
}

/// A mutation goes to the pot of the command, so it cannot name another one.
pub fn bound_mutation(mutation: serde_json::Value) -> Result<serde_json::Value, ClientError> {
    match mutation.get("pot_id") {
        None => Ok(mutation),
        Some(_) => Err(ClientError::validation(
            "validation_error",
            "Select the context with --pot; mutation bodies cannot contain pot_id.",
        )),
    }
}

fn mutation_template(kind: &str, notes: &mut Notes) -> Result<serde_json::Value, ClientError> {
    let templates: JsonMap = serde_json::from_str(include_str!("mutation_templates.json"))
        .map_err(|e| ClientError::validation("encode_error", e.to_string()))?;
    let wanted = kind.trim().to_lowercase();
    let Some(template) = templates.get(&wanted) else {
        let known: Vec<_> = templates.keys().map(String::as_str).collect();
        return Err(ClientError::validation(
            "unknown_template_kind",
            format!("Unknown mutation template kind '{kind}'."),
        )
        .next(format!("pick one of: {}", known.join(", "))));
    };
    notes.next = Some(
        "Fill the placeholders from sources you have read, then `potpie graph propose --file \
         <mutation.json> --pot <pot> --json`; `potpie graph describe <subgraph> --json` shows \
         the entity types and predicates to use."
            .to_owned(),
    );
    Ok(serde_json::json!({ "kind": wanted, "template": template }))
}

async fn status(session: &Session, notes: &mut Notes) -> Result<serde_json::Value, ClientError> {
    let selector = session.selector().await?;
    let request = Payload::DataPlaneStatus(DataPlaneStatusRequest {});
    let OperationResult::DataPlaneStatus(plane) =
        session.run_in(selector.clone(), request, false).await?
    else {
        return Err(wrong_answer());
    };
    let request = Payload::HostPotStatus(PotStatusRequest {});
    let OperationResult::HostPotStatus(pot) = session.ask(selector.clone(), request).await? else {
        return Err(wrong_answer());
    };
    // A store that cannot count its problems still has a status.
    let request = QualityRequest {
        limit: 20,
        ..Default::default()
    };
    let quality = session.run_in(selector, Payload::Quality(request), false);
    let quality = match quality.await {
        Ok(OperationResult::Quality(quality)) => {
            let metric = |name: &str| quality.metrics.get(name).cloned().unwrap_or_default();
            serde_json::json!({
                "status": quality.status,
                "health_status": quality.status,
                "source": "quality_summary",
                "claim_count": plane.counts.get("claims"),
                "quality_counts": metric("quality_counts"),
                "total_findings": metric("total_findings"),
                "recommended_next_action": quality.recommended_next_action,
            })
        }
        Ok(_) => return Err(wrong_answer()),
        Err(error) => serde_json::json!({
            "status": "unavailable",
            "health_status": "unavailable",
            "detail": format!("quality summary unavailable: {}", error.message),
        }),
    };
    let doctor = "Run `potpie backend doctor` to see what the store cannot do.";
    let healthy = quality["health_status"] == "ok";
    notes.next = match (plane.backend_ready, healthy) {
        (false, _) => Some(doctor.to_owned()),
        (true, false) => {
            let advice = quality["recommended_next_action"].as_str();
            let advice = advice.unwrap_or("Run `potpie graph quality summary --json`.");
            Some(advice.to_owned())
        }
        (true, true) => None,
    };
    let backed = |name: &String| {
        let family = potpie_core::include::Include::from_name(name)?;
        Some(potpie_core::workbench::view_of(family)?.name.as_str())
    };
    let mut views: Vec<_> = plane
        .reader_backed_includes
        .iter()
        .filter_map(backed)
        .collect();
    views.sort_unstable();
    Ok(serde_json::json!({
        "pot_id": plane.pot_id,
        "host": { "kind": session.origin.as_str(), "liveness": "ok" },
        "pot": {
            "id": plane.pot_id,
            "name": pot.active_pot.map(|pot| pot.name),
            "source_count": pot.sources.len(),
            "selected_backend": plane.backend_profile,
        },
        "graph_service": {
            "graph_contract_version": "v2",
            "ontology_version": potpie_core::ontology::ONTOLOGY_VERSION,
            "supported_commands": crate::catalog::COMMANDS,
            "backed_views": views,
            "validator_ready": true,
            "match_mode": plane.match_mode,
        },
        "backend": {
            "profile": plane.backend_profile,
            "ready": plane.backend_ready,
            "detail": plane.detail,
            "counts": plane.counts,
            "freshness": plane.freshness,
        },
        "ledger": { "status": "not_inspected" },
        "skills": { "status": "not_inspected" },
        "health_status": quality["health_status"],
        "quality": quality,
        "subgraph_versions": { "_global": plane.counts.get("claims").copied().unwrap_or(0) },
    }))
}

async fn neighborhood(
    session: &Session,
    request: NeighborhoodRequest,
    full: bool,
    unbounded: bool,
    notes: &mut Notes,
) -> Result<serde_json::Value, ClientError> {
    let asked = request.clone();
    let OperationResult::Neighborhood(slice) = session.run(Payload::Neighborhood(request)).await?
    else {
        return Err(wrong_answer());
    };
    let found = slice.nodes.iter().any(|node| node.key == asked.entity_key);
    let narrowed = !asked.predicates.is_empty() || asked.direction != "both";
    let identity = match (slice.edges.is_empty(), found) {
        (false, _) => "exact",
        (true, false) => "missing",
        (true, true) if narrowed => "no_matching_relations",
        (true, true) => "isolated",
    };
    let pot = quote(notes.pot_id.as_deref().unwrap_or(&slice.pot_id));
    if identity == "missing" {
        notes.next = Some(format!(
            "potpie graph search-entities {} --pot {pot}",
            quote(&asked.entity_key)
        ));
    }
    let relations: Vec<_> = slice.edges.iter().map(relation).collect();
    let mut answer = serde_json::json!({
        "pot_id": slice.pot_id,
        "identity_status": identity,
        "entity_key": asked.entity_key,
        "depth": asked.depth,
        "direction": asked.direction,
        "limit": asked.limit,
        "predicates": asked.predicates,
        "detail": if full { "full" } else { "summary" },
        "node_count": slice.nodes.len(),
        "relation_count": relations.len(),
        "relations": relations,
        "truncated": slice.truncated,
    });
    if full {
        answer["nodes"] = to_json(&slice.nodes)?;
        let edges = slice.edges.iter().map(|edge| {
            serde_json::json!({
                "predicate": edge.predicate,
                "from": edge.from_key,
                "to": edge.to_key,
                "properties": edge.properties,
            })
        });
        answer["edges"] = edges.collect();
    }
    if unbounded {
        return Ok(answer);
    }
    // The list of claims says the most, so it is the last one to be cut.
    let mut omitted = 0;
    for list in ["edges", "nodes", "relations"] {
        omitted += reading::fit(&mut answer, list);
    }
    if omitted > 0 {
        answer["truncated"] = true.into();
        answer["total_relation_count"] = answer["relation_count"].take();
        let shown = answer["relations"].as_array().map_or(0, Vec::len);
        answer["relation_count"] = shown.into();
        let mut again = format!(
            "potpie graph neighborhood --entity {} --depth {} --direction {} --limit {}",
            quote(&asked.entity_key),
            asked.depth,
            asked.direction,
            asked.limit
        );
        if full {
            again.push_str(" --detail full");
        }
        if !asked.predicates.is_empty() {
            again.push_str(&format!(" --predicate {}", asked.predicates.join(",")));
        }
        notes.next = Some(format!("{again} --unbounded --pot {pot}"));
    }
    Ok(answer)
}

fn relation(edge: &GraphEdge) -> serde_json::Value {
    let text = |names: &[&str]| {
        let mut texts = names
            .iter()
            .filter_map(|name| edge.properties.get(*name)?.as_str());
        texts.find(|text| !text.is_empty()).unwrap_or_default()
    };
    let refs = edge.properties.get("source_refs").cloned();
    let one = Some(text(&["source_ref"])).filter(|one| !one.is_empty());
    let score = ["semantic_similarity", "score"]
        .iter()
        .find_map(|name| edge.properties.get(*name)?.as_f64());
    serde_json::json!({
        "predicate": edge.predicate,
        "from": edge.from_key,
        "to": edge.to_key,
        "from_key": edge.from_key,
        "to_key": edge.to_key,
        "fact": text(&["fact", "description", "summary"]),
        "source_refs": refs.unwrap_or_else(|| one.into_iter().collect()),
        "truth": text(&["truth"]),
        "environment": text(&["environment"]),
        "score": score,
        "claim_key": text(&["claim_key"]),
        "source_system": text(&["source_system"]),
    })
}

async fn run_inbox(session: &Session, action: InboxCmd) -> Result<serde_json::Value, ClientError> {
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
    let result = session.run(payload).await?;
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

/// Reads a snapshot from a JSON file, or from a folder of the layout that Python
/// releases exported: `manifest.json`, the two files that it names, and the
/// documents under `resources`. A folder is read whole before anything is sent.
fn read_snapshot(path: &Path) -> Result<serde_json::Value, ClientError> {
    if !path.is_dir() {
        return read_json(Some(path));
    }
    let refuse = |message: String| ClientError::validation("invalid_snapshot", message);
    // A link could lead the import to files outside the folder.
    let plain = |relative: &str| -> Result<PathBuf, ClientError> {
        let mut at = path.to_path_buf();
        for part in relative.split('/') {
            at.push(part);
            if at.is_symlink() {
                return Err(refuse(format!("the snapshot has a link: {}", at.display())));
            }
        }
        Ok(at)
    };
    if path.is_symlink() {
        return Err(refuse(format!(
            "the snapshot folder is a link: {}",
            path.display()
        )));
    }
    let read = |relative: &str| -> Result<serde_json::Value, ClientError> {
        let file = plain(relative)?;
        let text = std::fs::read_to_string(&file)
            .map_err(|error| refuse(format!("{}: {error}", file.display())))?;
        serde_json::from_str(&text).map_err(|error| refuse(format!("{}: {error}", file.display())))
    };
    let manifest = read("manifest.json")?;
    if manifest["format_version"].as_str() != Some("2") {
        let found = &manifest["format_version"];
        return Err(refuse(format!(
            "the snapshot folder has format {found}; this release reads 2"
        )));
    }
    let file_of = |field: &str, default: &str| match &manifest[field] {
        serde_json::Value::Null => Ok(default.to_owned()),
        serde_json::Value::String(name) if is_part_name(name) => Ok(name.clone()),
        other => Err(refuse(format!("the manifest names {other} as its {field}"))),
    };
    let entities = read(&file_of("entities", "entities.json")?)?;
    let claims = read(&file_of("claims", "claims.json")?)?;
    if !entities.is_array() || !claims.is_array() {
        return Err(refuse(
            "the entities and claims of a snapshot are lists".to_owned(),
        ));
    }
    let mut payload = serde_json::json!({
        "format_version": "2",
        "pot_id": manifest["pot_id"],
        "entities": entities,
        "claims": claims,
    });
    if let Some(resources) = manifest.get("resources") {
        if resources["format_version"].as_str() != Some("1") {
            let found = &resources["format_version"];
            return Err(refuse(format!(
                "the documents have format {found}; this release reads 1"
            )));
        }
        let Some(names) = resources["files"].as_array() else {
            return Err(refuse("the manifest lists no document files".to_owned()));
        };
        let mut files = serde_json::Map::new();
        for listed in names {
            let name = listed
                .as_str()
                .filter(|name| !name.contains('\\') && name.split('/').all(is_part_name));
            let Some(name) = name else {
                return Err(refuse(format!(
                    "the manifest names the document file {listed}"
                )));
            };
            let file = plain(&format!("resources/{name}"))?;
            let text = std::fs::read_to_string(&file)
                .map_err(|error| refuse(format!("{}: {error}", file.display())))?;
            if files.insert(name.to_owned(), text.into()).is_some() {
                return Err(refuse(format!("the manifest lists {name} twice")));
            }
        }
        payload["resources"] = serde_json::json!({ "format_version": "1", "files": files });
    }
    Ok(payload)
}

/// Whether `name` is one part of a path, such as a file name.
fn is_part_name(name: &str) -> bool {
    !matches!(name, "" | "." | "..") && !name.contains(['/', '\\'])
}

/// Reads a JSON file, or stdin without a path or with `-`.
pub fn read_json(path: Option<&Path>) -> Result<serde_json::Value, ClientError> {
    let text = read_text(path)?;
    serde_json::from_str(&text).map_err(|e| ClientError::validation("invalid_json", e.to_string()))
}

pub fn read_text(path: Option<&Path>) -> Result<String, ClientError> {
    let text = match path.filter(|path| *path != Path::new("-")) {
        Some(path) => std::fs::read_to_string(path),
        None => std::io::read_to_string(std::io::stdin()),
    };
    text.map_err(|e| ClientError::validation("io_error", e.to_string()))
}

/// Seconds, or a number with one of the units `s`, `m`, `h` and `d`.
pub fn parse_duration(text: &str) -> Result<i64, String> {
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
