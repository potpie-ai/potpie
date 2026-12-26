//! `potpie graph bulk apply`: many operations, proposed and committed in
//! chunks (CLI-4 in `spec/rust-port/interfaces.md`).

use std::path::PathBuf;

use clap::Subcommand;
use potpie_core::protocol::requests::{CommitRequest, DataPlaneStatusRequest, ProposeRequest};
use potpie_core::protocol::{JsonMap, OperationResult, Payload};
use serde_json::{json, Value};

use crate::answer::Notes;
use crate::client::{wrong_answer, ClientError};
use crate::graph::{bound_mutation, check_failed, commit, parse_duration, quote, read_text};
use crate::session::{to_json, Session};

#[derive(Debug, Subcommand)]
pub enum BulkCmd {
    /// Propose and commit operations in chunks.
    Apply(ApplyArgs),
}

#[derive(Debug, clap::Args)]
pub struct ApplyArgs {
    /// Mutations as JSON, or one JSON object in each line. Without it, the
    /// command reads stdin.
    #[arg(long)]
    file: Option<PathBuf>,
    /// The most operations of a chunk.
    #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u32).range(1..))]
    chunk_size: u32,
    /// Leave out the chunks before this one. The first is 1.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    start_chunk: u32,
    /// Check every chunk and commit none. The history of the pot shows the
    /// plans of the check. They end at once and do not use up the key.
    #[arg(long)]
    dry_run: bool,
    /// Go on with the next chunk after one that failed.
    #[arg(long)]
    continue_on_error: bool,
    /// Read each commit back, and the state of the store at the end.
    #[arg(long)]
    verify: bool,
    /// Keep a report of the run in this file, after each chunk.
    #[arg(long)]
    manifest: Option<PathBuf>,
    /// The identity of the input. Use the same one to resume.
    #[arg(long)]
    idempotency_key: Option<String>,
    /// How long a plan stays valid, such as `30m`, `1h` or `2d`.
    #[arg(long, default_value = "1h", value_parser = parse_duration)]
    ttl: i64,
    /// Who approves chunks that need a review.
    #[arg(long)]
    approved_by: Option<String>,
}

/// How often a chunk gets a plan while other writes come first.
const ATTEMPTS: usize = 3;

struct Chunk {
    index: usize,
    source: usize,
    operations: usize,
    key: Option<String>,
    mutation: JsonMap,
}

fn invalid(message: impl Into<String>) -> ClientError {
    ClientError::validation("validation_error", message)
}

/// Reads one JSON document, or a stream of JSON lines. Lines that are single
/// operations form one mutation until a line that is a whole one.
fn mutations(text: &str) -> Result<Vec<JsonMap>, ClientError> {
    if let Ok(whole) = serde_json::from_str(text) {
        return Ok(vec![mutation(whole, "mutation payload")?]);
    }
    let mut all = Vec::new();
    let mut loose: Vec<Value> = Vec::new();
    let flush = |loose: &mut Vec<Value>, all: &mut Vec<JsonMap>| {
        if !loose.is_empty() {
            let operations = Value::Array(std::mem::take(loose));
            all.push(JsonMap::from_iter([("operations".to_owned(), operations)]));
        }
    };
    for (at, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let place = format!("NDJSON line {}", at + 1);
        let value: Value = serde_json::from_str(line)
            .map_err(|e| invalid(format!("invalid JSON on {place}: {e}")))?;
        if value["operations"].is_array() {
            flush(&mut loose, &mut all);
            all.push(mutation(value, &place)?);
        } else if value.is_object() {
            loose.push(value);
        } else {
            return Err(invalid(format!("{place} must be a JSON object")));
        }
    }
    flush(&mut loose, &mut all);
    if all.is_empty() {
        return Err(invalid(
            "bulk mutation input did not contain any operations",
        ));
    }
    Ok(all)
}

fn mutation(value: Value, place: &str) -> Result<JsonMap, ClientError> {
    let mut mutation = match value {
        Value::Array(operations) => {
            JsonMap::from_iter([("operations".to_owned(), operations.into())])
        }
        Value::Object(map) if map.contains_key("operations") => map,
        Value::Object(one) => {
            JsonMap::from_iter([("operations".to_owned(), json!([Value::Object(one)]))])
        }
        _ => return Err(invalid(format!("{place} must be a JSON object or array"))),
    };
    let operations = mutation.get_mut("operations").and_then(Value::as_array_mut);
    let operations =
        operations.ok_or_else(|| invalid(format!("{place} field 'operations' must be a list")))?;
    if operations.is_empty() {
        return Err(invalid(format!("{place} contains no operations")));
    }
    if let Some(at) = operations.iter().position(|one| !one.is_object()) {
        let message = format!("{place} operation {} must be a JSON object", at + 1);
        return Err(invalid(message));
    }
    match bound_mutation(Value::Object(mutation))? {
        Value::Object(mutation) => Ok(mutation),
        _ => Err(invalid(format!("{place} must be a JSON object"))),
    }
}

/// Splits mutations into chunks. Each gets a key of its own from the key of
/// the input, so a resumed run finds the plans of the first one.
fn chunks(mutations: Vec<JsonMap>, size: usize, key: Option<&str>) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    let several = mutations.len() > 1;
    for (source, mut mutation) in mutations.into_iter().enumerate() {
        let operations = match mutation.remove("operations") {
            Some(Value::Array(operations)) => operations,
            _ => Vec::new(),
        };
        let own = mutation.get("idempotency_key").and_then(Value::as_str);
        let base = key.or(own).map(str::trim).filter(|key| !key.is_empty());
        let base = base.map(str::to_owned);
        let split = several || operations.len() > size;
        for part in operations.chunks(size) {
            let index = chunks.len() + 1;
            let key = base.as_ref().map(|base| match split {
                true => format!("{base}:chunk-{index:04}"),
                false => base.clone(),
            });
            let mut mutation = mutation.clone();
            if let Some(key) = &key {
                mutation.insert("idempotency_key".to_owned(), key.clone().into());
            }
            mutation.insert("operations".to_owned(), part.to_vec().into());
            chunks.push(Chunk {
                index,
                source: source + 1,
                operations: part.len(),
                key,
                mutation,
            });
        }
    }
    chunks
}

/// The report of a run, which is also its manifest.
struct Run {
    report: Value,
    manifest: Option<PathBuf>,
}

impl Run {
    fn save(&self) -> Result<(), ClientError> {
        let Some(path) = &self.manifest else {
            return Ok(());
        };
        let text = format!("{:#}\n", self.report);
        // An interrupted run leaves the last whole report.
        crate::publish(path, text.as_bytes(), true).map_err(|e| {
            invalid(format!(
                "cannot write bulk manifest {}: {e}",
                path.display()
            ))
        })
    }

    fn add(&mut self, count: &str, more: usize) {
        let before = self.report[count].as_u64().unwrap_or(0);
        self.report[count] = (before + more as u64).into();
    }

    fn issue(&mut self, code: &str, message: &str, chunk: Option<usize>) {
        let mut issue = json!({ "code": code, "message": message, "severity": "error" });
        if let Some(chunk) = chunk {
            issue["chunk"] = chunk.into();
        }
        self.push("issues", issue);
    }

    fn push(&mut self, list: &str, row: Value) {
        if let Some(rows) = self.report[list].as_array_mut() {
            rows.push(row);
        }
    }
}

pub async fn run(
    session: &Session,
    action: BulkCmd,
    notes: &mut Notes,
) -> Result<Value, ClientError> {
    let BulkCmd::Apply(args) = action;
    let place = |path: &Option<PathBuf>| path.as_deref()?.canonicalize().ok();
    if place(&args.manifest).is_some_and(|one| Some(one) == place(&args.file)) {
        return Err(
            invalid("--manifest names the input file, and would replace it")
                .next("pass another file to --manifest"),
        );
    }
    // The input can take a while, and a managed host resolves a name each time.
    let pot_id = crate::pots::pot_id(session, session.selector().await?).await?;
    notes.pot_id = Some(pot_id.clone());
    let session = &session.pinned(pot_id)?;
    let key = args.idempotency_key.as_deref();
    let input = mutations(&read_text(args.file.as_deref())?)?;
    let chunks = chunks(input, args.chunk_size as usize, key);
    let start = args.start_chunk as usize;
    if start > chunks.len() {
        let message = format!("--start-chunk {start} is beyond {} chunks", chunks.len());
        return Err(invalid(message));
    }
    let total: usize = chunks.iter().map(|chunk| chunk.operations).sum();
    let mut run = Run {
        manifest: args.manifest.clone(),
        report: json!({
            "ok": true,
            "status": "running",
            "pot_id": notes.pot_id,
            "chunks_total": chunks.len(),
            "chunks_attempted": 0,
            "chunks_validated": 0,
            "chunks_committed": 0,
            "operations_total": total,
            "operations_attempted": 0,
            "operations_validated": 0,
            "operations_committed": 0,
            "chunk_size": args.chunk_size,
            "dry_run": args.dry_run,
            "start_chunk": start,
            "manifest": args.manifest.as_ref().map(|path| path.display().to_string()),
            "chunks": [],
            "issues": [],
        }),
    };
    // A script resumes from this file, so it is there before the first call.
    run.save()?;
    let mut ok = true;
    for chunk in chunks {
        let mut entry = json!({
            "index": chunk.index,
            "source_payload_index": chunk.source,
            "operation_count": chunk.operations,
            "idempotency_key": chunk.key,
            "ok": true,
            "status": "skipped",
        });
        if chunk.index >= start {
            run.add("chunks_attempted", 1);
            run.add("operations_attempted", chunk.operations);
            entry["ok"] = false.into();
            apply(session, &args, chunk, &mut entry, &mut run).await?;
        }
        let done = entry["ok"] == true;
        run.push("chunks", entry);
        run.save()?;
        if !done {
            ok = false;
            if !args.continue_on_error {
                break;
            }
        }
    }
    if args.verify {
        // The commits are counted already. An interrupted check must not look
        // like a finished one.
        run.report["verification"] = json!({ "status": "pending" });
        run.save()?;
        let request = Payload::DataPlaneStatus(DataPlaneStatusRequest {});
        match session.run(request).await {
            Ok(state) => run.report["verification"] = to_json(state)?,
            Err(error) => {
                ok = false;
                run.report["verification"] = json!({
                    "ok": false,
                    "status": "unavailable",
                    "error": { "code": error.code, "message": error.message },
                });
                let message = format!("graph data-plane status failed: {}", error.message);
                run.issue("verification_unavailable", &message, None);
            }
        }
    }
    let did = |count: &str| run.report[count].as_u64() > Some(0);
    let status = match (ok, args.dry_run) {
        (true, true) => "validated",
        (true, false) => "committed",
        _ if did("chunks_committed") || did("chunks_validated") => "partial",
        _ => "failed",
    };
    run.report["ok"] = ok.into();
    run.report["status"] = status.into();
    run.save()?;
    notes.next = advice(&run.report, notes.pot_id.as_deref().unwrap_or_default());
    Ok(run.report)
}

/// Proposes and commits one chunk. `entry` says how it ended. Only an error
/// that no later chunk could avoid ends the run.
async fn apply(
    session: &Session,
    args: &ApplyArgs,
    chunk: Chunk,
    entry: &mut Value,
    run: &mut Run,
) -> Result<(), ClientError> {
    let (index, operations) = (chunk.index, chunk.operations);
    let mut attempt = 1;
    let result = loop {
        let mut mutation = chunk.mutation.clone();
        if args.dry_run {
            // The real run would get this plan, or a refusal for other input.
            mutation.remove("idempotency_key");
        }
        let request = Payload::Propose(ProposeRequest {
            mutation,
            ttl_seconds: Some(if args.dry_run { 1 } else { args.ttl }),
            approved_by: None,
        });
        let proposal = match session.run(request).await {
            Ok(OperationResult::Propose(proposal)) => proposal,
            Ok(_) => return Err(wrong_answer()),
            Err(error) => {
                entry["status"] = "proposal_failed".into();
                entry["error"] = failure(&error);
                run.issue(&error.code, &error.message, Some(index));
                return Ok(());
            }
        };
        entry["plan_id"] = proposal.plan_id.clone().into();
        let shown = [
            "ok",
            "plan_id",
            "status",
            "risk",
            "auto_applicable",
            "issues",
            "rejected_operations",
            "review_required_operations",
            "claim_keys",
            "diff",
        ];
        entry["proposal"] = pick(to_json(&proposal)?, &shown);
        if !proposal.ok {
            entry["status"] = "proposal_failed".into();
            for issue in &proposal.issues {
                let mut issue = Value::Object(issue.clone());
                issue["chunk"] = index.into();
                run.push("issues", issue);
            }
            if proposal.issues.is_empty() {
                run.issue(&proposal.status, "chunk proposal failed", Some(index));
            }
            return Ok(());
        }
        if args.dry_run {
            entry["ok"] = true.into();
            entry["status"] = proposal.status.into();
            run.add("chunks_validated", 1);
            run.add("operations_validated", operations);
            return Ok(());
        }
        if proposal.status == "review_required" && args.approved_by.is_none() {
            entry["status"] = "review_required".into();
            let message = format!(
                "chunk {index} requires approval; rerun with --approved-by <user-ref> or inspect the \
                 plan"
            );
            run.issue("approval_required", &message, Some(index));
            return Ok(());
        }
        let request = CommitRequest {
            plan_id: proposal.plan_id.clone(),
            approved_by: args.approved_by.clone(),
            verify: args.verify,
            defer_verification: args.verify,
            recover_stale: true,
        };
        let result = match commit(session, request).await {
            Ok(result) => result,
            Err(error) => {
                entry["error"] = failure(&error);
                if error.outcome_unknown {
                    // It may have landed, so a second run must look first.
                    entry["status"] = "commit_outcome_unknown".into();
                    entry["outcome_unknown"] = true.into();
                    run.issue("commit_outcome_unknown", &error.message, Some(index));
                } else {
                    entry["status"] = "commit_failed".into();
                    run.issue(&error.code, &error.message, Some(index));
                }
                return Ok(());
            }
        };
        // Another write came first, or an earlier run left its plan. Nothing was
        // written, so the same chunk can get a new plan (PLN-5, PLN-7).
        if result.status != "conflict" || attempt == ATTEMPTS {
            break result;
        }
        attempt += 1;
    };
    let shown = [
        "ok",
        "plan_id",
        "status",
        "risk",
        "mutation_id",
        "detail",
        "claim_keys",
        "diff",
        "verification",
    ];
    entry["commit"] = pick(to_json(&result)?, &shown);
    entry["status"] = result.status.clone().into();
    if !result.ok {
        let detail = result.detail.as_deref().unwrap_or("chunk commit failed");
        run.issue(&result.status, detail, Some(index));
        return Ok(());
    }
    run.add("chunks_committed", 1);
    run.add("operations_committed", operations);
    entry["mutation_id"] = json!(result.mutation_id);
    let checked = result.verification.as_ref();
    if args.verify && check_failed(checked) {
        let detail = checked.and_then(|checked| checked.detail.as_deref());
        let detail = detail.or(result.detail.as_deref());
        let message = detail.unwrap_or("the commit could not be verified");
        entry["verified"] = false.into();
        run.issue("verification_failed", message, Some(index));
        return Ok(());
    }
    entry["ok"] = true.into();
    Ok(())
}

fn failure(error: &ClientError) -> Value {
    json!({
        "code": error.code,
        "message": error.message,
        "recommended_next_action": error.next_action,
    })
}

fn pick(value: Value, names: &[&str]) -> Value {
    match value {
        Value::Object(mut fields) => {
            fields.retain(|name, _| names.contains(&name.as_str()));
            Value::Object(fields)
        }
        other => other,
    }
}

/// What to do next. It looks at every chunk, because chunks after a failure
/// can have landed, and one that landed without a key would be written twice.
fn advice(run: &Value, pot: &str) -> Option<String> {
    let pot = quote(pot);
    let dry = run["dry_run"] == true;
    if run["ok"] == true {
        return dry.then(|| "Rerun without --dry-run to commit the chunks.".to_owned());
    }
    let mut parts = Vec::new();
    let (mut landed, mut missing) = (Vec::new(), Vec::new());
    let chunks = run["chunks"].as_array().into_iter().flatten();
    let chunks: Vec<_> = chunks
        .filter(|chunk| chunk["status"] != "skipped")
        .collect();
    for chunk in &chunks {
        let index = chunk["index"].as_u64().unwrap_or(0);
        let plan = quote(chunk["plan_id"].as_str().unwrap_or_default());
        if chunk["outcome_unknown"] == true {
            landed.push((index, chunk));
            parts.push(format!(
                "Chunk {index} may already be applied: check with 'potpie --json graph history \
                 --plan {plan} --pot {pot}' before retrying it."
            ));
        } else if chunk["commit"]["ok"] == true {
            landed.push((index, chunk));
            if chunk["verified"] == false {
                parts.push(format!(
                    "Chunk {index} committed but did not verify; do not rerun it. Recheck it with \
                     'potpie --json graph commit {plan} --verify --pot {pot}'."
                ));
            }
        } else if chunk["ok"] != true {
            missing.push(index);
            if chunk["status"] == "review_required" {
                parts.push(format!(
                    "Chunk {index} needs approval: review its plan, then rerun it with \
                     --approved-by when policy allows."
                ));
            }
        }
    }
    let list = |all: &[u64]| {
        let all: Vec<_> = all.iter().map(u64::to_string).collect();
        all.join(", ")
    };
    if let Some(first) = missing.first() {
        let later = landed.iter().filter(|(index, _)| index > first);
        let unkeyed = later
            .clone()
            .filter(|(_, chunk)| chunk["idempotency_key"].is_null());
        let unkeyed: Vec<_> = unkeyed.map(|(index, _)| *index).collect();
        let missing = list(&missing);
        parts.push(if !unkeyed.is_empty() {
            format!(
                "Do not rerun with --start-chunk {first}: chunks {} committed or may have and \
                 have no idempotency key, so they would be written again. Retry chunks {missing} \
                 on their own instead.",
                list(&unkeyed)
            )
        } else if later.count() > 0 {
            format!(
                "Chunks {missing} did not apply. Rerun with --start-chunk {first} only with the \
                 same input and flags, so that every chunk keeps its key and its plan."
            )
        } else {
            format!(
                "Chunks {missing} did not apply: fix their input and rerun with --start-chunk \
                 {first}."
            )
        });
    } else if let Some(last) = chunks.last().and_then(|chunk| chunk["index"].as_u64()) {
        if Some(last) < run["chunks_total"].as_u64() {
            parts.push(format!("Resume the rest with --start-chunk {}.", last + 1));
        }
    }
    let unread = run["verification"]["status"] == "unavailable";
    if unread {
        parts.push(format!(
            "The state of the store is unknown; look with 'potpie --json graph status --pot \
             {pot}'."
        ));
    }
    Some(parts.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(text: &str, size: usize, key: Option<&str>) -> Vec<(usize, usize, Option<String>)> {
        let chunks = chunks(mutations(text).unwrap(), size, key);
        let rows = chunks.into_iter();
        rows.map(|one| (one.source, one.operations, one.key))
            .collect()
    }

    #[test]
    fn a_chunk_has_the_same_key_in_every_run() {
        let some = |key: &str| Some(key.to_owned());
        let whole = r#"{"idempotency_key": "k", "operations": [{}, {}, {}]}"#;
        assert_eq!(keys(whole, 3, None), [(1, 3, some("k"))]);
        let split = [(1, 2, some("k:chunk-0001")), (1, 1, some("k:chunk-0002"))];
        assert_eq!(keys(whole, 2, None), split);
        assert_eq!(keys(whole, 3, Some("x")), [(1, 3, some("x"))]);
        assert_eq!(keys("[{}, {}]", 5, None), [(1, 2, None)]);

        // Loose lines form one mutation, up to a line that is a whole one.
        let lines = "{\"op\": 1}\n# note\n{\"op\": 2}\n{\"operations\": [{}]}\n{\"op\": 3}";
        assert_eq!(
            keys(lines, 9, None),
            [(1, 2, None), (2, 1, None), (3, 1, None)]
        );
        for wrong in [
            "",
            "3",
            "{\"operations\": []}",
            "[1]",
            "{}\n[]",
            "{\"pot_id\": \"p\", \"operations\": [{}]}",
        ] {
            assert!(mutations(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn a_landed_chunk_without_a_key_is_never_run_again() {
        let run = |key: Value| {
            json!({
                "ok": false,
                "chunks_total": 3,
                "chunks": [
                    { "index": 1, "ok": false, "status": "proposal_failed" },
                    { "index": 2, "ok": true, "commit": { "ok": true }, "idempotency_key": key },
                ],
            })
        };
        let unkeyed = advice(&run(Value::Null), "p").unwrap();
        assert!(
            unkeyed.starts_with("Do not rerun with --start-chunk 1"),
            "{unkeyed}"
        );
        let keyed = advice(&run("k".into()), "p").unwrap();
        assert!(keyed.contains("only with the same input"), "{keyed}");
    }
}
