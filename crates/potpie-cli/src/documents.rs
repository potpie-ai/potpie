//! What the CLI reads on this machine without the daemon: documents to import,
//! and evidence in a checkout.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use clap::Subcommand;
use parsing_rs::documents::{prepare_to_directory, ParseError, ParseOptions, ParseReceipt};
use parsing_rs::workspace::discover_documents;
use parsing_rs::{build_workspace_index, find_symbols, outline, Symbol};
use potpie_core::repository::RepositoryIdentity;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::client::ClientError;

const GIT_TIMEOUT: Duration = Duration::from_secs(2);
/// A larger blob cannot be a parsed document.
const MAX_BLOB_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Subcommand)]
pub enum CodeCmd {
    /// List definitions and their source line ranges in a file.
    Outline { file: PathBuf },
    /// Find definitions by name in a workspace.
    Symbols {
        query: String,
        #[arg(long, default_value = ".")]
        root: PathBuf,
        #[arg(long, default_value_t = 20, value_parser = limit(200))]
        limit: u64,
    },
    /// Search workspace paths or text with the local lexical index.
    Search {
        query: String,
        #[arg(long, default_value = ".")]
        root: PathBuf,
        #[arg(long, default_value_t = 20, value_parser = limit(200))]
        limit: u64,
        /// Search paths instead of contents.
        #[arg(long)]
        paths: bool,
    },
}

pub fn limit(most: u64) -> clap::builder::RangedU64ValueParser {
    clap::value_parser!(u64).range(1..=most)
}

pub fn run_code(action: CodeCmd) -> Result<Value, ClientError> {
    let items = match action {
        CodeCmd::Outline { file } => {
            let symbols = outline(&file).map_err(|error| invalid(&error))?;
            symbols.iter().map(symbol).collect()
        }
        CodeCmd::Symbols { query, root, limit } => {
            let found = find_symbols(folder(&root)?, text(&query)?, limit as usize);
            let found = found.map_err(|error| invalid(&error))?;
            found.iter().map(symbol).collect()
        }
        CodeCmd::Search {
            query,
            root,
            limit,
            paths,
        } => search(folder(&root)?, text(&query)?, limit as usize, paths)?,
    };
    Ok(json!({ "items": Value::Array(items) }))
}

fn search(root: &Path, query: &str, limit: usize, paths: bool) -> Result<Vec<Value>, ClientError> {
    let index = build_workspace_index(root).map_err(|error| invalid(&error))?;
    if paths {
        let hits = index.search_files(query, limit).into_iter();
        return Ok(hits
            .map(|hit| json!({ "path": hit.path, "score": hit.score }))
            .collect());
    }
    let mut outlines: BTreeMap<String, Vec<Symbol>> = BTreeMap::new();
    let hits = index.search_content(query, limit).into_iter();
    let items = hits.map(|hit| {
        let mut item = json!({
            "path": hit.path, "line": hit.line, "snippet": hit.snippet, "score": hit.score,
        });
        let symbols = outlines
            .entry(hit.path)
            .or_insert_with_key(|path| outline(&root.join(path)).unwrap_or_default());
        let around = symbols
            .iter()
            .filter(|one| (one.line..=one.end_line).contains(&hit.line));
        if let Some(nearest) = around.min_by_key(|one| one.end_line - one.line) {
            item["symbol"] = json!(nearest.name);
        }
        item
    });
    Ok(items.collect())
}

fn symbol(one: &Symbol) -> Value {
    json!({
        "path": one.path, "name": one.name, "kind": one.kind, "language": one.language,
        "line": one.line, "end_line": one.end_line,
    })
}

fn invalid(error: &dyn std::fmt::Display) -> ClientError {
    ClientError::validation("validation_error", error.to_string())
}

fn text(query: &str) -> Result<&str, ClientError> {
    match query.trim() {
        "" => Err(invalid(&"query must not be empty")),
        query => Ok(query),
    }
}

fn folder(root: &Path) -> Result<&Path, ClientError> {
    match root.is_dir() {
        true => Ok(root),
        false => Err(invalid(&format!("{} is not a directory", root.display()))),
    }
}

/// The documents of a workspace that `resource import` can read.
pub fn discover(root: &Path, limit: usize) -> Result<Value, ClientError> {
    let found = discover_documents(folder(root)?, limit + 1);
    let mut paths = found.map_err(|error| invalid(&error))?;
    let truncated = paths.len() > limit;
    paths.truncate(limit);
    Ok(json!({ "paths": paths, "truncated": truncated }))
}

/// Parses a document into a new chunk directory, and says what is in it.
pub async fn parse(
    source: &Path,
    output: &Path,
    allow_degraded: bool,
    record_origin: bool,
) -> Result<Value, ClientError> {
    let (from, to) = (source.to_owned(), output.to_owned());
    let options = ParseOptions { allow_degraded };
    let parsed = tokio::task::spawn_blocking(move || prepare_to_directory(&from, &to, options));
    // The parsers read untrusted files, and a defect in one must stay an answer.
    let parsed = parsed.await.unwrap_or(Err(ParseError::Malformed));
    let parsed = parsed.map_err(|error| refused(&error))?;
    let origin = match record_origin {
        true => source_ref(source, parsed.source_sha256()).await,
        false => None,
    };
    let receipt = parsed.publish(origin).map_err(|error| refused(&error))?;
    Ok(report(&receipt))
}

fn refused(error: &ParseError) -> ClientError {
    let pages = error.skipped_pages();
    ClientError {
        detail: (!pages.is_empty()).then(|| json!({ "skipped_pages": pages })),
        ..ClientError::validation(error.code(), error.to_string())
    }
}

fn report(receipt: &ParseReceipt) -> Value {
    let mut report = json!({
        "source_kind": receipt.source_kind,
        "sections": receipt.sections,
        "chunks": receipt.chunks,
    });
    // What a citation of a chunk can name.
    let granularity = match &*receipt.source_kind {
        "pdf" => Some("page"),
        "xlsx" | "csv" | "tsv" | "jsonl" => Some("labeled-row-range"),
        "pptx" => Some("labeled-slide"),
        "markdown" | "text" => None,
        _ => Some("section"),
    };
    if let Some(granularity) = granularity {
        report["citation_granularity"] = json!(granularity);
    }
    if !receipt.skipped_pages.is_empty() {
        report["status"] = json!("partial");
        report["skipped_pages"] = json!(receipt.skipped_pages);
    }
    if let Some(source_ref) = &receipt.source_ref {
        report["source_ref"] = json!(source_ref);
    }
    report
}

/// Where a document is in its repository. It names the commit only if that has
/// exactly the bytes that were parsed.
async fn source_ref(source: &Path, sha256: &str) -> Option<String> {
    let source = std::path::absolute(source).ok()?;
    let folder = source.parent()?;
    let origin = git(folder, &["remote", "get-url", "origin"]).await?;
    let is_remote = ["https://", "http://", "ssh://", "git://", "git@"]
        .iter()
        .any(|scheme| origin.starts_with(scheme));
    let remote = RepositoryIdentity::parse(&origin).filter(|_| is_remote)?;
    let remote = remote.key();
    if remote.contains(['@', '?', '#', '\n', '\r']) {
        return None;
    }
    let root = PathBuf::from(git(folder, &["rev-parse", "--show-toplevel"]).await?);
    let relative = source.canonicalize().ok()?;
    let relative = relative.strip_prefix(root.canonicalize().ok()?).ok()?;
    let relative = relative.to_str()?.replace('\\', "/");

    let commit = git(&root, &["rev-parse", "--verify", "HEAD"]).await;
    let is_hash = |text: &String| {
        matches!(text.len(), 40 | 64) && text.bytes().all(|byte| byte.is_ascii_hexdigit())
    };
    if let Some(commit) = commit.filter(is_hash) {
        let blob = format!("{commit}:{relative}");
        let size = git(&root, &["cat-file", "-s", &blob]).await;
        let size = size.and_then(|size| size.parse::<u64>().ok());
        if size.is_some_and(|size| size <= MAX_BLOB_BYTES) {
            let blob = git_bytes(&root, &["cat-file", "blob", &blob]).await;
            if blob.is_some_and(|blob| format!("{:x}", Sha256::digest(blob)) == sha256) {
                return Some(format!("{remote}@{commit}:{relative}"));
            }
        }
    }
    Some(format!("{remote}@worktree:{relative}"))
}

async fn git(folder: &Path, arguments: &[&str]) -> Option<String> {
    let output = git_bytes(folder, arguments).await?;
    Some(String::from_utf8_lossy(&output).trim().to_owned()).filter(|text| !text.is_empty())
}

/// What git says about the repository at `folder`, or nothing if it fails or
/// takes too long.
async fn git_bytes(folder: &Path, arguments: &[&str]) -> Option<Vec<u8>> {
    let mut command = tokio::process::Command::new("git");
    command.arg("-C").arg(folder).args(arguments);
    // These would name another repository.
    for name in [
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_IMPLICIT_WORK_TREE",
        "GIT_COMMON_DIR",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_GRAFT_FILE",
        "GIT_SHALLOW_FILE",
    ] {
        command.env_remove(name);
    }
    command.stdin(Stdio::null()).kill_on_drop(true);
    let output = tokio::time::timeout(GIT_TIMEOUT, command.output()).await;
    let output = output.ok()?.ok()?;
    output.status.success().then_some(output.stdout)
}
