//! `potpie resource`: the documents of a pot.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use clap::Subcommand;
use potpie_core::protocol::Operation;

use crate::answer::Answer;
use crate::client::ClientError;
use crate::documents::{self, limit};
use crate::session::Session;

/// The most text that one `resource import` sends.
const MAX_IMPORT_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Subcommand)]
pub enum ResourceCmd {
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
        /// Print all of the text, however long it is.
        #[arg(long)]
        full: bool,
    },
    /// List the sections of a document.
    List {
        #[arg(long)]
        doc: String,
        #[arg(long)]
        section: Option<String>,
        /// The most sections to show, when none is named.
        #[arg(long, default_value_t = 10, value_parser = limit(100_000))]
        limit: u64,
        /// Print the sections in full, however long they are.
        #[arg(long)]
        full: bool,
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
pub enum ResourceIndexCmd {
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

pub async fn run_resource(session: &Session, action: ResourceCmd) -> Result<Answer, ClientError> {
    let (operation, payload) = match action {
        ResourceCmd::Discover { root, limit } => {
            return documents::discover(&root, limit as usize).map(Answer::from);
        }
        ResourceCmd::Parse {
            source,
            out,
            allow_degraded,
        } => {
            let mut report = documents::parse(&source, &out, allow_degraded, true).await?;
            report["output"] = serde_json::json!(out);
            return Ok(report.into());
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
            let operation = Operation::ResourceImport;
            let mut imported = session.call(operation, payload).await?;
            if let Some(report) = report {
                imported["parsing"] = report;
            }
            return Ok(imported_answer(imported));
        }
        ResourceCmd::Get {
            resource_ids,
            with_neighbors,
            full,
        } => {
            let payload = serde_json::json!({
                "resource_ids": resource_ids,
                "with_neighbors": with_neighbors,
            });
            let mut answer = session.call(Operation::ResourceGet, payload).await?;
            answer["requested"] = resource_ids.into();
            if !full {
                crate::reading::fit(&mut answer, "chunks");
            }
            answer["count"] = answer["chunks"].as_array().map_or(0, Vec::len).into();
            let found_none = answer["status"] == "error";
            let mut answer = Answer::from(answer);
            if found_none {
                answer.exit = crate::EXIT_VALIDATION;
            }
            return Ok(answer);
        }
        ResourceCmd::List {
            doc,
            section,
            limit,
            full,
        } => {
            let payload = serde_json::json!({ "doc": doc, "section": section });
            let mut answer = session.call(Operation::ResourceList, payload).await?;
            let Some(sections) = answer["sections"].as_array_mut() else {
                return Err(crate::client::wrong_answer());
            };
            let all = sections.len();
            let chunks = |one: &serde_json::Value| one["chunks"].as_array().map_or(0, Vec::len);
            let chunk_count: usize = sections.iter().map(chunks).sum();
            if section.is_none() {
                sections.truncate(limit as usize);
            }
            if !full {
                crate::reading::fit(&mut answer, "sections");
            }
            let shown = answer["sections"].as_array().map_or(0, Vec::len);
            answer["section_count"] = all.into();
            answer["chunk_count"] = chunk_count.into();
            answer["returned_section_count"] = shown.into();
            answer["omitted_section_count"] = (all - shown).into();
            return Ok(answer.into());
        }
        ResourceCmd::Rm { doc, confirm } => {
            crate::confirm(
                session,
                confirm,
                "--confirm",
                "removing a document deletes its text",
            )?;
            let payload = serde_json::json!({ "doc": &doc });
            let removed = session
                .call_confirmed(Operation::ResourceRm, payload)
                .await?;
            let graph = &removed["graph"];
            let (said, failed) = match (removed["removed"] == true, graph.is_null()) {
                (true, _) => (
                    format!("removed document '{doc}' (chunks and section claims)"),
                    false,
                ),
                (false, true) => (format!("no document '{doc}' stored in this pot"), false),
                // The graph write failed, so the document stays.
                (false, false) => {
                    let status = graph["status"].as_str().unwrap_or("unknown");
                    let detail = graph["detail"].as_str().or(graph["message"].as_str());
                    let detail = detail.map(|one| format!(": {one}")).unwrap_or_default();
                    (
                        format!(
                            "document '{doc}' was not removed: the graph write failed ({status}){detail}"
                        ),
                        true,
                    )
                }
            };
            let mut answer = Answer {
                shown: Some(said.into()),
                ..removed.into()
            };
            if failed {
                answer.exit = crate::EXIT_VALIDATION;
            }
            return Ok(answer);
        }
        ResourceCmd::Status => (Operation::ResourceStatus, serde_json::json!({})),
        ResourceCmd::Index { action } => match action {
            ResourceIndexCmd::Status => (Operation::ResourceIndexStatus, serde_json::json!({})),
            ResourceIndexCmd::Build { doc, wait } => (
                Operation::ResourceIndexBuild,
                serde_json::json!({ "doc": doc, "wait": wait }),
            ),
            ResourceIndexCmd::Rebuild { doc, confirm } => {
                crate::confirm(
                    session,
                    confirm,
                    "--confirm",
                    "a rebuild replaces the index",
                )?;
                (
                    Operation::ResourceIndexRebuild,
                    serde_json::json!({ "doc": doc }),
                )
            }
        },
    };
    session.call(operation, payload).await.map(Answer::from)
}

/// What a person reads after an import. The whole answer, with the claims that
/// the import wrote, is what `--json` prints.
fn imported_answer(json: serde_json::Value) -> Answer {
    let manifest = &json["manifest"];
    let names = |field: &str| {
        let names = manifest[field].as_array().into_iter().flatten();
        names.filter_map(|one| one.as_str()).collect::<Vec<_>>()
    };
    let index = &json["index"];
    let doc = manifest["doc"].as_str().unwrap_or_default();
    let revision = &manifest["revision"];
    let sections = manifest["sections"].as_array().map_or(0, Vec::len);
    let changed = [
        ("added", "sections_added"),
        ("kept", "sections_kept"),
        ("removed", "sections_removed"),
    ];
    let changed = changed.iter().filter_map(|(word, field)| {
        let count = names(field).len();
        (count > 0).then(|| format!("{count} {word}"))
    });
    let mut lines = vec![
        format!("imported {doc} revision {revision}"),
        format!(
            "  sections: {sections} ({})",
            changed.collect::<Vec<_>>().join(", ")
        ),
        match index["pending_embeddings"].as_i64().unwrap_or(0) {
            0 => format!("  chunks: {}", index["chunks"]),
            pending => format!(
                "  chunks: {} ({pending} embedding(s) pending)",
                index["chunks"]
            ),
        },
        format!(
            "  graph: {}",
            json["graph"]["status"].as_str().unwrap_or("not written")
        ),
    ];
    let sections = manifest["sections"].as_array().into_iter().flatten();
    let pending = sections.filter(|one| one["summary_pending"] == true);
    let pending: Vec<_> = pending.filter_map(|one| one["slug"].as_str()).collect();
    let mut notes = Vec::new();
    let skipped = json["parsing"]["skipped_pages"]
        .as_array()
        .into_iter()
        .flatten();
    let skipped: Vec<_> = skipped.map(|page| page.to_string()).collect();
    if !skipped.is_empty() {
        notes.push(format!(
            "! pages left out because they could not be read: {}",
            skipped.join(", ")
        ));
    }
    if !pending.is_empty() {
        let pending = pending.join(", ");
        lines.push(format!("  summary pending: {pending}"));
        notes.push(format!(
            "! {} section(s) imported without a summary: {pending}. Summaries improve graph \
             context retrieval; indexed chunk text is searchable with 'potpie search <phrase> \
             --include resources'.",
            pending.split(", ").count()
        ));
    }
    // The import stands, but search reads only the passages with a vector.
    if let Some(detail) = index["detail"].as_str().filter(|one| !one.is_empty()) {
        notes.push(format!(
            "! {detail}; run 'potpie resource index build --wait' to embed the rest"
        ));
    }
    let warnings = manifest["warnings"].as_array().into_iter().flatten();
    notes.extend(
        warnings
            .filter_map(|one| one.as_str())
            .map(|one| format!("! {one}")),
    );
    // Every section cites only its own document, which the check calls weak
    // evidence. Nobody who imports can do anything about that.
    let issues = json["graph"]["issues"].as_array().into_iter().flatten();
    let issues = issues.filter(|one| one["code"] != "weak_evidence");
    notes.extend(
        issues
            .filter_map(|one| one["message"].as_str())
            .map(|one| format!("! {one}")),
    );
    Answer {
        shown: Some(lines.join("\n").into()),
        notes,
        ..json.into()
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_import_summary_keeps_what_went_wrong() {
        let answer = imported_answer(json!({
            "manifest": {
                "doc": "guide", "revision": 2,
                "sections": [{ "slug": "a", "summary_pending": false }, { "slug": "b" }],
                "sections_added": ["a", "b"],
                "warnings": ["section 'b' has no chunks"],
            },
            "index": { "chunks": 1, "pending_embeddings": 3, "detail": "embedding stopped: no model" },
            "graph": { "status": "applied", "issues": [
                { "code": "weak_evidence", "message": "weak" },
                { "code": "other", "message": "check this" },
            ] },
            "parsing": { "status": "partial", "skipped_pages": [2, 5] },
        }));
        let shown = "imported guide revision 2\n  sections: 2 (2 added)\n  \
                     chunks: 1 (3 embedding(s) pending)\n  graph: applied";
        assert_eq!(answer.shown, Some(shown.into()));
        assert_eq!(
            answer.notes,
            [
                "! pages left out because they could not be read: 2, 5",
                "! embedding stopped: no model; run 'potpie resource index build --wait' to embed the rest",
                "! section 'b' has no chunks",
                "! check this",
            ]
        );
        assert_eq!(answer.exit, 0);
    }
}
