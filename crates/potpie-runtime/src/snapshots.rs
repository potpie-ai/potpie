//! Snapshots of a pot, and its reset.
//!
//! The rules are `SNP-1`, `SNP-2` and `DOC-6` to `DOC-8` in
//! `spec/rust-port/core-invariants.md`. The graph goes first, and the documents
//! follow at the revision where it landed.

use std::path::Path;

use potpie_core::claims::UtcMicros;
use potpie_core::document::{read_snapshot_files, snapshot_files};
use potpie_core::identity::sha256_hex;
use potpie_core::mutations::canonical_json_bytes;
use potpie_core::snapshot::normalize_snapshot_v2;
use potpie_protocol::requests::{ExportSnapshotRequest, ImportSnapshotRequest};
use potpie_protocol::results::{
    ExecutionMetadata, ExportSnapshotResult, ResetContextResult, SnapshotManifest,
};
use potpie_protocol::{BoundaryError, JsonMap, Timestamp};
use potpie_store_api::{
    AppliedMutation, ClaimQuery, Documents, Embedder, Fingerprint, GraphAnalytics, GraphInspection,
    GraphJournal, GraphMutationDoor, GraphSnapshot, MutationExecutionLookup, MutationId, PlanStore,
    PotId, ProvenanceContext, StoreError, VectorIndex,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::read::fields;
use crate::service::{now_utc_micros, store_to_proto, EngineRuntime};

const DOCUMENTS_VERSION: &str = "1";
const RESET: &str = "reset_pot";

fn invalid(message: impl Into<String>) -> BoundaryError {
    BoundaryError::domain("validation_error", message)
}

/// Whether the snapshot travels in the message, and not in a file of the host.
fn is_inline(version: i64) -> Result<bool, BoundaryError> {
    match version {
        1 => Ok(false),
        2 => Ok(true),
        other => {
            let message = format!("unsupported snapshot request version: {other}; use 1 or 2");
            Err(invalid(message))
        }
    }
}

fn file_error(action: &str, path: &str, error: impl std::fmt::Display) -> BoundaryError {
    let message = format!("cannot {action} the snapshot file {path:?}: {error}");
    BoundaryError::domain("snapshot_file_unavailable", message)
}

/// The documents of a snapshot, as they are in it.
#[derive(Deserialize)]
struct Archive {
    format_version: String,
    files: std::collections::BTreeMap<String, String>,
}

fn read_documents(archive: Value) -> Result<Documents, BoundaryError> {
    let archive: Archive = serde_json::from_value(archive)
        .map_err(|error| invalid(format!("snapshot resources: {error}")))?;
    if archive.format_version != DOCUMENTS_VERSION {
        return Err(invalid("unsupported resource snapshot format_version"));
    }
    read_snapshot_files(&archive.files).map_err(|error| store_to_proto(error.into()))
}

fn provenance(actor: &str, message: &str, now: UtcMicros) -> ProvenanceContext {
    ProvenanceContext {
        actor_user_id: Some(actor.to_owned()),
        message: Some(message.to_owned()),
        origin: Some(message.replace(' ', "_")),
        committed_at: Some(now),
        ..Default::default()
    }
}

impl<G, P, V, E> EngineRuntime<G, P, V, E>
where
    G: GraphMutationDoor
        + ClaimQuery
        + GraphInspection
        + GraphAnalytics
        + GraphSnapshot
        + GraphJournal
        + 'static,
    P: PlanStore + 'static,
    V: VectorIndex + 'static,
    E: Embedder + 'static,
{
    pub(crate) fn export_snapshot(
        &self,
        pot_id: &PotId,
        request: &ExportSnapshotRequest,
    ) -> Result<ExportSnapshotResult, BoundaryError> {
        let inline = is_inline(request.version)?;
        let destination = request.destination.trim();
        if inline && !destination.is_empty() {
            return Err(invalid(
                "a version 2 snapshot export takes no destination: the snapshot is returned as \
                 data and the caller writes the files",
            ));
        }
        if !inline && destination.is_empty() {
            return Err(invalid("destination is required"));
        }
        // A store without documents has none to leave out.
        let documents = match self.resources() {
            Some(store) if inline && request.include_resources => {
                Some(store.export(pot_id).map_err(store_to_proto)?)
            }
            _ => None,
        };
        let graph = self.graph().export_snapshot(pot_id);
        let graph = graph.map_err(store_to_proto)?;
        let mut answer = ExportSnapshotResult {
            pot_id: pot_id.0.clone(),
            location: destination.to_owned(),
            format_version: graph.format_version.clone(),
            entity_count: graph.entities.len() as i64,
            claim_count: graph.claims.len() as i64,
            metadata: JsonMap::new(),
            payload: None,
        };
        if !inline {
            let path = Path::new(destination);
            let bytes = serde_json::to_vec(&graph);
            let bytes = bytes.map_err(|error| file_error("write", destination, error))?;
            // A reader never sees half a file.
            let partial = path.with_extension("partial");
            std::fs::write(&partial, bytes)
                .and_then(|()| std::fs::rename(&partial, path))
                .map_err(|error| file_error("write", destination, error))?;
            return Ok(answer);
        }
        let Value::Object(mut payload) = json!(graph) else {
            unreachable!("a snapshot is an object");
        };
        if let Some(documents) = documents {
            answer
                .metadata
                .insert("documents".to_owned(), json!(documents.len()));
            let files = documents.values().flat_map(|one| snapshot_files(one));
            let files: serde_json::Map<_, _> =
                files.map(|(name, text)| (name, json!(text))).collect();
            let archive = json!({ "format_version": DOCUMENTS_VERSION, "files": files });
            payload.insert("resources".to_owned(), archive);
        }
        answer.payload = Some(payload);
        Ok(answer)
    }

    pub(crate) fn import_snapshot(
        &self,
        pot_id: &PotId,
        request: ImportSnapshotRequest,
        actor: &str,
    ) -> Result<SnapshotManifest, BoundaryError> {
        let source = request.source.trim();
        let mut payload = match is_inline(request.version)? {
            true if !source.is_empty() => {
                return Err(invalid(
                    "a version 2 snapshot import takes no source path: send the snapshot itself \
                     as 'payload'",
                ));
            }
            true if request.payload.is_empty() => {
                return Err(invalid(
                    "payload is required for a version 2 snapshot import",
                ));
            }
            true => request.payload,
            false if !request.payload.is_empty() => {
                return Err(invalid(
                    "a version 1 snapshot import reads 'source'; send the snapshot as 'payload' \
                     with version 2",
                ));
            }
            false if source.is_empty() => return Err(invalid("source is required")),
            false => {
                let bytes = std::fs::read(source);
                let bytes = bytes.map_err(|error| file_error("read", source, error))?;
                serde_json::from_slice(&bytes)
                    .map_err(|error| invalid(format!("the snapshot file is not JSON: {error}")))?
            }
        };
        let documents = payload
            .remove("resources")
            .map(read_documents)
            .transpose()?;
        let graph = normalize_snapshot_v2(&Value::Object(payload), pot_id.as_str())
            .map_err(|error| invalid(error.to_string()))?;
        let store = match &documents {
            Some(_) => Some(self.require_documents()?),
            None => None,
        };

        let mutation_id = request
            .mutation_id
            .map(|id| MutationId(id.as_str().to_owned()));
        let content = documents.as_ref().map(|documents| {
            let files = documents.values().map(|one| snapshot_files(one));
            files.collect::<Vec<_>>()
        });
        let content = canonical_json_bytes(&json!([graph, content]));
        let fingerprint = Fingerprint(format!("snapshot-import:{}", sha256_hex(&content)));
        let execution = mutation_id.as_ref().map(|id| (id, &fingerprint));
        let is_replay = match execution {
            Some((id, fingerprint)) => {
                let found = self.graph().lookup_execution(pot_id, id, fingerprint);
                let found = found.map_err(store_to_proto)?;
                matches!(found, MutationExecutionLookup::Found(_))
            }
            None => false,
        };
        if let (Some(store), Some(documents), false) = (store, &documents, is_replay) {
            // A conflict must leave the graph alone.
            store
                .check_publish(pot_id, documents)
                .map_err(store_to_proto)?;
        }
        let now = now_utc_micros();
        let revision = self.graph().current_version(pot_id);
        let landed = self.graph().import_snapshot(
            pot_id,
            &graph,
            revision.map_err(store_to_proto)?,
            execution,
            Some(&provenance(actor, "snapshot import", now)),
        );
        let landed = landed.map_err(store_to_proto)?;

        let mut warnings = Vec::new();
        if let (Some(store), Some(documents)) = (store, &documents) {
            store
                .publish(pot_id, documents, landed.revision)
                .map_err(store_to_proto)?;
            warnings.extend(self.embed_all(pot_id).detail);
        }
        if !is_replay {
            let claims = graph.claims.iter();
            let ids: Vec<_> = claims.filter_map(|one| one.record_id.clone()).collect();
            let made = self.graph().claims_by_id(pot_id, &ids);
            let indexed = made.and_then(|claims| self.index_claims(pot_id, &claims));
            if let Err(error) = indexed {
                warnings.push(format!("the claims have no vectors yet: {error}"));
            }
        }
        let mut metadata = fields([("warnings", json!(warnings))]);
        if let Some(documents) = &documents {
            metadata.insert("documents".to_owned(), json!(documents.len()));
        }
        if let Some(id) = &mutation_id {
            metadata.insert("mutation_id".to_owned(), json!(id));
        }
        Ok(SnapshotManifest {
            pot_id: pot_id.0.clone(),
            location: source.to_owned(),
            format_version: graph.format_version.clone(),
            entity_count: graph.entities.len() as i64,
            claim_count: graph.claims.len() as i64,
            metadata,
        })
    }

    pub(crate) fn reset_context(
        &self,
        pot_id: &PotId,
        mutation_id: Option<String>,
        actor: &str,
    ) -> Result<ResetContextResult, BoundaryError> {
        let mutation_id = mutation_id.filter(|id| !id.trim().is_empty());
        let id = mutation_id.clone().map(MutationId);
        let provenance = provenance(actor, "reset", now_utc_micros());
        let landed = self
            .graph()
            .reset_pot(pot_id, id.as_ref(), Some(&provenance));
        let landed = landed.map_err(store_to_proto)?;
        // A claim without a vector is embedded when it is next read.
        let cleared = self.vectors().clear_pot(pot_id);

        let mut answer = ResetContextResult {
            context_id: pot_id.0.clone(),
            reset: true,
            resources_purged: None,
            execution: self.execution(pot_id, &landed).map_err(store_to_proto)?,
            mutation_id,
            resources_status: "not_configured".to_owned(),
            detail: cleared.err().map(|error| error.to_string()),
        };
        if let Some(store) = self.resources() {
            // Also on a repeated call: it removes only what the reset meant.
            match store.purge(pot_id, landed.revision) {
                Ok(purged) => {
                    answer.resources_purged = Some(purged > 0);
                    "completed".clone_into(&mut answer.resources_status);
                }
                Err(error) => {
                    "failed".clone_into(&mut answer.resources_status);
                    let detail = format!(
                        "The graph is reset, but its documents are not purged: {error}. Reset \
                         again to finish."
                    );
                    answer.detail = Some(detail);
                }
            }
        }
        Ok(answer)
    }

    fn execution(
        &self,
        pot_id: &PotId,
        landed: &AppliedMutation,
    ) -> Result<Option<ExecutionMetadata>, StoreError> {
        let Some(commit_id) = &landed.result.commit_id else {
            return Ok(None);
        };
        let commit = self.graph().get_commit(pot_id, commit_id)?;
        let time = commit.map(|(header, _)| header.committed_at.0);
        Ok(Some(ExecutionMetadata {
            pot_id: pot_id.0.clone(),
            applied_at: time
                .and_then(Timestamp::from_utc_micros)
                .unwrap_or_else(Timestamp::now),
            version_before: landed.revision.0.saturating_sub(1) as i64,
            version_after: landed.revision.0 as i64,
            batch_fingerprint: RESET.to_owned(),
            request_fingerprint: None,
            affected_claim_record_ids: Vec::new(),
            schema_version: 2,
            fingerprint_version: 1,
        }))
    }
}
