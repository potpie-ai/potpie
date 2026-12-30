//! The `resource_*` operations: documents, their claims and their index.
//!
//! The rules are `DOC-1` to `DOC-10` in `spec/rust-port/core-invariants.md`. The
//! wire calls a document a resource.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use potpie_core::claims::{ClaimRow, UtcMicros};
use potpie_core::document::{
    check_slug, ChunkRef, DocumentError, Imported, Manifest, ResourceId, Section, Source,
    RESOURCE_PREFIX,
};
use potpie_core::identity::MAX_NAME_BYTES;
use potpie_core::mutations::{
    InvalidationOp, MutationActor, MutationBatch, ReviewMark, SemanticMutation,
    SemanticMutationRequest,
};
use potpie_core::ontology::GRAPH_CONTRACT_VERSION;
use potpie_core::protocol::requests::{
    ResourceGetRequest, ResourceImportRequest, ResourceIndexBuildRequest, ResourceListRequest,
};
use potpie_core::protocol::results::{
    Chunk, DocumentManifest, DrainReport, IndexReport, ResourceBatchResult, ResourceDeleteResult,
    ResourceImportResult, ResourceIndexRebuildResult, ResourceIndexStatus, ResourceListResult,
    ResourceReadOutcome, ResourceStoreStatus, SectionManifest,
};
use potpie_core::protocol::{BoundaryError, JsonMap};
use potpie_core::redaction::redact_text;
use potpie_store::{ClaimQueryFilter, Embedder, GraphStore, Indexed, PotId, Reader, StoreError};
use serde_json::{json, Value};

use crate::engine::{now_utc_micros, scope_restricted, store_to_proto, ResourceBackend, ScopedPot};
use crate::graph::ScopedGraph;
use crate::plans::{claim_keys, Ask, End, Written};
use crate::read::fields;

const MAX_IDS: usize = 128;
/// How many windows one pass over the pending ones embeds.
const EMBED_BUDGET: usize = 256;
const MAX_CHOICES: usize = 5;
const PROFILE: &str = "hybrid";
const SECTION_OF: &str = "SECTION_OF";

fn invalid(message: impl Into<String>) -> BoundaryError {
    BoundaryError::domain("validation_error", message)
}

fn refused(error: DocumentError) -> BoundaryError {
    store_to_proto(StoreError::Document(error))
}

fn document_key(doc: &str) -> String {
    format!("document:{doc}")
}

fn section_key(doc: &str, section: &str) -> String {
    format!("docsection:{doc}:{section}")
}

fn no_document(doc: &str) -> DocumentError {
    let message = format!("no document stored as {doc:?}");
    DocumentError::new("resource_not_found", message)
        .next_action("Check the active pot, then run potpie resource import to add it.")
}

fn required(doc: &str) -> Result<&str, BoundaryError> {
    let doc = doc.trim();
    if doc.is_empty() {
        return Err(invalid("doc is required"));
    }
    check_slug(doc, "document").map_err(refused)?;
    Ok(doc)
}

fn chunk_ref(chunk: &ChunkRef) -> potpie_core::protocol::results::ChunkRef {
    potpie_core::protocol::results::ChunkRef {
        seq: chunk.seq.into(),
        label: chunk.label.clone(),
        page: chunk.page,
        offset: chunk.offset,
    }
}

fn section_manifest(section: &Section, revision: Option<u32>) -> SectionManifest {
    SectionManifest {
        slug: section.slug.clone(),
        title: section.title.clone(),
        summary: section.summary.clone(),
        ordinal: section.ordinal,
        content_hash: section.content_hash.clone(),
        chunks: section.chunks.iter().map(chunk_ref).collect(),
        summary_pending: section.summary_pending,
        revision: revision.map(i64::from),
    }
}

fn document_manifest(pot_id: &PotId, imported: &Imported) -> DocumentManifest {
    let manifest = &imported.revision.manifest;
    let sections = manifest.sections.iter();
    DocumentManifest {
        pot_id: pot_id.0.clone(),
        doc: manifest.doc.clone(),
        revision: manifest.revision.into(),
        source_ref: manifest.source_ref.clone(),
        source_kind: manifest.source_kind.clone(),
        sections: sections.map(|one| section_manifest(one, None)).collect(),
        sections_added: imported.added.clone(),
        sections_kept: imported.kept.clone(),
        sections_removed: imported.removed.clone(),
        warnings: imported.warnings.clone(),
        pending_review_refs: manifest.pending_review_refs.clone(),
        pending_review_sections: manifest.pending_review_sections.clone(),
        pending_review_reason: manifest.pending_review_reason.clone(),
    }
}

fn index_report(doc: String, sections: usize, indexed: &Indexed) -> IndexReport {
    IndexReport {
        doc,
        profile: PROFILE.to_owned(),
        sections: sections as i64,
        chunks: indexed.chunks as i64,
        windows: indexed.windows as i64,
        pending_embeddings: indexed.pending as i64,
        removed_chunks: indexed.removed_chunks as i64,
        detail: None,
    }
}

/// What an import says in the graph, before the claims that it ends.
fn import_operations(manifest: &Manifest) -> Vec<SemanticMutation> {
    let doc = &manifest.doc;
    let document = json!({ "key": document_key(doc), "type": "Document" });
    let titles = manifest.sections.iter().map(|one| one.title.as_str());
    let titles: Vec<_> = titles.filter(|title| !title.is_empty()).collect();
    let kind = manifest.source_kind.iter().map(|kind| format!(" ({kind})"));
    let sections = match titles.is_empty() {
        true => format!("{} section(s)", manifest.sections.len()),
        false => format!("sections: {}", titles.join(", ")),
    };
    let about = format!("Document '{doc}'{}: {sections}", kind.collect::<String>());
    let mut whole = document.clone();
    whole["name"] = json!(doc);
    whole["description"] = json!(about);
    whole["properties"] = json!({
        "revision": manifest.revision,
        "source_ref": manifest.source_ref,
        "source_kind": manifest.source_kind,
        "section_count": manifest.sections.len(),
        "is_stored": true,
    });
    let upsert = json!({ "op": "upsert_entity", "subgraph": "knowledge", "subject": whole });

    let claims = manifest.sections.iter().map(|section| {
        let chunks = section.chunks.iter();
        let evidence: Vec<_> = chunks
            .map(|chunk| json!({ "source_ref": manifest.id(section, chunk).to_string() }))
            .collect();
        let title = Some(&section.title).filter(|title| !title.is_empty());
        let title = title.unwrap_or(&section.slug);
        // A search finds the section by this text.
        let about = match section.summary.trim() {
            "" => format!("{doc} · {title}"),
            summary => format!("{doc} · {title}: {summary}"),
        };
        json!({
            "op": "assert_claim",
            "subgraph": "knowledge",
            "predicate": SECTION_OF,
            "truth": if evidence.is_empty() { "agent_claim" } else { "source_observation" },
            "subject": {
                "key": section_key(doc, &section.slug),
                "type": "DocumentSection",
                "name": title,
                "description": about,
                "summary": section.summary,
                "properties": {
                    "title": section.title,
                    "ordinal": section.ordinal,
                    "chunk_count": section.chunks.len(),
                    "content_hash": section.content_hash,
                    "revision": manifest.revision,
                    "summary_pending": section.summary_pending,
                },
            },
            "object": document,
            "evidence": evidence,
            "description": about,
        })
    });
    let discriminators = manifest.sections.iter();
    let discriminators =
        discriminators.map(|one| Some(format!("resource-section:{doc}:{}", one.slug)));
    std::iter::once((upsert, None))
        .chain(claims.zip(discriminators))
        .map(|(operation, discriminator)| SemanticMutation {
            discriminator,
            ..parsed(operation)
        })
        .collect()
}

fn parsed(operation: Value) -> SemanticMutation {
    serde_json::from_value(operation).expect("the engine writes its own operations correctly")
}

fn request(
    pot_id: &PotId,
    operations: Vec<SemanticMutation>,
    key: String,
    by: &str,
) -> SemanticMutationRequest {
    SemanticMutationRequest {
        pot_id: pot_id.0.clone(),
        graph_contract_version: Some(GRAPH_CONTRACT_VERSION.to_owned()),
        operations,
        idempotency_key: Some(key),
        created_by: MutationActor {
            surface: Some("cli".to_owned()),
            harness: Some(by.to_owned()),
            user: None,
        },
        // Someone asked for this very write.
        approved_by: Some(by.to_owned()),
        expected_subgraph_versions: BTreeMap::new(),
    }
}

/// The claims that a write about a document ends and marks.
struct Cleanup<'a> {
    graph: &'a dyn GraphStore,
    /// Sees the whole pot: a document takes all of its structure with it.
    reader: Reader,
    doc: &'a str,
    /// The sections that the document has now.
    stays: BTreeSet<String>,
    review: Option<Review<'a>>,
}

/// The sections whose claims need a second look (`DOC-5`).
struct Review<'a> {
    sections: Vec<&'a str>,
    refs: Vec<String>,
    reason: String,
}

impl Cleanup<'_> {
    /// The claims that have not ended at `now`, also those that have not begun.
    fn open(
        &self,
        now: UtcMicros,
        narrow: impl Fn(&mut ClaimQueryFilter),
    ) -> Result<Vec<ClaimRow>, StoreError> {
        let mut filter = ClaimQueryFilter {
            include_invalidated: true,
            ..Default::default()
        };
        narrow(&mut filter);
        let mut claims = self.graph.find_claims(&self.reader, &filter)?;
        claims.retain(|claim| claim.interval.end().is_none_or(|end| end > now));
        Ok(claims)
    }

    /// Adds to `change` the end of the structure that the store had before, and
    /// of every claim about a section that is gone.
    fn add_to(&self, change: &mut MutationBatch, now: UtcMicros) -> Result<(), StoreError> {
        let mut ended = self.open(now, |filter| {
            filter.predicates = vec![SECTION_OF.to_owned()];
            filter.object_keys = vec![document_key(self.doc)];
        })?;
        let sections = ended.iter().map(|claim| claim.subject_key.clone());
        let gone: BTreeSet<_> = sections.filter(|key| !self.stays.contains(key)).collect();
        if !gone.is_empty() {
            let gone: Vec<_> = gone.into_iter().collect();
            ended.extend(self.open(now, |filter| filter.subject_keys.clone_from(&gone))?);
            ended.extend(self.open(now, |filter| filter.object_keys.clone_from(&gone))?);
        }
        // A claim about the future cannot end before it starts.
        ended.retain(|one| one.interval.valid_at.is_none_or(|start| start < now));
        let ended: BTreeSet<_> = ended.into_iter().map(|claim| claim.record_id).collect();

        if let Some(review) = &self.review {
            let cited = self.open(now, |_| {})?.into_iter().filter(|claim| {
                claim.predicate != SECTION_OF
                    && !ended.contains(&claim.record_id)
                    && review.is_cited_by(claim, self.doc)
            });
            change.reviews.extend(cited.map(|claim| ReviewMark {
                record_id: claim.record_id,
                claim_key: claim.claim_key,
                reason: review.reason.clone(),
                refs: review.refs.clone(),
            }));
        }
        if !ended.is_empty() {
            change.invalidations.push(InvalidationOp {
                reason: format!("document '{}' has another structure", self.doc),
                valid_to: now,
                target_claim_record_ids: ended.into_iter().collect(),
                ..Default::default()
            });
        }
        Ok(())
    }
}

impl Review<'_> {
    fn is_cited_by(&self, claim: &ClaimRow, doc: &str) -> bool {
        let evidence = claim.evidence.iter();
        let evidence = evidence.filter_map(|one| one.get("source_ref")?.as_str());
        let mut refs = claim.source_refs.iter().map(String::as_str).chain(evidence);
        refs.any(|cited| {
            let path = cited.strip_prefix(RESOURCE_PREFIX);
            let path = path.and_then(|path| path.strip_prefix(doc)?.strip_prefix('/'));
            let section = path.and_then(|path| path.split('/').next());
            section.is_some_and(|section| self.sections.contains(&section))
        })
    }
}

/// How the graph half of a call went.
struct GraphHalf {
    result: potpie_core::protocol::results::SemanticMutationResult,
    marked: Vec<String>,
    errors: Vec<String>,
    /// The claims that this or an earlier attempt made.
    keys: Vec<String>,
    had_landed: bool,
}

impl ScopedPot {
    pub(crate) fn require_documents(&self) -> Result<&dyn ResourceBackend, BoundaryError> {
        self.stores().resources.as_deref().ok_or_else(|| {
            BoundaryError::domain(
                "not_implemented",
                "this runtime does not compose a document resource store",
            )
            .next_action("run against the local Potpie runtime, which composes one")
        })
    }

    /// Writes the graph half of a call about a document.
    fn write_structure(
        &self,
        actor: &str,
        request: SemanticMutationRequest,
        cleanup: &Cleanup<'_>,
    ) -> Result<GraphHalf, BoundaryError> {
        let settle = |change: &mut MutationBatch, now| cleanup.add_to(change, now);
        let message = request.created_by.harness.clone().unwrap_or_default();
        let ask = Ask {
            request,
            ttl_seconds: None,
            actor,
            message: &message,
            settle: Some(&settle),
        };
        let written = self.write(&ask)?;
        let (mut marked, mut keys, mut had_landed) = (Vec::new(), Vec::new(), false);
        if let Written::Ended(commit) = &written {
            if let End::Landed { before } = commit.end {
                let reviews = commit.change.reviews.iter();
                let ids: Vec<_> = reviews.map(|mark| mark.record_id.clone()).collect();
                marked = self.seen_keys(&ids)?;
                keys = claim_keys(&commit.change);
                had_landed = before;
            }
        }
        let mut result = self.writes().mutated(&ask.request.operations, written);
        result.review_required_claim_keys.clone_from(&marked);
        let failed = !result.ok && cleanup.review.is_some();
        let errors = failed.then(|| result.detail.clone().unwrap_or_default());
        Ok(GraphHalf {
            result,
            marked,
            errors: errors.into_iter().collect(),
            keys,
            had_landed,
        })
    }

    /// The keys of those claims that the reader sees.
    fn seen_keys(&self, record_ids: &[String]) -> Result<Vec<String>, BoundaryError> {
        let claims = self.graph().claims_by_id(self.seen().reader, record_ids);
        let claims = claims.map_err(store_to_proto)?.into_iter();
        Ok(claims.map(|claim| claim.claim_key).collect())
    }

    /// Which of these claims are not open.
    fn not_open(&self, doc: &str, keys: &[String]) -> Result<Vec<String>, BoundaryError> {
        let sections = ClaimQueryFilter {
            predicates: vec![SECTION_OF.to_owned()],
            object_keys: vec![document_key(doc)],
            ..Default::default()
        };
        let whole = Reader::whole(self.pot_id());
        let open = self.graph().find_claims(&whole, &sections);
        let open: BTreeSet<_> = open
            .map_err(store_to_proto)?
            .into_iter()
            .map(|claim| claim.claim_key)
            .collect();
        let missing = keys.iter().filter(|key| !open.contains(*key));
        Ok(missing.cloned().collect())
    }

    pub(crate) fn import_document(
        &self,
        request_in: ResourceImportRequest,
        actor: &str,
    ) -> Result<ResourceImportResult, BoundaryError> {
        let store = self.require_documents()?;
        let doc = required(&request_in.doc)?;
        let source = Source::read(&request_in.files, request_in.allow_degraded);
        let mut source = source.map_err(refused)?;
        // The graph gets an entity for the document and for each section, and
        // no store holds a longer name (`MUT-9`). Nothing is stored for one.
        let keys = source.sections.iter();
        let mut keys = keys.map(|one| section_key(doc, &one.slug));
        let long = |key: &String| key.len() > MAX_NAME_BYTES;
        if let Some(key) = keys.find(long).or(Some(document_key(doc)).filter(long)) {
            let message = format!(
                "the graph key {key:?} has {} bytes; a name has at most {MAX_NAME_BYTES}",
                key.len()
            );
            let error = DocumentError::new("name_too_long", message);
            return Err(refused(error.next_action(
                "Use a shorter name for the document or its section.",
            )));
        }
        let seen = self.seen().seen_documents(vec![doc.to_owned()]);
        if seen.map_err(store_to_proto)?.is_empty() {
            let stored = store.manifest(self.pot_id(), doc, None);
            if stored.map_err(store_to_proto)?.is_some() {
                let message = "a document with this name exists, and this caller cannot read it";
                return Err(scope_restricted(message));
            }
        }
        let named = |text: Option<String>| text.filter(|text| !text.trim().is_empty());
        source.source_ref = named(request_in.source_ref).or(source.source_ref);
        source.source_kind = named(request_in.source_kind).or(source.source_kind);

        let at = self
            .graph()
            .current_version(self.pot_id())
            .map_err(store_to_proto)?;
        let (imported, indexed) = store
            .import(self.pot_id(), doc, source, at)
            .map_err(store_to_proto)?;
        let manifest = &imported.revision.manifest;
        let mut index = index_report(doc.to_owned(), manifest.sections.len(), &indexed);
        let embedded = self.embed_all();
        index.pending_embeddings = embedded.remaining;
        index.detail = embedded.detail;

        let stays = manifest.sections.iter();
        let stays = stays.map(|one| section_key(doc, &one.slug)).collect();
        let pending = manifest.pending_review_reason.clone();
        let cleanup = Cleanup {
            graph: self.graph(),
            reader: Reader::whole(self.pot_id()),
            doc,
            stays,
            review: pending.map(|reason| Review {
                sections: manifest
                    .pending_review_sections
                    .iter()
                    .map(String::as_str)
                    .collect(),
                refs: manifest.pending_review_refs.clone(),
                reason,
            }),
        };
        let key = format!("resource-import:{doc}:{}", manifest.revision);
        let ask = |key| {
            request(
                self.pot_id(),
                import_operations(manifest),
                key,
                "resource_import",
            )
        };
        let mut graph = self.write_structure(actor, ask(key.clone()), &cleanup)?;
        let mut missing = self.not_open(doc, &graph.keys)?;
        if graph.had_landed && !missing.is_empty() {
            // Something ended the claims since, such as a retraction.
            graph = self.write_structure(actor, ask(format!("{key}@{}", at.0)), &cleanup)?;
            missing = self.not_open(doc, &graph.keys)?;
        }

        let mut shown = document_manifest(self.pot_id(), &imported);
        if graph.result.ok && cleanup.review.is_some() {
            store
                .reviewed(self.pot_id(), doc, manifest.revision)
                .map_err(store_to_proto)?;
            shown.pending_review_refs.clear();
            shown.pending_review_sections.clear();
            shown.pending_review_reason = None;
        }
        let mut about: Vec<_> = cleanup.stays.iter().cloned().collect();
        about.push(document_key(doc));
        let scopes = self.seen().find_claims(&ClaimQueryFilter {
            predicates: vec!["DOCUMENTS".to_owned()],
            subject_keys: about,
            active_at: Some(now_utc_micros()),
            ..Default::default()
        })?;
        Ok(ResourceImportResult {
            manifest: shown,
            graph: Some(graph.result),
            missing_claim_keys: missing,
            scope_claim_count: Some(scopes.len() as i64),
            index: Some(index),
            review_required_claim_keys: graph.marked,
            review_marker_errors: graph.errors,
        })
    }

    pub(crate) fn delete_document(
        &self,
        doc: &str,
        actor: &str,
    ) -> Result<ResourceDeleteResult, BoundaryError> {
        let store = self.require_documents()?;
        let doc = required(doc)?;
        let manifest = seen_manifest(&self.seen(), store, doc, None).map_err(store_to_proto)?;
        let Some(manifest) = manifest else {
            return Ok(ResourceDeleteResult {
                removed: false,
                graph: None,
                review_required_claim_keys: Vec::new(),
                review_marker_errors: Vec::new(),
            });
        };
        let mut sections: Vec<_> = manifest.sections.iter().map(|one| &*one.slug).collect();
        // An import that stopped halfway can have left some more.
        sections.extend(manifest.pending_review_sections.iter().map(String::as_str));
        let chunks = manifest
            .sections
            .iter()
            .flat_map(|one| one.chunks.iter().map(move |chunk| (one, chunk)));
        let mut refs = manifest.pending_review_refs.clone();
        refs.extend(chunks.map(|(section, chunk)| manifest.id(section, chunk).to_string()));
        let cleanup = Cleanup {
            graph: self.graph(),
            reader: Reader::whole(self.pot_id()),
            doc,
            stays: BTreeSet::new(),
            review: Some(Review {
                sections,
                refs,
                reason: format!("document '{doc}' was deleted"),
            }),
        };
        let gone = parsed(json!({
            "op": "upsert_entity",
            "subgraph": "knowledge",
            "subject": {
                "key": document_key(doc),
                "type": "Document",
                "properties": { "is_stored": false, "section_count": 0 },
            },
        }));
        let key = format!("resource-delete:{doc}:{}", manifest.revision);
        let ask = request(self.pot_id(), vec![gone], key, "resource_rm");
        let graph = self.write_structure(actor, ask, &cleanup)?;
        let removed = graph.result.ok && {
            let at = self.graph().current_version(self.pot_id());
            let at = at.map_err(store_to_proto)?;
            store
                .remove(self.pot_id(), doc, at)
                .map_err(store_to_proto)?
        };
        Ok(ResourceDeleteResult {
            removed,
            graph: Some(graph.result),
            review_required_claim_keys: graph.marked,
            review_marker_errors: graph.errors,
        })
    }

    pub(crate) fn list_sections(
        &self,
        request: &ResourceListRequest,
    ) -> Result<ResourceListResult, BoundaryError> {
        let store = self.require_documents()?;
        let doc = required(&request.doc)?;
        let manifest = seen_manifest(&self.seen(), store, doc, None).map_err(store_to_proto)?;
        let manifest = manifest.ok_or_else(|| refused(no_document(doc)))?;
        let sections = match &request.section {
            None => manifest.sections.iter().collect(),
            Some(wanted) => {
                check_slug(wanted, "section").map_err(refused)?;
                let found = manifest.section(wanted).ok_or_else(|| {
                    let message = format!("document {doc:?} has no section {wanted:?}");
                    let next = format!("Run potpie resource list --doc {doc} to see its sections.");
                    refused(DocumentError::new("resource_not_found", message).next_action(next))
                })?;
                vec![found]
            }
        };
        let sections = sections.into_iter();
        Ok(ResourceListResult {
            doc: doc.to_owned(),
            sections: sections
                .map(|one| section_manifest(one, Some(manifest.revision)))
                .collect(),
        })
    }

    pub(crate) fn get_chunks(
        &self,
        request: &ResourceGetRequest,
    ) -> Result<ResourceBatchResult, BoundaryError> {
        let store = self.require_documents()?;
        let ids = &request.resource_ids;
        if ids.is_empty() {
            return Err(invalid("resource_ids is required"));
        }
        if ids.len() > MAX_IDS {
            let message = format!(
                "Resource batches support at most {MAX_IDS} ids; received {}. No chunks were read.",
                ids.len()
            );
            let next = format!("Split the original ids into batches of at most {MAX_IDS}.");
            let error = DocumentError::new("resource_batch_too_large", message);
            return Err(refused(error.next_action(next)));
        }
        let mut manifests = Manifests {
            store,
            seen: self.seen(),
            read: BTreeMap::new(),
        };
        // Each chunk once, in the order that the IDs ask for it.
        let mut wanted: Vec<(ResourceId, Chunk)> = Vec::new();
        let mut outcomes = Vec::with_capacity(ids.len());
        for asked in ids {
            let mut outcome = ResourceReadOutcome {
                resource_id: asked.clone(),
                status: "success".to_owned(),
                chunk_ids: Vec::new(),
                errors: Vec::new(),
            };
            match manifests.find(asked) {
                Ok(found) => {
                    for (id, chunk) in found.chunks(request.with_neighbors) {
                        outcome.chunk_ids.push(id.to_string());
                        if wanted.iter().all(|(one, _)| *one != id) {
                            wanted.push((id, chunk));
                        }
                    }
                }
                Err(Missed::Refused(error)) => {
                    "error".clone_into(&mut outcome.status);
                    outcome.errors.push(read_error(self.pot_id(), asked, error));
                }
                Err(Missed::Failed(error)) => return Err(store_to_proto(error)),
            }
            outcomes.push(outcome);
        }

        let ids: Vec<_> = wanted.iter().map(|(id, _)| id.clone()).collect();
        let texts = store.texts(self.pot_id(), &ids).map_err(store_to_proto)?;
        let failed = outcomes.iter().any(|one| !one.errors.is_empty());
        let mut chunks = Vec::with_capacity(wanted.len());
        for ((id, mut chunk), text) in wanted.into_iter().zip(texts) {
            let text = text.ok_or_else(|| {
                let message = format!("the text of {id} is missing");
                store_to_proto(StoreError::Internal(message))
            })?;
            chunk.text = redact_text(&text).unwrap_or(text);
            chunk.chars = chunk.text.chars().count() as i64;
            if failed {
                // The outcomes name the chunks by these IDs.
                chunk.resource_id = id.to_string();
            }
            chunks.push(chunk);
        }
        let status = match (failed, chunks.is_empty()) {
            (false, _) => "success",
            (true, false) => "partial",
            (true, true) => "error",
        };
        Ok(ResourceBatchResult {
            chunks,
            outcomes: if failed { outcomes } else { Vec::new() },
            status: status.to_owned(),
        })
    }

    pub(crate) fn store_status(&self) -> Result<ResourceStoreStatus, BoundaryError> {
        let store = self.require_documents()?;
        let location = store.location();
        let kind = if location.is_some() {
            "local"
        } else {
            "memory"
        };
        let documents = store.documents(self.pot_id());
        let documents = documents.and_then(|documents| self.seen().seen_documents(documents));
        Ok(ResourceStoreStatus {
            kind: kind.to_owned(),
            ready: documents.is_ok(),
            location,
            detail: documents.as_ref().err().map(ToString::to_string),
            documents: documents.ok().map(|documents| documents.len() as i64),
        })
    }

    pub(crate) fn index_status(&self) -> Result<ResourceIndexStatus, BoundaryError> {
        let store = self.require_documents()?;
        let found = store.resource_index_status(self.pot_id());
        let detail = found.as_ref().err().map(ToString::to_string);
        let ready = found.is_ok();
        let found = found.unwrap_or_default();
        let embeds = self.embedder();
        let mut capabilities = vec!["lexical", "snippets", "incremental"];
        if embeds.is_some() {
            capabilities.splice(1..1, ["semantic", "hybrid"]);
        }
        let match_mode = match (ready, embeds) {
            (false, _) => "disabled",
            (true, Some(_)) => "hybrid",
            (true, None) => "lexical",
        };
        let (embedder, dimensions) = found.embedder.unzip();
        Ok(ResourceIndexStatus {
            profile: PROFILE.to_owned(),
            ready,
            capabilities: capabilities.into_iter().map(str::to_owned).collect(),
            match_mode: match_mode.to_owned(),
            documents: found.documents as i64,
            chunks: found.chunks as i64,
            windows: found.windows as i64,
            pending_embeddings: found.pending as i64,
            embedder: embedder.or_else(|| embeds.map(|one| one.embedder_id().to_owned())),
            dimensions: dimensions
                .or_else(|| embeds.map(Embedder::dimensions))
                .map(|dimensions| dimensions as i64),
            location: store.location(),
            replica: None,
            shared_store: false,
            detail,
        })
    }

    pub(crate) fn build_index(
        &self,
        request: &ResourceIndexBuildRequest,
    ) -> Result<DrainReport, BoundaryError> {
        if request.doc.as_deref().is_some_and(|doc| !doc.is_empty()) {
            self.make_index(request.doc.as_deref())?;
        }
        Ok(match request.wait {
            true => self.embed_all(),
            false => self.embed(EMBED_BUDGET),
        })
    }

    /// Makes the index again. The vectors follow with `resource index build`.
    pub(crate) fn rebuild_index(
        &self,
        doc: Option<&str>,
    ) -> Result<ResourceIndexRebuildResult, BoundaryError> {
        let mut reports = self.make_index(doc)?;
        let left = self.embed_all();
        for report in &mut reports {
            report.detail.clone_from(&left.detail);
            if left.remaining == 0 {
                report.pending_embeddings = 0;
            }
        }
        Ok(ResourceIndexRebuildResult { reports })
    }

    fn make_index(&self, doc: Option<&str>) -> Result<Vec<IndexReport>, BoundaryError> {
        let store = self.require_documents()?;
        let doc = doc.map(str::trim).filter(|doc| !doc.is_empty());
        let rebuilt = store.rebuild_resource_index(self.pot_id(), doc);
        let rebuilt = rebuilt.map_err(store_to_proto)?;
        if let (Some(doc), true) = (doc, rebuilt.is_empty()) {
            return Err(refused(no_document(doc)));
        }
        let mut reports = Vec::with_capacity(rebuilt.len());
        for (doc, indexed) in rebuilt {
            let manifest = store
                .manifest(self.pot_id(), &doc, None)
                .map_err(store_to_proto)?;
            let sections = manifest.map_or(0, |manifest| manifest.sections.len());
            reports.push(index_report(doc, sections, &indexed));
        }
        Ok(reports)
    }

    pub(crate) fn embed_all(&self) -> DrainReport {
        self.embed(usize::MAX)
    }

    /// Embeds pending windows. A failure is part of the report, because the
    /// texts and the word index do not need the vectors (`DOC-9`).
    fn embed(&self, budget: usize) -> DrainReport {
        let started = Instant::now();
        let mut report = DrainReport {
            profile: PROFILE.to_owned(),
            embedded: 0,
            remaining: 0,
            batches: 0,
            elapsed_ms: 0,
            detail: None,
            processed: 0,
        };
        let Some(store) = self.stores().resources.as_deref() else {
            return report;
        };
        let Some(embedder) = self.embedder() else {
            let status = store.resource_index_status(self.pot_id());
            report.remaining = status.map_or(0, |status| status.pending as i64);
            report.detail = Some("no embedder is configured, so search matches words only".into());
            return report;
        };
        while (report.embedded as usize) < budget {
            let left = budget - report.embedded as usize;
            match store.embed_pending(self.pot_id(), embedder, left.min(EMBED_BUDGET)) {
                Ok((embedded, remaining)) => {
                    report.embedded += embedded as i64;
                    report.remaining = remaining as i64;
                    report.batches += i64::from(embedded > 0);
                    if embedded == 0 || remaining == 0 {
                        break;
                    }
                }
                Err(error) => {
                    let status = store.resource_index_status(self.pot_id());
                    report.remaining = status.map_or(0, |status| status.pending as i64);
                    report.detail = Some(format!("embedding stopped: {error}"));
                    break;
                }
            }
        }
        report.processed = report.embedded;
        report.elapsed_ms = i64::try_from(started.elapsed().as_millis()).unwrap_or(i64::MAX);
        report
    }
}

/// A manifest, if the reader sees its document (`VIS-5`).
fn seen_manifest(
    seen: &ScopedGraph<'_>,
    store: &dyn ResourceBackend,
    doc: &str,
    revision: Option<u32>,
) -> Result<Option<Manifest>, StoreError> {
    if seen.seen_documents(vec![doc.to_owned()])?.is_empty() {
        return Ok(None);
    }
    store.manifest(seen.pot_id(), doc, revision)
}

/// The manifests that a batch of reads needs, each read once.
struct Manifests<'a> {
    store: &'a dyn ResourceBackend,
    seen: ScopedGraph<'a>,
    read: BTreeMap<(String, Option<u32>), Option<Manifest>>,
}

enum Missed {
    Refused(DocumentError),
    Failed(StoreError),
}

impl From<DocumentError> for Missed {
    fn from(error: DocumentError) -> Self {
        Self::Refused(error)
    }
}

/// A chunk in the manifest of its revision.
struct FoundChunk<'a> {
    asked: ResourceId,
    manifest: &'a Manifest,
    section: &'a Section,
    place: usize,
}

impl Manifests<'_> {
    fn load(&mut self, doc: &str, revision: Option<u32>) -> Result<(), Missed> {
        let key = (doc.to_owned(), revision);
        if !self.read.contains_key(&key) {
            let found = seen_manifest(&self.seen, self.store, doc, revision);
            self.read.insert(key, found.map_err(Missed::Failed)?);
        }
        Ok(())
    }

    fn find(&mut self, text: &str) -> Result<FoundChunk<'_>, Missed> {
        let asked = ResourceId::parse(text)?;
        self.load(&asked.doc, asked.revision)?;
        self.load(&asked.doc, None)?;
        let get = |revision| self.read[&(asked.doc.clone(), revision)].as_ref();
        let none = || {
            let message = format!("no chunk stored for {text}");
            let error = DocumentError::new("resource_not_found", message);
            match get(None) {
                Some(current) => error.detail(choices(current, &asked)),
                None => error,
            }
        };
        let manifest = get(asked.revision).ok_or_else(none)?;
        // `DOC-1`.
        if asked.revision.is_none() && manifest.revision > 1 {
            let message = format!(
                "unversioned resource id is ambiguous after {:?} changed: {text}",
                asked.doc
            );
            let error = DocumentError::new("resource_revision_ambiguous", message);
            return Err(error.detail(choices(manifest, &asked)).into());
        }
        let section = manifest.section(&asked.section).ok_or_else(none)?;
        let mut places = section.chunks.iter();
        let place = places.position(|chunk| chunk.seq == asked.seq);
        let place = place.ok_or_else(none)?;
        Ok(FoundChunk {
            asked,
            manifest,
            section,
            place,
        })
    }
}

impl FoundChunk<'_> {
    /// The chunk, and one on each side of it, without their texts.
    fn chunks(&self, with_neighbors: bool) -> Vec<(ResourceId, Chunk)> {
        let reach = usize::from(with_neighbors);
        let last = (self.place + reach + 1).min(self.section.chunks.len());
        let chunks = &self.section.chunks[self.place.saturating_sub(reach)..last];
        let manifest = self.manifest;
        let all = chunks.iter().map(|chunk| {
            let id = manifest.id(self.section, chunk);
            // An answer without a failure uses the form that was asked for.
            let shown = ResourceId {
                revision: self.asked.revision,
                ..id.clone()
            };
            let chunk = Chunk {
                resource_id: shown.to_string(),
                doc: manifest.doc.clone(),
                section: self.section.slug.clone(),
                seq: chunk.seq.into(),
                text: String::new(),
                chars: 0,
                revision: manifest.revision.into(),
                source_ref: manifest.source_ref.clone(),
                page: chunk.page,
                offset: chunk.offset,
            };
            (id, chunk)
        });
        all.collect()
    }
}

/// Some chunks of the current revision that the caller may have meant.
fn choices(manifest: &Manifest, asked: &ResourceId) -> Value {
    let sections = manifest.sections.iter();
    let of = |section: &Section| section.slug == asked.section;
    let has_section = manifest.section(&asked.section).is_some();
    let chunks = sections
        .filter(|section| !has_section || of(section))
        .flat_map(|section| section.chunks.iter().map(move |chunk| (section, chunk)));
    let candidates = chunks.take(MAX_CHOICES).map(|(section, chunk)| {
        json!({
            "resource_id": manifest.id(section, chunk).to_string(),
            "section": section.slug,
            "revision": manifest.revision,
            "label": chunk.label,
        })
    });
    json!({
        "candidates": candidates.collect::<Vec<_>>(),
        "requested_revision": asked.revision,
        "candidate_status": "choices_only",
        "revision_substituted": false,
    })
}

fn read_error(pot_id: &PotId, asked: &str, error: DocumentError) -> JsonMap {
    let pot = pot_id.as_str();
    let mut detail = error.detail;
    let candidates = detail
        .as_mut()
        .and_then(|detail| detail.get_mut("candidates"));
    for candidate in candidates
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        let id = candidate["resource_id"].as_str().unwrap_or_default();
        let command = format!("potpie resource get {id} --pot {pot}");
        candidate["fetch_command"] = json!(command);
    }
    let next = match ResourceId::parse(asked) {
        Ok(id) => format!("potpie resource list --doc {} --pot {pot}", id.doc),
        Err(_) => "Use a potpie://res/<doc>/<section>/<seq>@revN id.".to_owned(),
    };
    fields([
        ("resource_id", json!(asked)),
        ("code", json!(error.code)),
        ("message", json!(error.message)),
        ("detail", json!(detail)),
        ("recommended_next_action", json!(next)),
    ])
}

#[cfg(test)]
mod tests {
    use potpie_core::protocol::requests::ExportSnapshotRequest;
    use potpie_core::protocol::{OperationResult, Payload};

    use super::*;
    use crate::engine::memory_pot;

    /// Imports a document whose sections have one chunk each.
    fn import(runtime: &ScopedPot, sections: &[(&str, &str)]) -> ResourceImportResult {
        let rows = sections.iter().map(|(slug, _)| {
            json!({
                "slug": slug, "title": slug, "summary": format!("about {slug}"),
                "chunks": [{ "seq": 0, "label": "All" }],
            })
        });
        let meta = json!({ "sections": rows.collect::<Vec<_>>() });
        let mut files = BTreeMap::from([("meta.json".to_owned(), meta.to_string())]);
        files.extend(
            sections
                .iter()
                .map(|(slug, text)| (format!("{slug}/0000.txt"), (*text).to_owned())),
        );
        let request = ResourceImportRequest {
            doc: "guide".to_owned(),
            files,
            ..Default::default()
        };
        let result = runtime.import_document(request, "test").unwrap();
        let graph = result.graph.as_ref().unwrap();
        assert!(graph.ok, "{graph:?}");
        assert_eq!(result.missing_claim_keys, [""; 0]);
        result
    }

    /// `MUT-9`: the graph holds no name over 511 bytes, so a document that
    /// needs one is refused before its text is stored.
    #[test]
    fn a_document_with_a_name_too_long_for_the_graph_stores_nothing() {
        let runtime = memory_pot();
        let doc = "a".repeat(505);
        let section = json!({ "slug": "body", "title": "Body", "summary": "all of it",
            "chunks": [{ "seq": 0, "label": "All" }] });
        let files = BTreeMap::from([
            (
                "meta.json".to_owned(),
                json!({ "sections": [section] }).to_string(),
            ),
            ("body/0000.txt".to_owned(), "the text".to_owned()),
        ]);
        let request = ResourceImportRequest {
            doc: doc.clone(),
            files,
            ..Default::default()
        };
        let refused = runtime.import_document(request, "test").unwrap_err();
        assert_eq!(refused.code, "name_too_long", "{refused:?}");
        let documents = runtime.require_documents().unwrap();
        let stored = documents.manifest(runtime.pot_id(), &doc, None).unwrap();
        assert!(stored.is_none());
    }

    /// Writes a claim that cites a chunk, and returns its key.
    fn cite(runtime: &ScopedPot, service: &str, chunk: &str) -> String {
        cite_between(runtime, service, chunk, None, None)
    }

    fn cite_between(
        runtime: &ScopedPot,
        service: &str,
        chunk: &str,
        from: Option<&str>,
        until: Option<&str>,
    ) -> String {
        let mutation = json!({
            "valid_from": from,
            "valid_until": until,
            "op": "link_entities",
            "subject": format!("service:{service}"),
            "predicate": "DEPENDS_ON",
            "object": "service:db",
            "truth": "source_observation",
            "evidence": [{ "source_ref": chunk }],
            "description": format!("{service} calls the database"),
        });
        let request = serde_json::from_value(json!({ "mutation": mutation })).unwrap();
        let answer = runtime.execute(Payload::Mutate(request));
        let Ok(OperationResult::Mutate(result)) = answer else {
            panic!("the write failed");
        };
        assert!(result.ok, "{result:?}");
        result.claim_keys[0].clone()
    }

    fn open_sections(runtime: &ScopedPot) -> Vec<String> {
        let filter = ClaimQueryFilter {
            predicates: vec![SECTION_OF.to_owned()],
            ..Default::default()
        };
        let claims = runtime.seen().find_claims(&filter).unwrap();
        let mut keys: Vec<_> = claims.into_iter().map(|one| one.subject_key).collect();
        keys.sort();
        keys
    }

    fn get(runtime: &ScopedPot, ids: &[&str]) -> ResourceBatchResult {
        let request = ResourceGetRequest {
            resource_ids: ids.iter().map(|&id| id.to_owned()).collect(),
            with_neighbors: false,
        };
        runtime.get_chunks(&request).unwrap()
    }

    /// DOC-3, DOC-5 and DOC-7.
    #[test]
    fn an_import_replaces_the_structure_and_marks_only_what_cites_a_change() {
        let runtime = memory_pot();
        let first = import(&runtime, &[("a", "one"), ("b", "two"), ("c", "three")]);
        assert_eq!(first.manifest.revision, 1);
        let on_a = cite(&runtime, "x", "potpie://res/guide/a/0000@rev1");
        let on_b = cite(&runtime, "y", "potpie://res/guide/b/0000@rev1");
        let on_c = cite(&runtime, "z", "potpie://res/guide/c/0000@rev1");
        // Only a claim that is over needs no second look.
        let b = "potpie://res/guide/b/0000@rev1";
        let far = Some("2099-01-01T00:00:00Z");
        let ends_later = cite_between(&runtime, "ends-later", b, None, far);
        let starts_later = cite_between(&runtime, "starts-later", b, far, None);
        let (from, until) = ("2020-01-01T00:00:00Z", "2021-01-01T00:00:00Z");
        cite_between(&runtime, "over", b, Some(from), Some(until));

        let version = runtime.graph().current_version(runtime.pot_id()).unwrap();
        let same = import(&runtime, &[("a", "one"), ("b", "two"), ("c", "three")]);
        assert_eq!(same.manifest.revision, 1);
        assert_eq!(
            runtime.graph().current_version(runtime.pot_id()).unwrap(),
            version
        );

        // `b` changes and `c` goes away.
        let second = import(&runtime, &[("a", "one"), ("b", "2")]);
        assert_eq!(second.manifest.revision, 2);
        assert_eq!(second.manifest.sections_removed, ["c"]);
        let marked: BTreeSet<_> = second.review_required_claim_keys.iter().collect();
        let open = BTreeSet::from([&on_b, &on_c, &ends_later, &starts_later]);
        assert_eq!(marked, open);
        assert!(!marked.contains(&on_a));
        assert_eq!(second.manifest.pending_review_reason, None);
        let sections = ["docsection:guide:a", "docsection:guide:b"];
        assert_eq!(open_sections(&runtime), sections);

        let gone = runtime.delete_document("guide", "test").unwrap();
        assert!(gone.removed);
        assert_eq!(open_sections(&runtime), [""; 0]);
        let again = runtime.delete_document("guide", "test").unwrap();
        assert!(!again.removed && again.graph.is_none());
        // DOC-4.
        assert_eq!(import(&runtime, &[("a", "one")]).manifest.revision, 3);
        assert_eq!(open_sections(&runtime), ["docsection:guide:a"]);
    }

    /// DOC-1: one bad ID does not take the others with it.
    #[test]
    fn a_batch_reads_what_it_can_and_names_what_it_cannot() {
        let runtime = memory_pot();
        import(&runtime, &[("a", "one")]);
        let plain = "potpie://res/guide/a/0000";
        assert_eq!(get(&runtime, &[plain]).chunks[0].resource_id, plain);
        import(&runtime, &[("a", "two")]);

        let old = "potpie://res/guide/a/0000@rev1";
        let answer = get(&runtime, &[plain, old, old]);
        assert_eq!(answer.status, "partial");
        assert_eq!(answer.chunks.len(), 1);
        assert_eq!(answer.chunks[0].text, "one");
        let code = &answer.outcomes[0].errors[0]["code"];
        assert_eq!(code, "resource_revision_ambiguous");
        assert_eq!(answer.outcomes[2].chunk_ids, [old]);
        assert_eq!(get(&runtime, &["potpie://res/guide/a/0"]).status, "error");
    }

    /// DOC-7 and DOC-8.
    #[test]
    fn a_late_retry_of_a_reset_or_an_import_leaves_newer_documents_alone() {
        let runtime = memory_pot();
        import(&runtime, &[("a", "one")]);
        let export = ExportSnapshotRequest {
            version: 2,
            ..Default::default()
        };
        let export = runtime.export_snapshot(&export).unwrap();
        let reset = || {
            let id = Some("reset-1".to_owned());
            runtime.reset_context(id, "test").unwrap()
        };
        assert_eq!(reset().resources_purged, Some(true));
        assert_eq!(open_sections(&runtime), [""; 0]);

        let restore = || {
            let request = json!({
                "version": 2, "payload": export.payload, "mutation_id": "restore-1",
            });
            let request = serde_json::from_value(request).unwrap();
            runtime.import_snapshot(request, "test").unwrap()
        };
        restore();
        let chunk = "potpie://res/guide/a/0000@rev1";
        assert_eq!(get(&runtime, &[chunk]).chunks[0].text, "one");
        assert_eq!(open_sections(&runtime), ["docsection:guide:a"]);

        assert_eq!(reset().resources_purged, Some(false));
        assert_eq!(get(&runtime, &[chunk]).status, "success");
        assert_eq!(open_sections(&runtime), ["docsection:guide:a"]);

        runtime.delete_document("guide", "test").unwrap();
        let version = runtime.graph().current_version(runtime.pot_id()).unwrap();
        restore();
        assert_eq!(
            runtime.graph().current_version(runtime.pot_id()).unwrap(),
            version
        );
        assert_eq!(get(&runtime, &[chunk]).status, "error");
    }

    #[test]
    fn an_import_repairs_a_structure_that_a_rollback_took_back() {
        let runtime = memory_pot();
        let ask = |operation: &str, payload: Value| {
            let operation = potpie_core::protocol::Operation::from_name(operation).unwrap();
            let payload = potpie_core::protocol::decode_payload(operation, &payload.to_string());
            let answer = runtime.execute(payload.unwrap()).unwrap();
            serde_json::to_value(answer).unwrap()["document"].take()
        };
        cite(&runtime, "x", "pr-1");
        import(&runtime, &[("a", "one")]);
        let commits = ask("commits", json!({}));
        let commit = |place: usize| commits["headers"][place]["commit_id"].clone();
        let request = json!({ "target_commit_id": commit(1), "expected_head": commit(0) });
        let preview = ask("rollback_preview", request);
        ask(
            "apply_preview",
            json!({ "preview_id": preview["preview"]["preview_id"] }),
        );
        assert_eq!(open_sections(&runtime), [""; 0]);

        assert_eq!(import(&runtime, &[("a", "one")]).manifest.revision, 1);
        assert_eq!(open_sections(&runtime), ["docsection:guide:a"]);
    }
}
