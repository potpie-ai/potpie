//! The graph of a pot as one reader sees it.
//!
//! The rules are `VIS-2` to `VIS-6` in `spec/rust-port/core-invariants.md`. The
//! store leaves hidden records out. This adds what no store can know: which
//! documents are hidden, and that a shown record names no hidden source.

use std::collections::{BTreeMap, BTreeSet};

use potpie_core::claims::ClaimRow;
use potpie_core::document::RESOURCE_PREFIX;
use potpie_core::inspection::{Overview, Walk};
use potpie_core::journal::CommitHeader;
use potpie_core::mutations::MutationBatch;
use potpie_core::ontology::EntityLabel;
use potpie_core::protocol::BoundaryError;
use potpie_core::visibility::{REPOSITORIES, SOURCES};
use potpie_store::delta::Delta;
use potpie_store::restore::{CommitFilter, CommitPage};
use potpie_store::{
    Candidates, ClaimQueryFilter, ClaimSummary, EntityKey, GraphSlice, GraphStore, Lookup, Near,
    PlanRecord, PotId, Reader, Revision, StoreError,
};
use serde_json::Value;

use crate::engine::store_to_proto;

/// How many pages of commits one request reads to fill its own page.
const COMMIT_PAGES: usize = 8;

type Properties = BTreeMap<String, Value>;

pub(crate) struct ScopedGraph<'a> {
    pub store: &'a dyn GraphStore,
    pub reader: &'a Reader,
}

impl ScopedGraph<'_> {
    pub fn pot_id(&self) -> &PotId {
        &self.reader.pot_id
    }

    pub fn revision(&self) -> Result<Revision, BoundaryError> {
        let revision = self.store.current_version(self.pot_id());
        revision.map_err(store_to_proto)
    }

    pub fn find_claims(&self, filter: &ClaimQueryFilter) -> Result<Vec<ClaimRow>, BoundaryError> {
        let claims = self.store.find_claims(self.reader, filter);
        self.clean(claims).map_err(store_to_proto)
    }

    /// The claims, and how close each one is to `near` if that is known.
    pub fn find_similar_claims(
        &self,
        filter: &ClaimQueryFilter,
        near: &Near<'_>,
    ) -> Result<Vec<(ClaimRow, Option<f32>)>, BoundaryError> {
        let found = self.store.find_similar_claims(self.reader, filter, near);
        let found = found.map_err(store_to_proto)?;
        if self.reader.allowed.is_none() {
            return Ok(found);
        }
        let (claims, scores): (Vec<_>, Vec<_>) = found.into_iter().unzip();
        let claims = self.clean(Ok(claims)).map_err(store_to_proto)?;
        Ok(claims.into_iter().zip(scores).collect())
    }

    /// The claims that compete for the answer to a question (`RET-4`).
    pub fn find_candidates(
        &self,
        filter: &ClaimQueryFilter,
        lookup: &Lookup<'_>,
    ) -> Result<Candidates, BoundaryError> {
        let found = self.store.find_candidates(self.reader, filter, lookup);
        let found = found.map_err(store_to_proto)?;
        if self.reader.allowed.is_none() {
            return Ok(found);
        }
        let (claims, scores): (Vec<_>, Vec<_>) = found.claims.into_iter().unzip();
        let claims = self.clean(Ok(claims)).map_err(store_to_proto)?;
        Ok(Candidates {
            claims: claims.into_iter().zip(scores).collect(),
            ..found
        })
    }

    pub fn entity_labels(
        &self,
        keys: &[EntityKey],
    ) -> Result<BTreeMap<EntityKey, Vec<EntityLabel>>, BoundaryError> {
        let labels = self.store.entity_labels(self.reader, keys);
        labels.map_err(store_to_proto)
    }

    pub fn entity_properties(
        &self,
        keys: &[EntityKey],
    ) -> Result<BTreeMap<EntityKey, Properties>, BoundaryError> {
        let found = self.store.entity_properties_many(self.reader, keys);
        let mut found = found.map_err(store_to_proto)?;
        let cleaned = self.clean_entities(found.values_mut().collect());
        cleaned.map_err(store_to_proto)?;
        Ok(found)
    }

    pub fn neighborhood(&self, walk: &Walk) -> Result<GraphSlice, BoundaryError> {
        self.slice(self.store.neighborhood(self.reader, walk))
    }

    pub fn overview(&self, view: &Overview) -> Result<GraphSlice, BoundaryError> {
        self.slice(self.store.overview(self.reader, view))
    }

    pub fn claim_summary(&self) -> Result<ClaimSummary, BoundaryError> {
        let summary = self.store.claim_summary(self.reader);
        summary.map_err(store_to_proto)
    }

    fn slice(&self, slice: Result<GraphSlice, StoreError>) -> Result<GraphSlice, BoundaryError> {
        let mut slice = slice.map_err(store_to_proto)?;
        let entities = slice.entities.iter_mut();
        let cleaned = self.clean_entities(entities.map(|one| &mut one.properties).collect());
        cleaned.map_err(store_to_proto)?;
        slice.claims = self.clean(Ok(slice.claims)).map_err(store_to_proto)?;
        Ok(slice)
    }

    /// Takes the hidden sources and documents out of shown entities.
    fn clean_entities(&self, entities: Vec<&mut Properties>) -> Result<(), StoreError> {
        if self.reader.allowed.is_none() {
            return Ok(());
        }
        let mut cited = BTreeSet::new();
        for value in entities.iter().flat_map(|one| one.values()) {
            find_documents(value, &mut cited);
        }
        let hidden = self.hidden_documents(&cited)?;
        for properties in entities {
            forget(properties, &hidden);
        }
        Ok(())
    }

    /// Takes the hidden sources and documents out of shown claims.
    pub(crate) fn clean(
        &self,
        claims: Result<Vec<ClaimRow>, StoreError>,
    ) -> Result<Vec<ClaimRow>, StoreError> {
        let mut claims = claims?;
        if self.reader.allowed.is_none() {
            return Ok(claims);
        }
        let hidden = self.hidden_documents(&cited(&claims))?;
        let shows = |one: &str| document_of(one).is_none_or(|doc| !hidden.contains(doc));
        for claim in &mut claims {
            forget(&mut claim.properties, &hidden);
            claim.source_refs.retain(|one| shows(one));
            claim.source_ref = claim.source_ref.take().filter(|one| shows(one));
            claim.evidence.retain_mut(|one| keeps(one, &hidden));
        }
        Ok(claims)
    }

    /// Which of these documents the reader does not see (`VIS-5`).
    pub fn hidden_documents(&self, docs: &BTreeSet<&str>) -> Result<BTreeSet<String>, StoreError> {
        if self.reader.allowed.is_none() || docs.is_empty() {
            return Ok(BTreeSet::new());
        }
        let keys: Vec<_> = docs.iter().map(|doc| document_entity(doc)).collect();
        let seen = self.store.entity_labels(self.reader, &keys)?;
        let hidden = docs.iter().zip(&keys);
        let hidden = hidden.filter(|(_, key)| !seen.contains_key(*key));
        Ok(hidden.map(|(doc, _)| (*doc).to_owned()).collect())
    }

    /// The documents of `docs` that the reader sees.
    pub fn seen_documents(&self, mut docs: Vec<String>) -> Result<Vec<String>, StoreError> {
        let hidden = self.hidden_documents(&docs.iter().map(String::as_str).collect())?;
        docs.retain(|doc| !hidden.contains(doc));
        Ok(docs)
    }

    /// Whether the reader sees who planned it (`VIS-6`).
    pub fn sees_origin(&self, plan: &PlanRecord) -> bool {
        match (&self.reader.allowed, &plan.provenance.from) {
            (Some(allowed), Some(origin)) => allowed.shows_origin(origin),
            _ => true,
        }
    }

    /// Whether the reader sees every claim that a change ends (`VIS-6`,
    /// `VIS-8`).
    pub fn sees_ends(&self, change: &MutationBatch) -> Result<bool, StoreError> {
        if self.reader.allowed.is_none() {
            return Ok(true);
        }
        let closed = change.invalidations.iter().flat_map(|one| &one.closed);
        let replaced = change.claim_resolutions.iter();
        let replaced = replaced.flat_map(|one| &one.superseded_record_ids);
        let ended: BTreeSet<_> = closed.map(|one| &one.record_id).chain(replaced).collect();
        let ended: Vec<_> = ended.into_iter().cloned().collect();
        let seen = self.store.claims_by_id(self.reader, &ended)?;
        Ok(seen.len() == ended.len())
    }

    /// Whether the reader sees a commit with these changes (`VIS-6`).
    fn sees_commit(&self, delta: &Delta) -> Result<bool, StoreError> {
        let Some(allowed) = &self.reader.allowed else {
            return Ok(true);
        };
        let entities = delta.entities.iter();
        let entities = entities.flat_map(|one| [&one.before, &one.after]).flatten();
        let claims = delta.claims.iter();
        let claims = claims.flat_map(|one| [&one.before, &one.after]).flatten();
        let mut documents = cited(claims.clone());
        let mut records =
            claims
                .map(|one| &one.properties)
                .chain(entities.map(|one| &one.properties).inspect(|properties| {
                    for value in properties.values() {
                        find_documents(value, &mut documents);
                    }
                }));
        let is_known = records.all(|properties| allowed.knows_all(properties));
        drop(records);
        Ok(is_known && self.hidden_documents(&documents)?.is_empty())
    }

    pub fn commit(&self, commit_id: &str) -> Result<Option<(CommitHeader, Delta)>, StoreError> {
        let found = self.store.get_commit(self.pot_id(), commit_id)?;
        match found {
            Some((header, delta)) if self.sees_commit(&delta)? => Ok(Some((header, delta))),
            _ => Ok(None),
        }
    }

    /// A page of the commits that the reader sees. It can be short, or empty, and
    /// still have a next one, which starts at the first commit not looked at.
    pub fn commits(&self, filter: &CommitFilter<'_>) -> Result<CommitPage, StoreError> {
        if self.reader.allowed.is_none() {
            return self.store.list_commits(self.pot_id(), filter);
        }
        let mut filter = filter.clone();
        let mut seen = Vec::new();
        for _ in 0..COMMIT_PAGES {
            let page = self.store.list_commits(self.pot_id(), &filter)?;
            filter.before = page.next_before;
            for commit in page.commits {
                if self.commit(&commit.commit_id)?.is_some() {
                    seen.push(commit);
                }
                if seen.len() == filter.limit {
                    break;
                }
            }
            let last = seen.last().filter(|_| seen.len() == filter.limit);
            if let Some(last) = last {
                filter.before = Some(last.sequence).filter(|&sequence| sequence > 1);
                break;
            }
            if filter.before.is_none() {
                break;
            }
        }
        Ok(CommitPage {
            commits: seen,
            next_before: filter.before,
        })
    }
}

pub(crate) fn document_entity(doc: &str) -> EntityKey {
    EntityKey(format!("document:{doc}"))
}

/// The documents that these claims cite.
fn cited<'a>(claims: impl IntoIterator<Item = &'a ClaimRow>) -> BTreeSet<&'a str> {
    let mut cited = BTreeSet::new();
    for claim in claims {
        let refs = claim.source_refs.iter().chain(&claim.source_ref);
        cited.extend(refs.filter_map(|one| document_of(one)));
        for value in claim.evidence.iter().chain(claim.properties.values()) {
            find_documents(value, &mut cited);
        }
    }
    cited
}

/// Adds the documents that a stored value cites, at any depth.
fn find_documents<'a>(value: &'a Value, cited: &mut BTreeSet<&'a str>) {
    match value {
        Value::String(text) => cited.extend(document_of(text)),
        Value::Array(values) => values.iter().for_each(|one| find_documents(one, cited)),
        Value::Object(fields) => fields.values().for_each(|one| find_documents(one, cited)),
        _ => {}
    }
}

/// A record that is shown can still name a source or a document that is not.
fn forget(properties: &mut Properties, hidden: &BTreeSet<String>) {
    properties.remove(SOURCES);
    properties.remove(REPOSITORIES);
    if !hidden.is_empty() {
        properties.retain(|_, value| keeps(value, hidden));
    }
}

/// Takes the citations of hidden documents out of a value. Returns whether
/// anything is left of it: evidence is gone with its source.
fn keeps(value: &mut Value, hidden: &BTreeSet<String>) -> bool {
    let shows = |text: &str| document_of(text).is_none_or(|doc| !hidden.contains(doc));
    match value {
        Value::String(text) => shows(text),
        Value::Array(values) => {
            values.retain_mut(|one| keeps(one, hidden));
            true
        }
        Value::Object(fields) => {
            let source = fields.get("source_ref").and_then(Value::as_str);
            let is_shown = source.is_none_or(shows);
            fields.retain(|_, one| keeps(one, hidden));
            is_shown
        }
        _ => true,
    }
}

/// The document that a chunk ID names.
fn document_of(reference: &str) -> Option<&str> {
    reference.strip_prefix(RESOURCE_PREFIX)?.split('/').next()
}
