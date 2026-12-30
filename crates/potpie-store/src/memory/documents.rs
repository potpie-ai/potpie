//! The documents of each pot and a plain search over them.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::{
    embedding_windows, Documents, Embedder, Indexed, PotId, ResourceHit, ResourceIndex,
    ResourceIndexStatus, ResourceStore, Revision, StoreError,
};
use potpie_core::document::{
    self, came_before, DocumentError, Imported, Manifest, ResourceId, Source, Texts,
};
use potpie_core::fts::tokenize_fts_query;
use potpie_core::ranking::RRF_K;
use potpie_core::redaction::redact_text;

use crate::memory::cosine_similarity;

#[derive(Debug, Default)]
struct Document {
    /// Oldest first, and empty after the document was deleted.
    revisions: Vec<document::Revision>,
    highest: u32,
    changed: u64,
    chunks: BTreeMap<(String, u32), Chunk>,
}

/// One chunk as the index holds it.
#[derive(Debug, PartialEq)]
struct Chunk {
    title: String,
    label: String,
    text: String,
    /// The vector of each window, once it has one.
    windows: Vec<Option<Vec<f32>>>,
}

#[derive(Debug, Default)]
struct Pot {
    documents: BTreeMap<String, Document>,
    purged: u64,
    embedder: Option<(String, usize)>,
}

/// In-process document store and search index with no disk persistence.
#[derive(Debug, Default)]
pub struct MemoryResourceStore {
    pots: Mutex<BTreeMap<String, Pot>>,
}

impl MemoryResourceStore {
    /// Creates an empty document store.
    pub fn new() -> Self {
        Self::default()
    }

    fn pots(&self) -> MutexGuard<'_, BTreeMap<String, Pot>> {
        self.pots.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn with<T>(&self, pot_id: &PotId, work: impl FnOnce(&mut Pot) -> T) -> T {
        work(self.pots().entry(pot_id.0.clone()).or_default())
    }
}

impl Pot {
    fn live(&self) -> impl Iterator<Item = (&String, &Document)> {
        let documents = self.documents.iter();
        documents.filter(|(_, one)| !one.revisions.is_empty())
    }

    fn check_same(&self, slug: &str, revisions: &[document::Revision]) -> Result<(), StoreError> {
        let stored = self.documents.get(slug).map(|one| &one.revisions[..]);
        match stored {
            Some(stored) if !stored.is_empty() && stored != revisions => {
                let message = format!("snapshot document conflicts with target: {slug}");
                Err(DocumentError::new("validation_error", message).into())
            }
            _ => Ok(()),
        }
    }

    fn bind(&mut self, embedder: &dyn Embedder) -> Result<(), StoreError> {
        let own = (embedder.embedder_id().to_owned(), embedder.dimensions());
        let bound = self.embedder.get_or_insert_with(|| own.clone());
        if *bound == own {
            return Ok(());
        }
        Err(StoreError::EmbedderMismatch {
            expected: bound.0.clone(),
            actual: own.0,
        })
    }
}

impl Document {
    fn revision(&self, number: Option<u32>) -> Option<&document::Revision> {
        match number {
            Some(number) => {
                let mut revisions = self.revisions.iter();
                revisions.find(|one| one.manifest.revision == number)
            }
            None => self.revisions.last(),
        }
    }

    fn store(&mut self, revision: document::Revision, at: Revision) {
        let number = revision.manifest.revision;
        self.highest = self.highest.max(number);
        self.changed = at.0;
        self.revisions.push(revision);
    }

    fn delete(&mut self, at: Revision) {
        self.revisions.clear();
        self.chunks.clear();
        self.changed = at.0;
    }

    fn index(&mut self, anew: bool) -> Indexed {
        let mut before = std::mem::take(&mut self.chunks);
        let mut removed_chunks = 0;
        if let Some(document::Revision { manifest, texts }) = self.revisions.last() {
            for (key, chunk) in shown(manifest, texts) {
                let kept = before.remove(&key).filter(|old| {
                    let same = (&old.title, &old.label, &old.text)
                        == (&chunk.title, &chunk.label, &chunk.text);
                    removed_chunks += usize::from(anew || !same);
                    !anew && same
                });
                self.chunks.insert(key, kept.unwrap_or(chunk));
            }
        }
        let windows = || self.chunks.values().flat_map(|chunk| &chunk.windows);
        Indexed {
            chunks: self.chunks.len(),
            windows: windows().count(),
            pending: windows().filter(|vector| vector.is_none()).count(),
            removed_chunks: removed_chunks + before.len(),
        }
    }
}

fn shown<'a>(
    manifest: &'a Manifest,
    texts: &'a Texts,
) -> impl Iterator<Item = ((String, u32), Chunk)> + 'a {
    manifest.sections.iter().flat_map(move |section| {
        section.chunks.iter().map(move |chunk| {
            let key = (section.slug.clone(), chunk.seq);
            let text = &texts[&key];
            let text = redact_text(text).unwrap_or_else(|| text.clone());
            let windows = embedding_windows(&section.title, &chunk.label, &text).len();
            let chunk = Chunk {
                title: section.title.clone(),
                label: chunk.label.clone(),
                text,
                windows: vec![None; windows],
            };
            (key, chunk)
        })
    })
}

impl ResourceStore for MemoryResourceStore {
    fn location(&self) -> Option<String> {
        None
    }

    fn documents(&self, pot_id: &PotId) -> Result<Vec<String>, StoreError> {
        Ok(self.with(pot_id, |pot| {
            pot.live().map(|(slug, _)| slug.clone()).collect()
        }))
    }

    fn manifest(
        &self,
        pot_id: &PotId,
        doc: &str,
        revision: Option<u32>,
    ) -> Result<Option<Manifest>, StoreError> {
        Ok(self.with(pot_id, |pot| {
            let found = pot.documents.get(doc)?.revision(revision)?;
            Some(found.manifest.clone())
        }))
    }

    fn texts(&self, pot_id: &PotId, ids: &[ResourceId]) -> Result<Vec<Option<String>>, StoreError> {
        Ok(self.with(pot_id, |pot| {
            let text = |id: &ResourceId| {
                let revision = pot.documents.get(&id.doc)?.revision(id.revision)?;
                revision.texts.get(&(id.section.clone(), id.seq)).cloned()
            };
            ids.iter().map(text).collect()
        }))
    }

    fn import(
        &self,
        pot_id: &PotId,
        doc: &str,
        source: Source,
        at: Revision,
    ) -> Result<(Imported, Indexed), StoreError> {
        Ok(self.with(pot_id, |pot| {
            let document = pot.documents.entry(doc.to_owned()).or_default();
            let prior = document.revisions.last();
            let imported = document::import(doc, source, prior, document.highest);
            if imported.is_new {
                document.store(imported.revision.clone(), at);
            }
            let indexed = document.index(false);
            (imported, indexed)
        }))
    }

    fn reviewed(&self, pot_id: &PotId, doc: &str, revision: u32) -> Result<(), StoreError> {
        self.with(pot_id, |pot| {
            let document = pot.documents.get_mut(doc).into_iter();
            let mut revisions = document.flat_map(|one| &mut one.revisions);
            let found = revisions.find(|one| one.manifest.revision == revision);
            if let Some(found) = found {
                found.manifest.clear_review();
            }
        });
        Ok(())
    }

    fn remove(&self, pot_id: &PotId, doc: &str, at: Revision) -> Result<bool, StoreError> {
        Ok(self.with(pot_id, |pot| match pot.documents.get_mut(doc) {
            Some(document) if !document.revisions.is_empty() => {
                document.delete(at);
                true
            }
            _ => false,
        }))
    }

    fn purge(&self, pot_id: &PotId, landed: Revision) -> Result<usize, StoreError> {
        Ok(self.with(pot_id, |pot| {
            pot.purged = pot.purged.max(landed.0);
            let documents = pot.documents.values_mut();
            let old = documents
                .filter(|one| !one.revisions.is_empty() && came_before(one.changed, 0, landed.0));
            old.map(|document| document.delete(landed)).count()
        }))
    }

    fn export(&self, pot_id: &PotId) -> Result<Documents, StoreError> {
        Ok(self.with(pot_id, |pot| {
            let live = pot.live();
            live.map(|(slug, one)| (slug.clone(), one.revisions.clone()))
                .collect()
        }))
    }

    fn check_publish(&self, pot_id: &PotId, documents: &Documents) -> Result<(), StoreError> {
        self.with(pot_id, |pot| {
            let mut documents = documents.iter();
            documents.try_for_each(|(slug, revisions)| pot.check_same(slug, revisions))
        })
    }

    fn publish(
        &self,
        pot_id: &PotId,
        documents: &Documents,
        landed: Revision,
    ) -> Result<(), StoreError> {
        self.with(pot_id, |pot| {
            let is_late = |pot: &Pot, slug: &String| {
                let changed = pot.documents.get(slug).map_or(0, |one| one.changed);
                !came_before(changed, pot.purged, landed.0)
            };
            let wanted: Vec<_> = documents
                .iter()
                .filter(|(slug, _)| !is_late(pot, slug))
                .collect();
            for (slug, revisions) in &wanted {
                pot.check_same(slug, revisions)?;
            }
            for (slug, revisions) in wanted {
                let document = pot.documents.entry(slug.clone()).or_default();
                document.revisions.clear();
                for revision in revisions {
                    document.store(revision.clone(), landed);
                }
                document.index(false);
            }
            Ok(())
        })
    }
}

impl ResourceIndex for MemoryResourceStore {
    fn resource_index_status(&self, pot_id: &PotId) -> Result<ResourceIndexStatus, StoreError> {
        Ok(self.with(pot_id, |pot| {
            let chunks = || pot.live().flat_map(|(_, one)| one.chunks.values());
            let windows = || chunks().flat_map(|chunk| &chunk.windows);
            ResourceIndexStatus {
                documents: pot.live().count(),
                chunks: chunks().count(),
                windows: windows().count(),
                pending: windows().filter(|vector| vector.is_none()).count(),
                embedder: pot.embedder.clone(),
            }
        }))
    }

    fn embed_pending(
        &self,
        pot_id: &PotId,
        embedder: &dyn Embedder,
        budget: usize,
    ) -> Result<(usize, usize), StoreError> {
        self.with(pot_id, |pot| {
            pot.bind(embedder)?;
            let (mut embedded, mut left) = (0, 0);
            for chunk in pot
                .documents
                .values_mut()
                .flat_map(|one| one.chunks.values_mut())
            {
                let texts = embedding_windows(&chunk.title, &chunk.label, &chunk.text);
                for (vector, text) in chunk.windows.iter_mut().zip(&texts) {
                    if vector.is_some() {
                        continue;
                    }
                    if embedded == budget {
                        left += 1;
                        continue;
                    }
                    *vector = Some(embedder.embed(text)?);
                    embedded += 1;
                }
            }
            Ok((embedded, left))
        })
    }

    fn rebuild_resource_index(
        &self,
        pot_id: &PotId,
        doc: Option<&str>,
    ) -> Result<Vec<(String, Indexed)>, StoreError> {
        Ok(self.with(pot_id, |pot| {
            if doc.is_none() {
                pot.embedder = None;
            }
            let documents = pot.documents.iter_mut();
            documents
                .filter(|(slug, one)| {
                    !one.revisions.is_empty() && doc.is_none_or(|doc| *slug == doc)
                })
                .map(|(slug, one)| (slug.clone(), one.index(true)))
                .collect()
        }))
    }

    fn search_resources(
        &self,
        pot_id: &PotId,
        query: &str,
        docs: Option<&[String]>,
        embedder: Option<&dyn Embedder>,
        limit: usize,
    ) -> Result<Vec<ResourceHit>, StoreError> {
        let words = tokenize_fts_query(query).into_iter();
        let words: Vec<_> = words.map(|word| word.to_lowercase()).collect();
        if words.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        self.with(pot_id, |pot| {
            let vector = match embedder.filter(|_| pot.embedder.is_some()) {
                Some(embedder) => {
                    pot.bind(embedder)?;
                    Some(embedder.embed(query)?)
                }
                None => None,
            };
            let mut hits = Vec::new();
            for (slug, document) in pot
                .live()
                .filter(|(slug, _)| docs.is_none_or(|docs| docs.contains(slug)))
            {
                let Some(current) = document.revisions.last() else {
                    continue;
                };
                for ((section, seq), chunk) in &document.chunks {
                    let text = [&*chunk.title, &chunk.label, &chunk.text].join(" ");
                    let text = text.to_lowercase();
                    let same = words.iter().filter(|word| text.contains(word.as_str()));
                    let near = vector.iter().flat_map(|query| {
                        let windows = chunk.windows.iter().flatten();
                        windows.map(|window| f64::from(cosine_similarity(query, window)))
                    });
                    let hit = ResourceHit {
                        id: ResourceId {
                            doc: slug.clone(),
                            section: section.clone(),
                            seq: *seq,
                            revision: Some(current.manifest.revision),
                        },
                        section_title: chunk.title.clone(),
                        label: chunk.label.clone(),
                        source_ref: current.manifest.source_ref.clone(),
                        snippet: chunk.text.chars().take(240).collect(),
                        chars: chunk.text.chars().count(),
                        score: 0.0,
                        lexical_rank: None,
                        semantic_rank: None,
                        similarity: near.max_by(f64::total_cmp).filter(|&best| best > 0.0),
                    };
                    hits.push((same.count(), hit));
                }
            }
            let share = |place: usize| 1.0 / (RRF_K + place) as f64;
            hits.sort_by_key(|(words, _)| std::cmp::Reverse(*words));
            for (place, (_, hit)) in hits.iter_mut().filter(|(words, _)| *words > 0).enumerate() {
                hit.lexical_rank = Some(place + 1);
                hit.score += share(place + 1);
            }
            hits.sort_by(|(_, a), (_, b)| {
                b.similarity
                    .unwrap_or(0.0)
                    .total_cmp(&a.similarity.unwrap_or(0.0))
            });
            for (place, (_, hit)) in hits.iter_mut().enumerate() {
                if hit.similarity.is_some() {
                    hit.semantic_rank = Some(place + 1);
                    hit.score += share(place + 1);
                }
            }
            let mut hits: Vec<_> = hits.into_iter().map(|(_, hit)| hit).collect();
            hits.retain(|hit| hit.score > 0.0);
            hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
            hits.truncate(limit);
            Ok(hits)
        })
    }
}
