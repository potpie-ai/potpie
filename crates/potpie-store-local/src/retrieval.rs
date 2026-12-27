//! Rebuildable indexes for exact, unrestricted questions (MAP-4, RET-5).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ops::Bound;

use heed::types::SerdeBincode;
use heed::{BytesDecode, BytesEncode, RoTxn, RwTxn};
use potpie_core::claims::{ClaimRow, UtcMicros};
use potpie_core::include::{is_knowledge, Include, Reads};
use potpie_core::ontology::EvidenceStrength;
use potpie_core::ranking::{
    claim_similarity, combine_factors, recency_score, unscored_similarity, Place, RankingWeights,
    DEFAULT_HALF_LIFE_SECS,
};
use potpie_core::scope::CodeScope;
use potpie_core::search::QueryWords;
use potpie_store::{
    claim_text, ClaimPage, ClaimPaths, ClaimQueryFilter, ExactLookup, RankedClaim, StoreError,
};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::db::{is_key, map_heed_err, read_bitmap, read_time_key, time_key, PotDb, TxnErr};
use crate::vector::PotVectors;
use crate::{allowed_claims, codec, incident, matching_names, Index, IndexMoves};

// All formats share one mark. Replacing the tables at the same revision
// must invalidate readers of the previous format too.
const REVISION: &str = "retrieval_revision";
const FORMAT: u8 = 1;
// A service slug cannot contain a star.
const EVERY_SERVICE: &str = "*";

/// A standing question needs neither text nor endpoints. Keep these fields
/// first so a cursor can decode just this prefix of a bincode record.
#[derive(Serialize, Deserialize)]
struct Standing<'a> {
    key: &'a str,
    record: &'a str,
    start: Option<UtcMicros>,
    strength: EvidenceStrength,
    confidence: Option<f64>,
    corroboration: u32,
}

/// A page needs the evidence, sources and properties only for its winners.
#[derive(Serialize, Deserialize)]
struct Rank<'a> {
    #[serde(borrow)]
    standing: Standing<'a>,
    service_fit: Option<f64>,
    subject: &'a str,
    object: &'a str,
    text: &'a str,
}

fn membership(claim: &ClaimRow) -> (Vec<String>, Option<f64>) {
    let Some((mut names, fit)) = CodeScope::service_membership(claim) else {
        return Default::default();
    };
    if names.is_empty() {
        names.push(EVERY_SERVICE.to_owned());
    }
    // An explicit code_scope can contain a longer name than LMDB accepts.
    // Questions about those names use the full reader.
    names.retain(|name| is_key(name));
    (names, Some(fit))
}

pub(super) fn entry(claim: &ClaimRow) -> Result<(Vec<String>, Vec<u8>), StoreError> {
    let (names, service_fit) = membership(claim);
    let rank = Rank {
        standing: Standing {
            key: &claim.claim_key,
            record: &claim.record_id,
            start: claim.interval.valid_at,
            strength: claim.evidence_strength,
            confidence: claim.confidence,
            corroboration: claim.source_refs.len().max(1) as u32,
        },
        service_fit,
        subject: &claim.subject_key,
        object: &claim.object_key,
        text: &claim_text(claim).to_lowercase(),
    };
    let bytes =
        SerdeBincode::bytes_encode(&rank).map_err(|e| StoreError::Internal(e.to_string()))?;
    Ok((names, bytes.into_owned()))
}

impl PotDb {
    fn retrieval_stamp(&self, txn: &RoTxn<'_>) -> Result<[u8; 9], StoreError> {
        let mut stamp = [0; 9];
        stamp[0] = FORMAT;
        stamp[1..].copy_from_slice(&self.read_revision(txn)?.0.to_le_bytes());
        Ok(stamp)
    }

    pub(super) fn has_retrieval(&self, txn: &RoTxn<'_>) -> Result<bool, StoreError> {
        let marked = self.meta.get(txn, REVISION).map_err(map_heed_err)?;
        Ok(marked == Some(&self.retrieval_stamp(txn)?))
    }

    pub(super) fn mark_retrieval(&self, txn: &mut RwTxn<'_>) -> Result<(), TxnErr> {
        let stamp = self.retrieval_stamp(txn)?;
        self.meta
            .put(txn, REVISION, &stamp)
            .map_err(TxnErr::from_heed)
    }

    /// Try once per open. If this fails, or an older writer changes the pot
    /// afterwards, reads decode the claims until another successful build.
    pub(super) fn prepare_retrieval(&self) {
        self.retrieval_checked.get_or_init(|| {
            let _ = self.complete_retrieval();
        });
    }

    pub(super) fn complete_retrieval(&self) -> Result<(), StoreError> {
        if self.read_txn(|txn| self.has_retrieval(txn))? {
            return Ok(());
        }
        self.write_txn(|txn| {
            if self.has_retrieval(txn)? {
                return Ok(());
            }
            self.claim_starts.clear(txn).map_err(TxnErr::from_heed)?;
            self.claim_ranks.clear(txn).map_err(TxnErr::from_heed)?;
            self.idx_service.clear(txn).map_err(TxnErr::from_heed)?;
            // Keep only ordinals while switching from a read cursor to writes.
            let mut ids = RoaringBitmap::new();
            for item in self.claims.iter(txn).map_err(TxnErr::from_heed)? {
                ids.insert(item.map_err(TxnErr::from_heed)?.0);
            }
            let mut moves = IndexMoves::default();
            for id in ids {
                let claim = self.full_claim(txn, id)?;
                self.index_claim(txn, &mut moves, id, None, Some(&claim))?;
            }
            moves.write(self, txn)?;
            self.mark_retrieval(txn)
        })
    }

    pub(super) fn index_claim(
        &self,
        txn: &mut RwTxn<'_>,
        moves: &mut IndexMoves,
        id: u32,
        before: Option<&ClaimRow>,
        after: Option<&ClaimRow>,
    ) -> Result<(), TxnErr> {
        let start = |row: &ClaimRow| row.interval.valid_at.map(|time| time_key(time, id));
        let (old, new) = (before.and_then(start), after.and_then(start));
        if old != new {
            if let Some(key) = old {
                self.claim_starts
                    .delete(txn, &key)
                    .map_err(TxnErr::from_heed)?;
            }
            if let Some(key) = new {
                self.claim_starts
                    .put(txn, &key, &())
                    .map_err(TxnErr::from_heed)?;
            }
        }
        let old = before.map(|row| membership(row).0).unwrap_or_default();
        let new = match after {
            Some(row) => {
                let (names, bytes) = entry(row)?;
                self.claim_ranks
                    .put(txn, &id, &bytes)
                    .map_err(TxnErr::from_heed)?;
                names
            }
            None => {
                self.claim_ranks
                    .delete(txn, &id)
                    .map_err(TxnErr::from_heed)?;
                Vec::new()
            }
        };
        for key in old.iter().filter(|key| !new.contains(key)) {
            moves.add(Index::Service, id, Some(key), None);
        }
        for key in new.iter().filter(|key| !old.contains(key)) {
            moves.add(Index::Service, id, None, Some(key));
        }
        Ok(())
    }

    fn full_claim(&self, txn: &RoTxn<'_>, id: u32) -> Result<ClaimRow, StoreError> {
        let bytes = self
            .claims
            .get(txn, &id)
            .map_err(map_heed_err)?
            .ok_or_else(|| StoreError::Internal(format!("missing claim {id}")))?;
        codec::decode_claim(&self.pot_id, bytes)
    }

    fn rank<'a>(&self, txn: &'a RoTxn<'_>, id: u32) -> Result<Rank<'a>, StoreError> {
        let bytes = self
            .claim_ranks
            .get(txn, &id)
            .map_err(map_heed_err)?
            .ok_or_else(|| StoreError::Internal(format!("missing rank of claim {id}")))?;
        SerdeBincode::bytes_decode(bytes).map_err(|e| StoreError::Internal(e.to_string()))
    }

    pub(super) fn pages(
        &self,
        txn: &RoTxn<'_>,
        filter: &ClaimQueryFilter,
        lookup: &ExactLookup<'_>,
        files: Option<&PotVectors>,
    ) -> Result<Option<BTreeMap<Include, ClaimPage>>, StoreError> {
        let Some(at) = filter.active_at else {
            return Ok(None);
        };
        let words = QueryWords::new(lookup.query);
        if !self.has_retrieval(txn)?
            || lookup.services.iter().any(|name| !is_key(name))
            || words.iter().any(|word| !is_key(word))
        {
            return Ok(None);
        }
        let mut allowed = allowed_claims(self, txn, filter)?;
        let last = time_key(at, u32::MAX);
        let later = (Bound::Excluded(&last[..]), Bound::Unbounded);
        for entry in self.claim_starts.range(txn, &later).map_err(map_heed_err)? {
            let (key, ()) = entry.map_err(map_heed_err)?;
            allowed.remove(read_time_key(key)?.0);
        }
        let mut services = RoaringBitmap::new();
        if !lookup.services.is_empty() {
            services = read_bitmap(&self.idx_service, txn, EVERY_SERVICE)?;
            for name in &lookup.services {
                services |= read_bitmap(&self.idx_service, txn, name)?;
            }
        }
        let knowledge = matching_names(&self.idx_subgraph, txn, is_knowledge)?;
        let mut chosen = BTreeMap::new();
        let mut rest = allowed.clone();
        for &family in lookup.families {
            let Reads::Claims(predicates) = family.reads() else {
                continue;
            };
            let mut ids = RoaringBitmap::new();
            for predicate in predicates {
                ids |= read_bitmap(&self.idx_predicate, txn, predicate)?;
            }
            ids &= &allowed;
            if !family.reads_knowledge() {
                ids -= &knowledge;
            }
            // The implicit raw family gets only predicates that no requested
            // family reads, even when none of its claims fit the scope.
            rest -= &ids;
            chosen.insert(family, self.choose(txn, lookup, &services, family, ids)?);
        }
        if lookup.families.contains(&Include::RawGraph) {
            let ids = if lookup.open { &rest } else { &allowed };
            let ids = ids.clone();
            chosen.insert(
                Include::RawGraph,
                self.choose(txn, lookup, &services, Include::RawGraph, ids)?,
            );
        }
        let query = lookup.query.to_lowercase();
        // The global cutoff is before any walk, scope or family filter. A
        // stronger result in a different service can change the winner here.
        let mut similar = HashMap::new();
        if let (Some(near), Some(files)) = (lookup.near, files) {
            let mut measured = allowed.clone();
            for mark in self.claim_pending.iter(txn).map_err(map_heed_err)? {
                measured.remove(mark.map_err(map_heed_err)?.0);
            }
            if !measured.is_empty() {
                files.check(near.embedder_id, near.vector.len())?;
            }
            // A similarity only ranks claims. Without one to rank, such as for
            // a service that nothing mentions, every page is empty already.
            if !measured.is_empty() && chosen.values().any(|one| !one.ids.is_empty()) {
                for (id, score) in
                    files.search(near.embedder_id, near.vector, &measured, near.limit)?
                {
                    let quoted = self.rank(txn, id)?.text.contains(&query);
                    let score = f64::from(score).clamp(0.0, 1.0);
                    if let Some(score) = claim_similarity(Some(score), quoted) {
                        similar.insert(id, score);
                    }
                }
            }
        }
        let mut every_word = None;
        for word in words.iter() {
            let ids = read_bitmap(&self.idx_word, txn, word)?;
            every_word = Some(match every_word {
                None => ids,
                Some(previous) => previous & ids,
            });
        }
        let search = Search {
            lookup,
            at,
            query,
            similar,
            every_word: every_word.unwrap_or_default(),
        };
        let pages = chosen.into_iter().map(|(family, chosen)| {
            let page = search.page(self, txn, family, chosen)?;
            Ok((family, page))
        });
        pages.collect::<Result<_, StoreError>>().map(Some)
    }

    /// Those of a family's claims that fit the scope, by whatever leads to
    /// them: a service, a walk, or a bug that fits.
    fn choose(
        &self,
        txn: &RoTxn<'_>,
        lookup: &ExactLookup<'_>,
        services: &RoaringBitmap,
        family: Include,
        ids: RoaringBitmap,
    ) -> Result<Chosen, StoreError> {
        let scoped = !lookup.services.is_empty() && (family != Include::RawGraph || lookup.open);
        let mut inherited = HashMap::new();
        let ids = if !scoped {
            ids
        } else if let (Include::InfraTopology, Some(paths)) = (family, &lookup.topology) {
            self.walk(txn, paths, ids)?
        } else {
            let mut matching = &ids & services;
            if family == Include::PriorBugs {
                inherited = self.follow(txn, &ids, &mut matching)?;
            }
            matching
        };
        Ok(Chosen {
            ids,
            scoped,
            inherited,
        })
    }

    fn walk(
        &self,
        txn: &RoTxn<'_>,
        paths: &ClaimPaths,
        mut left: RoaringBitmap,
    ) -> Result<RoaringBitmap, StoreError> {
        let mut reached = RoaringBitmap::new();
        let mut frontier: BTreeSet<_> = paths.roots.iter().cloned().collect();
        let mut visited = frontier.clone();
        for step in 0..paths.steps {
            if frontier.is_empty() || left.is_empty() {
                break;
            }
            let mut hop = incident(self, txn, &frontier, paths.outward, paths.inward)?;
            hop &= &left;
            left -= &hop;
            frontier.clear();
            if step + 1 < paths.steps {
                for id in &hop {
                    let rank = self.rank(txn, id)?;
                    for key in [rank.subject, rank.object] {
                        if visited.insert(key.to_owned()) {
                            frontier.insert(key.to_owned());
                        }
                    }
                }
            }
            reached |= hop;
        }
        Ok(reached)
    }

    /// Follow bug → fix → verification in the same breadth-first order as
    /// the full reader. At each depth the strongest matching root wins.
    fn follow(
        &self,
        txn: &RoTxn<'_>,
        family: &RoaringBitmap,
        found: &mut RoaringBitmap,
    ) -> Result<HashMap<u32, f64>, StoreError> {
        let mut roots = Vec::new();
        for id in &*found {
            let rank = self.rank(txn, id)?;
            if let Some(fit) = rank.service_fit {
                roots.push((rank.subject, fit));
            }
        }
        roots.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let mut next = VecDeque::from(roots);
        let mut visited = HashSet::new();
        let mut inherited = HashMap::new();
        while let Some((subject, fit)) = next.pop_front() {
            if !visited.insert(subject) {
                continue;
            }
            let about = read_bitmap(&self.idx_object, txn, subject)?;
            for id in about & family {
                if found.insert(id) {
                    inherited.insert(id, fit);
                    next.push_back((self.rank(txn, id)?.subject, fit));
                }
            }
        }
        Ok(inherited)
    }
}

/// The claims that one family ranks.
struct Chosen {
    ids: RoaringBitmap,
    /// Whether the scope narrowed them, so that each has a fit.
    scoped: bool,
    /// The fits that claims have from the bugs that lead to them.
    inherited: HashMap<u32, f64>,
}

/// Computed once, for the pages of all families.
struct Search<'a> {
    lookup: &'a ExactLookup<'a>,
    at: UtcMicros,
    query: String,
    every_word: RoaringBitmap,
    similar: HashMap<u32, f64>,
}

impl Search<'_> {
    fn page<'txn>(
        &self,
        db: &PotDb,
        txn: &'txn RoTxn<'_>,
        family: Include,
        chosen: Chosen,
    ) -> Result<ClaimPage, StoreError> {
        let Chosen {
            ids,
            scoped,
            inherited,
        } = chosen;
        let mut anchors = HashSet::new();
        if let (Include::InfraTopology, Some(paths)) = (family, &self.lookup.topology) {
            anchors.extend(paths.roots.iter().map(String::as_str));
        }

        // A quoted but unmeasured claim has at least 0.85 similarity. It
        // cannot lower RNK-4's default of 0.5, so only measured hits matter.
        let in_family = self.similar.iter().filter(|(id, _)| ids.contains(**id));
        let fallback = unscored_similarity(in_family.map(|(_, &sim)| sim));
        let querying = !self.query.is_empty();
        let weights = RankingWeights::for_context(querying, self.lookup.freshness);
        let combine = |rank: &Standing<'_>, fit, similarity| {
            let age = recency_score(
                rank.start,
                self.at,
                DEFAULT_HALF_LIFE_SECS,
                self.lookup.freshness,
            );
            combine_factors(
                Some(rank.strength),
                rank.confidence,
                age,
                fit,
                rank.corroboration,
                similarity,
                fallback,
                None,
                weights,
                false,
            )
        };
        let score = |id: u32, rank: &Rank<'_>| {
            let fit = if !scoped {
                None
            } else if family == Include::InfraTopology {
                let direct = anchors.contains(rank.subject) || anchors.contains(rank.object);
                Some(if direct { 1.0 } else { 0.5 })
            } else {
                inherited.get(&id).copied().or(rank.service_fit)
            };
            let similarity =
                self.similar.get(&id).copied().or_else(|| {
                    claim_similarity(None, querying && rank.text.contains(&self.query))
                });
            combine(&rank.standing, fit, similarity)
        };
        // The stable full sort sees records in ID order. Pick the same record
        // per key *before* preferring whole words (RET-3). Keep the breakdown
        // only for the page, not every distinct key in the pot.
        let matches = ids.len() as usize;
        let mut winners = HashMap::with_capacity(matches);
        let mut keep = |id, rank: &Standing<'txn>, value| {
            let hit = (id, rank.record, value);
            let best = winners.entry(rank.key).or_insert(hit);
            if value > best.2 || (value == best.2 && rank.record < best.1) {
                *best = hit;
            }
        };
        // For a broad standing question, avoid a tree descent per claim.
        // Narrow families still seek straight to their own records.
        if !querying && !scoped && ids.len() * 8 > db.claim_ranks.len(txn).map_err(map_heed_err)? {
            let mut seen = 0;
            for entry in db.claim_ranks.iter(txn).map_err(map_heed_err)? {
                let (id, bytes) = entry.map_err(map_heed_err)?;
                if ids.contains(id) {
                    let rank: Standing = SerdeBincode::bytes_decode(bytes)
                        .map_err(|e| StoreError::Internal(e.to_string()))?;
                    keep(id, &rank, combine(&rank, None, None).0);
                    seen += 1;
                }
            }
            if seen != matches {
                return Err(StoreError::Internal("missing claim ranks".into()));
            }
        } else {
            for id in ids {
                let rank = db.rank(txn, id)?;
                keep(id, &rank.standing, score(id, &rank).0);
            }
        }
        let distinct = winners.len();
        let mut ordered: Vec<_> = winners
            .into_iter()
            .map(|(key, (id, _, score))| {
                let has_every_word = self.every_word.contains(id);
                (
                    Place {
                        has_every_word,
                        score,
                        key,
                    },
                    id,
                )
            })
            .collect();
        let limit = self.lookup.limit;
        if ordered.len() > limit {
            ordered.select_nth_unstable_by(limit, |a, b| a.0.best_first(&b.0));
            ordered.truncate(limit);
        }
        ordered.sort_unstable_by(|a, b| a.0.best_first(&b.0));
        let mut best = Vec::with_capacity(ordered.len());
        for (place, id) in ordered {
            let (_, breakdown) = score(id, &db.rank(txn, id)?);
            best.push(RankedClaim {
                claim: db.full_claim(txn, id)?,
                score: place.score,
                breakdown,
                has_words: place.has_every_word,
            });
        }
        Ok(ClaimPage {
            matches,
            distinct,
            best,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use potpie_core::claims::ClaimInterval;
    use potpie_core::ranking::FreshnessPreference;
    use potpie_store::delta::{Change, Delta};
    use potpie_store::{
        ClaimIndex, Embedder, HashEmbedder, LocalStoreOptions, Near, PotId, Reader,
    };
    use tempfile::TempDir;

    use crate::LmdbStore;

    const NOW: i64 = 100 * 86_400 * UtcMicros::MICROS_PER_SEC;

    fn pot() -> PotId {
        PotId::from("pot")
    }

    fn row(id: &str, subject: &str, predicate: &str, object: &str) -> ClaimRow {
        ClaimRow {
            record_id: id.into(),
            claim_key: format!("key-{id}"),
            pot_id: pot().0,
            subgraph: None,
            subject_key: subject.into(),
            predicate: predicate.into(),
            object_key: object.into(),
            environment: None,
            source_system: None,
            source_ref: None,
            fact: None,
            description: None,
            truth: None,
            evidence_strength: EvidenceStrength::Stated,
            confidence: None,
            mutation_id: None,
            interval: ClaimInterval {
                valid_at: Some(UtcMicros(0)),
                invalid_at: None,
                valid_until: None,
            },
            observed_at: None,
            retired: false,
            source_refs: vec![],
            evidence: vec![],
            fact_embedding: None,
            properties: BTreeMap::new(),
        }
    }

    /// Writes new claims in one commit.
    fn add(store: &LmdbStore, claims: impl IntoIterator<Item = ClaimRow>) {
        let claims = claims.into_iter().map(|claim| Change {
            before: None,
            after: Some(claim),
        });
        let delta = Delta {
            entities: vec![],
            claims: claims.collect(),
        };
        let db = store.pool.get_or_open(&pot()).unwrap();
        db.write_txn(|txn| crate::commit(&db, txn, &delta, None, true, "test").map(drop))
            .unwrap();
    }

    fn ask(
        store: &LmdbStore,
        at: i64,
        lookup: &ExactLookup<'_>,
    ) -> Result<BTreeMap<Include, ClaimPage>, StoreError> {
        let filter = ClaimQueryFilter {
            active_at: Some(UtcMicros(at)),
            ..Default::default()
        };
        let pages = store.exact_pages(&Reader::whole(&pot()), &filter, lookup)?;
        Ok(pages.expect("the indexes cover the question"))
    }

    /// RET-5: only a question that no claim can answer leaves the vectors
    /// alone. Here they cannot be read, so a scan fails.
    #[test]
    fn only_a_proven_miss_skips_the_vectors() {
        use Include::*;
        let dir = TempDir::new().unwrap();
        let options = LocalStoreOptions {
            // Read the files instead of mapping them.
            memory_budget_mb: Some(0),
            ..Default::default()
        };
        let store = LmdbStore::open(dir.path(), options).unwrap();
        let mut ended = row("ended", "activity:1", "TOUCHED", "service:gone");
        ended.interval.invalid_at = Some(UtcMicros(NOW));
        let named = "service:named";
        add(
            &store,
            [
                row("use", named, "USES", "datastore:main"),
                row("bug", "bug:1", "REPRODUCES", "service:buggy"),
                row("fix", "fix:1", "RESOLVED", "bug:1"),
                row("touch", "activity:2", "TOUCHED", "service:touched"),
                ended,
            ],
        );
        let embedder = HashEmbedder::default();
        store.embed_claims(&pot(), &embedder, usize::MAX).unwrap();
        add(
            &store,
            [row("new", "activity:3", "TOUCHED", "service:waiting")],
        );
        let files = dir.path().join(potpie_core::identity::pot_dir_name("pot"));
        std::fs::File::create(files.join("vectors.sq8")).unwrap();

        let everything = Include::EVERYTHING;
        let vector = embedder.embed("why").unwrap();
        let read = |service: &str, root: &str, families: &[Include], id: &str| {
            let lookup = ExactLookup {
                families,
                open: families.len() == everything.len(),
                services: vec![service.into()],
                topology: Some(ClaimPaths {
                    roots: vec![root.into()],
                    steps: 2,
                    outward: true,
                    inward: true,
                    environment: None,
                }),
                query: "why",
                near: Some(Near {
                    embedder_id: id,
                    vector: &vector,
                    limit: 500,
                }),
                freshness: FreshnessPreference::Balanced,
                limit: 3,
            };
            ask(&store, NOW, &lookup)
        };
        let own = embedder.embedder_id();
        let misses = |service: &str, families: &[Include]| {
            let pages = read(service, &format!("service:{service}"), families, own).unwrap();
            let claims = families
                .iter()
                .filter(|one| !matches!(one.reads(), Reads::Documents));
            assert_eq!(pages.len(), claims.count());
            for page in pages.values() {
                assert_eq!((page.matches, page.distinct, page.best.len()), (0, 0, 0));
            }
        };
        misses("absent", &everything);
        misses("gone", &everything);
        // The service has a claim, but none that this family reads.
        misses("touched", &[PriorBugs, InfraTopology]);

        let scans = |service: &str, root: &str, families: &[Include]| {
            let failed = read(service, root, families, own).err();
            let is_scan = matches!(&failed, Some(StoreError::Internal(why)) if why.contains("EOF"));
            assert!(is_scan, "{service} {root} {families:?}: {failed:?}");
        };
        scans("named", named, &everything);
        // A claim that waits for its vector still competes.
        scans("waiting", "service:waiting", &everything);
        // Only the walk leads there, and only the bug to its fix.
        scans("absent", "datastore:main", &everything);
        scans("buggy", "service:buggy", &[PriorBugs]);
        // `raw_graph` by its name ignores the service.
        scans("absent", "service:absent", &[Timeline, RawGraph]);

        // IDX-8: no answer hides that the vectors are of another embedder.
        let refused = read("absent", "service:absent", &everything, "other").err();
        assert!(matches!(refused, Some(StoreError::EmbedderMismatch { .. })));

        // A rule for every service holds for one that nothing mentions.
        add(
            &store,
            [row(
                "rule",
                "preference:1",
                "POLICY_APPLIES_TO",
                "scope:any",
            )],
        );
        scans("absent", "service:absent", &everything);
    }
}
