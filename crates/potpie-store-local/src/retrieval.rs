//! Rebuildable indexes for exact, unrestricted questions (MAP-4, RET-5).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ops::Bound;
use std::sync::{Arc, Mutex, PoisonError};

use heed::types::{Bytes, SerdeBincode};
use heed::{BytesDecode, BytesEncode, PutFlags, RoTxn, RwTxn};
use potpie_core::claims::{ClaimRow, UtcMicros};
use potpie_core::include::{is_knowledge, Include, Reads};
use potpie_core::ontology::EvidenceStrength;
use potpie_core::ranking::{
    claim_similarity, combine_factors, recency_score, unscored_similarity, FreshnessPreference,
    Place, RankingWeights, DEFAULT_HALF_LIFE_SECS,
};
use potpie_core::scope::CodeScope;
use potpie_core::search::QueryWords;
use potpie_store::{
    claim_text, ClaimPage, ClaimPaths, ClaimQueryFilter, ExactLookup, RankedClaim, StoreError,
};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::db::{is_key, map_heed_err, read_bitmap, read_time_key, time_key, PotDb, TxnErr};
use crate::upgrade::{in_parallel, Difference};
use crate::vector::PotVectors;
use crate::{allowed_claims, codec, incident, matching_names, Index, IndexMoves};

// All formats share one mark. Replacing the tables at the same revision
// must invalidate readers of the previous format too.
pub(super) const REVISION: &str = "retrieval_revision";
/// The tables that the mark speaks for.
pub(super) const TABLES: [&str; 3] = ["claim_starts", "idx_service", "claim_ranks"];
const FORMAT: u8 = 1;
/// How many records of a family a kept page ranks again. A page of up to half
/// as many leaves room for other records of the same claims.
const SHORTLIST: usize = 128;
/// How many claims the threads of a comparison share.
const COMPARED_AT_ONCE: usize = 8 * 1024;
/// How many pages a pot keeps. A question that names no family fills nine.
const KEPT_PAGES: usize = 64;
/// More than the arithmetic of two scores can differ.
const ROUNDING: f64 = 1e-12;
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

/// What a page without a query or a scope depends on, besides the time.
#[derive(PartialEq)]
struct Question {
    /// The indexes and the revision (`MAP-2`).
    stamp: [u8; 9],
    /// Without its moment. A restricted reader never gets here.
    filter: ClaimQueryFilter,
    families: Vec<Include>,
    open: bool,
    freshness: FreshnessPreference,
    limit: usize,
}

/// The records that can win a page for a while, and what bounds the others.
///
/// A score falls with the age of its claim, so it is made again for each
/// question. The recency of every claim here falls by the same factor, and a
/// score is linear in it. So a record that scores `a` now and would score `b`
/// without any recency has a score of `a * decay + b * (1 - decay)` later.
/// The highest `a` and the highest `b` of all others bound each of them.
struct KeptPage {
    question: Arc<Question>,
    family: Include,
    at: UtcMicros,
    /// When the next claim starts or ends.
    until: UtcMicros,
    distinct: usize,
    ids: Vec<u32>,
    others: Others,
}

impl KeptPage {
    /// No other record has a higher score at `at`.
    fn bound(&self, at: UtcMicros) -> f64 {
        let freshness = self.question.freshness;
        let decay = recency_score(Some(self.at), at, DEFAULT_HALF_LIFE_SECS, freshness);
        self.others.now * decay + self.others.stale * (1.0 - decay) + ROUNDING
    }
}

/// The pages of one revision that spare the next question a full scan (`MAP-5`).
#[derive(Default)]
pub(crate) struct KeptPages(Mutex<Vec<Arc<KeptPage>>>);

impl KeptPages {
    fn find(&self, question: &Question, family: Include, at: UtcMicros) -> Option<Arc<KeptPage>> {
        let pages = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let page = pages.iter().find(|one| {
            one.family == family && (one.at..one.until).contains(&at) && *one.question == *question
        });
        page.cloned()
    }

    fn keep(&self, page: KeptPage) {
        let mut pages = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        pages.retain(|one| {
            one.question.stamp == page.question.stamp
                && (one.family != page.family || *one.question != *page.question)
        });
        if pages.len() == KEPT_PAGES {
            pages.remove(0);
        }
        pages.push(Arc::new(page));
    }
}

/// The highest scores among the records that a shortlist leaves out.
#[derive(Default)]
struct Others {
    now: f64,
    /// Without any recency.
    stale: f64,
}

/// The best records of a scan. One claim can have several of them.
#[derive(Default)]
struct Shortlist {
    best: Vec<(f64, f64, u32)>,
    others: Others,
}

impl Shortlist {
    /// `stale` is the score without recency, which is never the higher one.
    fn offer(&mut self, id: u32, now: f64, stale: impl FnOnce() -> f64) {
        if now > self.others.now {
            self.best.push((now, stale(), id));
            if self.best.len() == 2 * SHORTLIST {
                self.cut();
            }
        } else if now > self.others.stale {
            self.others.stale = self.others.stale.max(stale());
        }
    }

    fn cut(&mut self) {
        if self.best.len() <= SHORTLIST {
            return;
        }
        let best_first = |a: &(f64, f64, u32), b: &(f64, f64, u32)| b.0.total_cmp(&a.0);
        self.best.select_nth_unstable_by(SHORTLIST, best_first);
        for (now, stale, _) in self.best.drain(SHORTLIST..) {
            self.others.now = self.others.now.max(now);
            self.others.stale = self.others.stale.max(stale);
        }
    }
}

/// The best record of each claim. The stable full sort sees records in ID
/// order, so this picks the same one per key *before* preferring whole words
/// (RET-3). It has no breakdown, which only the page needs.
struct Winners<'txn>(HashMap<&'txn str, (u32, &'txn str, f64)>);

impl<'txn> Winners<'txn> {
    fn keep(&mut self, id: u32, rank: &Standing<'txn>, score: f64) {
        let hit = (id, rank.record, score);
        let best = self.0.entry(rank.key).or_insert(hit);
        if score > best.2 || (score == best.2 && rank.record < best.1) {
            *best = hit;
        }
    }

    fn best(self, every_word: &RoaringBitmap, limit: usize) -> Vec<(Place<&'txn str>, u32)> {
        let mut ordered: Vec<_> = self
            .0
            .into_iter()
            .map(|(key, (id, _, score))| {
                let has_every_word = every_word.contains(id);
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
        if ordered.len() > limit {
            ordered.select_nth_unstable_by(limit, |a, b| a.0.best_first(&b.0));
            ordered.truncate(limit);
        }
        ordered.sort_unstable_by(|a, b| a.0.best_first(&b.0));
        ordered
    }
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
            // The tables are empty, so entries in the order of their keys fill
            // each page.
            let mut starts = Vec::new();
            let mut moves = IndexMoves::default();
            for id in ids {
                let claim = self.full_claim(txn, id)?;
                let (names, rank) = entry(&claim)?;
                self.claim_ranks
                    .put_with_flags(txn, PutFlags::APPEND, &id, &rank)
                    .map_err(TxnErr::from_heed)?;
                starts.extend(claim.interval.valid_at.map(|time| time_key(time, id)));
                for name in &names {
                    moves.add(Index::Service, id, None, Some(name));
                }
            }
            starts.sort_unstable();
            for key in &starts {
                self.claim_starts
                    .put_with_flags(txn, PutFlags::APPEND, key, &())
                    .map_err(TxnErr::from_heed)?;
            }
            moves.write(self, txn)?;
            self.mark_retrieval(txn)
        })
    }

    /// Compares what the upgrade made in this pot with the claims (`UPG-15`). A
    /// table without its mark is not used, and is made again.
    pub(super) fn compare_made(&self, made_ends: bool) -> Result<Option<Difference>, StoreError> {
        self.read_txn(|txn| {
            if made_ends && self.has_every_end(txn)? {
                let mut wanted = self.wanted_ends(txn)?;
                let stored = self.claim_ends.remap_types::<Bytes, Bytes>();
                for item in stored.iter(txn).map_err(map_heed_err)? {
                    let (key, start) = item.map_err(map_heed_err)?;
                    let wanted = wanted.remove(key).map(i64::to_be_bytes);
                    if wanted.as_ref().map(<[u8; 8]>::as_slice) != Some(start) {
                        return Ok(Some(Difference::at("claim_ends", key)));
                    }
                }
                if let Some(key) = wanted.keys().next() {
                    return Ok(Some(Difference::at("claim_ends", key)));
                }
            }
            match self.has_retrieval(txn)? {
                true => self.compare_retrieval(txn),
                false => Ok(None),
            }
        })
    }

    fn compare_retrieval(&self, txn: &RoTxn<'_>) -> Result<Option<Difference>, StoreError> {
        let differs = |table: &str, key: &[u8]| Ok(Some(Difference::at(table, key)));
        let mut starts = Vec::new();
        let mut services: BTreeMap<Vec<u8>, RoaringBitmap> = BTreeMap::new();
        let mut claims = self.claims.iter(txn).map_err(map_heed_err)?;
        let ranks = self.claim_ranks.remap_types::<Bytes, Bytes>();
        let mut ranks = ranks.iter(txn).map_err(map_heed_err)?;
        loop {
            let some = claims.by_ref().take(COMPARED_AT_ONCE);
            let some: Vec<_> = some.collect::<Result<_, _>>().map_err(map_heed_err)?;
            if some.is_empty() {
                break;
            }
            let made = in_parallel(&some, |(id, bytes)| {
                let claim = codec::decode_claim(&self.pot_id, bytes)?;
                let (names, rank) = entry(&claim)?;
                let start = claim.interval.valid_at.map(|time| time_key(time, id));
                Ok((id, names, rank, start))
            })?;
            for (id, names, rank, start) in made {
                let wanted = id.to_be_bytes();
                match ranks.next().transpose().map_err(map_heed_err)? {
                    Some((key, stored)) if key == wanted && stored == rank => {}
                    _ => return differs("claim_ranks", &wanted),
                }
                starts.extend(start);
                for name in names {
                    services.entry(name.into_bytes()).or_default().insert(id);
                }
            }
        }
        if let Some((key, _)) = ranks.next().transpose().map_err(map_heed_err)? {
            return differs("claim_ranks", key);
        }

        starts.sort_unstable();
        let mut starts = starts.iter();
        let stored = self.claim_starts.remap_types::<Bytes, Bytes>();
        for item in stored.iter(txn).map_err(map_heed_err)? {
            let (key, value) = item.map_err(map_heed_err)?;
            if starts.next().map(|key| key.as_slice()) != Some(key) || !value.is_empty() {
                return differs("claim_starts", key);
            }
        }
        if let Some(key) = starts.next() {
            return differs("claim_starts", key);
        }

        let stored = self.idx_service.remap_types::<Bytes, Bytes>();
        for item in stored.iter(txn).map_err(map_heed_err)? {
            let (name, bytes) = item.map_err(map_heed_err)?;
            let stored = RoaringBitmap::deserialize_from(bytes).ok();
            if stored.is_none() || stored != services.remove(name) {
                return differs("idx_service", name);
            }
        }
        match services.keys().next() {
            Some(name) => differs("idx_service", name),
            None => Ok(None),
        }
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
        let question = Question {
            stamp: self.retrieval_stamp(txn)?,
            filter: ClaimQueryFilter {
                active_at: None,
                ..filter.clone()
            },
            families: lookup.families.to_vec(),
            open: lookup.open,
            freshness: lookup.freshness,
            limit: lookup.limit,
        };
        let search = Search {
            lookup,
            question: Arc::new(question),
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

    /// When other claims hold than at `at`, if nobody writes.
    fn next_change(&self, txn: &RoTxn<'_>, at: UtcMicros) -> Result<UtcMicros, StoreError> {
        // Without every end nobody knows (`MAP-3`).
        if !self.has_every_end(txn)? {
            return Ok(at);
        }
        let last = time_key(at, u32::MAX);
        let later = (Bound::Excluded(&last[..]), Bound::Unbounded);
        let starts = self.claim_starts.range(txn, &later).map_err(map_heed_err)?;
        let ends = self.ends_after(txn, at)?;
        let start = starts.map(|one| one.map(|(key, ())| key)).next();
        let end = ends.map(|one| one.map(|(key, _)| key)).next();
        let mut next = UtcMicros(i64::MAX);
        for key in [start, end].into_iter().flatten() {
            next = next.min(read_time_key(key.map_err(map_heed_err)?)?.1);
        }
        Ok(next)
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
    question: Arc<Question>,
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
        let recency = |rank: &Standing<'_>| {
            recency_score(
                rank.start,
                self.at,
                DEFAULT_HALF_LIFE_SECS,
                self.lookup.freshness,
            )
        };
        let combine = |rank: &Standing<'_>, recency, fit, similarity| {
            combine_factors(
                Some(rank.strength),
                rank.confidence,
                recency,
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
            combine(&rank.standing, recency(&rank.standing), fit, similarity)
        };
        let matches = ids.len() as usize;
        let limit = self.lookup.limit;
        let keeps =
            !querying && !scoped && matches > SHORTLIST && (1..=SHORTLIST / 2).contains(&limit);
        let mut found = None;
        if keeps {
            let kept = &db.kept_pages;
            if let Some(kept) = kept.find(&self.question, family, self.at) {
                let mut winners = Winners(HashMap::with_capacity(kept.ids.len()));
                for &id in &kept.ids {
                    let rank = db.rank(txn, id)?;
                    winners.keep(id, &rank.standing, score(id, &rank).0);
                }
                let ordered = winners.best(&self.every_word, limit);
                // A record that was left out, also another one of a claim on
                // the page, must be worse than all of the page. On a tie the
                // key would decide, and nobody kept it.
                let worst = ordered.get(limit - 1).map(|(place, _)| place.score);
                if worst.is_some_and(|worst| worst > kept.bound(self.at)) {
                    found = Some((ordered, kept.distinct));
                }
            }
        }
        let (ordered, distinct) = if let Some(found) = found {
            found
        } else {
            let mut winners = Winners(HashMap::with_capacity(matches));
            let mut shortlist = Shortlist::default();
            let mut keep = |id, rank: &Standing<'txn>, score| {
                winners.keep(id, rank, score);
                if keeps {
                    let recency = if rank.start.is_some() { 0.0 } else { 0.5 };
                    shortlist.offer(id, score, || combine(rank, recency, None, None).0);
                }
            };
            // For a broad standing question, avoid a tree descent per claim.
            // Narrow families still seek straight to their own records.
            let ranked = db.claim_ranks.len(txn).map_err(map_heed_err)?;
            if !querying && !scoped && ids.len() * 8 > ranked {
                let mut seen = 0;
                for entry in db.claim_ranks.iter(txn).map_err(map_heed_err)? {
                    let (id, bytes) = entry.map_err(map_heed_err)?;
                    if ids.contains(id) {
                        let rank: Standing = SerdeBincode::bytes_decode(bytes)
                            .map_err(|e| StoreError::Internal(e.to_string()))?;
                        keep(id, &rank, combine(&rank, recency(&rank), None, None).0);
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
            let distinct = winners.0.len();
            if keeps {
                shortlist.cut();
                db.kept_pages.keep(KeptPage {
                    question: Arc::clone(&self.question),
                    family,
                    at: self.at,
                    until: db.next_change(txn, self.at)?,
                    distinct,
                    ids: shortlist.best.iter().map(|&(_, _, id)| id).collect(),
                    others: shortlist.others,
                });
            }
            (winners.best(&self.every_word, limit), distinct)
        };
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
    use potpie_store::delta::{Change, Delta};
    use potpie_store::{
        ClaimIndex, Embedder, HashEmbedder, LocalStoreOptions, Near, PotId, Reader,
    };
    use proptest::prelude::*;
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

    const SECOND: i64 = UtcMicros::MICROS_PER_SEC;
    const DAY: i64 = 86_400 * SECOND;

    /// A claim on the timeline that began at `start`.
    fn event(number: usize, start: i64) -> ClaimRow {
        let id = format!("e{number:04}");
        let mut event = row(&id, &format!("activity:{number}"), "TOUCHED", "service:web");
        event.interval.valid_at = Some(UtcMicros(start));
        event
    }

    fn timeline(limit: usize) -> ExactLookup<'static> {
        ExactLookup {
            families: &[Include::Timeline],
            open: false,
            services: vec![],
            topology: None,
            query: "",
            near: None,
            freshness: FreshnessPreference::Balanced,
            limit,
        }
    }

    fn kept(store: &LmdbStore) -> Vec<Arc<KeptPage>> {
        let db = store.pool.get_or_open(&pot()).unwrap();
        let pages = db.kept_pages.0.lock().unwrap();
        pages.clone()
    }

    /// The answer in a form that differs if any bit of a score does.
    fn exactly(pages: &BTreeMap<Include, ClaimPage>) -> String {
        let pages = pages.iter().map(|(family, page)| {
            let best = page.best.iter().map(|hit| {
                let id = &hit.claim.record_id;
                (id, hit.score.to_bits(), hit.breakdown, hit.has_words)
            });
            let best: Vec<_> = best.collect();
            format!("{family:?} {} {} {best:?}", page.matches, page.distinct)
        });
        pages.collect::<Vec<_>>().join("\n")
    }

    /// Asks, checks the answer against a full scan, and returns when the scan
    /// was that the answer came from.
    fn scanned_at(store: &LmdbStore, at: i64, lookup: &ExactLookup<'_>) -> i64 {
        let answer = exactly(&ask(store, at, lookup).unwrap());
        let before = kept(store);
        let db = store.pool.get_or_open(&pot()).unwrap();
        db.kept_pages.0.lock().unwrap().clear();
        assert_eq!(answer, exactly(&ask(store, at, lookup).unwrap()), "at {at}");
        db.kept_pages.0.lock().unwrap().clone_from(&before);
        before.last().expect("a page is kept").at.0
    }

    /// 300 claims, one second apart.
    fn events() -> (TempDir, LmdbStore) {
        let dir = TempDir::new().unwrap();
        let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        add(&store, (0..300).map(|n| event(n, NOW - n as i64 * SECOND)));
        (dir, store)
    }

    /// MAP-5: a kept page has the scores of the moment that asks, and only
    /// while time takes nobody in or out.
    #[test]
    fn a_kept_page_lasts_until_a_claim_starts_or_ends() {
        let (_dir, store) = events();
        let page = timeline(12);
        assert_eq!(scanned_at(&store, NOW, &page), NOW);
        assert_eq!(scanned_at(&store, NOW + DAY, &page), NOW);
        let score = |at| ask(&store, at, &page).unwrap()[&Include::Timeline].best[0].score;
        assert!(score(NOW + DAY) < score(NOW));
        // The clock went back, first with the same claims.
        assert_eq!(scanned_at(&store, NOW + 9, &page), NOW);
        let older = NOW - 1;
        assert_eq!(scanned_at(&store, older, &page), older);
        assert_eq!(scanned_at(&store, NOW + 9, &page), NOW + 9);
        assert_eq!(scanned_at(&store, NOW + 5, &page), NOW + 5);

        let mut ends = event(301, NOW);
        ends.interval.valid_until = Some(UtcMicros(NOW + 50));
        add(&store, [event(300, NOW + 20), ends]);
        for (at, scanned) in [
            (NOW, NOW),
            (NOW + 19, NOW),
            (NOW + 20, NOW + 20),
            (NOW + 49, NOW + 20),
            (NOW + 50, NOW + 50),
            (NOW + DAY, NOW + 50),
        ] {
            assert_eq!(scanned_at(&store, at, &page), scanned);
        }
    }

    #[test]
    fn a_kept_page_belongs_to_one_revision_and_its_indexes() {
        let (_dir, store) = events();
        let page = timeline(12);
        assert_eq!(scanned_at(&store, NOW, &page), NOW);
        // Vectors are no part of it.
        let embedder = HashEmbedder::default();
        store.embed_claims(&pot(), &embedder, usize::MAX).unwrap();
        assert_eq!(scanned_at(&store, NOW + 1, &page), NOW);
        // The same number of claims, and other ones.
        let db = store.pool.get_or_open(&pot()).unwrap();
        let first = event(0, NOW);
        let mut better = first.clone();
        better.evidence_strength = EvidenceStrength::Attested;
        let delta = Delta {
            entities: vec![],
            claims: vec![Change {
                before: Some(first),
                after: Some(better),
            }],
        };
        db.write_txn(|txn| crate::commit(&db, txn, &delta, None, true, "test").map(drop))
            .unwrap();
        assert_eq!(scanned_at(&store, NOW + 2, &page), NOW + 2);
        assert_eq!(kept(&store).len(), 1);
        // Without the mark of the indexes no page counts, kept or not.
        db.write_txn(|txn| {
            db.meta.delete(txn, REVISION).map_err(TxnErr::from_heed)?;
            Ok(())
        })
        .unwrap();
        let filter = ClaimQueryFilter {
            active_at: Some(UtcMicros(NOW + 2)),
            ..Default::default()
        };
        let whole = Reader::whole(&pot());
        assert!(store.exact_pages(&whole, &filter, &page).unwrap().is_none());
        db.complete_retrieval().unwrap();
        // Another reader never gets a page of the whole pot.
        let some = potpie_core::visibility::Allowed::only(vec![1], &[]).unwrap();
        let restricted = Reader {
            pot_id: pot(),
            allowed: Some(Arc::new(some)),
        };
        let pages = store.exact_pages(&restricted, &filter, &page).unwrap();
        assert!(pages.is_none());
    }

    #[test]
    fn every_other_question_has_a_kept_page_of_its_own() {
        let (_dir, store) = events();
        let raw = ExactLookup {
            families: &[Include::RawGraph],
            ..timeline(12)
        };
        let both = ExactLookup {
            families: &[Include::Timeline, Include::RawGraph],
            ..timeline(12)
        };
        let fresh = ExactLookup {
            freshness: FreshnessPreference::Fresh,
            ..timeline(12)
        };
        let historical = ExactLookup {
            freshness: FreshnessPreference::Historical,
            ..timeline(12)
        };
        let questions = [timeline(12), timeline(13), raw, both, fresh, historical];
        for (at, question) in (NOW..).zip(&questions) {
            assert_eq!(scanned_at(&store, at, question), at);
        }
        assert_eq!(kept(&store).len(), 7);
        // Another filter, with the same number of claims.
        let filter = ClaimQueryFilter {
            active_at: Some(UtcMicros(NOW + 10)),
            predicates: vec!["TOUCHED".into()],
            ..Default::default()
        };
        let whole = Reader::whole(&pot());
        store.exact_pages(&whole, &filter, &timeline(12)).unwrap();
        assert_eq!(kept(&store).last().unwrap().at.0, NOW + 10);

        // A page that needs most of the shortlist, a scope or a text keeps none.
        let count = kept(&store).len();
        let scoped = ExactLookup {
            services: vec!["web".into()],
            ..timeline(12)
        };
        let text = ExactLookup {
            services: vec!["web".into()],
            query: "touched",
            ..timeline(12)
        };
        for question in [timeline(SHORTLIST / 2 + 1), scoped, text] {
            ask(&store, NOW + 11, &question).unwrap();
        }
        assert_eq!(kept(&store).len(), count);
        // What is kept has a bound.
        for (at, limit) in (NOW + 12..).zip((1..=SHORTLIST / 2).chain(1..=SHORTLIST / 2)) {
            for freshness in [FreshnessPreference::Fresh, FreshnessPreference::Balanced] {
                let question = ExactLookup {
                    freshness,
                    ..timeline(limit)
                };
                ask(&store, at, &question).unwrap();
            }
        }
        let pages = kept(&store);
        assert_eq!(pages.len(), KEPT_PAGES);
        assert!(pages.iter().all(|page| page.ids.len() == SHORTLIST));
    }

    /// RNK-5: the key decides between equal scores, and the page keeps no key.
    #[test]
    fn a_tie_at_the_end_of_a_page_needs_a_scan() {
        let dir = TempDir::new().unwrap();
        let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        add(&store, (0..300).map(|n| event(n, 0)));
        let page = timeline(12);
        for at in [NOW, NOW + 1, NOW + DAY] {
            assert_eq!(scanned_at(&store, at, &page), at);
        }
        // Twelve better ones end the tie at the cut. Among them it is no matter.
        add(&store, (300..312).map(|n| event(n, NOW)));
        assert_eq!(scanned_at(&store, NOW, &page), NOW);
        assert_eq!(scanned_at(&store, NOW + 1, &page), NOW);
    }

    /// The best records can all be of a few claims, too few for a page.
    #[test]
    fn a_shortlist_with_too_few_claims_needs_a_scan() {
        let dir = TempDir::new().unwrap();
        let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        let mut events: Vec<_> = (0..300)
            .map(|n| event(n, NOW - n as i64 * SECOND))
            .collect();
        for event in &mut events[..200] {
            event.claim_key = "key".into();
        }
        add(&store, events);
        assert_eq!(scanned_at(&store, NOW, &timeline(1)), NOW);
        assert_eq!(scanned_at(&store, NOW + 1, &timeline(1)), NOW);
        for at in [NOW, NOW + 1] {
            assert_eq!(scanned_at(&store, at, &timeline(2)), at);
        }
    }

    /// What is new now loses to what was always more certain. That can also be
    /// another record of a claim on the page.
    #[test]
    fn a_page_that_age_can_change_needs_a_scan() {
        for same_claims in [false, true] {
            let dir = TempDir::new().unwrap();
            let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
            let new = (0..200).map(|n| event(n, NOW - n as i64 * 60 * SECOND));
            let old = (0..200).map(|n| {
                let mut old = event(200 + n, NOW - 1_000 * DAY - n as i64);
                old.evidence_strength = EvidenceStrength::Attested;
                old.confidence = Some(0.76);
                if same_claims {
                    old.claim_key = format!("key-e{n:04}");
                }
                old
            });
            add(&store, new.chain(old));
            let page = timeline(12);
            let first = |at| {
                let pages = ask(&store, at, &page).unwrap();
                pages[&Include::Timeline].best[0].claim.record_id.clone()
            };
            assert_eq!(scanned_at(&store, NOW, &page), NOW);
            assert_eq!(first(NOW), "e0000");
            assert_eq!(scanned_at(&store, NOW + DAY, &page), NOW);
            let later = NOW + 400 * DAY;
            assert_eq!(scanned_at(&store, later, &page), later);
            assert_eq!(first(later), "e0200");
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]

        /// Whatever the claims are and whenever somebody asks, a kept page is
        /// the page of a full scan. `scanned_at` compares them.
        #[test]
        fn a_kept_page_is_the_page_of_a_full_scan(
            claims in prop::collection::vec(
                (
                    0usize..260,
                    // Many are new, and what is old and certain wins later.
                    prop_oneof![
                        6 => (Just((EvidenceStrength::Stated, Some(1.0))), -10i64..20),
                        1 => (Just((EvidenceStrength::Attested, Some(0.76))), 0i64..200),
                        2 => (Just((EvidenceStrength::Deterministic, Some(0.65))), 100i64..200),
                    ],
                    prop::bool::weighted(0.95),
                    prop::option::weighted(0.05, 0i64..90),
                    1usize..3,
                ),
                250..420,
            ),
            // Otherwise every claim holds all the time, and pages last.
            changes in any::<bool>(),
            steps in prop::collection::vec((0i64..40, 0i64..DAY), 1..8),
            limit in 1usize..30,
            freshness in prop::sample::select(vec![
                FreshnessPreference::Fresh,
                FreshnessPreference::Balanced,
                FreshnessPreference::Historical,
            ]),
        ) {
            let dir = TempDir::new().unwrap();
            let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
            let claims = claims.into_iter().enumerate().map(|(n, claim)| {
                let (key, ((strength, confidence), age), starts, end, sources) = claim;
                let mut event = event(n, 0);
                event.claim_key = format!("key-{key}");
                event.evidence_strength = strength;
                event.confidence = confidence;
                let age = if changes { age } else { age.max(1) };
                event.interval.valid_at = starts.then_some(UtcMicros(NOW - age * DAY + n as i64));
                let end = end.filter(|_| changes);
                event.interval.invalid_at = end.map(|end| UtcMicros(NOW + end * DAY));
                event.source_refs = (0..sources).map(|one| one.to_string()).collect();
                event
            });
            add(&store, claims);
            let page = ExactLookup { freshness, ..timeline(limit) };
            let mut at = NOW;
            scanned_at(&store, at, &page);
            for (days, rest) in steps {
                at += days * DAY + rest;
                scanned_at(&store, at, &page);
            }
        }
    }
}
