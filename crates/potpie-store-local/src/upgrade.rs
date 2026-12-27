//! Rewriting a pot of home format 4 for the upgrade to format 5 (`UPG-15` in
//! `spec/rust-port/core-invariants.md`).

use std::fs;
use std::path::Path;

use heed::types::Bytes;
use heed::{Env, EnvFlags, EnvOpenOptions, PutFlags, WithoutTls};
use potpie_core::claims::ClaimRow;
use potpie_core::identity::pot_dir_name;
use potpie_core::journal::JournalState;
use potpie_store::{DurabilityMode, LocalStoreOptions, StoreError};

use crate::db::{map_heed_err, PotDb, MAX_NAMED_DBS};
use crate::{codec, retrieval};

/// Converts an entry of the old pot. It gets the name of the table and the
/// value, and it cannot drop the entry.
///
/// It sees every entry that the rewrite does not convert itself, and also those
/// of a pot that is in format 5 already, which it returns as they are.
pub type Convert<'a> = &'a (dyn Fn(&str, &[u8]) -> Result<Vec<u8>, StoreError> + Sync);

/// What a rewrite found in a pot.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Rewritten {
    /// Nothing if the pot does not say whose it is.
    pub pot_id: Option<String>,
    pub entities: usize,
    pub claims: usize,
    pub plans: usize,
    pub inbox_items: usize,
    /// Claims and entities that no record could stand for. They keep the bytes
    /// that they had, and a read finds in them what it found before.
    pub kept: usize,
}

/// How much one batch of rows holds. The threads share a batch, and a
/// transaction ends after some of them, so that neither grows with the pot.
const BATCH_ROWS: usize = 8 * 1024;
const BATCH_BYTES: usize = 8 << 20;
const TXN_BYTES: usize = 64 << 20;

/// Writes the LMDB file of the pot in `from` anew into the folder `to`, with
/// claims and entities as records and every table in the order of its keys, so
/// that its pages are full. `from` is only read, and nobody may write to it.
///
/// The indexes for exact questions (`MAP-4`) are made here. A pot of format 4
/// can lack them, and its first question would have to wait for them.
pub fn rewrite_pot(from: &Path, to: &Path, convert: Convert<'_>) -> Result<Rewritten, StoreError> {
    fs::create_dir_all(to)
        .map_err(|e| StoreError::Internal(format!("create pot dir {}: {e}", to.display())))?;
    // Without a lock, not even `lock.mdb` changes.
    let old = open(from, EnvFlags::READ_ONLY | EnvFlags::NO_LOCK, None)?;
    let map_size = old.info().map_size;
    let done = {
        let new = open(
            to,
            EnvFlags::NO_SYNC | EnvFlags::NO_META_SYNC,
            Some(map_size),
        )?;
        let done = copy(&old, &new, from, convert)?;
        new.force_sync().map_err(map_heed_err)?;
        done
    };
    if let Some(pot_id) = &done.pot_id {
        let options = LocalStoreOptions {
            durability: DurabilityMode::Bulk,
            initial_map_bytes: map_size,
            ..LocalStoreOptions::default()
        };
        let db = PotDb::open(pot_id, to, options)?;
        // A pot with a claim that cannot be read has no such indexes. Its
        // questions read the claims, as they did before.
        db.prepare_retrieval();
        db.force_sync()?;
    }
    Ok(done)
}

fn open(
    dir: &Path,
    flags: EnvFlags,
    map_size: Option<usize>,
) -> Result<Env<WithoutTls>, StoreError> {
    let mut options = EnvOpenOptions::new().read_txn_without_tls();
    options.max_dbs(MAX_NAMED_DBS);
    if let Some(map_size) = map_size {
        options.map_size(map_size);
    }
    // SAFETY: the old pot is only read. The new one is nobody else's yet, and it
    // is synced before anyone relies on it.
    unsafe {
        options.flags(flags);
        options.open(dir)
    }
    .map_err(|e| StoreError::Internal(format!("open lmdb {}: {e}", dir.display())))
}

type Row<'a> = (&'a [u8], &'a [u8]);

fn copy(
    old: &Env<WithoutTls>,
    new: &Env<WithoutTls>,
    from: &Path,
    convert: Convert<'_>,
) -> Result<Rewritten, StoreError> {
    let rtxn = old.read_txn().map_err(map_heed_err)?;
    let table = |name: Option<&str>| {
        old.open_database::<Bytes, Bytes>(&rtxn, name)
            .map_err(map_heed_err)
    };
    let mut names = Vec::new();
    if let Some(main) = table(None)? {
        for item in main.iter(&rtxn).map_err(map_heed_err)? {
            let (name, _) = item.map_err(map_heed_err)?;
            let name = std::str::from_utf8(name);
            names.push(name.map_err(|e| StoreError::Internal(format!("a table name: {e}")))?);
        }
    }
    let journal = match table(Some("meta"))? {
        Some(meta) => meta.get(&rtxn, b"journal_state").map_err(map_heed_err)?,
        None => None,
    };
    let journal: Option<JournalState> = journal
        .map(serde_json::from_slice)
        .transpose()
        .map_err(|e| StoreError::Internal(format!("corrupt journal_state: {e}")))?;
    let first = match table(Some("claims"))? {
        Some(claims) => claims.first(&rtxn).map_err(map_heed_err)?,
        None => None,
    };
    let first = first.and_then(|(_, bytes)| codec::decode_claim("", bytes).ok());
    // A record leaves out the ID of its own pot, so a wrong one must not get in.
    let ids = journal.map(|journal| journal.pot_id).into_iter();
    let ids = ids.chain(first.map(|claim| claim.pot_id));
    let folder = from.file_name().unwrap_or_default();
    let mut done = Rewritten {
        pot_id: ids
            .into_iter()
            .find(|id| folder == pot_dir_name(id).as_str()),
        ..Rewritten::default()
    };

    let mut wtxn = new.write_txn().map_err(map_heed_err)?;
    let mut in_txn = 0;
    for name in names {
        let Some(source) = table(Some(name))? else {
            continue;
        };
        let target = new
            .create_database::<Bytes, Bytes>(&mut wtxn, Some(name))
            .map_err(map_heed_err)?;
        if retrieval::TABLES.contains(&name) {
            continue;
        }
        let entries = source.len(&rtxn).map_err(map_heed_err)? as usize;
        match name {
            "claims" => done.claims = entries,
            "entities" => done.entities = entries,
            "plans" => done.plans = entries,
            "inbox" => done.inbox_items = entries,
            _ => {}
        }
        let pot_id = done.pot_id.as_deref();
        let one = |(key, value): Row<'_>| -> Result<Option<Vec<u8>>, StoreError> {
            let record = match name {
                "claims" => pot_id.and_then(|pot_id| claim_record(pot_id, value)),
                "entities" => entity_record(key, value),
                "meta" if key == retrieval::REVISION.as_bytes() => return Ok(None),
                _ => return convert(name, value).map(Some),
            };
            Ok(Some(record.unwrap_or_else(|| value.to_vec())))
        };
        let is_row = matches!(name, "claims" | "entities");
        let mut rows = source.iter(&rtxn).map_err(map_heed_err)?.peekable();
        while rows.peek().is_some() {
            let (mut batch, mut size) = (Vec::new(), 0);
            while batch.len() < BATCH_ROWS && size < BATCH_BYTES {
                let Some(row) = rows.next() else { break };
                let row: Row<'_> = row.map_err(map_heed_err)?;
                size += row.1.len();
                batch.push(row);
            }
            for ((key, _), value) in batch.iter().zip(in_parallel(&batch, one)?) {
                let Some(value) = value else { continue };
                done.kept += usize::from(is_row && value.first() == Some(&b'{'));
                in_txn += value.len();
                target
                    .put_with_flags(&mut wtxn, PutFlags::APPEND, key, &value)
                    .map_err(map_heed_err)?;
            }
            if in_txn > TXN_BYTES {
                wtxn.commit().map_err(map_heed_err)?;
                wtxn = new.write_txn().map_err(map_heed_err)?;
                in_txn = 0;
            }
        }
    }
    wtxn.commit().map_err(map_heed_err)?;
    Ok(done)
}

/// Runs `one` on each row, on all cores, and returns the results in order.
fn in_parallel<'a, T: Send>(
    rows: &[Row<'a>],
    one: impl Fn(Row<'a>) -> Result<T, StoreError> + Sync,
) -> Result<Vec<T>, StoreError> {
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    let share = rows.len().div_ceil(workers).max(1);
    let some = |rows: &[Row<'a>]| {
        rows.iter()
            .map(|row| one(*row))
            .collect::<Result<Vec<_>, _>>()
    };
    if rows.len() <= share {
        return some(rows);
    }
    let some = &some;
    std::thread::scope(|scope| {
        let parts: Vec<_> = rows
            .chunks(share)
            .map(|rows| scope.spawn(move || some(rows)))
            .collect();
        let mut all = Vec::with_capacity(rows.len());
        for part in parts {
            let part = part.join();
            all.extend(part.map_err(|_| StoreError::Internal("a rewrite failed".into()))??);
        }
        Ok(all)
    })
}

/// The record of a claim, if it reads back as the row does (`ROW-2`).
fn claim_record(pot_id: &str, bytes: &[u8]) -> Option<Vec<u8>> {
    let claim: ClaimRow = codec::decode_claim(pot_id, bytes).ok()?;
    let record = codec::encode_claim(pot_id, &claim).ok()?;
    (codec::decode_claim(pot_id, &record).ok()? == claim).then_some(record)
}

/// The same for an entity. One that names another key than its own stays as it
/// is, because a record would hide that.
fn entity_record(key: &[u8], bytes: &[u8]) -> Option<Vec<u8>> {
    let key = std::str::from_utf8(key).ok()?;
    let entity = codec::decode_entity(key, bytes).ok()?;
    let record = codec::encode_entity(&entity).ok()?;
    (codec::decode_entity(key, &record).ok()? == entity).then_some(record)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adopt::WholePot;
    use crate::{journal, LmdbStore};
    use potpie_core::journal::CommitHeader;
    use potpie_store::delta::Delta;
    use potpie_store::restore::CommitFilter;
    use potpie_store::{conformance, GraphAnalytics, GraphJournal, PotId};

    /// Every commit with its changes, newest first.
    fn history(store: &LmdbStore, pot: &PotId) -> Vec<(CommitHeader, Delta)> {
        let every = CommitFilter {
            limit: 1_000,
            ..CommitFilter::default()
        };
        let commits = store.list_commits(pot, &every).unwrap().commits;
        let changes = commits
            .iter()
            .map(|commit| store.get_commit(pot, &commit.commit_id).unwrap().unwrap());
        changes.collect()
    }

    /// Gives a pot the rows of format 4, without the indexes that it can lack.
    /// It returns the bytes of an entity under the key of another one, as only
    /// a damaged pot can have it.
    fn make_old(store: &LmdbStore, pot: &PotId, whole: &WholePot) -> Vec<u8> {
        let db = store.pool.get_or_open(pot).unwrap();
        db.write_txn(|txn| {
            for claim in &whole.claims {
                let at = db.claim_by_record_id.get(txn, &claim.record_id);
                let at = at.unwrap().unwrap();
                let json = serde_json::to_vec(claim).unwrap();
                db.claims.put(txn, &at, &json).unwrap();
            }
            for entity in &whole.entities {
                let json = serde_json::to_vec(entity).unwrap();
                db.entities.put(txn, entity.key.as_str(), &json).unwrap();
            }
            let json = serde_json::to_vec(&whole.entities[0]).unwrap();
            db.entities.put(txn, "service:other", &json).unwrap();
            db.claim_starts.clear(txn).unwrap();
            db.claim_ranks.clear(txn).unwrap();
            db.idx_service.clear(txn).unwrap();
            db.meta.delete(txn, retrieval::REVISION).unwrap();
            for table in [&db.commits, &db.commit_deltas] {
                let stored = table.iter(txn).unwrap().map(|item| {
                    let (sequence, value) = item.unwrap();
                    (sequence, journal::unpack(value).unwrap().into_owned())
                });
                for (sequence, value) in stored.collect::<Vec<_>>() {
                    table.put(txn, &sequence, &value).unwrap();
                }
            }
            Ok(json)
        })
        .unwrap()
    }

    /// UPG-15.
    #[test]
    fn a_rewrite_changes_the_form_of_the_rows_and_nothing_else() {
        let folder = tempfile::tempdir().unwrap();
        let [old, new, again] = ["old", "new", "again"].map(|name| folder.path().join(name));
        let pot = PotId::from("pot-candidates");
        let inner = pot_dir_name(pot.as_str());
        let options = LocalStoreOptions::default();
        let (before, commits, misplaced) = {
            let store = LmdbStore::open(&old, options).unwrap();
            conformance::verify_candidates_contract(&store);
            // What an upgrade from a Python release kept (`UPG-14`).
            let db = store.pool.get_or_open(&pot).unwrap();
            db.write_txn(|txn| {
                let plan = br#"{"status":"invalid"}"#;
                db.legacy.put(txn, "plan/one", plan).unwrap();
                Ok(())
            })
            .unwrap();
            let whole = store.whole(&pot).unwrap();
            let misplaced = make_old(&store, &pot, &whole);
            let commits = history(&store, &pot);
            assert!(!commits.is_empty());
            (whole, commits, misplaced)
        };
        let file = |root: &Path| fs::read(root.join(&inner).join("data.mdb")).unwrap();
        let bytes = file(&old);

        let convert = |table: &str, value: &[u8]| {
            assert!(!["claims", "entities", "claim_ranks"].contains(&table));
            journal::upgrade_v4(table, value)
        };
        let done = rewrite_pot(&old.join(&inner), &new.join(&inner), &convert).unwrap();
        assert_eq!(done.pot_id.as_deref(), Some(pot.as_str()));
        assert_eq!(done.claims, before.claims.len());
        assert_eq!(done.kept, 1);
        assert_eq!(file(&old), bytes);
        // The rows are records now, and a second rewrite accepts them.
        let twice = rewrite_pot(&new.join(&inner), &again.join(&inner), &convert).unwrap();
        assert_eq!((twice.claims, twice.kept), (done.claims, 1));

        for root in [new, again] {
            let store = LmdbStore::open(root, options).unwrap();
            let db = store.pool.get_or_open(&pot).unwrap();
            db.read_txn(|txn| {
                // The first question finds its indexes, and does not make them.
                assert!(db.has_retrieval(txn)?);
                for item in db.claims.iter(txn).unwrap() {
                    assert_ne!(item.unwrap().1[0], b'{');
                }
                let kept = db.entities.get(txn, "service:other").unwrap();
                assert_eq!(kept, Some(misplaced.as_slice()));
                Ok(())
            })
            .unwrap();
            db.write_txn(|txn| {
                db.entities.delete(txn, "service:other").unwrap();
                Ok(())
            })
            .unwrap();
            assert_eq!(store.whole(&pot).unwrap(), before);
            assert_eq!(history(&store, &pot), commits);
            assert!(store.check_indexes(&pot, false).unwrap().is_empty());
        }
    }
}
