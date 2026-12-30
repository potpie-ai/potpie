//! Rewriting a pot of home format 4 for the upgrade to format 5 (`UPG-15` in
//! `spec/rust-port/core-invariants.md`).

use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::Path;

use heed::types::Bytes;
use heed::{Env, EnvFlags, EnvOpenOptions, PutFlags, RoTxn, WithoutTls};
use potpie_core::claims::ClaimRow;
use potpie_core::identity::pot_dir_name;
use potpie_core::journal::JournalState;
use potpie_store::{DurabilityMode, LocalStoreOptions, StoreError};

use crate::db::{map_heed_err, PotDb, MAX_NAMED_DBS};
use crate::{codec, journal, retrieval};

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

/// Whether the pot in `dir` has a file of LMDB without a page. A stop leaves it
/// between the moment when LMDB makes the file and its first write, and the next
/// opener goes on as with a new pot.
pub fn is_blank(dir: &Path) -> bool {
    fs::metadata(dir.join("data.mdb")).is_ok_and(|file| file.len() == 0)
}

/// Makes the LMDB file of a pot without a table in `dir`, as that opener does.
pub fn write_blank(dir: &Path) -> Result<(), StoreError> {
    let env = open(dir, EnvFlags::empty(), None)?;
    env.force_sync().map_err(map_heed_err)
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

fn table_names<'a>(env: &Env<WithoutTls>, txn: &'a RoTxn<'_>) -> Result<Vec<&'a str>, StoreError> {
    let main = env.open_database::<Bytes, Bytes>(txn, None);
    let mut names = Vec::new();
    if let Some(main) = main.map_err(map_heed_err)? {
        for item in main.iter(txn).map_err(map_heed_err)? {
            let (name, _) = item.map_err(map_heed_err)?;
            let name = std::str::from_utf8(name);
            names.push(name.map_err(|e| StoreError::Internal(format!("a table name: {e}")))?);
        }
    }
    Ok(names)
}

/// Whose pot the old one in `from` is, if it says so.
fn pot_id(
    old: &Env<WithoutTls>,
    rtxn: &RoTxn<'_>,
    from: &Path,
) -> Result<Option<String>, StoreError> {
    let table = |name| {
        old.open_database::<Bytes, Bytes>(rtxn, Some(name))
            .map_err(map_heed_err)
    };
    let journal = match table("meta")? {
        Some(meta) => meta.get(rtxn, b"journal_state").map_err(map_heed_err)?,
        None => None,
    };
    let journal: Option<JournalState> = journal
        .map(serde_json::from_slice)
        .transpose()
        .map_err(|e| StoreError::Internal(format!("corrupt journal_state: {e}")))?;
    let first = match table("claims")? {
        Some(claims) => claims.first(rtxn).map_err(map_heed_err)?,
        None => None,
    };
    let first = first.and_then(|(_, bytes)| codec::decode_claim("", bytes).ok());
    // A record leaves out the ID of its own pot, so a wrong one must not get in.
    let ids = journal.map(|journal| journal.pot_id).into_iter();
    let mut ids = ids.chain(first.map(|claim| claim.pot_id));
    let folder = from.file_name().unwrap_or_default();
    Ok(ids.find(|id| folder == pot_dir_name(id).as_str()))
}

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
    let names = table_names(old, &rtxn)?;
    let mut done = Rewritten {
        pot_id: pot_id(old, &rtxn, from)?,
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
pub(crate) fn in_parallel<R: Copy + Sync, T: Send>(
    rows: &[R],
    one: impl Fn(R) -> Result<T, StoreError> + Sync,
) -> Result<Vec<T>, StoreError> {
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    let share = rows.len().div_ceil(workers).max(1);
    let some = |rows: &[R]| {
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

/// The first entry that the new stores do not give back as the old ones do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Difference {
    pub table: String,
    pub key: String,
}

impl Difference {
    pub(crate) fn new(table: &str, key: impl fmt::Display) -> Self {
        Self {
            table: table.to_owned(),
            key: key.to_string(),
        }
    }

    /// Names a claim by its number, also where the key starts with a time.
    pub(crate) fn at(table: &str, key: &[u8]) -> Self {
        let number = match (table, key) {
            ("claims" | "claim_pending" | "claim_ranks", &[a, b, c, d])
            | ("claim_ends" | "claim_starts", &[.., a, b, c, d]) => {
                Some(u32::from_be_bytes([a, b, c, d]).into())
            }
            ("commits" | "commit_deltas", key) => key.try_into().ok().map(u64::from_be_bytes),
            _ => None,
        };
        match (number, std::str::from_utf8(key)) {
            (Some(number), _) => Self::new(table, number),
            (None, Ok(text)) => Self::new(table, text),
            (None, Err(_)) => {
                let hex: Vec<_> = key.iter().map(|byte| format!("{byte:02x}")).collect();
                Self::new(table, hex.concat())
            }
        }
    }
}

impl fmt::Display for Difference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "table {}, key {}", self.table, self.key)
    }
}

/// Reads the pot that [`rewrite_pot`] wrote to `to` in a new environment, and
/// compares each entry with the pot in `from`, by what a read makes of it
/// (`UPG-15`). What the rewrite made itself is compared with the claims: the
/// indexes for exact questions, and the ends of claims if the old pot had not
/// marked them as complete.
pub fn compare_pot(from: &Path, to: &Path) -> Result<Option<Difference>, StoreError> {
    let [old, new] = [from, to].map(|dir| open(dir, EnvFlags::READ_ONLY | EnvFlags::NO_LOCK, None));
    let (old, new) = (old?, new?);
    let old_txn = old.read_txn().map_err(map_heed_err)?;
    let new_txn = new.read_txn().map_err(map_heed_err)?;
    let pot_id = pot_id(&old, &old_txn, from)?;
    let pot_id = pot_id.as_deref();
    let old_names = table_names(&old, &old_txn)?;
    let mut names = table_names(&new, &new_txn)?;
    names.extend(old_names);
    names.sort_unstable();
    names.dedup();

    let made_ends = {
        let meta = old.open_database::<Bytes, Bytes>(&old_txn, Some("meta"));
        let meta = meta.map_err(map_heed_err)?;
        let get = |key: &[u8]| match meta {
            Some(meta) => meta.get(&old_txn, key).map_err(map_heed_err),
            None => Ok(None),
        };
        get(ENDS)? != Some(get(b"revision")?.unwrap_or(&[0; 8]))
    };

    for name in names {
        if retrieval::TABLES.contains(&name) || (name == "claim_ends" && made_ends) {
            continue;
        }
        let is_made = |key: &[u8]| {
            name == "meta" && (key == retrieval::REVISION.as_bytes() || (key == ENDS && made_ends))
        };
        let tables = [(&old, &old_txn), (&new, &new_txn)].map(|(env, txn)| {
            let table = env.open_database::<Bytes, Bytes>(txn, Some(name));
            let rows = table.and_then(|table| table.map(|table| table.iter(txn)).transpose());
            rows.map(|rows| {
                let rows = rows.into_iter().flatten();
                rows.filter(|row| !row.as_ref().is_ok_and(|(key, _)| is_made(key)))
            })
        });
        let [olds, news] = tables;
        let (mut olds, mut news) = (olds.map_err(map_heed_err)?, news.map_err(map_heed_err)?);
        loop {
            let (mut batch, mut size) = (Vec::new(), 0);
            let (mut alone, mut is_over) = (None, false);
            while !is_over && batch.len() < BATCH_ROWS && size < BATCH_BYTES {
                let old = olds.next().transpose().map_err(map_heed_err)?;
                let new = news.next().transpose().map_err(map_heed_err)?;
                match (old, new) {
                    (Some((key, old)), Some((other, new))) if key == other => {
                        size += old.len();
                        batch.push((key, old, new));
                    }
                    // The key that comes first is in one of them only.
                    (old, new) => {
                        alone = old.into_iter().chain(new).map(|(key, _)| key).min();
                        is_over = true;
                    }
                }
            }
            let same = in_parallel(&batch, |(key, old, new)| {
                Ok(is_same(name, pot_id, key, old, new))
            })?;
            let changed = same.iter().position(|same| !same).map(|at| batch[at].0);
            if let Some(key) = changed.or(alone) {
                return Ok(Some(Difference::at(name, key)));
            }
            if is_over {
                break;
            }
        }
    }
    drop(new_txn);
    // Only one environment of a pot can be open.
    drop(new);
    match pot_id {
        Some(pot_id) => {
            PotDb::open(pot_id, to, LocalStoreOptions::default())?.compare_made(made_ends)
        }
        // The rewrite made nothing for a pot that does not say whose it is.
        None => Ok(None),
    }
}

/// Whether two files hold the same bytes. A file that is not there is empty.
pub fn same_bytes(old: &Path, new: &Path) -> io::Result<bool> {
    let open = |path: &Path| match File::open(path) {
        Ok(file) => Ok(Some(file)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    };
    let (mut old, mut new) = (open(old)?, open(new)?);
    let mut parts = [vec![0; 1 << 20], vec![0; 1 << 20]];
    let fill = |file: &mut Option<File>, part: &mut [u8]| {
        let mut size = 0;
        while let Some(file) = file.as_mut().filter(|_| size < part.len()) {
            match file.read(&mut part[size..])? {
                0 => break,
                read => size += read,
            }
        }
        io::Result::Ok(size)
    };
    loop {
        let [left, right] = &mut parts;
        let sizes = (fill(&mut old, left)?, fill(&mut new, right)?);
        if sizes.0 != sizes.1 || left[..sizes.0] != right[..sizes.0] {
            return Ok(false);
        }
        if sizes.0 == 0 {
            return Ok(true);
        }
    }
}

/// The mark that `claim_ends` is complete (`MAP-3`).
const ENDS: &[u8] = b"ends_revision";

/// Whether a read of `new` gives what a read of `old` gave.
fn is_same(table: &str, pot_id: Option<&str>, key: &[u8], old: &[u8], new: &[u8]) -> bool {
    // Most old rows are the JSON of what they hold, byte for byte.
    fn as_json<T: serde::Serialize>(
        old: &[u8],
        new: &[u8],
        read: impl Fn(&[u8]) -> Option<T>,
    ) -> bool {
        let json = |stored| serde_json::to_vec(&read(stored)?).ok();
        json(new).is_some_and(|new| new == old || json(old) == Some(new))
    }
    old == new
        || match table {
            "claims" => pot_id.is_some_and(|pot_id| {
                as_json(old, new, |stored| codec::decode_claim(pot_id, stored).ok())
            }),
            "entities" => std::str::from_utf8(key).is_ok_and(|key| {
                as_json(old, new, |stored| codec::decode_entity(key, stored).ok())
            }),
            "commits" | "commit_deltas" | "plan_changes" => {
                matches!((journal::unpack(old), journal::unpack(new)), (Ok(old), Ok(new)) if old == new)
            }
            _ => false,
        }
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

    fn change(dir: &Path, change: impl FnOnce(&Env<WithoutTls>, &mut heed::RwTxn<'_>)) {
        let env = open(dir, EnvFlags::empty(), None).unwrap();
        let mut txn = env.write_txn().unwrap();
        change(&env, &mut txn);
        txn.commit().unwrap();
    }

    /// `MAP-4`: a claim that nobody can read leaves a pot without the indexes
    /// for exact questions. It still upgrades.
    #[test]
    fn a_pot_without_its_retrieval_mark_is_no_difference() {
        let folder = tempfile::tempdir().unwrap();
        let pot = PotId::from("pot-candidates");
        let inner = pot_dir_name(pot.as_str());
        let [old, new] = ["old", "new"].map(|name| folder.path().join(name));
        {
            let store = LmdbStore::open(&old, LocalStoreOptions::default()).unwrap();
            conformance::verify_candidates_contract(&store);
        }
        let [old, new] = [old, new].map(|root| root.join(&inner));
        change(&old, |env, txn| {
            let claims = env.open_database::<Bytes, Bytes>(txn, Some("claims"));
            let claims = claims.unwrap().unwrap();
            let (last, _) = claims.last(txn).unwrap().unwrap();
            let last = last.to_vec();
            claims.put(txn, &last, b"{").unwrap();
        });
        let done = rewrite_pot(&old, &new, &journal::upgrade_v4).unwrap();
        assert_eq!(done.kept, 1);
        assert_eq!(compare_pot(&old, &new).unwrap(), None);
        let db = PotDb::open(pot.as_str(), &new, LocalStoreOptions::default()).unwrap();
        assert!(!db.read_txn(|txn| db.has_retrieval(txn)).unwrap());
    }

    /// Damages one entry of each table in a copy of `new`, in three ways.
    fn finds_every_damage(old: &Path, new: &Path) {
        let folder = tempfile::tempdir().unwrap();
        // The folder of a pot says whose it is.
        let copy = folder.path().join(new.file_name().unwrap());
        fs::create_dir(&copy).unwrap();
        let names: Vec<String> = {
            let env = open(new, EnvFlags::READ_ONLY | EnvFlags::NO_LOCK, None).unwrap();
            let txn = env.read_txn().unwrap();
            let names = table_names(&env, &txn).unwrap();
            names.into_iter().map(str::to_owned).collect()
        };
        let mut damaged = std::collections::BTreeSet::new();
        for name in &names {
            for damage in ["change", "remove", "add"] {
                fs::copy(new.join("data.mdb"), copy.join("data.mdb")).unwrap();
                {
                    let env = open(&copy, EnvFlags::empty(), None).unwrap();
                    let mut txn = env.write_txn().unwrap();
                    let table = env.open_database::<Bytes, Bytes>(&txn, Some(name));
                    let table = table.unwrap().unwrap();
                    let first = table.first(&txn).unwrap();
                    let first = first.map(|(key, value)| (key.to_vec(), value.to_vec()));
                    match (damage, first) {
                        // The key is all that this table has.
                        ("add", _) if name == "claim_starts" => {
                            table.put(&mut txn, &[0xff; 12], b"").unwrap();
                        }
                        ("add", _) => table.put(&mut txn, &[0xff; 4], b"more").unwrap(),
                        (_, None) => continue,
                        ("remove", Some((key, _))) => {
                            assert!(table.delete(&mut txn, &key).unwrap());
                        }
                        (_, Some((key, mut value))) => {
                            match value.last_mut() {
                                Some(last) => *last ^= 1,
                                None => value.push(1),
                            }
                            table.put(&mut txn, &key, &value).unwrap();
                        }
                    }
                    txn.commit().unwrap();
                }
                let found = compare_pot(old, &copy).unwrap();
                let table = found.map(|found| found.table);
                assert_eq!(table.as_ref(), Some(name), "{damage}");
                damaged.insert((name.as_str(), damage));
            }
        }
        // The pot of this test has an entry in each of these.
        for name in [
            "claims",
            "entities",
            "commits",
            "commit_deltas",
            "receipts",
            "claim_ends",
            "legacy",
        ] {
            assert!(damaged.contains(&(name, "change")), "{name}");
        }
        for name in retrieval::TABLES {
            assert!(damaged.contains(&(name, "change")), "{name}");
        }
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
        for (from, to) in [(&old, &new), (&new, &again)] {
            let found = compare_pot(&from.join(&inner), &to.join(&inner));
            assert_eq!(found.unwrap(), None);
        }
        finds_every_damage(&old.join(&inner), &new.join(&inner));

        // An older build does not mark the ends of claims, so they are made too.
        let [unmarked, made] = ["unmarked", "made"].map(|name| folder.path().join(name));
        fs::create_dir_all(unmarked.join(&inner)).unwrap();
        fs::copy(
            old.join(&inner).join("data.mdb"),
            unmarked.join(&inner).join("data.mdb"),
        )
        .unwrap();
        change(&unmarked.join(&inner), |env, txn| {
            let table = |name| {
                env.open_database::<Bytes, Bytes>(txn, Some(name))
                    .unwrap()
                    .unwrap()
            };
            let (meta, ends) = (table("meta"), table("claim_ends"));
            assert!(meta.delete(txn, ENDS).unwrap());
            ends.clear(txn).unwrap();
        });
        rewrite_pot(&unmarked.join(&inner), &made.join(&inner), &convert).unwrap();
        finds_every_damage(&unmarked.join(&inner), &made.join(&inner));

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
