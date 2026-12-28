//! Taking over a whole pot from another store, for the upgrade of a home
//! (`UPG-6` in `spec/rust-port/core-invariants.md`).

use std::collections::{BTreeMap, BTreeSet};

use potpie_core::claims::ClaimRow;
use potpie_core::mutations::MutationBatch;
use potpie_store::delta::Change;
use potpie_store::{
    Documents, GraphEntity, InboxItem, MutationReceipt, PlanRecord, PlanStatus, PotId,
    ResourceStore, Revision, StoreError,
};
use rusqlite::params;
use serde::de::DeserializeOwned;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::db::{is_key, map_heed_err, TxnErr};
use crate::resources::{run, SqliteResourceStore};
use crate::{codec, decode, encode, journal, write_claim, IndexMoves, LmdbStore};

/// Everything that a graph store keeps of one pot, except what it can make
/// again. Each list is in the order of its IDs.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WholePot {
    /// Graph version to preserve across migration.
    pub revision: Revision,
    /// Entity rows with their original identities.
    pub entities: Vec<GraphEntity>,
    /// Claim incarnations including closed history.
    pub claims: Vec<ClaimRow>,
    /// Receipts for replaying earlier writes.
    pub receipts: Vec<MutationReceipt>,
    /// Plan metadata paired with the prepared changes.
    pub plans: Vec<(PlanRecord, MutationBatch)>,
    /// Review queue including completed items.
    pub inbox: Vec<InboxItem>,
    /// What the pot had in an older release that none of the lists above can
    /// hold, under `<kind>/<id>` (`UPG-14`).
    pub legacy: BTreeMap<String, Value>,
}

impl WholePot {
    /// Checks for the default revision and no records, including legacy values.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Whether nobody ever wrote to the pot. A plan that nobody started to
    /// commit is no write.
    pub fn is_unwritten(&self) -> bool {
        !self.plans.iter().any(|(plan, _)| is_started(plan))
            && self.revision == Revision::default()
            && self.entities.is_empty()
            && self.claims.is_empty()
            && self.receipts.is_empty()
            && self.inbox.is_empty()
    }

    /// Puts the lists in their order. Two records with one ID are refused.
    pub fn sort(&mut self) -> Result<(), StoreError> {
        fn by<T>(
            what: &str,
            list: &mut [T],
            id: impl for<'a> Fn(&'a T) -> &'a str,
        ) -> Result<(), StoreError> {
            list.sort_by(|a, b| id(a).as_bytes().cmp(id(b).as_bytes()));
            if let Some(bad) = list.iter().find(|one| !is_key(id(one))) {
                let message = format!("{what} {:?}: an ID has 1 to 511 bytes", id(bad));
                return Err(StoreError::Validation(message));
            }
            match list.windows(2).find(|pair| id(&pair[0]) == id(&pair[1])) {
                Some(pair) => {
                    let message = format!("{what} {:?} is there twice", id(&pair[0]));
                    Err(StoreError::Validation(message))
                }
                None => Ok(()),
            }
        }
        by("entity", &mut self.entities, |one| one.key.as_str())?;
        by("claim", &mut self.claims, |one| &one.record_id)?;
        by("receipt", &mut self.receipts, |one| {
            one.mutation_id.as_str()
        })?;
        by("plan", &mut self.plans, |one| one.0.plan_id.as_str())?;
        by("inbox item", &mut self.inbox, |one| &one.item_id)?;
        match self.legacy.keys().find(|key| !is_key(key)) {
            Some(bad) => {
                let message = format!("legacy record {bad:?}: a key has 1 to 511 bytes");
                Err(StoreError::Validation(message))
            }
            None => Ok(()),
        }
    }
}

fn is_started(plan: &PlanRecord) -> bool {
    matches!(plan.status, PlanStatus::Committing | PlanStatus::Committed)
}

impl LmdbStore {
    /// Stores a pot that is not there yet, in one transaction.
    pub fn adopt(&self, pot_id: &PotId, pot: &WholePot) -> Result<(), StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            let refuse = |message: String| TxnErr::Store(StoreError::Validation(message));
            if db.read_revision(wtxn)? != Revision(0)
                || !db.entities.is_empty(wtxn).map_err(TxnErr::from_heed)?
            {
                return Err(refuse(format!("pot {} has records", pot_id.as_str())));
            }
            for entity in &pot.entities {
                db.entities
                    .put(wtxn, entity.key.as_str(), &codec::encode_entity(entity)?)
                    .map_err(TxnErr::from_heed)?;
            }
            let mut moves = IndexMoves::default();
            for claim in &pot.claims {
                let change = Change {
                    before: None,
                    after: Some(claim.clone()),
                };
                write_claim(&db, wtxn, &change, pot.revision, &mut moves)?;
            }
            moves.write(&db, wtxn)?;
            for receipt in &pot.receipts {
                db.receipts
                    .put(wtxn, receipt.mutation_id.as_str(), &encode(receipt)?)
                    .map_err(TxnErr::from_heed)?;
            }
            let mut keys = BTreeSet::new();
            for (plan, change) in &pot.plans {
                let id = plan.plan_id.as_str();
                db.plans
                    .put(wtxn, id, &encode(plan)?)
                    .map_err(TxnErr::from_heed)?;
                db.plan_changes
                    .put(wtxn, id, &journal::pack(&encode(change)?)?)
                    .map_err(TxnErr::from_heed)?;
                let key = plan.idempotency_key.as_deref();
                if let Some(key) = key.filter(|_| plan.reserves_idempotency) {
                    if !is_key(key) || !keys.insert(key) {
                        return Err(refuse(format!("plan {id} cannot own the key {key:?}")));
                    }
                    db.plan_reservations
                        .put(wtxn, key, id)
                        .map_err(TxnErr::from_heed)?;
                }
            }
            for item in &pot.inbox {
                db.inbox
                    .put(wtxn, &item.item_id, &encode(item)?)
                    .map_err(TxnErr::from_heed)?;
            }
            for (key, value) in &pot.legacy {
                db.legacy
                    .put(wtxn, key, &encode(value)?)
                    .map_err(TxnErr::from_heed)?;
            }
            db.write_revision(wtxn, pot.revision)
        })?;
        self.sync_pot(pot_id)
    }

    /// Reads a pot back, all in one moment.
    pub fn whole(&self, pot_id: &PotId) -> Result<WholePot, StoreError> {
        fn all<K, T: DeserializeOwned>(
            table: &heed::Database<K, heed::types::Bytes>,
            txn: &heed::RoTxn<'_>,
            read: fn(&[u8]) -> Result<T, StoreError>,
        ) -> Result<Vec<T>, StoreError>
        where
            K: for<'a> heed::BytesDecode<'a>,
        {
            let stored = table.iter(txn).map_err(map_heed_err)?;
            stored
                .map(|item| read(item.map_err(map_heed_err)?.1))
                .collect()
        }
        let db = self.pool.get_or_open(pot_id)?;
        let mut pot = db.read_txn(|txn| {
            let plans: Vec<PlanRecord> = all(&db.plans, txn, decode)?;
            let changes: Vec<MutationBatch> = all(&db.plan_changes, txn, journal::read)?;
            let entities = db.entities.iter(txn).map_err(map_heed_err)?;
            let entities = entities.map(|item| {
                let (key, bytes) = item.map_err(map_heed_err)?;
                codec::decode_entity(key, bytes)
            });
            let claims = db.claims.iter(txn).map_err(map_heed_err)?;
            let claims = claims.map(|item| {
                let (_, bytes) = item.map_err(map_heed_err)?;
                codec::decode_claim(&db.pot_id, bytes)
            });
            Ok(WholePot {
                revision: db.read_revision(txn)?,
                entities: entities.collect::<Result<_, _>>()?,
                claims: claims.collect::<Result<_, _>>()?,
                receipts: all(&db.receipts, txn, decode)?,
                plans: plans.into_iter().zip(changes).collect(),
                inbox: all(&db.inbox, txn, decode)?,
                legacy: {
                    let stored = db.legacy.iter(txn).map_err(map_heed_err)?;
                    stored
                        .map(|item| {
                            let (key, bytes) = item.map_err(map_heed_err)?;
                            Ok((key.to_owned(), decode(bytes)?))
                        })
                        .collect::<Result<_, StoreError>>()?
                },
            })
        })?;
        pot.sort()?;
        Ok(pot)
    }

    /// A hash of everything that a caller wrote in a pot. A plan that nobody
    /// started to commit is not in it.
    pub fn content_hash(&self, pot_id: &PotId) -> Result<String, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|txn| {
            let mut hash = Sha256::new();
            hash.update(db.read_revision(txn)?.0.to_be_bytes());
            let journal = db.read_journal_state(txn)?;
            hash.update(encode(&journal)?);
            for (at, table) in [&db.plans, &db.inbox, &db.receipts, &db.previews]
                .into_iter()
                .enumerate()
            {
                for item in table.iter(txn).map_err(map_heed_err)? {
                    let (key, bytes) = item.map_err(map_heed_err)?;
                    if at == 0 && !is_started(&decode(bytes)?) {
                        continue;
                    }
                    for part in [key.as_bytes(), bytes] {
                        hash.update((part.len() as u64).to_be_bytes());
                        hash.update(part);
                    }
                }
                hash.update([0; 8]);
            }
            Ok(format!("{:x}", hash.finalize()))
        })
    }
}

impl SqliteResourceStore {
    /// Stores the documents of a pot that has none. `highest` is the highest
    /// revision that each slug ever had, also a deleted one (`DOC-4`).
    pub fn adopt(
        &self,
        pot_id: &PotId,
        documents: &Documents,
        highest: &[(String, u32)],
        at: Revision,
    ) -> Result<(), StoreError> {
        // A document always comes after revision 0.
        let at = Revision(at.0.max(1));
        self.publish(pot_id, documents, at)?;
        self.write(pot_id, |txn, _| {
            for (slug, highest) in highest {
                let sql = "INSERT INTO documents (slug, current, highest, changed, source_ref)
                           VALUES (?1, NULL, ?2, ?3, NULL)
                           ON CONFLICT (slug) DO UPDATE SET highest = MAX(highest, ?2)";
                run(txn, sql, params![slug, highest, at.0 as i64])?;
            }
            Ok(())
        })?;
        self.sync_pot(pot_id)
    }

    /// The highest revision that each slug ever had, also a deleted one.
    pub fn highest(&self, pot_id: &PotId) -> Result<Vec<(String, u32)>, StoreError> {
        self.read(pot_id, |conn| {
            let sql = "SELECT slug, highest FROM documents ORDER BY slug";
            crate::resources::rows(conn, sql, [], |row| Ok((row.get(0)?, row.get(1)?)))
        })
    }

    /// A hash of the documents of a pot, with the deleted ones.
    pub fn content_hash(&self, pot_id: &PotId) -> Result<String, StoreError> {
        self.read(pot_id, |conn| {
            let sql = "SELECT slug, COALESCE(revision, 0), highest, changed,
                              manifest, COALESCE(raw_len, 0)
                       FROM documents LEFT JOIN revisions USING (slug)
                       ORDER BY slug, revision";
            let raw_rows = crate::resources::rows(conn, sql, [], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    [row.get::<_, i64>(1)?, row.get(2)?, row.get(3)?],
                    row.get::<_, Option<Vec<u8>>>(4)?,
                    row.get::<_, i64>(5)?,
                ))
            })?;
            let mut listed = Vec::with_capacity(raw_rows.len());
            for (slug, nums, blob, raw_len) in raw_rows {
                let manifest = match blob {
                    Some(bytes) => {
                        let raw_len = usize::try_from(raw_len).map_err(|_| {
                            StoreError::Internal(format!("negative manifest raw_len for {slug}"))
                        })?;
                        let decoded = crate::resources::decode_manifest(&bytes, raw_len)?;
                        String::from_utf8(decoded).map_err(|e| {
                            StoreError::Internal(format!("manifest utf8 for {slug}: {e}"))
                        })?
                    }
                    None => String::new(),
                };
                listed.push((slug, nums, manifest));
            }
            let mut hash = Sha256::new();
            hash.update(encode(&listed)?);
            hash.update(crate::resources::purged(conn)?.to_be_bytes());
            Ok(format!("{:x}", hash.finalize()))
        })
    }
}
