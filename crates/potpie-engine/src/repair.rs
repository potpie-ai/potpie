//! The `repair` operation, and the `integrity` report that says what it would
//! do.
//!
//! The rules are `FIX-1` to `FIX-4` in `spec/rust-port/core-invariants.md`.

use std::collections::BTreeMap;

use potpie_core::identity::entity_key_prefix;
use potpie_core::mutations::{EntityUpsert, MutationBatch};
use potpie_core::ontology::EntityLabel;
use potpie_core::protocol::results::{RepairFinding, RepairReport};
use potpie_core::protocol::BoundaryError;
use potpie_store::{PreparedMutation, Revision, StoreError};

use crate::engine::{now_utc_micros, store_to_proto, ScopedPot};
use crate::snapshots::provenance;

const LABELS: &str = "entity_labels";
const SUMMARIES: &str = "entity_summaries";
const VECTORS: &str = "semantic_index";
const INDEXES: &str = "indexes";
const TARGETS: [&str; 4] = [LABELS, SUMMARIES, VECTORS, INDEXES];
/// How often a repair of the graph starts again after another write came first.
const ATTEMPTS: usize = 3;

impl ScopedPot {
    pub(crate) fn repair(&self, targets: Vec<String>) -> Result<RepairReport, BoundaryError> {
        let asked: Vec<_> = targets
            .iter()
            .map(|name| name.trim().to_lowercase().replace('-', "_"))
            .collect();
        if let Some(unknown) = asked.iter().find(|one| !TARGETS.contains(&one.as_str())) {
            let known = TARGETS.join(", ");
            let message = format!("unknown repair target '{unknown}'; known: {known}");
            return Err(BoundaryError::domain("validation_error", message));
        }
        let is_named = |target: &str| asked.iter().any(|one| one == target);
        let wants = |target: &str| asked.is_empty() || is_named(target);
        let mut repaired = BTreeMap::new();
        let mut findings = Vec::new();
        // First, because the other repairs read through the indexes.
        if wants(INDEXES) {
            let wrong = self.graph().check_indexes(self.pot_id(), true);
            let wrong = wrong.map_err(store_to_proto)?;
            repaired.insert(INDEXES.to_owned(), wrong.values().sum::<usize>() as i64);
        }
        if wants(LABELS) {
            repaired.insert(LABELS.to_owned(), self.repair_labels()? as i64);
        }
        if wants(SUMMARIES) {
            // A reader makes a missing summary itself (`FIX-3`).
            repaired.insert(SUMMARIES.to_owned(), 0);
        }
        if wants(VECTORS) && self.embedder().is_some() {
            let (done, problem) = self.repair_vectors(is_named(VECTORS));
            repaired.insert(VECTORS.to_owned(), done as i64);
            findings.extend(problem);
        }
        let parts = repaired
            .iter()
            .map(|(target, count)| format!("repaired {count} {}", target.replace('_', " ")));
        let detail = parts.collect::<Vec<_>>().join(", ");
        Ok(RepairReport {
            pot_id: self.pot_id().as_str().to_owned(),
            targets,
            detail: Some(detail),
            ok: findings.is_empty(),
            status: match findings.is_empty() {
                true => "completed".to_owned(),
                false => "partial".to_owned(),
            },
            repaired,
            findings,
        })
    }

    /// Writes the type that its key says to each entity that has another one,
    /// as one commit (`FIX-2`).
    fn repair_labels(&self) -> Result<usize, BoundaryError> {
        let mut attempts = 0;
        loop {
            attempts += 1;
            let (revision, upserts) = self.wrong_labels().map_err(store_to_proto)?;
            let count = upserts.len();
            if count == 0 {
                return Ok(0);
            }
            let batch = MutationBatch {
                entity_upserts: upserts,
                ..MutationBatch::default()
            };
            let written = self.graph().compare_and_apply(
                self.pot_id(),
                revision,
                &PreparedMutation::from_batch(None, batch),
                Some(&provenance(self.actor(), "repair", now_utc_micros())),
            );
            match written {
                Ok(_) => return Ok(count),
                Err(StoreError::VersionConflict { .. }) if attempts < ATTEMPTS => {}
                Err(error) => return Err(store_to_proto(error)),
            }
        }
    }

    fn wrong_labels(&self) -> Result<(Revision, Vec<EntityUpsert>), StoreError> {
        let revision = self.graph().current_version(self.pot_id())?;
        let labels = self.graph().all_labels(self.pot_id())?;
        let wrong = labels.into_iter().filter_map(|(key, stored)| {
            let label = entity_key_prefix(key.as_str()).and_then(EntityLabel::from_prefix)?;
            (stored != [label]).then(|| EntityUpsert {
                entity_key: key.0,
                labels: vec![label],
                properties: BTreeMap::new(),
            })
        });
        Ok((revision, wrong.collect()))
    }

    /// Embeds what waits for a vector. If someone asks for the vectors by name,
    /// or if they are from another embedder, it makes them all again (`FIX-4`).
    fn repair_vectors(&self, from_scratch: bool) -> (usize, Option<RepairFinding>) {
        let finding = |count, detail: String| RepairFinding {
            target: VECTORS.to_owned(),
            count,
            samples: Vec::new(),
            detail,
            recommended_next_action: Some("Run the repair again.".to_owned()),
        };
        let Some(embedder) = self.embedder() else {
            return (0, None);
        };
        let embed = || {
            let status = self.graph().claim_index_status(self.pot_id())?;
            let own = (embedder.embedder_id(), embedder.dimensions());
            let is_other = status
                .embedder
                .is_some_and(|(id, size)| (id.as_str(), size) != own);
            if from_scratch || is_other {
                self.graph().rebuild_claim_index(self.pot_id())?;
            }
            self.graph()
                .embed_claims(self.pot_id(), embedder, usize::MAX)
        };
        match embed() {
            Ok((done, 0)) => (done, None),
            Ok((done, left)) => {
                let detail = format!("{left} claims changed meanwhile and still wait");
                (done, Some(finding(left as i64, detail)))
            }
            Err(error) => {
                let detail = format!("the claims are found by their words only: {error}");
                (0, Some(finding(0, detail)))
            }
        }
    }

    /// The indexes that do not agree with the claims, with some wrong keys.
    pub(crate) fn broken_indexes(&self) -> Result<Vec<(String, usize)>, BoundaryError> {
        let wrong = self.graph().check_indexes(self.pot_id(), false);
        let wrong = wrong.map_err(store_to_proto)?;
        Ok(wrong.into_iter().filter(|(_, count)| *count > 0).collect())
    }
}
