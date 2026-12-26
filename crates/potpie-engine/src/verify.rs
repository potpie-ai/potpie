//! The `verify_commit` operation, and `commit` with `verify`: whether the pot
//! still says what a plan wrote.
//!
//! The rules are `VFY-1` to `VFY-4` in `spec/rust-port/core-invariants.md`.

use std::collections::{BTreeMap, BTreeSet};

use potpie_core::claims::ClaimRow;
use potpie_core::mutations::EdgeUpsert;
use potpie_core::protocol::results::GraphIngestionVerificationResult;
use potpie_core::protocol::{BoundaryError, Timestamp};
use potpie_store::{EntityKey, PotId, Reader, StoreError};
use serde_json::json;

use crate::engine::store_to_proto;
use crate::plans::{claim_keys, Commit, Plans};
use crate::read::fields;

/// How often a check starts again after a write came in between.
const ATTEMPTS: usize = 3;

/// What became of the records that a plan wrote.
#[derive(Default)]
struct Readback {
    found: BTreeSet<String>,
    missing: BTreeSet<String>,
    /// The claim keys and entities that are not as the plan left them.
    differing: BTreeSet<String>,
}

impl Plans<'_> {
    /// Verifies the plan with this ID. It never writes the plan.
    pub fn verify(&self, plan_id: &str) -> Result<GraphIngestionVerificationResult, BoundaryError> {
        let Some(plan) = self.find(plan_id)? else {
            let detail = "the pot has no such plan";
            return Ok(not_verified(self.pot_id, plan_id, "not_committed", detail));
        };
        self.verified(&self.status(plan)?)
    }

    /// The check that goes with a landed commit. If it cannot run, that says
    /// nothing about the commit (`VFY-4`).
    pub fn verified_or_deferred(&self, commit: &Commit) -> GraphIngestionVerificationResult {
        self.verified(commit).unwrap_or_else(|error| {
            let detail = format!("the check could not run: {}", error.message);
            let plan_id = &commit.plan.plan_id.0;
            not_verified(self.pot_id, plan_id, "inconclusive", &detail)
        })
    }

    fn verified(&self, commit: &Commit) -> Result<GraphIngestionVerificationResult, BoundaryError> {
        let plan_id = commit.plan.plan_id.0.as_str();
        let landed = commit.plan.committed_revision;
        let Some(landed) = landed.filter(|_| commit.plan.status.has_landed()) else {
            let detail = format!("plan is {}", commit.plan.status.as_str());
            return Ok(not_verified(self.pot_id, plan_id, "not_committed", &detail));
        };
        for _ in 0..ATTEMPTS {
            let before = self.revision()?;
            let read = self.read_back(commit).map_err(store_to_proto)?;
            if self.revision()? == before {
                return Ok(self.verdict(commit, read, landed.0, before));
            }
        }
        let detail = "the pot changed during every check";
        Ok(not_verified(self.pot_id, plan_id, "inconclusive", detail))
    }

    /// Reads the records themselves, also if the reader would not see each one:
    /// the answer names only what the plan does (`PLN-9`).
    fn read_back(&self, commit: &Commit) -> Result<Readback, StoreError> {
        let whole = Reader::whole(self.pot_id);
        let change = &commit.change;
        let closed = change.invalidations.iter().flat_map(|one| &one.closed);
        let resolutions = change.claim_resolutions.iter();
        let ids = resolutions
            .flat_map(|one| {
                [&one.record_id]
                    .into_iter()
                    .chain(&one.superseded_record_ids)
            })
            .chain(closed.clone().map(|one| &one.record_id));
        let ids: BTreeSet<_> = ids.cloned().collect();
        let ids: Vec<_> = ids.into_iter().collect();
        let stored = self.graph.claims_by_id(&whole, &ids)?;
        let stored: BTreeMap<_, _> = stored
            .iter()
            .map(|claim| (claim.record_id.as_str(), claim))
            .collect();

        let mut read = Readback::default();
        for (edge, wanted) in change.edge_upserts.iter().zip(&change.claim_resolutions) {
            let key = edge
                .properties
                .get("claim_key")
                .and_then(|key| key.as_str());
            let key = key.unwrap_or(&edge.from_entity_key).to_owned();
            let Some(claim) = stored.get(wanted.record_id.as_str()) else {
                read.differing.insert(key.clone());
                read.missing.insert(key);
                continue;
            };
            read.found.insert(claim.claim_key.clone());
            let same_end = claim.interval.end() == wanted.interval.end();
            if claim.retired || !same_end || !says(claim, edge) {
                read.differing.insert(key);
            }
        }
        // What the plan ended is still over.
        let replaced = change.claim_resolutions.iter();
        let replaced = replaced.flat_map(|one| &one.superseded_record_ids);
        for id in replaced.chain(closed.map(|one| &one.record_id)) {
            match stored.get(id.as_str()) {
                Some(claim) if claim.interval.invalid_at.is_some() => {}
                Some(claim) => drop(read.differing.insert(claim.claim_key.clone())),
                None => drop(read.differing.insert(id.clone())),
            }
        }
        let entities = change.entity_upserts.iter();
        let entities: Vec<_> = entities
            .map(|one| EntityKey(one.entity_key.clone()))
            .collect();
        let there = self.graph.entity_labels(&whole, &entities)?;
        let gone = entities.into_iter().filter(|key| !there.contains_key(key));
        read.differing.extend(gone.map(|key| key.0));
        Ok(read)
    }

    fn verdict(
        &self,
        commit: &Commit,
        read: Readback,
        landed: u64,
        revision: u64,
    ) -> GraphIngestionVerificationResult {
        let claim_keys = claim_keys(&commit.change);
        // Only another commit can change what a commit left (`VFY-2`).
        let (status, outcome) = match (read.differing.is_empty(), revision > landed) {
            (true, _) if claim_keys.is_empty() => ("no_claims", "matching"),
            (true, _) => ("ok", "matching"),
            (false, true) => ("superseded_retracted", "superseded_retracted"),
            (false, false) => ("degraded", "mismatched"),
        };
        let (detail, next_action) = match outcome {
            "superseded_retracted" => (Some("later commits changed what the plan wrote"), None),
            "mismatched" => (
                Some("the pot does not hold what the plan wrote"),
                Some("Run `potpie graph quality integrity` and `potpie graph repair`."),
            ),
            _ => (None, None),
        };
        GraphIngestionVerificationResult {
            ok: outcome != "mismatched",
            state: "completed".to_owned(),
            outcome: outcome.to_owned(),
            claim_keys,
            readback_count: read.found.len() as i64,
            readback_claim_keys: read.found.into_iter().collect(),
            missing_claim_keys: read.missing.into_iter().collect(),
            content_readback: fields([
                ("outcome", json!(outcome)),
                ("differing", json!(read.differing)),
            ]),
            recommended_next_action: next_action.map(str::to_owned),
            subgraph_versions: BTreeMap::from([("_global".to_owned(), revision as i64)]),
            checked_revision: Some(revision as i64),
            ..not_verified(
                self.pot_id,
                &commit.plan.plan_id.0,
                status,
                detail.unwrap_or_default(),
            )
        }
    }
}

/// Whether a claim still says what `edge` wrote. A repeated claim keeps what
/// the later one left out, so only what `edge` gives counts.
fn says(claim: &ClaimRow, edge: &EdgeUpsert) -> bool {
    let text = |field: &str| edge.properties.get(field).and_then(|text| text.as_str());
    let same = |field: &str, stored: &Option<String>| {
        text(field).is_none_or(|text| stored.as_deref() == Some(text))
    };
    claim.subject_key == edge.from_entity_key
        && claim.predicate == edge.edge_type
        && claim.object_key == edge.to_entity_key
        && same("fact", &claim.fact)
        && same("description", &claim.description)
}

fn not_verified(
    pot_id: &PotId,
    plan_id: &str,
    status: &str,
    detail: &str,
) -> GraphIngestionVerificationResult {
    GraphIngestionVerificationResult {
        ok: false,
        status: status.to_owned(),
        plan_id: plan_id.to_owned(),
        pot_id: pot_id.as_str().to_owned(),
        claim_keys: Vec::new(),
        readback_claim_keys: Vec::new(),
        missing_claim_keys: Vec::new(),
        readback_count: 0,
        content_readback: Default::default(),
        quality_status: None,
        quality_counts: BTreeMap::new(),
        quality_delta: BTreeMap::new(),
        quality_regressions: BTreeMap::new(),
        checked_reports: Vec::new(),
        warnings: Vec::new(),
        unsupported: Vec::new(),
        detail: Some(detail.to_owned()).filter(|detail| !detail.is_empty()),
        recommended_next_action: Some(
            "Ask again later; a check never writes the plan again.".to_owned(),
        ),
        subgraph_versions: BTreeMap::new(),
        state: "deferred".to_owned(),
        outcome: "inconclusive".to_owned(),
        checked_revision: None,
        verified_at: Some(Timestamp::now()),
    }
}
