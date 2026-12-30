//! The writes: `propose` stores a plan, `commit` writes it, and `mutate` does
//! both.
//!
//! The rules are `PLN-1` to `PLN-7` in `spec/rust-port/core-invariants.md`, and
//! `DurablePlan.tla` models [`Plans::commit`].

use std::collections::{BTreeMap, BTreeSet};

use potpie_core::checks::{check_operation, parse_operations, Issue};
use potpie_core::claims::{ClaimInterval as Interval, UtcMicros};
use potpie_core::journal::CommitHeader;
use potpie_core::mutations::{
    batch_fingerprint, lower_semantic_request, request_fingerprint, validate_contract_version,
    MutationBatch, MutationRisk, SemanticMutation, SemanticMutationRequest,
};
use potpie_core::ontology::{GRAPH_CONTRACT_VERSION, ONTOLOGY_VERSION};
use potpie_core::protocol::results::{
    ClaimClosureResolution, ClaimInterval, ClaimTarget, ExecutionMetadata, GraphMutationApproval,
    GraphMutationCommitResult, GraphMutationDiff, GraphMutationProposal, SemanticMutationResult,
    SemanticMutationValidationIssue,
};
use potpie_core::protocol::{BoundaryError, ErrorCategory, JsonMap, RetryPosture, Timestamp};
use potpie_core::visibility::{self, Origin};
use potpie_store::delta::{settle_batch, StoredClaims};
use potpie_store::restore::{commit_sequence, still_holds, CommitFilter};
use potpie_store::{
    EntityKey, Fingerprint, GraphStore, MutationExecutionLookup, MutationId, PlanApproval, PlanId,
    PlanRecord, PlanStatus, PlanStore, PotId, PreparedMutation, ProvenanceContext, Reader,
    Revision, StoreError, WriteDisposition,
};
use serde_json::{json, Value};

use crate::engine::{now_utc_micros, outcome_unknown, store_to_proto, SCOPE_RESTRICTED};
use crate::graph::ScopedGraph;
use crate::read::fields;

/// How long a plan waits for its commit, in seconds.
const PLAN_LIFE: i64 = 3_600;
const LONGEST_PLAN_LIFE: i64 = 365 * 86_400;
/// How often a write in one call plans again after another write came first.
const ATTEMPTS: usize = 3;
/// How many commits one read of the journal takes.
const COMMITS_READ: usize = 1_000;

/// A write that someone asks for.
pub(crate) struct Ask<'a> {
    pub request: SemanticMutationRequest,
    pub ttl_seconds: Option<i64>,
    pub actor: &'a str,
    /// What the journal says about the write.
    pub message: &'a str,
    /// Adds what follows from the claims that are stored now. It runs again
    /// when the write is planned again, and its part is not in the fingerprint.
    pub settle: Option<Settle<'a>>,
}

type Settle<'a> = &'a dyn Fn(&mut MutationBatch, UtcMicros) -> Result<(), StoreError>;

/// Why a request gave no plan.
pub(crate) struct Refusal {
    status: &'static str,
    risk: MutationRisk,
    issues: Vec<Issue>,
    detail: String,
    next_action: &'static str,
}

impl Refusal {
    fn invalid(issues: Vec<Issue>, risk: MutationRisk) -> Self {
        let errors = issues.iter().filter(|issue| issue.is_error());
        let messages: Vec<_> = errors.map(|issue| issue.message.as_str()).collect();
        Self {
            status: "invalid",
            risk,
            detail: messages.join("; "),
            issues,
            next_action: "Fix the validation errors and run graph propose again.",
        }
    }

    fn one(code: &'static str, message: String, risk: MutationRisk) -> Self {
        Self::invalid(vec![Issue::error(code, message, None)], risk)
    }

    pub fn code(&self) -> &'static str {
        let error = self.issues.iter().find(|issue| issue.is_error());
        error.map_or(self.status, |issue| issue.code)
    }

    pub fn into_detail(self) -> String {
        self.detail
    }
}

/// A stored plan with its frozen change.
pub(crate) struct Planned {
    pub plan: PlanRecord,
    pub change: MutationBatch,
    warnings: Vec<Issue>,
    /// An earlier call with the same idempotency key made the plan.
    is_known: bool,
    /// The change landed together with the plan (`PLN-12`).
    has_landed: bool,
}

/// How a commit ended.
pub(crate) struct Commit {
    pub plan: PlanRecord,
    pub change: MutationBatch,
    pub end: End,
}

pub(crate) enum End {
    Landed {
        /// An earlier attempt had already written it.
        before: bool,
    },
    Refused {
        detail: String,
        next_action: String,
    },
}

impl Commit {
    pub fn landed(&self) -> bool {
        matches!(self.end, End::Landed { .. })
    }

    /// Whether this very call wrote the change.
    pub fn is_new(&self) -> bool {
        matches!(self.end, End::Landed { before: false })
    }
}

/// How a write in one call ended.
pub(crate) enum Written {
    Refused(Refusal),
    /// The plan waits for an approval.
    Waiting(Planned),
    Ended(Commit),
}

/// Reads the mutation of a request.
pub(crate) fn parse(
    pot_id: &PotId,
    mutation: &JsonMap,
    approved_by: Option<&str>,
) -> Result<SemanticMutationRequest, Refusal> {
    let refuse =
        |message: String| Refusal::one("invalid_mutation_payload", message, MutationRisk::Low);
    let operations =
        parse_operations(mutation).map_err(|issues| Refusal::invalid(issues, MutationRisk::Low))?;
    let mut rest = mutation.clone();
    rest.retain(|field, value| {
        let is_known = [
            "graph_contract_version",
            "idempotency_key",
            "created_by",
            "expected_subgraph_versions",
        ];
        is_known.contains(&field.as_str()) && !value.is_null()
    });
    rest.insert("pot_id".to_owned(), pot_id.as_str().into());
    rest.insert("operations".to_owned(), json!([]));
    let mut request: SemanticMutationRequest =
        serde_json::from_value(Value::Object(rest)).map_err(|error| refuse(error.to_string()))?;
    let version = request.graph_contract_version.as_deref();
    let version = validate_contract_version(version).map_err(|error| refuse(error.to_string()))?;
    request.graph_contract_version = Some(version.to_owned());
    request.idempotency_key = request
        .idempotency_key
        .map(|key| key.trim().to_owned())
        .filter(|key| !key.is_empty());
    request.approved_by = named(approved_by);
    request.operations = operations;
    Ok(request)
}

/// The fingerprint that a request gets which an older release stored
/// (`UPG-7`). Nothing if this release would refuse the request.
pub fn stored_request_fingerprint(pot_id: &PotId, mutation: &JsonMap) -> Option<Fingerprint> {
    let request = parse(pot_id, mutation, None).ok()?;
    Some(Fingerprint(request_fingerprint(&request)))
}

fn named(name: Option<&str>) -> Option<String> {
    let name = name.map(str::trim).filter(|name| !name.is_empty());
    name.map(str::to_owned)
}

/// The writes of one pot.
pub(crate) struct Plans<'a> {
    /// What whoever asks sees (`VIS-6`, `VIS-8`).
    pub seen: ScopedGraph<'a>,
    pub graph: &'a dyn GraphStore,
    pub plans: &'a dyn PlanStore,
    pub pot_id: &'a PotId,
    /// Where the writes come from (`VIS-1`).
    pub origin: Option<&'a Origin>,
}

impl Plans<'_> {
    /// Checks and settles a request, and stores its plan (`PLN-1`).
    ///
    /// With `start`, a plan that needs nothing more lands at once if the stores
    /// can do that (`PLN-12`). Otherwise it is stored as started, which saves the
    /// commit one write.
    pub fn prepare(
        &self,
        ask: &Ask<'_>,
        start: bool,
    ) -> Result<Result<Planned, Refusal>, BoundaryError> {
        let (request, now) = (&ask.request, now_utc_micros());
        let mut risk = MutationRisk::Low;
        let mut issues = Vec::new();
        for (index, operation) in request.operations.iter().enumerate() {
            let (found, one) = check_operation(index, operation);
            issues.extend(found);
            risk = risk.max(one);
        }
        if issues.iter().any(Issue::is_error) {
            return Ok(Err(Refusal::invalid(issues, risk)));
        }

        let key = request.idempotency_key.as_deref();
        let fingerprint = Fingerprint(request_fingerprint(request));
        // Looked up before the claims are settled: they can say already what
        // the first attempt wrote.
        if let Some(key) = key {
            let owner = self.plans.owner_of(self.pot_id, key);
            match owner.map_err(store_to_proto)? {
                Some(owner) if owner.request_fingerprint != fingerprint => {
                    return Ok(Err(key_reused(key)));
                }
                Some(owner) if !owner.status.has_failed() => {
                    let change = self.change(&owner)?;
                    let owner = self.unless_undone(owner, &change)?;
                    if !owner.status.has_failed() {
                        return self.known(owner, issues);
                    }
                }
                _ => {}
            }
        }

        let revision = self.revision()?;
        let expected = request.expected_subgraph_versions.get("_global");
        if let Some(&expected) = expected.filter(|&&expected| expected != revision) {
            return Ok(Err(Refusal {
                status: PlanStatus::Conflict.as_str(),
                risk,
                issues,
                detail: moved(expected, revision),
                next_action: REPLAN,
            }));
        }
        let mut change = match lower_semantic_request(request, now) {
            Ok(change) => change,
            Err(error) => {
                let code = "invalid_mutation_payload";
                issues.push(Issue::error(code, error.to_string(), None));
                return Ok(Err(Refusal::invalid(issues, risk)));
            }
        };
        if let Some(settle) = ask.settle {
            settle(&mut change, now).map_err(store_to_proto)?;
        }
        let mutation_id = MutationId(uuid::Uuid::new_v4().simple().to_string());
        let named: Vec<_> = change
            .invalidations
            .iter()
            .map(|one| !one.target_claim_record_ids.is_empty())
            .collect();
        let mut stored = StoredClaims {
            graph: self.graph,
            reader: Reader::whole(self.pot_id),
        };
        match settle_batch(&mut stored, self.pot_id, &mutation_id, &mut change, now) {
            Ok(()) => {}
            Err(StoreError::Lifecycle(message) | StoreError::Validation(message)) => {
                // The message can name a hidden claim.
                let message = match self.seen.reader.allowed {
                    Some(_) => "the change does not fit the claims of the pot".to_owned(),
                    None => message,
                };
                let code = "claim_lifecycle_conflict";
                issues.push(Issue::error(code, message, None));
                return Ok(Err(Refusal::invalid(issues, risk)));
            }
            Err(error) => return Err(store_to_proto(error)),
        }
        // What `settle` ends belongs to the document that the write is about.
        let sees_ends = ask.settle.is_some() || self.sees_ends(&change)?;
        if !sees_ends {
            return Ok(Err(hidden_end(risk)));
        }
        self.mark_origin(&mut change).map_err(store_to_proto)?;
        for (one, is_named) in change.invalidations.iter().zip(named) {
            // `MUT-8`.
            if let Some((predicate, subject, object)) = &one.target_edge {
                if !is_named && one.closed.len() != 1 {
                    let message = format!(
                        "{} open claims fit {subject} {predicate} {object}; name exactly one, \
                         such as by target_claim_record_ids",
                        one.closed.len()
                    );
                    let code = "ambiguous_correction_target";
                    issues.push(Issue::error(code, message, None));
                    return Ok(Err(Refusal::invalid(issues, risk)));
                }
            }
        }

        let approval = request.approved_by.clone().map(|approved_by| PlanApproval {
            approved_by,
            approved_at: now,
        });
        let status = match (&approval, risk) {
            (None, MutationRisk::Medium | MutationRisk::High) => PlanStatus::ReviewRequired,
            _ if start => PlanStatus::Committing,
            _ => PlanStatus::Validated,
        };
        let life = ask.ttl_seconds.filter(|&seconds| seconds != 0);
        let life = life.unwrap_or(PLAN_LIFE).clamp(1, LONGEST_PLAN_LIFE);
        let id = uuid::Uuid::new_v4().simple().to_string();
        let plan = PlanRecord {
            plan_id: PlanId(format!("mutation-plan:{}", &id[..12])),
            pot_id: self.pot_id.clone(),
            mutation_id,
            idempotency_key: key.map(str::to_owned),
            reserves_idempotency: key.is_some(),
            request_fingerprint: fingerprint,
            batch_fingerprint: Fingerprint(batch_fingerprint(&change)),
            status,
            risk,
            approval,
            expected_revision: Revision(revision),
            committed_revision: None,
            provenance: ProvenanceContext {
                actor_user_id: request
                    .created_by
                    .user
                    .clone()
                    .or_else(|| Some(ask.actor.to_owned())),
                actor_surface: request.created_by.surface.clone(),
                message: Some(ask.message.to_owned()),
                origin: Some("mutation".to_owned()),
                from: self.origin.cloned(),
                ..Default::default()
            },
            created_at: now,
            expires_at: UtcMicros(now.0 + life * 1_000_000),
            updated_at: now,
        };
        let change = if plan.status == PlanStatus::Committing {
            let mutation = mutation_of(&plan, change);
            let stored = self.plans.add_and_apply(self.graph, &plan, &mutation);
            let change = mutation.batch;
            match stored {
                Ok(Some(stored)) if stored.plan_id == plan.plan_id => {
                    return Ok(Ok(Planned {
                        plan: stored,
                        change,
                        warnings: issues,
                        is_known: false,
                        has_landed: true,
                    }));
                }
                Ok(Some(owner)) => return self.known(owner, issues),
                // The separate steps give the answer. If the store failed after
                // the write, they find its receipt.
                Ok(None) | Err(_) => change,
            }
        } else {
            change
        };
        match self.plans.add(&plan, &change) {
            Ok(None) => Ok(Ok(Planned {
                plan,
                change,
                warnings: issues,
                is_known: false,
                has_landed: false,
            })),
            Ok(Some(owner)) => self.known(owner, issues),
            Err(StoreError::IdempotencyConflict { key }) => Ok(Err(key_reused(&key))),
            Err(StoreError::Validation(message)) => {
                let code = "invalid_mutation_payload";
                Ok(Err(Refusal::one(code, message, risk)))
            }
            Err(error) => Err(store_to_proto(error)),
        }
    }

    /// Says on each record that the change writes where it comes from.
    fn mark_origin(&self, change: &mut MutationBatch) -> Result<(), StoreError> {
        let Some(origin) = self.origin else {
            // Only a host can name sources, and never a payload.
            let entities = change.entity_upserts.iter_mut();
            let entities = entities.map(|one| &mut one.properties);
            let edges = change
                .edge_upserts
                .iter_mut()
                .map(|one| &mut one.properties);
            for properties in entities.chain(edges) {
                properties.remove(visibility::SOURCES);
                properties.remove(visibility::REPOSITORIES);
            }
            return Ok(());
        };
        let whole = Reader::whole(self.pot_id);
        let keys = change.entity_upserts.iter();
        let keys: Vec<_> = keys.map(|one| EntityKey(one.entity_key.clone())).collect();
        let entities = self.graph.entity_properties_many(&whole, &keys)?;
        for (one, key) in change.entity_upserts.iter_mut().zip(&keys) {
            origin.mark(&mut one.properties, entities.get(key));
        }
        let extended = change.claim_resolutions.iter().filter(|one| one.existing);
        let ids: Vec<_> = extended.map(|one| one.record_id.clone()).collect();
        let claims = self.graph.claims_by_id(&whole, &ids)?;
        let claims: BTreeMap<_, _> = claims
            .iter()
            .map(|claim| (claim.record_id.as_str(), &claim.properties))
            .collect();
        for (edge, settled) in change
            .edge_upserts
            .iter_mut()
            .zip(&change.claim_resolutions)
        {
            let stored = claims.get(settled.record_id.as_str()).copied();
            origin.mark(&mut edge.properties, stored);
        }
        Ok(())
    }

    fn sees_ends(&self, change: &MutationBatch) -> Result<bool, BoundaryError> {
        self.seen.sees_ends(change).map_err(store_to_proto)
    }

    /// The plan that an earlier request with the same key and content made.
    fn known(
        &self,
        plan: PlanRecord,
        warnings: Vec<Issue>,
    ) -> Result<Result<Planned, Refusal>, BoundaryError> {
        let change = self.change(&plan)?;
        if !self.sees_ends(&change)? {
            return Ok(Err(hidden_end(plan.risk)));
        }
        Ok(Ok(Planned {
            change,
            plan,
            warnings,
            is_known: true,
            has_landed: false,
        }))
    }

    /// A plan that whoever asks sees (`VIS-6`).
    pub fn find(&self, plan_id: &str) -> Result<Option<PlanRecord>, BoundaryError> {
        let plan_id = PlanId(plan_id.trim().to_owned());
        let plan = self.plans.get(self.pot_id, &plan_id);
        let plan = plan.map_err(store_to_proto)?;
        let Some(plan) = plan.filter(|plan| self.seen.sees_origin(plan)) else {
            return Ok(None);
        };
        if self.seen.reader.allowed.is_some() && !self.sees_ends(&self.change(&plan)?)? {
            return Ok(None);
        }
        Ok(Some(plan))
    }

    fn change(&self, plan: &PlanRecord) -> Result<MutationBatch, BoundaryError> {
        let change = self.plans.change(self.pot_id, &plan.plan_id);
        let change = change.map_err(store_to_proto)?;
        // `PLN-10`.
        let approved =
            |change: &MutationBatch| batch_fingerprint(change) == plan.batch_fingerprint.as_str();
        change.filter(approved).ok_or_else(|| {
            let id = plan.plan_id.as_str();
            let message = format!("the change of plan {id} is missing or is not the planned one");
            let error = BoundaryError::new(ErrorCategory::Dependency, "plan_damaged", message);
            error
                .retry(RetryPosture::Unsafe)
                .next_action("Run graph propose again.")
        })
    }

    pub fn revision(&self) -> Result<u64, BoundaryError> {
        let revision = self.graph.current_version(self.pot_id);
        revision.map(|revision| revision.0).map_err(store_to_proto)
    }

    /// Moves a plan to `next`. Returns the plan as it is stored now, and
    /// whether this call moved it.
    fn swap(
        &self,
        plan: PlanRecord,
        next: PlanRecord,
    ) -> Result<(PlanRecord, bool), BoundaryError> {
        let moved = self.plans.compare_and_set(&plan, &next);
        if moved.map_err(store_to_proto)? {
            return Ok((next, true));
        }
        let stored = self.plans.get(self.pot_id, &plan.plan_id);
        Ok((stored.map_err(store_to_proto)?.unwrap_or(plan), false))
    }

    /// The plan, marked as undone if the pot no longer has what it wrote.
    fn unless_undone(
        &self,
        plan: PlanRecord,
        change: &MutationBatch,
    ) -> Result<PlanRecord, BoundaryError> {
        let Some(undone) = self.undone(&plan, change).map_err(store_to_proto)? else {
            return Ok(plan);
        };
        Ok(self.swap(plan, undone)?.0)
    }

    /// The plan as undone, if it landed and a reset or a restore took that back
    /// (`PLN-6`).
    fn undone(
        &self,
        plan: &PlanRecord,
        change: &MutationBatch,
    ) -> Result<Option<PlanRecord>, StoreError> {
        if !matches!(plan.status, PlanStatus::Committing | PlanStatus::Committed) {
            return Ok(None);
        }
        let fingerprint = &plan.batch_fingerprint;
        let found = self
            .graph
            .lookup_execution(self.pot_id, &plan.mutation_id, fingerprint)?;
        let receipt = match found {
            MutationExecutionLookup::Found(receipt) => Some(receipt),
            _ if plan.status == PlanStatus::Committing => return Ok(None),
            _ => None,
        };
        let mut made = change.claim_resolutions.iter().filter(|one| !one.existing);
        let holds = if let Some(made) = made.next() {
            // A later write can end a claim, but only an undo removes it.
            let ids = [made.record_id.clone()];
            let whole = Reader::whole(self.pot_id);
            !self.graph.claims_by_id(&whole, &ids)?.is_empty()
        } else {
            // The records were there before, so only the journal can tell. An
            // upgraded plan is older than the journal.
            let commit_id = receipt
                .as_ref()
                .and_then(|one| one.result.commit_id.as_ref());
            let sequence = commit_id.and_then(|id| commit_sequence(id)).unwrap_or(0);
            still_holds(sequence, &self.commits_after(sequence)?)
        };
        Ok((!holds).then(|| PlanRecord {
            status: PlanStatus::Undone,
            committed_revision: receipt.map(|one| one.revision).or(plan.committed_revision),
            ..plan.clone()
        }))
    }

    /// The commits after `sequence`, oldest first.
    fn commits_after(&self, sequence: u64) -> Result<Vec<CommitHeader>, StoreError> {
        let mut commits = Vec::new();
        let mut before = None;
        loop {
            let filter = CommitFilter {
                before,
                limit: COMMITS_READ,
                ..CommitFilter::default()
            };
            let page = self.graph.list_commits(self.pot_id, &filter)?;
            let later = page.commits.into_iter();
            commits.extend(later.take_while(|one| one.sequence > sequence));
            before = page.next_before.filter(|&next| next > sequence + 1);
            if before.is_none() {
                commits.reverse();
                return Ok(commits);
            }
        }
    }

    /// Writes a plan (`PLN-2` to `PLN-6`).
    ///
    /// Without `take_over`, it leaves a plan alone that another caller started.
    pub fn commit(
        &self,
        plan: PlanRecord,
        approved_by: Option<&str>,
        take_over: bool,
    ) -> Result<Commit, BoundaryError> {
        let change = self.change(&plan)?;
        let plan = self.unless_undone(plan, &change)?;
        self.commit_change(plan, change, approved_by, take_over)
    }

    fn commit_change(
        &self,
        mut plan: PlanRecord,
        change: MutationBatch,
        approved_by: Option<&str>,
        mut take_over: bool,
    ) -> Result<Commit, BoundaryError> {
        let refuse = |plan: PlanRecord, change, detail: String, next_action: String| {
            Ok(Commit {
                plan,
                change,
                end: End::Refused {
                    detail,
                    next_action,
                },
            })
        };
        // Each round moves the plan on, or finds that someone else did.
        loop {
            match plan.status {
                PlanStatus::Committed => {
                    let before = true;
                    return Ok(Commit {
                        plan,
                        change,
                        end: End::Landed { before },
                    });
                }
                PlanStatus::Conflict => {
                    let detail = moved(plan.expected_revision.0, self.revision()?);
                    return refuse(plan, change, detail, REPLAN.to_owned());
                }
                PlanStatus::Expired => {
                    let detail = "the plan expired before its commit".to_owned();
                    return refuse(plan, change, detail, REPLAN.to_owned());
                }
                PlanStatus::Undone => {
                    let detail = "a reset or a restore took back what the plan wrote".to_owned();
                    return refuse(plan, change, detail, REPLAN_UNDONE.to_owned());
                }
                PlanStatus::Committing if !take_over => {
                    let detail = "another caller has started this plan".to_owned();
                    let next = "Commit again without --no-recover-stale to finish it.";
                    return refuse(plan, change, detail, next.to_owned());
                }
                PlanStatus::Committing => {}
                PlanStatus::Validated | PlanStatus::ReviewRequired => {
                    let now = now_utc_micros();
                    let mut next = plan.clone();
                    next.updated_at = now;
                    next.status = if now >= plan.expires_at {
                        PlanStatus::Expired
                    } else if self.revision()? != plan.expected_revision.0 {
                        PlanStatus::Conflict
                    } else {
                        if let (None, Some(approved_by)) = (&next.approval, named(approved_by)) {
                            next.approval = Some(PlanApproval {
                                approved_by,
                                approved_at: now,
                            });
                        }
                        if next.approval.is_none() && plan.risk > MutationRisk::Low {
                            let detail = "approval required for medium- or high-risk plan";
                            let next = commit_command(&plan);
                            return refuse(plan, change, detail.to_owned(), next);
                        }
                        PlanStatus::Committing
                    };
                    let (stored, is_mine) = self.swap(plan, next)?;
                    plan = stored;
                    take_over |= is_mine;
                    continue;
                }
            }

            let prepared = mutation_of(&plan, change);
            let provenance = plan.write_provenance();
            let written = self.graph.compare_and_apply(
                self.pot_id,
                plan.expected_revision,
                &prepared,
                Some(&provenance),
            );
            let written = match written {
                Ok(written) => {
                    let before = written.disposition == WriteDisposition::Replayed;
                    Ok((written.revision, before))
                }
                Err(StoreError::Internal(message)) => self
                    .receipt(&plan)
                    .map(|revision| (revision, true))
                    .ok_or(StoreError::Internal(message)),
                Err(error) => Err(error),
            };
            let change = prepared.batch;
            let mut next = plan.clone();
            match written {
                Ok((revision, before)) => {
                    let next = plan.landed_at(revision);
                    // The receipt decides, so a lost status change is harmless.
                    let _ = self.plans.compare_and_set(&plan, &next);
                    return Ok(Commit {
                        plan: next,
                        change,
                        end: End::Landed { before },
                    });
                }
                Err(StoreError::VersionConflict { .. }) => {
                    next.status = PlanStatus::Conflict;
                    let (stored, _) = self.swap(plan, next)?;
                    return self.commit_change(stored, change, approved_by, take_over);
                }
                Err(error @ StoreError::Internal(_)) => {
                    let next = format!(
                        "Do not send the change again. {} It lands at most once.",
                        commit_command(&plan)
                    );
                    return Err(outcome_unknown(store_to_proto(error))
                        .detail("plan_id", plan.plan_id.as_str())
                        .next_action(next));
                }
                // The store looked for the receipt first, so nothing landed, and
                // this change never will (`PLN-11`).
                Err(error @ (StoreError::Validation(_) | StoreError::Lifecycle(_))) => {
                    next.status = PlanStatus::Conflict;
                    next.updated_at = now_utc_micros();
                    // The next commit is refused too, so a lost change is harmless.
                    let _ = self.plans.compare_and_set(&plan, &next);
                    return Err(store_to_proto(error)
                        .detail("plan_id", plan.plan_id.as_str())
                        .next_action(REPLAN));
                }
                Err(error) => return Err(store_to_proto(error)),
            }
        }
    }

    /// The revision at which a plan landed, if its receipt can be read.
    fn receipt(&self, plan: &PlanRecord) -> Option<Revision> {
        let found =
            self.graph
                .lookup_execution(self.pot_id, &plan.mutation_id, &plan.batch_fingerprint);
        match found {
            Ok(MutationExecutionLookup::Found(receipt)) => Some(receipt.revision),
            _ => None,
        }
    }

    /// Plans and commits in one call. If another write comes first, it plans
    /// again at the new revision.
    pub fn write(&self, ask: &Ask<'_>) -> Result<Written, BoundaryError> {
        let approved_by = ask.request.approved_by.as_deref();
        let mut attempts = 0;
        loop {
            attempts += 1;
            let planned = match self.prepare(ask, true)? {
                Ok(planned) => planned,
                Err(refusal) => return Ok(Written::Refused(refusal)),
            };
            if planned.plan.status == PlanStatus::ReviewRequired && approved_by.is_none() {
                return Ok(Written::Waiting(planned));
            }
            if planned.has_landed {
                return Ok(Written::Ended(Commit {
                    plan: planned.plan,
                    change: planned.change,
                    end: End::Landed { before: false },
                }));
            }
            let commit = self.commit_change(planned.plan, planned.change, approved_by, true)?;
            if commit.landed() || attempts == ATTEMPTS {
                return Ok(Written::Ended(commit));
            }
        }
    }

    /// Where a plan stands. It writes nothing.
    pub fn status(&self, plan: PlanRecord) -> Result<Commit, BoundaryError> {
        let change = self.change(&plan)?;
        let mut plan = plan;
        if plan.status == PlanStatus::Committing {
            // Its write can be done although no caller could say so.
            let found = self.graph.lookup_execution(
                self.pot_id,
                &plan.mutation_id,
                &plan.batch_fingerprint,
            );
            if let MutationExecutionLookup::Found(receipt) = found.map_err(store_to_proto)? {
                plan.status = PlanStatus::Committed;
                plan.committed_revision = Some(receipt.revision);
            }
        }
        let undone = self.undone(&plan, &change).map_err(store_to_proto)?;
        let plan = undone.unwrap_or(plan);
        let end = match plan.status {
            PlanStatus::Committed => End::Landed { before: true },
            status => End::Refused {
                detail: format!("plan is {}", status.as_str()),
                next_action: match status {
                    PlanStatus::Undone => REPLAN_UNDONE.to_owned(),
                    _ if status.has_failed() => REPLAN.to_owned(),
                    _ => commit_command(&plan),
                },
            },
        };
        Ok(Commit { plan, change, end })
    }

    // --- answers ---

    pub fn proposal(
        &self,
        prepared: Result<Planned, Refusal>,
    ) -> Result<GraphMutationProposal, BoundaryError> {
        let current = versions(self.revision()?);
        let pot_id = self.pot_id.as_str().to_owned();
        let Planned {
            plan,
            change,
            warnings,
            is_known,
            ..
        } = match prepared {
            Ok(planned) => planned,
            Err(refusal) => {
                let rejected = refusal.issues.iter().filter(|issue| issue.is_error());
                let id = uuid::Uuid::new_v4().simple().to_string();
                return Ok(GraphMutationProposal {
                    ok: false,
                    plan_id: format!("mutation-plan:{}", &id[..12]),
                    status: refusal.status.to_owned(),
                    risk: risk_name(refusal.risk),
                    pot_id,
                    auto_applicable: false,
                    expires_at: Timestamp::now(),
                    expected_subgraph_versions: current.clone(),
                    current_subgraph_versions: current,
                    diff: GraphMutationDiff::default(),
                    warnings: warning_texts(&refusal.issues),
                    rejected_operations: rejected
                        .map(|issue| {
                            fields([
                                ("op_index", json!(issue.op_index)),
                                ("code", json!(issue.code)),
                                ("message", json!(issue.message)),
                            ])
                        })
                        .collect(),
                    issues: issue_maps(&refusal.issues),
                    review_required_operations: Vec::new(),
                    claim_keys: Vec::new(),
                    recommended_next_action: Some(refusal.next_action.to_owned()),
                    detail: Some(refusal.detail),
                    graph_contract_version: GRAPH_CONTRACT_VERSION.to_owned(),
                    ontology_version: ONTOLOGY_VERSION.to_owned(),
                    approval: None,
                });
            }
        };
        let next = match plan.status {
            PlanStatus::Committed => "The plan is already committed.".to_owned(),
            _ => commit_command(&plan),
        };
        Ok(GraphMutationProposal {
            ok: true,
            plan_id: plan.plan_id.0.clone(),
            status: plan.status.as_str().to_owned(),
            risk: risk_name(plan.risk),
            pot_id,
            auto_applicable: plan.status == PlanStatus::Validated && plan.risk == MutationRisk::Low,
            expires_at: stamp(plan.expires_at),
            expected_subgraph_versions: versions(plan.expected_revision.0),
            current_subgraph_versions: current,
            diff: diff(&change),
            warnings: warning_texts(&warnings),
            issues: issue_maps(&warnings),
            rejected_operations: Vec::new(),
            review_required_operations: Vec::new(),
            claim_keys: claim_keys(&change),
            recommended_next_action: Some(next),
            detail: is_known.then(|| "an earlier request with this key made the plan".to_owned()),
            graph_contract_version: GRAPH_CONTRACT_VERSION.to_owned(),
            ontology_version: ONTOLOGY_VERSION.to_owned(),
            approval: approval(&plan),
        })
    }

    pub fn committed(
        &self,
        commit: Commit,
        verify: bool,
    ) -> Result<GraphMutationCommitResult, BoundaryError> {
        let verification = match verify && commit.landed() {
            true => Some(self.verified_or_deferred(&commit)),
            false => None,
        };
        let Commit { plan, change, end } = commit;
        let (ok, detail, next_action) = match end {
            End::Landed { before: true } => (true, Some("plan was already committed".into()), None),
            End::Landed { before: false } => (true, None, None),
            End::Refused {
                detail,
                next_action,
            } => (false, Some(detail), Some(next_action)),
        };
        let revision = plan.committed_revision.map(|revision| revision.0);
        let current = match revision {
            Some(_) => plan.expected_revision.0,
            None => self.revision()?,
        };
        let mutation_id = Some(plan.mutation_id.0.clone());
        Ok(GraphMutationCommitResult {
            ok,
            plan_id: plan.plan_id.0.clone(),
            status: plan.status.as_str().to_owned(),
            risk: risk_name(plan.risk),
            pot_id: self.pot_id.as_str().to_owned(),
            mutation_id: mutation_id.filter(|_| ok),
            applied_at: ok.then(|| stamp(plan.updated_at)),
            expected_subgraph_versions: versions(plan.expected_revision.0),
            current_subgraph_versions: versions(current),
            new_subgraph_versions: revision.map(versions).unwrap_or_default(),
            diff: diff(&change),
            claim_keys: claim_keys(&change),
            approval: approval(&plan),
            verification_state: match &verification {
                Some(verification) => verification.state.clone(),
                None => "not_requested".to_owned(),
            },
            verification,
            detail,
            recommended_next_action: next_action,
            graph_contract_version: GRAPH_CONTRACT_VERSION.to_owned(),
            ontology_version: ONTOLOGY_VERSION.to_owned(),
            execution: revision.map(|revision| ExecutionMetadata {
                pot_id: self.pot_id.as_str().to_owned(),
                applied_at: stamp(plan.updated_at),
                version_before: plan.expected_revision.0 as i64,
                version_after: revision as i64,
                batch_fingerprint: plan.batch_fingerprint.0.clone(),
                request_fingerprint: Some(plan.request_fingerprint.0.clone()),
                affected_claim_record_ids: affected(&change),
                schema_version: 2,
                fingerprint_version: 1,
            }),
        })
    }

    pub fn mutated(
        &self,
        operations: &[SemanticMutation],
        written: Written,
    ) -> SemanticMutationResult {
        let subgraphs = operations.iter().filter_map(|one| one.subgraph.clone());
        let subgraphs: BTreeSet<_> = subgraphs.collect();
        let mut answer = SemanticMutationResult {
            ok: false,
            status: "rejected".to_owned(),
            risk: risk_name(MutationRisk::Low),
            pot_id: self.pot_id.as_str().to_owned(),
            auto_committed: false,
            would_apply: None,
            mutation_id: None,
            operations_accepted: 0,
            operations_applied: 0,
            mutations_applied: BTreeMap::new(),
            preview: None,
            claim_keys: Vec::new(),
            subgraphs: subgraphs.into_iter().collect(),
            warnings: Vec::new(),
            issues: Vec::new(),
            detail: None,
            graph_contract_version: GRAPH_CONTRACT_VERSION.to_owned(),
            ontology_version: ONTOLOGY_VERSION.to_owned(),
            plan_id: None,
            review_required_claim_keys: Vec::new(),
        };
        let accepted = |answer: &mut SemanticMutationResult, plan: &PlanRecord, change| {
            answer.risk = risk_name(plan.risk);
            answer.plan_id = Some(plan.plan_id.0.clone());
            answer.operations_accepted = operations.len() as i64;
            answer.claim_keys = claim_keys(change);
            let checked = operations.iter().enumerate();
            let issues: Vec<_> = checked
                .flat_map(|(index, one)| check_operation(index, one).0)
                .collect();
            answer.warnings = warning_texts(&issues);
            answer.issues = typed_issues(&issues);
        };
        match written {
            Written::Refused(refusal) => {
                answer.risk = risk_name(refusal.risk);
                answer.warnings = warning_texts(&refusal.issues);
                answer.issues = typed_issues(&refusal.issues);
                answer.detail = Some(refusal.detail);
            }
            Written::Waiting(planned) => {
                accepted(&mut answer, &planned.plan, &planned.change);
                answer.ok = true;
                planned.plan.status.as_str().clone_into(&mut answer.status);
                answer.detail = Some(commit_command(&planned.plan));
            }
            Written::Ended(commit) => {
                accepted(&mut answer, &commit.plan, &commit.change);
                match commit.end {
                    End::Landed { .. } => {
                        answer.ok = true;
                        answer.status = "applied".to_owned();
                        answer.auto_committed = true;
                        answer.mutation_id = Some(commit.plan.mutation_id.0.clone());
                        answer.operations_applied = operations.len() as i64;
                        let diff = diff(&commit.change);
                        answer.mutations_applied = [
                            ("entity_upserts", diff.entity_upserts),
                            ("edge_upserts", diff.edge_upserts),
                            ("edge_deletes", diff.edge_deletes),
                            ("invalidations", diff.invalidations),
                        ]
                        .map(|(name, count)| (name.to_owned(), count))
                        .into();
                    }
                    End::Refused { detail, .. } => {
                        commit.plan.status.as_str().clone_into(&mut answer.status);
                        answer.detail = Some(detail);
                    }
                }
            }
        }
        answer
    }
}

/// The answer about a plan that the pot does not have.
pub(crate) fn unknown_plan(pot_id: &PotId, plan_id: String) -> GraphMutationCommitResult {
    GraphMutationCommitResult {
        ok: false,
        detail: Some(format!(
            "mutation plan '{plan_id}' was not found for this pot"
        )),
        plan_id,
        status: "not_found".to_owned(),
        risk: risk_name(MutationRisk::Low),
        pot_id: pot_id.as_str().to_owned(),
        mutation_id: None,
        applied_at: None,
        expected_subgraph_versions: BTreeMap::new(),
        current_subgraph_versions: BTreeMap::new(),
        new_subgraph_versions: BTreeMap::new(),
        diff: GraphMutationDiff::default(),
        claim_keys: Vec::new(),
        approval: None,
        verification: None,
        recommended_next_action: Some(
            "Run graph propose and commit the returned plan_id.".to_owned(),
        ),
        graph_contract_version: GRAPH_CONTRACT_VERSION.to_owned(),
        ontology_version: ONTOLOGY_VERSION.to_owned(),
        execution: None,
        verification_state: "not_requested".to_owned(),
    }
}

const REPLAN: &str = "Run `potpie graph propose` again, then commit the new plan_id; nothing from \
                      this plan was applied.";
const REPLAN_UNDONE: &str = "To write the change again, run `potpie graph propose` again, then \
                             commit the new plan_id.";

fn moved(expected: u64, current: u64) -> String {
    if expected == current {
        // An upgrade (`UPG-7`) or a refusal of the store (`PLN-11`) leaves such a plan.
        return "the change of this plan cannot be written any more, such as one that an older \
                release proposed; nothing from it was applied."
            .to_owned();
    }
    format!(
        "the pot moved from revision {expected} to {current} after this plan was proposed. A plan \
         pins the revision of the whole pot, so any commit in between conflicts; nothing from \
         this plan was applied."
    )
}

fn hidden_end(risk: MutationRisk) -> Refusal {
    let message = "the change would end a claim from a source that this caller cannot read";
    Refusal {
        next_action: "Ask someone who can read every source of the pot to make the change.",
        ..Refusal::one(SCOPE_RESTRICTED, message.to_owned(), risk)
    }
}

fn key_reused(key: &str) -> Refusal {
    let message =
        format!("idempotency_key '{key}' already belongs to a request with other content");
    Refusal {
        next_action: "Use a new idempotency_key for different content.",
        ..Refusal::one("idempotency_key_reused", message, MutationRisk::Low)
    }
}

/// The change of a plan as the graph store takes it.
fn mutation_of(plan: &PlanRecord, change: MutationBatch) -> PreparedMutation {
    PreparedMutation {
        mutation_id: Some(plan.mutation_id.clone()),
        batch: change,
        batch_fingerprint: plan.batch_fingerprint.clone(),
    }
}

/// The command that commits this plan.
fn commit_command(plan: &PlanRecord) -> String {
    let id = plan.plan_id.as_str();
    if plan.approval.is_some() || plan.risk == MutationRisk::Low {
        return format!("Commit with `potpie graph commit {id} --verify`.");
    }
    format!(
        "Review the plan, then run `potpie graph commit {id} --approved-by <user-ref> --verify`."
    )
}

fn risk_name(risk: MutationRisk) -> String {
    json!(risk).as_str().unwrap_or_default().to_owned()
}

fn versions(revision: u64) -> BTreeMap<String, i64> {
    BTreeMap::from([("_global".to_owned(), revision as i64)])
}

fn stamp(time: UtcMicros) -> Timestamp {
    Timestamp::from_utc_micros(time.0).unwrap_or_else(Timestamp::now)
}

fn approval(plan: &PlanRecord) -> Option<GraphMutationApproval> {
    let approval = plan.approval.as_ref()?;
    Some(GraphMutationApproval {
        approved_by: approval.approved_by.clone(),
        approved_at: stamp(approval.approved_at),
        reason: None,
    })
}

fn warning_texts(issues: &[Issue]) -> Vec<String> {
    let warnings = issues.iter().filter(|issue| !issue.is_error());
    warnings.map(|issue| issue.message.clone()).collect()
}

fn issue_maps(issues: &[Issue]) -> Vec<JsonMap> {
    let maps = issues.iter().filter_map(|issue| match json!(issue) {
        Value::Object(map) => Some(map),
        _ => None,
    });
    maps.collect()
}

fn typed_issues(issues: &[Issue]) -> Vec<SemanticMutationValidationIssue> {
    let typed = issues.iter().map(|issue| SemanticMutationValidationIssue {
        code: issue.code.to_owned(),
        message: issue.message.clone(),
        severity: if issue.is_error() { "error" } else { "warning" }.to_owned(),
        op_index: issue.op_index.map(|index| index as i64),
    });
    typed.collect()
}

/// The keys of the claims that a change makes, each once.
pub(crate) fn claim_keys(change: &MutationBatch) -> Vec<String> {
    let edges = change.edge_upserts.iter();
    let keys = edges.filter_map(|edge| edge.properties.get("claim_key")?.as_str());
    distinct(keys)
}

fn distinct<'a>(keys: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    keys.filter(|key| seen.insert(*key))
        .map(str::to_owned)
        .collect()
}

/// The records of the claims that a change makes or ends.
fn affected(change: &MutationBatch) -> Vec<String> {
    let made = change.claim_resolutions.iter().flat_map(|one| {
        let ended = one.superseded_record_ids.iter();
        ended.chain([&one.record_id])
    });
    let ended = change.invalidations.iter().flat_map(|one| &one.closed);
    let ended = ended.map(|one| &one.record_id);
    let all: BTreeSet<_> = made.chain(ended).cloned().collect();
    all.into_iter().collect()
}

fn diff(change: &MutationBatch) -> GraphMutationDiff {
    let closed: Vec<_> = change
        .invalidations
        .iter()
        .flat_map(|one| &one.closed)
        .collect();
    let interval = |one: Interval| {
        let time = |time: Option<UtcMicros>| time.map(stamp);
        ClaimInterval {
            valid_at: time(one.valid_at),
            invalid_at: time(one.invalid_at),
            valid_until: time(one.valid_until),
        }
    };
    GraphMutationDiff {
        entity_upserts: change.entity_upserts.len() as i64,
        edge_upserts: change.edge_upserts.len() as i64,
        edge_deletes: 0,
        invalidations: change.invalidations.len() as i64,
        claim_keys: claim_keys(change),
        retracted_claim_keys: distinct(closed.iter().map(|one| one.claim_key.as_str())),
        claim_closures: closed
            .iter()
            .map(|one| ClaimClosureResolution {
                target: ClaimTarget {
                    claim_key: Some(one.claim_key.clone()),
                    record_id: one.record_id.clone(),
                },
                before: interval(one.before),
                after: interval(one.after),
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use potpie_store::memory::{MemoryGraphStore, MemoryPlanStore};
    use potpie_store::{ClaimQuery, ClaimQueryFilter, GraphJournal, LocalStoreOptions};
    use potpie_store_local::LmdbStore;

    use super::*;

    struct Pot {
        graph: MemoryGraphStore,
        plans: MemoryPlanStore,
        id: PotId,
        whole: Reader,
    }

    impl Pot {
        fn new() -> Self {
            Self {
                graph: MemoryGraphStore::new(),
                plans: MemoryPlanStore::new(),
                id: "pot".into(),
                whole: Reader::whole(&"pot".into()),
            }
        }

        fn writes(&self) -> Plans<'_> {
            Plans {
                seen: ScopedGraph {
                    store: &self.graph,
                    reader: &self.whole,
                },
                graph: &self.graph,
                plans: &self.plans,
                pot_id: &self.id,
                origin: None,
            }
        }

        fn propose(&self, mutation: Value) -> GraphMutationProposal {
            let writes = self.writes();
            let prepared = match parse(&self.id, mutation.as_object().unwrap(), None) {
                Ok(request) => writes.prepare(&asking(request), false).unwrap(),
                Err(refusal) => Err(refusal),
            };
            writes.proposal(prepared).unwrap()
        }

        fn commit(&self, plan_id: &str, approved_by: Option<&str>) -> GraphMutationCommitResult {
            let writes = self.writes();
            let plan = writes.find(plan_id).unwrap().unwrap();
            let commit = writes.commit(plan, approved_by, true).unwrap();
            writes.committed(commit, false).unwrap()
        }

        fn mutate(&self, mutation: Value) -> SemanticMutationResult {
            let request = parse(&self.id, mutation.as_object().unwrap(), None);
            let request = request.unwrap_or_else(|refusal| panic!("{}", refusal.detail));
            let ask = asking(request);
            let written = self.writes().write(&ask).unwrap();
            self.writes().mutated(&ask.request.operations, written)
        }

        fn open_claims(&self) -> Vec<String> {
            let whole = Reader::whole(&self.id);
            let claims = self.graph.find_claims(&whole, &ClaimQueryFilter::default());
            let claims = claims.unwrap();
            claims.into_iter().map(|claim| claim.object_key).collect()
        }

        /// Changes a stored plan as another caller or the clock would.
        fn edit(&self, plan_id: &str, edit: impl Fn(&mut PlanRecord)) {
            let plan = self.writes().find(plan_id).unwrap().unwrap();
            let mut next = plan.clone();
            edit(&mut next);
            assert!(self.plans.compare_and_set(&plan, &next).unwrap());
        }
    }

    fn asking(request: SemanticMutationRequest) -> Ask<'static> {
        Ask {
            request,
            ttl_seconds: None,
            actor: "test",
            message: "test",
            settle: None,
        }
    }

    fn uses(object: &str) -> Value {
        json!({
            "op": "link_entities", "subject": "service:web", "predicate": "DEPENDS_ON",
            "object": object, "description": format!("web calls {object}"),
        })
    }

    fn keyed(mut mutation: Value, key: &str) -> Value {
        mutation["idempotency_key"] = key.into();
        mutation
    }

    /// PLN-1, PLN-3 and PLN-5.
    #[test]
    fn a_plan_lands_once_or_not_at_all() {
        let pot = Pot::new();
        let first = pot.propose(uses("service:a"));
        let second = pot.propose(uses("service:b"));
        assert_eq!((first.ok, first.status.as_str()), (true, "validated"));
        assert!(pot.open_claims().is_empty());

        let landed = pot.commit(&first.plan_id, None);
        assert!(landed.ok, "{landed:?}");
        assert_eq!(landed.new_subgraph_versions["_global"], 1);
        let again = pot.commit(&first.plan_id, None);
        assert_eq!(again.execution, landed.execution);
        assert_eq!(again.applied_at, landed.applied_at);

        // The first plan moved the pot, so the second one is out of date.
        for _ in 0..2 {
            let late = pot.commit(&second.plan_id, None);
            assert_eq!((late.ok, late.status.as_str()), (false, "conflict"));
        }
        assert_eq!(pot.open_claims(), ["service:a"]);
    }

    /// PLN-2.
    #[test]
    fn a_risky_plan_waits_for_an_approval() {
        let pot = Pot::new();
        pot.mutate(uses("service:a"));
        let mut retraction = uses("service:a");
        retraction["op"] = "retract_claim".into();
        let waiting = pot.mutate(keyed(retraction.clone(), "k"));
        assert_eq!(
            (waiting.ok, waiting.status.as_str()),
            (true, "review_required")
        );
        let plan_id = waiting.plan_id.unwrap();
        let refused = pot.commit(&plan_id, Some("  "));
        assert_eq!(
            (refused.ok, refused.status.as_str()),
            (false, "review_required")
        );
        assert_eq!(pot.open_claims().len(), 1);
        let landed = pot.commit(&plan_id, Some("ada"));
        assert_eq!(landed.approval.unwrap().approved_by, "ada");
        assert_eq!(landed.diff.claim_closures.len(), 1);
        assert!(pot.open_claims().is_empty());

        // The same request still answers with its plan, although the claim that
        // it names is gone. Without the key, it names nothing.
        assert_eq!(pot.mutate(keyed(retraction.clone(), "k")).status, "applied");
        let gone = pot.mutate(retraction);
        assert_eq!(gone.status, "rejected");
        assert_eq!(gone.issues[1].code, "ambiguous_correction_target");
    }

    /// PLN-4.
    #[test]
    fn a_started_plan_never_expires_and_anyone_can_finish_it() {
        let pot = Pot::new();
        let started = pot.propose(uses("service:a")).plan_id;
        let is_late = |plan: &mut PlanRecord| plan.expires_at = plan.created_at;
        // Its first caller stopped before the write.
        pot.edit(&started, |plan| {
            is_late(plan);
            plan.status = PlanStatus::Committing;
        });
        let writes = pot.writes();
        let plan = writes.find(&started).unwrap().unwrap();
        assert!(!writes.commit(plan, None, false).unwrap().landed());
        assert!(pot.commit(&started, None).ok);
        // Its first caller stopped after the write.
        pot.edit(&started, |plan| {
            plan.status = PlanStatus::Committing;
            plan.committed_revision = None;
        });
        let plan = writes.find(&started).unwrap().unwrap();
        let status = writes.status(plan).unwrap();
        assert_eq!(status.plan.status, PlanStatus::Committed);
        assert!(pot.commit(&started, None).ok);
        assert_eq!(pot.open_claims(), ["service:a"]);

        let late = pot.propose(uses("service:b")).plan_id;
        pot.edit(&late, is_late);
        assert_eq!(pot.commit(&late, None).status, "expired");
        assert_eq!(pot.open_claims(), ["service:a"]);
    }

    /// PLN-7.
    #[test]
    fn a_key_belongs_to_one_request() {
        let pot = Pot::new();
        let stale = pot.propose(keyed(uses("service:a"), "k"));
        let same = pot.propose(keyed(uses("service:a"), "k"));
        assert_eq!(same.plan_id, stale.plan_id);
        let other = pot.propose(keyed(uses("service:b"), "k"));
        assert_eq!((other.ok, other.status.as_str()), (false, "invalid"));
        assert_eq!(other.issues[0]["code"], "idempotency_key_reused");
        assert!(pot.writes().find(&other.plan_id).unwrap().is_none());

        // The plan went out of date, so one call plans the request again.
        pot.mutate(uses("service:c"));
        let first = pot.mutate(keyed(uses("service:a"), "k"));
        assert_eq!(first.status, "applied");
        assert_ne!(first.plan_id.as_ref(), Some(&stale.plan_id));
        let retry = pot.mutate(keyed(uses("service:a"), "k"));
        assert_eq!(retry.mutation_id, first.mutation_id);
        assert_eq!(pot.open_claims().len(), 2);
    }

    /// PLN-12: what a write in one call answers and leaves behind, with the plans
    /// in the store of the graph or in another one.
    fn trace_of_writes(graph: &LmdbStore, plans: &LmdbStore) -> Vec<Value> {
        let id = PotId::from("pot");
        let whole = Reader::whole(&id);
        let writes = Plans {
            seen: ScopedGraph {
                store: graph,
                reader: &whole,
            },
            graph,
            plans,
            pot_id: &id,
            origin: None,
        };
        let request = |object: &str, key: &str| {
            let mutation = keyed(uses(object), key);
            let parsed = parse(&id, mutation.as_object().unwrap(), None);
            parsed.unwrap_or_else(|refusal| panic!("{}", refusal.detail))
        };
        let interfere = |object: &str| {
            let ask = asking(request(object, object));
            assert!(matches!(writes.write(&ask), Ok(Written::Ended(one)) if one.is_new()));
        };
        let mut trace = Vec::new();
        let mut write = |object: &str, key: &str, settle: Option<Settle<'_>>| {
            let ask = Ask {
                settle,
                ..asking(request(object, key))
            };
            let answer = match writes.write(&ask) {
                Ok(Written::Ended(commit)) => json!({
                    "landed": commit.landed(), "new": commit.is_new(),
                    "status": commit.plan.status, "revision": commit.plan.committed_revision,
                    "is_stored": plans.get(&id, &commit.plan.plan_id).unwrap()
                        == Some(commit.plan),
                }),
                Ok(Written::Refused(refusal)) => json!({ "refused": refusal.code() }),
                Ok(Written::Waiting(_)) => json!("waiting"),
                Err(error) => json!({
                    "code": error.code, "message": error.message,
                    "names_plan": error.details.contains_key("plan_id"),
                }),
            };
            let stored = plans.list(&id).unwrap();
            let mut left: Vec<_> = stored
                .iter()
                .map(|plan| {
                    assert!(plans.change(&id, &plan.plan_id).unwrap().is_some());
                    let owner = plans.owner_of(&id, key).unwrap();
                    json!([
                        plan.idempotency_key,
                        plan.status,
                        plan.reserves_idempotency,
                        plan.expected_revision,
                        plan.committed_revision,
                        owner.is_some_and(|owner| owner.plan_id == plan.plan_id),
                    ])
                    .to_string()
                })
                .collect();
            left.sort_unstable();
            let filter = CommitFilter {
                limit: 100,
                ..Default::default()
            };
            let commits = graph.list_commits(&id, &filter).unwrap().commits;
            for commit in &commits {
                let is_start = |plan: &PlanRecord| plan.updated_at == commit.committed_at;
                assert!(stored.iter().any(is_start), "{commit:?}");
            }
            let ids: Vec<_> = commits.into_iter().map(|one| one.commit_id).collect();
            trace.push(json!({ "answer": answer, "plans": left, "commits": ids }));
        };

        write("service:a", "a", None);
        write("service:a", "a", None);
        write("service:x", "a", None);
        // Another write comes between the plan and its change, once and always.
        let first = std::cell::Cell::new(true);
        let once = |_: &mut MutationBatch, _: UtcMicros| {
            if first.replace(false) {
                interfere("service:between");
            }
            Ok(())
        };
        write("service:b", "b", Some(&once));
        let count = std::cell::Cell::new(0);
        let always = |_: &mut MutationBatch, _: UtcMicros| {
            count.set(count.get() + 1);
            interfere(&format!("service:between-{}", count.get()));
            Ok(())
        };
        write("service:c", "c", Some(&always));
        write("service:c", "c", None);
        // The store refuses a name that LMDB cannot take (`PLN-11`).
        let too_long = |change: &mut MutationBatch, _: UtcMicros| {
            change.entity_upserts[0].entity_key = format!("service:{}", "n".repeat(600));
            Ok(())
        };
        write("service:d", "d", Some(&too_long));
        write("service:d", "d", None);
        write("service:e", &"k".repeat(600), None);
        trace
    }

    #[test]
    fn a_write_in_one_transaction_answers_as_one_in_steps() {
        let open = || {
            let dir = tempfile::tempdir().unwrap();
            let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
            (dir, store)
        };
        let ((_one, whole), (_two, graph), (_three, plans)) = (open(), open(), open());
        let (at_once, in_steps) = (
            trace_of_writes(&whole, &whole),
            trace_of_writes(&graph, &plans),
        );
        for (at_once, in_steps) in at_once.iter().zip(&in_steps) {
            assert_eq!(at_once, in_steps);
        }
        let ended = |at: usize| at_once[at]["answer"]["status"].as_str();
        assert_eq!((ended(0), ended(3)), (Some("committed"), Some("committed")));
        assert_eq!((ended(4), ended(5)), (Some("conflict"), Some("committed")));
        assert_eq!(at_once[1]["answer"]["new"], false);
        assert_eq!(at_once[2]["answer"]["refused"], "idempotency_key_reused");
        assert_eq!(at_once[6]["answer"]["code"], "validation_error");
        assert_eq!(at_once[7]["answer"]["new"], true);
        assert_eq!(at_once[8]["answer"]["refused"], "invalid_mutation_payload");
    }

    #[test]
    fn a_refused_request_says_everything_and_stores_nothing() {
        let pot = Pot::new();
        let refused = pot.propose(json!({ "operations": [
            { "op": "link_entities", "subject": "service:web", "predicate": "OWNED_BY",
              "object": "service:a" },
            { "op": "patch_entity", "subject": "service:web" },
        ] }));
        assert_eq!((refused.ok, refused.status.as_str()), (false, "invalid"));
        let codes: Vec<_> = refused.rejected_operations.iter().collect();
        assert_eq!(codes[0]["code"], "invalid_endpoints");
        assert_eq!(codes[1]["code"], "missing_patch");
        let unread = pot.propose(json!({ "operations": [], "created_by": "me" }));
        assert_eq!(unread.issues[0]["code"], "invalid_mutation_payload");
        let mut stale = uses("service:a");
        stale["expected_subgraph_versions"] = json!({ "_global": 7 });
        assert_eq!(pot.propose(stale).status, "conflict");
        assert!(pot.plans.list(&pot.id).unwrap().is_empty());
    }
}
