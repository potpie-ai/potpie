//! What the runtime serves of the wire protocol, and what each operation locks.
//!
//! `potpie-protocol` owns the contract. An operation in [`TYPED`] follows it.
//! The runtime still reads and writes its own shapes for the others, so it
//! registers them as untyped ones until each group moves.

use std::borrow::Cow;

use potpie_protocol::{Operation, OperationSet, Safety, Served, PROTOCOL_VERSION};
use sha2::{Digest, Sha256};

use crate::coordinator::{ConflictKey, LockMode};

const NOT_IMPLEMENTED: OperationSet = OperationSet::EMPTY
    .with(Operation::Repair)
    .with(Operation::VerifyCommit)
    .with(Operation::RebuildCommits)
    .with(Operation::Nudge)
    .with(Operation::SubmitEvent)
    .with(Operation::SubmitArtifact)
    .with(Operation::ProcessingStatus);

/// The operations that use their typed payload and result.
pub const TYPED: OperationSet = OperationSet::EMPTY
    .with(Operation::ApplyPreview)
    .with(Operation::Catalog)
    .with(Operation::Commit)
    .with(Operation::CommitShow)
    .with(Operation::CommitStatus)
    .with(Operation::Commits)
    .with(Operation::DataPlaneStatus)
    .with(Operation::Describe)
    .with(Operation::DisableRollback)
    .with(Operation::GraphSlice)
    .with(Operation::History)
    .with(Operation::InboxAdd)
    .with(Operation::InboxClaim)
    .with(Operation::InboxClose)
    .with(Operation::InboxList)
    .with(Operation::InboxMarkApplied)
    .with(Operation::InboxMarkRejected)
    .with(Operation::InboxShow)
    .with(Operation::Inspect)
    .with(Operation::JournalStatus)
    .with(Operation::Mutate)
    .with(Operation::Neighborhood)
    .with(Operation::Propose)
    .with(Operation::Quality)
    .with(Operation::Read)
    .with(Operation::Record)
    .with(Operation::Resolve)
    .with(Operation::RevertPreview)
    .with(Operation::RollbackPreview)
    .with(Operation::Search)
    .with(Operation::SearchEntities);

/// The engine operations that `EngineRuntime::call` answers.
pub fn implemented() -> impl Iterator<Item = Operation> {
    OperationSet::ENGINE
        .iter()
        .filter(|operation| !NOT_IMPLEMENTED.contains(*operation))
}

pub fn served() -> Served {
    Served {
        operations: TYPED,
        extensions: implemented()
            .filter(|operation| !TYPED.contains(*operation))
            .map(|operation| Cow::Borrowed(operation.as_str()))
            .collect(),
    }
}

/// Identifies this build's catalog.
///
/// It must differ from `potpie_protocol::CATALOG_FINGERPRINT` while any payload
/// differs from the contract: a released client that saw the published value
/// would get a full ticket and then misread the answers.
pub fn draft_catalog_fingerprint() -> String {
    let mut hasher = Sha256::new();
    hasher.update(format!("draft-v{PROTOCOL_VERSION}:"));
    for operation in implemented() {
        hasher.update(operation.as_str());
        // A build that types more operations has another catalog.
        hasher.update(if TYPED.contains(operation) { ":" } else { "," });
    }
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// The locks one operation takes for one pot.
pub fn conflict_requirements(operation: Operation, pot_id: &str) -> Vec<(ConflictKey, LockMode)> {
    let spec = operation.spec();
    let pot = |mode| (ConflictKey::Context(pot_id.to_owned()), mode);
    match (spec.safety, spec.resource) {
        (Safety::ContextRead, _) => vec![pot(LockMode::Read)],
        (Safety::ContextReadResourceWrite, Some(resource)) => vec![
            pot(LockMode::Read),
            (
                ConflictKey::Resource(format!("{}:{pot_id}", resource.kind)),
                LockMode::Write,
            ),
        ],
        _ => vec![pot(LockMode::Write)],
    }
}
