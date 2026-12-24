//! What the runtime serves of the wire protocol, and what each operation locks.
//!
//! `potpie-protocol` owns the contract. The runtime still reads and writes its
//! own payload shapes, so it registers its operations as untyped ones. Each
//! operation moves to its typed payload on its own.

use std::borrow::Cow;

use potpie_protocol::{Operation, OperationSet, Safety, Served, PROTOCOL_VERSION};
use sha2::{Digest, Sha256};

use crate::coordinator::{ConflictKey, LockMode};

const NOT_IMPLEMENTED: OperationSet = OperationSet::EMPTY
    .with(Operation::Inspect)
    .with(Operation::Repair)
    .with(Operation::VerifyCommit)
    .with(Operation::RebuildCommits)
    .with(Operation::Nudge)
    .with(Operation::SubmitEvent)
    .with(Operation::SubmitArtifact)
    .with(Operation::ProcessingStatus);

/// The engine operations that `EngineRuntime::dispatch` answers.
pub fn implemented() -> impl Iterator<Item = Operation> {
    OperationSet::ENGINE
        .iter()
        .filter(|operation| !NOT_IMPLEMENTED.contains(*operation))
}

pub fn served() -> Served {
    Served {
        operations: OperationSet::EMPTY,
        extensions: implemented()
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
        hasher.update(b",");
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
