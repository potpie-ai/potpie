//! What the runtime serves of the wire protocol.
//!
//! `potpie-protocol` owns the contract.

use potpie_engine::engine::implemented;
use potpie_protocol::{OperationSet, Served, PROTOCOL_VERSION};
use sha2::{Digest, Sha256};

pub fn served() -> Served {
    Served {
        operations: implemented().fold(OperationSet::EMPTY, OperationSet::with),
        extensions: Default::default(),
    }
}

/// Identifies this build's catalog.
///
/// It must differ from `potpie_protocol::CATALOG_FINGERPRINT` while an operation
/// is missing: a released client that saw the published value would rely on it.
pub fn draft_catalog_fingerprint() -> String {
    let mut hasher = Sha256::new();
    hasher.update(format!("draft-v{PROTOCOL_VERSION}:"));
    for operation in implemented() {
        hasher.update(operation.as_str());
        hasher.update(":");
    }
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}
