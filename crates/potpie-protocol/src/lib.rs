//! The Potpie wire protocol, version 3.
//!
//! The engine, the daemon, the CLI and managed hosts share this crate. It owns
//! the operation catalog, strict requests, lenient results and the decisions
//! every host takes the same way. `spec/rust-port/protocol.md` is the contract.
//!
//! The crate does no I/O and has no lock, clock policy or storage type.

#![forbid(unsafe_code)]

mod catalog;
mod decode;
mod envelope;
mod error;
mod policy;
pub mod requests;
pub mod results;
mod timestamp;
mod wire;

pub use catalog::{
    is_extension_name, schema_document, Control, LockedResource, Operation, OperationResult,
    OperationSet, OperationSpec, Payload, Safety, Served,
};
pub use envelope::{
    decode_payload, decode_request, decode_response, encode_failure, encode_success,
    request_identity, Call, DaemonBuild, DaemonStatusResult, DestructiveIntent, HandshakePayload,
    HandshakeResult, LifecycleState, OperationRequest, Request, RequestBody, Response,
    ResponseValue, Selector, ShutdownResult,
};
pub use error::{BoundaryError, ErrorCategory, RetryPosture};
pub use policy::{http_status, is_confirmed, ProtocolRange, TicketScope};
pub use timestamp::Timestamp;
pub use wire::{JsonMap, NonBlank};

/// The protocol version this crate writes.
pub const PROTOCOL_VERSION: i64 = 3;

/// The protocol versions this crate serves.
pub const PROTOCOL_RANGE: ProtocolRange = match ProtocolRange::new(3, PROTOCOL_VERSION) {
    Some(range) => range,
    None => panic!("the supported protocol range is empty"),
};

/// The largest request body a host reads unless it sets another limit.
pub const DEFAULT_MAX_REQUEST_BYTES: usize = 64 * 1024 * 1024;

/// The operation catalog fingerprint that Potpie 2.1.0 publishes.
///
/// The reference hashes the names of its Python types, so no other host can
/// compute it. A client compares it for equality to decide whether it shares
/// the whole catalog, and this crate has the catalog of that release.
pub const CATALOG_FINGERPRINT: &str =
    "56c78985c175f30d68e0a2a92b6517bb0baf809646d59292304cb480c1d51b0b";
