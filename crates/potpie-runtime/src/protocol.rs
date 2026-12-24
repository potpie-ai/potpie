//! Typed operation wire protocol v3 (`POST /v1/operations`) matching
//! `potpie/runtime/protocol.py`, `operations.py`, and `codec.py`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::coordinator::{ConflictKey, LifecycleState, LockMode};

pub const PROTOCOL_VERSION: u32 = 3;
pub const PROTOCOL_MIN_VERSION: u32 = PROTOCOL_VERSION;
pub const PROTOCOL_MAX_VERSION: u32 = PROTOCOL_VERSION;
pub const DEFAULT_MAX_REQUEST_BYTES: usize = 64 * 1024 * 1024;
pub const REQUEST_TOO_LARGE: &str = "request_too_large";
pub const REQUEST_FIELDS_UNSUPPORTED: &str = "request_fields_unsupported";

/// Closed catalog of all 49 `EngineOperation`s from `potpie/runtime/operations.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineOperation {
    Resolve,
    Search,
    Record,
    DataPlaneStatus,
    Catalog,
    Describe,
    Read,
    SearchEntities,
    Mutate,
    Neighborhood,
    Inspect,
    GraphSlice,
    ExportSnapshot,
    ImportSnapshot,
    Repair,
    ResetContext,
    Propose,
    Commit,
    History,
    Quality,
    InboxAdd,
    InboxList,
    InboxShow,
    InboxClaim,
    InboxMarkApplied,
    InboxMarkRejected,
    InboxClose,
    SubmitEvent,
    SubmitArtifact,
    ProcessingStatus,
    Nudge,
    ResourceImport,
    ResourceGet,
    ResourceList,
    ResourceRm,
    ResourceStatus,
    ResourceIndexStatus,
    ResourceIndexBuild,
    ResourceIndexRebuild,
    CommitStatus,
    VerifyCommit,
    JournalStatus,
    Commits,
    CommitShow,
    RevertPreview,
    RollbackPreview,
    ApplyPreview,
    DisableRollback,
    RebuildCommits,
}

impl EngineOperation {
    pub const ALL: [EngineOperation; 49] = [
        Self::Resolve,
        Self::Search,
        Self::Record,
        Self::DataPlaneStatus,
        Self::Catalog,
        Self::Describe,
        Self::Read,
        Self::SearchEntities,
        Self::Mutate,
        Self::Neighborhood,
        Self::Inspect,
        Self::GraphSlice,
        Self::ExportSnapshot,
        Self::ImportSnapshot,
        Self::Repair,
        Self::ResetContext,
        Self::Propose,
        Self::Commit,
        Self::History,
        Self::Quality,
        Self::InboxAdd,
        Self::InboxList,
        Self::InboxShow,
        Self::InboxClaim,
        Self::InboxMarkApplied,
        Self::InboxMarkRejected,
        Self::InboxClose,
        Self::SubmitEvent,
        Self::SubmitArtifact,
        Self::ProcessingStatus,
        Self::Nudge,
        Self::ResourceImport,
        Self::ResourceGet,
        Self::ResourceList,
        Self::ResourceRm,
        Self::ResourceStatus,
        Self::ResourceIndexStatus,
        Self::ResourceIndexBuild,
        Self::ResourceIndexRebuild,
        Self::CommitStatus,
        Self::VerifyCommit,
        Self::JournalStatus,
        Self::Commits,
        Self::CommitShow,
        Self::RevertPreview,
        Self::RollbackPreview,
        Self::ApplyPreview,
        Self::DisableRollback,
        Self::RebuildCommits,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Resolve => "resolve",
            Self::Search => "search",
            Self::Record => "record",
            Self::DataPlaneStatus => "data_plane_status",
            Self::Catalog => "catalog",
            Self::Describe => "describe",
            Self::Read => "read",
            Self::SearchEntities => "search_entities",
            Self::Mutate => "mutate",
            Self::Neighborhood => "neighborhood",
            Self::Inspect => "inspect",
            Self::GraphSlice => "graph_slice",
            Self::ExportSnapshot => "export_snapshot",
            Self::ImportSnapshot => "import_snapshot",
            Self::Repair => "repair",
            Self::ResetContext => "reset_context",
            Self::Propose => "propose",
            Self::Commit => "commit",
            Self::History => "history",
            Self::Quality => "quality",
            Self::InboxAdd => "inbox_add",
            Self::InboxList => "inbox_list",
            Self::InboxShow => "inbox_show",
            Self::InboxClaim => "inbox_claim",
            Self::InboxMarkApplied => "inbox_mark_applied",
            Self::InboxMarkRejected => "inbox_mark_rejected",
            Self::InboxClose => "inbox_close",
            Self::SubmitEvent => "submit_event",
            Self::SubmitArtifact => "submit_artifact",
            Self::ProcessingStatus => "processing_status",
            Self::Nudge => "nudge",
            Self::ResourceImport => "resource_import",
            Self::ResourceGet => "resource_get",
            Self::ResourceList => "resource_list",
            Self::ResourceRm => "resource_rm",
            Self::ResourceStatus => "resource_status",
            Self::ResourceIndexStatus => "resource_index_status",
            Self::ResourceIndexBuild => "resource_index_build",
            Self::ResourceIndexRebuild => "resource_index_rebuild",
            Self::CommitStatus => "commit_status",
            Self::VerifyCommit => "verify_commit",
            Self::JournalStatus => "journal_status",
            Self::Commits => "commits",
            Self::CommitShow => "commit_show",
            Self::RevertPreview => "revert_preview",
            Self::RollbackPreview => "rollback_preview",
            Self::ApplyPreview => "apply_preview",
            Self::DisableRollback => "disable_rollback",
            Self::RebuildCommits => "rebuild_commits",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|op| op.as_str() == name)
    }

    /// Context lock mode derived from operation safety class (`OperationCoordinator.tla`).
    pub const fn lock_mode(self) -> LockMode {
        match self {
            Self::Resolve
            | Self::Search
            | Self::DataPlaneStatus
            | Self::Catalog
            | Self::Describe
            | Self::Read
            | Self::SearchEntities
            | Self::Neighborhood
            | Self::Inspect
            | Self::GraphSlice
            | Self::ExportSnapshot
            | Self::History
            | Self::Quality
            | Self::InboxList
            | Self::InboxShow
            | Self::ProcessingStatus
            | Self::ResourceGet
            | Self::ResourceList
            | Self::ResourceStatus
            | Self::ResourceIndexStatus
            | Self::CommitStatus
            | Self::VerifyCommit
            | Self::JournalStatus
            | Self::Commits
            | Self::CommitShow => LockMode::Read,
            _ => LockMode::Write,
        }
    }

    pub fn conflict_requirements(self, pot_id: &str) -> Vec<(ConflictKey, LockMode)> {
        vec![(ConflictKey::Context(pot_id.to_string()), self.lock_mode())]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DaemonControlOperation {
    #[serde(rename = "daemon.handshake")]
    Handshake,
    #[serde(rename = "daemon.status")]
    Status,
    #[serde(rename = "daemon.shutdown")]
    Shutdown,
}

impl DaemonControlOperation {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "daemon.handshake" => Some(Self::Handshake),
            "daemon.status" => Some(Self::Status),
            "daemon.shutdown" => Some(Self::Shutdown),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Handshake => "daemon.handshake",
            Self::Status => "daemon.status",
            Self::Shutdown => "daemon.shutdown",
        }
    }
}

/// Deterministic SHA-256 fingerprint of this build's operation catalog.
pub fn operation_catalog_fingerprint() -> String {
    let mut hasher = Sha256::new();
    hasher.update(format!("v{PROTOCOL_VERSION}:").as_bytes());
    for op in EngineOperation::ALL {
        hasher.update(op.as_str().as_bytes());
        hasher.update(b",");
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for &b in &digest {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextSelector {
    pub kind: String, // "pot_id" | "pot_name" | "active"
    pub value: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HandshakePayload {
    pub client_protocol_min: u32,
    pub client_protocol_max: u32,
    #[serde(default)]
    pub expected_instance_id: Option<String>,
    pub client_operation_catalog_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandshakeResult {
    pub protocol_min: u32,
    pub protocol_max: u32,
    pub instance_id: String,
    pub lifecycle_state: LifecycleState,
    pub capabilities: Vec<String>,
    pub operation_catalog_fingerprint: String,
    pub compatibility_ticket: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShutdownPayload {
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShutdownResult {
    pub accepted: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonBuild {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rev: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dirty: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub built_at: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonStatusResult {
    pub instance_id: String,
    pub pid: u32,
    pub lifecycle_state: LifecycleState,
    pub backend_profile: String,
    pub ui_url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub build: Option<DaemonBuild>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProtocolError {
    pub code: String,
    pub message: String,
    #[serde(default)]
    pub details: BTreeMap<String, serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recommended_next_action: Option<String>,
    pub retry_posture: String,
    pub category: String,
}

impl ProtocolError {
    pub fn protocol(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            details: BTreeMap::new(),
            recommended_next_action: None,
            retry_posture: "not_applicable".to_string(),
            category: "protocol".to_string(),
        }
    }

    pub fn auth(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            details: BTreeMap::new(),
            recommended_next_action: None,
            retry_posture: "not_applicable".to_string(),
            category: "authentication".to_string(),
        }
    }

    pub fn domain(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            details: BTreeMap::new(),
            recommended_next_action: None,
            retry_posture: "not_applicable".to_string(),
            category: "domain".to_string(),
        }
    }

    pub fn selection(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            details: BTreeMap::new(),
            recommended_next_action: None,
            retry_posture: "not_applicable".to_string(),
            category: "selection".to_string(),
        }
    }

    pub fn unavailable(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            details: BTreeMap::new(),
            recommended_next_action: None,
            retry_posture: "safe".to_string(),
            category: "engine_lifecycle".to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum WireOutcome {
    Ok { ok: bool, value: serde_json::Value },
    Err { ok: bool, error: ProtocolError },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProtocolResponse {
    pub protocol_version: u32,
    pub request_id: String,
    pub outcome: WireOutcome,
}

impl ProtocolResponse {
    pub fn success(protocol_version: u32, request_id: String, value: serde_json::Value) -> Self {
        Self {
            protocol_version,
            request_id,
            outcome: WireOutcome::Ok { ok: true, value },
        }
    }

    pub fn failure(protocol_version: u32, request_id: String, error: ProtocolError) -> Self {
        Self {
            protocol_version,
            request_id,
            outcome: WireOutcome::Err { ok: false, error },
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum DecodedRequest {
    Handshake {
        protocol_version: u32,
        request_id: String,
        payload: HandshakePayload,
    },
    DaemonStatus {
        protocol_version: u32,
        request_id: String,
        compatibility_ticket: Option<String>,
    },
    Shutdown {
        protocol_version: u32,
        request_id: String,
        payload: ShutdownPayload,
        compatibility_ticket: Option<String>,
    },
    Engine {
        protocol_version: u32,
        request_id: String,
        operation: EngineOperation,
        selector: ContextSelector,
        payload: serde_json::Value,
        compatibility_ticket: Option<String>,
    },
}

/// Strictly check that a JSON object contains only keys in `allowed`; returns
/// `REQUEST_FIELDS_UNSUPPORTED` with dotted field paths if unknown fields exist.
pub fn reject_unknown_fields(
    operation: &str,
    obj: &serde_json::Map<String, serde_json::Value>,
    allowed: &[&str],
) -> Result<(), ProtocolError> {
    let mut unknown: Vec<String> = obj
        .keys()
        .filter(|k| !allowed.contains(&k.as_str()))
        .cloned()
        .collect();
    if !unknown.is_empty() {
        unknown.sort();
        let mut err = ProtocolError::protocol(
            REQUEST_FIELDS_UNSUPPORTED,
            format!(
                "this host does not support request fields: {}",
                unknown.join(", ")
            ),
        );
        err.details
            .insert("operation".into(), serde_json::json!(operation));
        err.details
            .insert("fields".into(), serde_json::json!(unknown));
        err.recommended_next_action = Some(
            "update the host to a Potpie version that supports these fields, or retry without them"
                .to_string(),
        );
        return Err(err);
    }
    Ok(())
}

/// Decode a raw JSON wire request envelope strictly.
pub fn decode_request(
    doc: &serde_json::Value,
) -> Result<DecodedRequest, (u32, String, ProtocolError)> {
    let Some(obj) = doc.as_object() else {
        return Err((
            PROTOCOL_VERSION,
            String::new(),
            ProtocolError::protocol(
                "request_envelope_malformed",
                "request must be a JSON object",
            ),
        ));
    };

    let protocol_version = obj
        .get("protocol_version")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(PROTOCOL_VERSION as u64) as u32;
    let request_id = obj
        .get("request_id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .to_string();

    if protocol_version < PROTOCOL_MIN_VERSION || protocol_version > PROTOCOL_MAX_VERSION {
        return Err((
            PROTOCOL_VERSION,
            request_id,
            ProtocolError::protocol(
                "protocol_version_unsupported",
                format!("unsupported protocol_version {protocol_version}; supported: {PROTOCOL_VERSION}"),
            ),
        ));
    }
    if request_id.trim().is_empty() {
        return Err((
            protocol_version,
            request_id,
            ProtocolError::protocol(
                "request_envelope_malformed",
                "request_id must be a non-empty string",
            ),
        ));
    }
    let Some(op_str) = obj.get("operation").and_then(serde_json::Value::as_str) else {
        return Err((
            protocol_version,
            request_id,
            ProtocolError::protocol("request_envelope_malformed", "operation must be a string"),
        ));
    };

    if let Some(ctrl) = DaemonControlOperation::from_name(op_str) {
        let payload_val = obj.get("payload").cloned().unwrap_or(serde_json::json!({}));
        let ticket = obj
            .get("compatibility_ticket")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        return match ctrl {
            DaemonControlOperation::Handshake => {
                reject_unknown_fields(
                    op_str,
                    obj,
                    &["protocol_version", "request_id", "operation", "payload"],
                )
                .map_err(|e| (protocol_version, request_id.clone(), e))?;
                let payload: HandshakePayload =
                    serde_json::from_value(payload_val).map_err(|e| {
                        (
                            protocol_version,
                            request_id.clone(),
                            ProtocolError::protocol(
                                "operation_payload_malformed",
                                format!("invalid handshake payload: {e}"),
                            ),
                        )
                    })?;
                Ok(DecodedRequest::Handshake {
                    protocol_version,
                    request_id,
                    payload,
                })
            }
            DaemonControlOperation::Status => {
                reject_unknown_fields(
                    op_str,
                    obj,
                    &[
                        "protocol_version",
                        "request_id",
                        "operation",
                        "payload",
                        "compatibility_ticket",
                    ],
                )
                .map_err(|e| (protocol_version, request_id.clone(), e))?;
                if payload_val.as_object().is_none_or(|m| !m.is_empty()) {
                    return Err((
                        protocol_version,
                        request_id,
                        ProtocolError::protocol(
                            "operation_payload_malformed",
                            "status payload must be empty object",
                        ),
                    ));
                }
                Ok(DecodedRequest::DaemonStatus {
                    protocol_version,
                    request_id,
                    compatibility_ticket: ticket,
                })
            }
            DaemonControlOperation::Shutdown => {
                reject_unknown_fields(
                    op_str,
                    obj,
                    &[
                        "protocol_version",
                        "request_id",
                        "operation",
                        "payload",
                        "compatibility_ticket",
                    ],
                )
                .map_err(|e| (protocol_version, request_id.clone(), e))?;
                let payload: ShutdownPayload =
                    serde_json::from_value(payload_val).map_err(|e| {
                        (
                            protocol_version,
                            request_id.clone(),
                            ProtocolError::protocol(
                                "operation_payload_malformed",
                                format!("invalid shutdown payload: {e}"),
                            ),
                        )
                    })?;
                Ok(DecodedRequest::Shutdown {
                    protocol_version,
                    request_id,
                    payload,
                    compatibility_ticket: ticket,
                })
            }
        };
    }

    let Some(op) = EngineOperation::from_name(op_str) else {
        let mut err = ProtocolError::protocol(
            "operation_unknown",
            "the requested operation is not registered",
        );
        err.details
            .insert("operation".into(), serde_json::json!(op_str));
        return Err((protocol_version, request_id, err));
    };

    reject_unknown_fields(
        op_str,
        obj,
        &[
            "protocol_version",
            "request_id",
            "operation",
            "selector",
            "payload",
            "destructive_intent",
            "compatibility_ticket",
        ],
    )
    .map_err(|e| (protocol_version, request_id.clone(), e))?;

    let selector: ContextSelector = obj
        .get("selector")
        .cloned()
        .ok_or_else(|| {
            (
                protocol_version,
                request_id.clone(),
                ProtocolError::protocol("request_envelope_malformed", "selector is required"),
            )
        })
        .and_then(|v| {
            serde_json::from_value(v).map_err(|e| {
                (
                    protocol_version,
                    request_id.clone(),
                    ProtocolError::protocol(
                        "request_envelope_malformed",
                        format!("invalid selector: {e}"),
                    ),
                )
            })
        })?;

    let payload = obj.get("payload").cloned().unwrap_or(serde_json::json!({}));
    if !payload.is_object() {
        return Err((
            protocol_version,
            request_id,
            ProtocolError::protocol(
                "operation_payload_malformed",
                "operation payload must be an object",
            ),
        ));
    }

    let compatibility_ticket = obj
        .get("compatibility_ticket")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string);

    Ok(DecodedRequest::Engine {
        protocol_version,
        request_id,
        operation: op,
        selector,
        payload,
        compatibility_ticket,
    })
}
