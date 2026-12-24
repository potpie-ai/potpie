//! Transport-neutral typed operation endpoint (`POST /v1/operations`) matching
//! `potpie/runtime/endpoint.py`.
//!
//! Enforces the 6-stage pipeline in strict order:
//! 1. Request payload size limit (`413 request_too_large`)
//! 2. Constant-time bearer authentication from headers alone (`401`)
//! 3. Strict wire request decoding (`400`, rejecting unknown fields)
//! 4. Compatibility ticket verification & daemon control (`handshake`, `status`, `shutdown`)
//! 5. `OperationCoordinator` lifecycle/drain gate (`503 daemon_draining`) and ordered locking
//! 6. `LocalPotCatalog` selector resolution (refusing archived pots) + `EngineRuntime` dispatch

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use potpie_store_api::{
    ClaimQuery, Embedder, GraphAnalytics, GraphInspection, GraphJournal, GraphMutationDoor,
    GraphSnapshot, PlanStore, PotId, VectorIndex,
};
use sha2::{Digest, Sha256};
use tokio::sync::Notify;

use crate::config::{LocalPotCatalog, LocalStateError};
use crate::coordinator::{CoordinatorError, LifecycleState, OperationCoordinator};
use crate::protocol::{
    decode_request, operation_catalog_fingerprint, ContextSelector, DaemonBuild,
    DaemonControlOperation, DaemonStatusResult, DecodedRequest, EngineOperation, HandshakePayload,
    HandshakeResult, ProtocolError, ProtocolResponse, ShutdownResult, DEFAULT_MAX_REQUEST_BYTES,
    PROTOCOL_MAX_VERSION, PROTOCOL_MIN_VERSION, PROTOCOL_VERSION, REQUEST_TOO_LARGE,
};
use crate::service::EngineRuntime;

pub const STATELESS_TICKET: &str = "stateless";
pub const HOST_CONTROL_REFUSED: &str = "host_control_refused";

/// Constant-time byte slice equality (no early exit on content mismatch).
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Pure-Rust RFC 2104 HMAC-SHA256 returning lowercase hex.
pub fn hmac_sha256_hex(key: &[u8], message: &[u8]) -> String {
    const BLOCK_SIZE: usize = 64;
    let mut key_block = [0u8; BLOCK_SIZE];
    if key.len() > BLOCK_SIZE {
        let hashed = Sha256::digest(key);
        key_block[..32].copy_from_slice(&hashed);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; BLOCK_SIZE];
    let mut opad = [0x5cu8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }

    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(message);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    let mac = outer.finalize();

    let mut hex = String::with_capacity(64);
    for &b in &mac {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

#[derive(Debug, Clone)]
pub struct HostIdentity {
    pub host_id: String,
    pub pid: u32,
    pub version: Option<String>,
    pub build: Option<DaemonBuild>,
    pub backend_profile: String,
    pub ui_url: String,
}

#[derive(Debug, Clone)]
pub struct EndpointResponse {
    pub status: u16,
    pub body: Vec<u8>,
    pub headers: BTreeMap<String, String>,
}

impl EndpointResponse {
    pub fn json_value(&self) -> Result<serde_json::Value, serde_json::Error> {
        serde_json::from_slice(&self.body)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TicketScope {
    Full,
    Control,
}

impl TicketScope {
    fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Control => "control",
        }
    }

    fn from_str_opt(s: &str) -> Option<Self> {
        match s {
            "full" => Some(Self::Full),
            "control" => Some(Self::Control),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum CompatibilityPolicy {
    /// Local daemon lock-step policy: HMAC-signed per-boot tickets (`full` or `control`).
    PerBoot {
        instance_id: String,
        catalog_fingerprint: String,
        secret: [u8; 32],
    },
    /// Managed/stateless host policy: no per-boot tickets; `daemon.shutdown` refused (403).
    Stateless,
}

impl CompatibilityPolicy {
    pub fn per_boot(instance_id: impl Into<String>) -> Self {
        let u1 = uuid::Uuid::new_v4();
        let u2 = uuid::Uuid::new_v4();
        let mut secret = [0u8; 32];
        secret[..16].copy_from_slice(u1.as_bytes());
        secret[16..].copy_from_slice(u2.as_bytes());
        Self::PerBoot {
            instance_id: instance_id.into(),
            catalog_fingerprint: operation_catalog_fingerprint(),
            secret,
        }
    }

    pub fn serves_shutdown(&self) -> bool {
        matches!(self, Self::PerBoot { .. })
    }

    pub fn issue_ticket(&self, payload: &HandshakePayload) -> String {
        match self {
            Self::Stateless => STATELESS_TICKET.to_string(),
            Self::PerBoot {
                instance_id,
                catalog_fingerprint,
                secret,
            } => {
                let scope = if payload.client_operation_catalog_fingerprint == *catalog_fingerprint
                {
                    TicketScope::Full
                } else {
                    TicketScope::Control
                };
                let nonce = uuid::Uuid::new_v4().simple().to_string();
                let msg = format!(
                    "{instance_id}:{PROTOCOL_VERSION}:{catalog_fingerprint}:{}:{nonce}",
                    scope.as_str()
                );
                let sig = hmac_sha256_hex(secret, msg.as_bytes());
                format!("{}.{nonce}.{sig}", scope.as_str())
            }
        }
    }

    fn verify_ticket(&self, ticket: Option<&str>) -> Option<TicketScope> {
        match self {
            Self::Stateless => Some(TicketScope::Full),
            Self::PerBoot {
                instance_id,
                catalog_fingerprint,
                secret,
            } => {
                let ticket = ticket?;
                let mut parts = ticket.splitn(3, '.');
                let scope_str = parts.next()?;
                let nonce = parts.next()?;
                let sig = parts.next()?;
                let scope = TicketScope::from_str_opt(scope_str)?;
                let msg = format!(
                    "{instance_id}:{PROTOCOL_VERSION}:{catalog_fingerprint}:{}:{nonce}",
                    scope.as_str()
                );
                let expected = hmac_sha256_hex(secret, msg.as_bytes());
                if constant_time_eq(sig.as_bytes(), expected.as_bytes()) {
                    Some(scope)
                } else {
                    None
                }
            }
        }
    }

    pub fn check(
        &self,
        is_control_op: bool,
        is_shutdown: bool,
        op_name: &str,
        ticket: Option<&str>,
    ) -> Result<(), (u16, ProtocolError)> {
        if let Self::Stateless = self {
            if is_shutdown {
                let mut err = ProtocolError::auth(
                    HOST_CONTROL_REFUSED,
                    "this host is not stopped through the protocol",
                );
                err.category = "authorization".to_string();
                err.details
                    .insert("operation".into(), serde_json::json!(op_name));
                return Err((403, err));
            }
            return Ok(());
        }

        let Some(scope) = self.verify_ticket(ticket) else {
            let mut err = ProtocolError::protocol(
                "compatibility_ticket_invalid",
                "a ticket from a compatible handshake is required before this operation",
            );
            err.recommended_next_action = Some("perform an authenticated handshake".to_string());
            err.retry_posture = "safe".to_string();
            return Err((409, err));
        };

        if scope == TicketScope::Full || is_control_op {
            return Ok(());
        }

        let mut err = ProtocolError::protocol(
            "operation_catalog_mismatch",
            "this daemon serves a different operation catalog; its ticket allows only daemon status and shutdown",
        );
        err.details
            .insert("operation".into(), serde_json::json!(op_name));
        err.recommended_next_action =
            Some("restart the daemon with 'potpie daemon restart'".to_string());
        Err((409, err))
    }
}

/// Latch + notify pair for shutdown signals so notifications sent before a
/// waiter starts awaiting are never missed.
#[derive(Default)]
pub struct ShutdownSignal {
    requested: AtomicBool,
    notify: Notify,
}

impl ShutdownSignal {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn trigger(&self) {
        self.requested.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }

    pub fn is_triggered(&self) -> bool {
        self.requested.load(Ordering::Acquire)
    }

    pub async fn wait(&self) {
        loop {
            let notified = self.notify.notified();
            if self.requested.load(Ordering::Acquire) {
                return;
            }
            notified.await;
        }
    }
}

/// Transport-neutral typed operation endpoint.
pub struct OperationEndpoint<G, P, V, E> {
    runtime: Arc<EngineRuntime<G, P, V, E>>,
    pots: LocalPotCatalog,
    coordinator: Arc<OperationCoordinator>,
    identity: HostIdentity,
    expected_auth_header: String,
    actor_id: String,
    compatibility: CompatibilityPolicy,
    max_request_bytes: usize,
    shutdown_signal: Arc<ShutdownSignal>,
}

impl<G, P, V, E> OperationEndpoint<G, P, V, E>
where
    G: GraphMutationDoor
        + ClaimQuery
        + GraphInspection
        + GraphAnalytics
        + GraphSnapshot
        + GraphJournal
        + 'static,
    P: PlanStore + 'static,
    V: VectorIndex + 'static,
    E: Embedder + 'static,
{
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        runtime: Arc<EngineRuntime<G, P, V, E>>,
        pots: LocalPotCatalog,
        coordinator: Arc<OperationCoordinator>,
        identity: HostIdentity,
        bearer_token: &str,
        compatibility: CompatibilityPolicy,
        shutdown_signal: Arc<ShutdownSignal>,
    ) -> Self {
        Self {
            runtime,
            pots,
            coordinator,
            identity,
            expected_auth_header: format!("Bearer {bearer_token}"),
            actor_id: "local-daemon".to_string(),
            compatibility,
            max_request_bytes: DEFAULT_MAX_REQUEST_BYTES,
            shutdown_signal,
        }
    }

    pub fn with_max_request_bytes(mut self, limit: usize) -> Self {
        self.max_request_bytes = limit;
        self
    }

    pub fn identity(&self) -> &HostIdentity {
        &self.identity
    }

    pub fn coordinator(&self) -> &Arc<OperationCoordinator> {
        &self.coordinator
    }

    pub fn pots(&self) -> &LocalPotCatalog {
        &self.pots
    }

    pub fn runtime(&self) -> &Arc<EngineRuntime<G, P, V, E>> {
        &self.runtime
    }

    /// Execute one raw HTTP request (`body`, lowercase `headers`) through the 6-stage pipeline.
    pub async fn handle(
        &self,
        body: &[u8],
        headers: &BTreeMap<String, String>,
    ) -> EndpointResponse {
        // Stage 1: Request payload size limit (413 request_too_large).
        if body.len() > self.max_request_bytes {
            let mut err = ProtocolError::protocol(
                REQUEST_TOO_LARGE,
                format!(
                    "request body exceeds limit of {} bytes",
                    self.max_request_bytes
                ),
            );
            err.details.insert(
                "max_request_bytes".into(),
                serde_json::json!(self.max_request_bytes),
            );
            return encode_response(
                413,
                ProtocolResponse::failure(PROTOCOL_VERSION, String::new(), err),
            );
        }

        // Stage 2: Authenticate from headers alone BEFORE full decode.
        // Only peek `protocol_version` and `request_id` if auth fails so the 401 correlates.
        let auth_val = headers
            .get("authorization")
            .map(String::as_str)
            .unwrap_or("");
        if !constant_time_eq(auth_val.as_bytes(), self.expected_auth_header.as_bytes()) {
            let (pv, rid) = peek_envelope_correlation(body);
            let mut resp = encode_response(
                401,
                ProtocolResponse::failure(
                    pv,
                    rid,
                    ProtocolError::auth(
                        "daemon_authentication_failed",
                        "daemon authentication failed",
                    ),
                ),
            );
            resp.headers
                .insert("www-authenticate".to_string(), "Bearer".to_string());
            return resp;
        }

        // Stage 3: Strict JSON parsing & wire decoding.
        let doc: serde_json::Value = match serde_json::from_slice(body) {
            Ok(v) => v,
            Err(e) => {
                return encode_response(
                    400,
                    ProtocolResponse::failure(
                        PROTOCOL_VERSION,
                        String::new(),
                        ProtocolError::protocol(
                            "request_envelope_malformed",
                            format!("request body is not valid JSON: {e}"),
                        ),
                    ),
                );
            }
        };

        let decoded = match decode_request(&doc) {
            Ok(req) => req,
            Err((pv, rid, err)) => {
                return encode_response(400, ProtocolResponse::failure(pv, rid, err));
            }
        };

        // Stage 4: Compatibility & daemon control operations.
        match decoded {
            DecodedRequest::Handshake {
                protocol_version,
                request_id,
                payload,
            } => {
                if payload.client_protocol_max < PROTOCOL_MIN_VERSION
                    || payload.client_protocol_min > PROTOCOL_MAX_VERSION
                {
                    return encode_response(
                        409,
                        ProtocolResponse::failure(
                            protocol_version,
                            request_id,
                            ProtocolError::protocol(
                                "protocol_version_unsupported",
                                format!(
                                    "client protocol range {}..={} does not overlap server {}",
                                    payload.client_protocol_min,
                                    payload.client_protocol_max,
                                    PROTOCOL_VERSION
                                ),
                            ),
                        ),
                    );
                }
                if let Some(ref expected) = payload.expected_instance_id {
                    if expected != &self.identity.host_id {
                        return encode_response(
                            409,
                            ProtocolResponse::failure(
                                protocol_version,
                                request_id,
                                ProtocolError::protocol(
                                    "daemon_instance_mismatch",
                                    format!(
                                        "expected instance '{}', connected to '{}'",
                                        expected, self.identity.host_id
                                    ),
                                ),
                            ),
                        );
                    }
                }
                let ticket = self.compatibility.issue_ticket(&payload);
                let result = HandshakeResult {
                    protocol_min: PROTOCOL_MIN_VERSION,
                    protocol_max: PROTOCOL_MAX_VERSION,
                    instance_id: self.identity.host_id.clone(),
                    lifecycle_state: self.coordinator.lifecycle_state(),
                    capabilities: vec![
                        "typed_operations".to_string(),
                        "journal_restore".to_string(),
                        "sq8_vector_search".to_string(),
                    ],
                    operation_catalog_fingerprint: operation_catalog_fingerprint(),
                    compatibility_ticket: ticket,
                };
                encode_response(
                    200,
                    ProtocolResponse::success(
                        protocol_version,
                        request_id,
                        serde_json::to_value(result).unwrap_or_default(),
                    ),
                )
            }
            DecodedRequest::DaemonStatus {
                protocol_version,
                request_id,
                compatibility_ticket,
            } => {
                if let Err((status, err)) = self.compatibility.check(
                    true,
                    false,
                    DaemonControlOperation::Status.as_str(),
                    compatibility_ticket.as_deref(),
                ) {
                    return encode_response(
                        status,
                        ProtocolResponse::failure(protocol_version, request_id, err),
                    );
                }
                let result = DaemonStatusResult {
                    instance_id: self.identity.host_id.clone(),
                    pid: self.identity.pid,
                    lifecycle_state: self.coordinator.lifecycle_state(),
                    backend_profile: self.identity.backend_profile.clone(),
                    ui_url: self.identity.ui_url.clone(),
                    version: self.identity.version.clone(),
                    build: self.identity.build.clone(),
                };
                encode_response(
                    200,
                    ProtocolResponse::success(
                        protocol_version,
                        request_id,
                        serde_json::to_value(result).unwrap_or_default(),
                    ),
                )
            }
            DecodedRequest::Shutdown {
                protocol_version,
                request_id,
                payload: _payload,
                compatibility_ticket,
            } => {
                if let Err((status, err)) = self.compatibility.check(
                    true,
                    true,
                    DaemonControlOperation::Shutdown.as_str(),
                    compatibility_ticket.as_deref(),
                ) {
                    return encode_response(
                        status,
                        ProtocolResponse::failure(protocol_version, request_id, err),
                    );
                }
                self.shutdown_signal.trigger();
                let result = ShutdownResult { accepted: true };
                encode_response(
                    200,
                    ProtocolResponse::success(
                        protocol_version,
                        request_id,
                        serde_json::to_value(result).unwrap_or_default(),
                    ),
                )
            }
            DecodedRequest::Engine {
                protocol_version,
                request_id,
                operation,
                selector,
                payload,
                compatibility_ticket,
            } => {
                if let Err((status, err)) = self.compatibility.check(
                    false,
                    false,
                    operation.as_str(),
                    compatibility_ticket.as_deref(),
                ) {
                    return encode_response(
                        status,
                        ProtocolResponse::failure(protocol_version, request_id, err),
                    );
                }

                // Stage 5 & 6: Resolve pot selector, acquire OperationCoordinator permit, dispatch.
                self.handle_engine_op(protocol_version, request_id, operation, selector, payload)
                    .await
            }
        }
    }

    async fn handle_engine_op(
        &self,
        protocol_version: u32,
        request_id: String,
        operation: EngineOperation,
        selector: ContextSelector,
        payload: serde_json::Value,
    ) -> EndpointResponse {
        let pot_id = match self.resolve_selector(&selector) {
            Ok(id) => id,
            Err((status, err)) => {
                return encode_response(
                    status,
                    ProtocolResponse::failure(protocol_version, request_id, err),
                );
            }
        };

        let reqs = operation.conflict_requirements(pot_id.as_str());
        let _permit = match self.coordinator.acquire(&reqs).await {
            Ok(p) => p,
            Err(CoordinatorError::Draining) => {
                return encode_response(
                    503,
                    ProtocolResponse::failure(
                        protocol_version,
                        request_id,
                        ProtocolError::unavailable(
                            "daemon_draining",
                            "daemon is draining and cannot accept new operations",
                        ),
                    ),
                );
            }
            Err(CoordinatorError::NotReady(st)) => {
                let code = if st == LifecycleState::Stopped {
                    "daemon_stopped"
                } else {
                    "daemon_not_ready"
                };
                return encode_response(
                    503,
                    ProtocolResponse::failure(
                        protocol_version,
                        request_id,
                        ProtocolError::unavailable(
                            code,
                            format!("daemon is not ready (state: {st:?})"),
                        ),
                    ),
                );
            }
        };

        // Run synchronous store work on blocking pool so async runtime stays responsive.
        let runtime = Arc::clone(&self.runtime);
        let actor_id = self.actor_id.clone();
        let pot_id_clone = pot_id.clone();
        let res = tokio::task::spawn_blocking(move || {
            runtime.dispatch(&pot_id_clone, operation, &payload, &actor_id)
        })
        .await;

        match res {
            Ok(Ok(val)) => encode_response(
                200,
                ProtocolResponse::success(protocol_version, request_id, val),
            ),
            Ok(Err(err)) => {
                let status = http_status_for_error(&err);
                encode_response(
                    status,
                    ProtocolResponse::failure(protocol_version, request_id, err),
                )
            }
            Err(join_err) => encode_response(
                500,
                ProtocolResponse::failure(
                    protocol_version,
                    request_id,
                    ProtocolError::unavailable(
                        "internal_error",
                        format!("operation worker panicked: {join_err}"),
                    ),
                ),
            ),
        }
    }

    pub fn resolve_selector(
        &self,
        selector: &ContextSelector,
    ) -> Result<PotId, (u16, ProtocolError)> {
        let pot_ref = match selector.kind.as_str() {
            "active" => None,
            "pot_id" | "pot_name" => Some(selector.value.as_str()),
            other => {
                return Err((
                    400,
                    ProtocolError::protocol(
                        "request_envelope_malformed",
                        format!("unknown selector kind '{other}'"),
                    ),
                ));
            }
        };

        match self.pots.resolve_live_pot(pot_ref) {
            Ok(rec) => Ok(PotId(rec.pot_id)),
            Err(LocalStateError::PotArchived(name)) => Err((
                409,
                ProtocolError::selection(
                    "pot_archived",
                    format!("pot '{name}' is archived and cannot be selected"),
                ),
            )),
            Err(LocalStateError::PotNotFound(name)) => Err((
                404,
                ProtocolError::selection("pot_not_found", format!("no pot matching '{name}'")),
            )),
            Err(LocalStateError::NoActivePot) => Err((
                409,
                ProtocolError::selection(
                    "no_active_pot",
                    "no active pot; run 'potpie pot create <name>' or pass --pot",
                ),
            )),
            Err(e) => Err((
                500,
                ProtocolError::unavailable("local_state_unreadable", e.to_string()),
            )),
        }
    }
}

fn http_status_for_error(err: &ProtocolError) -> u16 {
    match err.code.as_str() {
        "pot_not_found" | "entity_not_found" | "plan_not_found" | "commit_not_found"
        | "not_found" => 404,
        "validation_error" | "request_envelope_malformed" | "request_fields_unsupported" => 400,
        "not_implemented" => 501,
        "version_conflict"
        | "idempotency_conflict"
        | "mutation_execution_reuse"
        | "plan_conflict"
        | "plan_state_invalid"
        | "plan_expired"
        | "preview_stale"
        | "rollback_disabled"
        | "resource_guard_active"
        | "snapshot_merge_conflict"
        | "pot_archived"
        | "no_active_pot" => 409,
        _ => match err.category.as_str() {
            "authentication" => 401,
            "authorization" => 403,
            "engine_lifecycle" => 503,
            _ => 422,
        },
    }
}

fn peek_envelope_correlation(body: &[u8]) -> (u32, String) {
    let Ok(serde_json::Value::Object(map)) = serde_json::from_slice::<serde_json::Value>(body)
    else {
        return (PROTOCOL_VERSION, String::new());
    };
    let pv = map
        .get("protocol_version")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(PROTOCOL_VERSION as u64) as u32;
    let rid = map
        .get("request_id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .to_string();
    (pv, rid)
}

fn encode_response(status: u16, resp: ProtocolResponse) -> EndpointResponse {
    let body = serde_json::to_vec(&resp).unwrap_or_else(|_| b"{}".to_vec());
    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_string(), "application/json".to_string());
    EndpointResponse {
        status,
        body,
        headers,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use potpie_store_memory::{MemoryGraphStore, MemoryPlanStore, MemoryVectorIndex};
    use tempfile::tempdir;

    use crate::service::DeterministicHashEmbedder;

    fn test_endpoint() -> (
        tempfile::TempDir,
        OperationEndpoint<
            MemoryGraphStore,
            MemoryPlanStore,
            MemoryVectorIndex,
            DeterministicHashEmbedder,
        >,
        String,
    ) {
        let dir = tempdir().unwrap();
        let pots = LocalPotCatalog::new(dir.path());
        pots.create("default", true).unwrap();

        let runtime = Arc::new(EngineRuntime::new(
            Arc::new(MemoryGraphStore::new()),
            Arc::new(MemoryPlanStore::new()),
            Arc::new(MemoryVectorIndex::new()),
            Arc::new(DeterministicHashEmbedder::default()),
            "memory",
        ));
        let coord = Arc::new(OperationCoordinator::new(LifecycleState::Ready));
        let token = "a".repeat(64);
        let identity = HostIdentity {
            host_id: "inst-test-1".to_string(),
            pid: std::process::id(),
            version: Some("0.1.0".to_string()),
            build: None,
            backend_profile: "memory".to_string(),
            ui_url: "http://127.0.0.1:0/ui".to_string(),
        };
        let ep = OperationEndpoint::new(
            runtime,
            pots,
            coord,
            identity,
            &token,
            CompatibilityPolicy::per_boot("inst-test-1"),
            Arc::new(ShutdownSignal::new()),
        );
        (dir, ep, token)
    }

    fn auth_headers(token: &str) -> BTreeMap<String, String> {
        let mut h = BTreeMap::new();
        h.insert("authorization".to_string(), format!("Bearer {token}"));
        h
    }

    #[tokio::test]
    async fn auth_failure_correlates_request_id_and_rejects_bad_token() {
        let (_dir, ep, _token) = test_endpoint();
        let body = serde_json::to_vec(&serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "request_id": "req-auth-1",
            "operation": "daemon.status",
            "payload": {}
        }))
        .unwrap();

        let resp = ep.handle(&body, &BTreeMap::new()).await;
        assert_eq!(resp.status, 401);
        assert_eq!(
            resp.headers.get("www-authenticate").map(String::as_str),
            Some("Bearer")
        );
        let json = resp.json_value().unwrap();
        assert_eq!(json["request_id"], "req-auth-1");
        assert_eq!(json["outcome"]["ok"], false);
        assert_eq!(
            json["outcome"]["error"]["code"],
            "daemon_authentication_failed"
        );
    }

    #[tokio::test]
    async fn payload_too_large_returns_413_before_auth() {
        let (_dir, ep, _token) = test_endpoint();
        let ep = ep.with_max_request_bytes(64);
        let resp = ep.handle(&[b'x'; 65], &BTreeMap::new()).await;
        assert_eq!(resp.status, 413);
        let json = resp.json_value().unwrap();
        assert_eq!(json["outcome"]["error"]["code"], REQUEST_TOO_LARGE);
    }

    #[tokio::test]
    async fn control_ticket_allows_status_but_blocks_engine_ops() {
        let (_dir, ep, token) = test_endpoint();
        let headers = auth_headers(&token);

        // Handshake with mismatched catalog fingerprint -> control-scoped ticket.
        let hs_body = serde_json::to_vec(&serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "request_id": "hs-1",
            "operation": "daemon.handshake",
            "payload": {
                "client_protocol_min": PROTOCOL_VERSION,
                "client_protocol_max": PROTOCOL_VERSION,
                "client_operation_catalog_fingerprint": "old-build-fp"
            }
        }))
        .unwrap();
        let hs = ep.handle(&hs_body, &headers).await;
        assert_eq!(hs.status, 200);
        let ticket = hs.json_value().unwrap()["outcome"]["value"]["compatibility_ticket"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(ticket.starts_with("control."));

        // daemon.status succeeds with control ticket.
        let status_body = serde_json::to_vec(&serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "request_id": "st-1",
            "operation": "daemon.status",
            "payload": {},
            "compatibility_ticket": ticket
        }))
        .unwrap();
        let st = ep.handle(&status_body, &headers).await;
        assert_eq!(st.status, 200);

        // Engine operation is rejected with 409 operation_catalog_mismatch.
        let cat_body = serde_json::to_vec(&serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "request_id": "cat-1",
            "operation": "catalog",
            "selector": { "kind": "active", "value": "" },
            "payload": {},
            "compatibility_ticket": ticket
        }))
        .unwrap();
        let cat = ep.handle(&cat_body, &headers).await;
        assert_eq!(cat.status, 409);
        assert_eq!(
            cat.json_value().unwrap()["outcome"]["error"]["code"],
            "operation_catalog_mismatch"
        );
    }

    #[tokio::test]
    async fn full_lifecycle_record_search_propose_commit_and_revert() {
        let (_dir, ep, token) = test_endpoint();
        let headers = auth_headers(&token);

        let hs_body = serde_json::to_vec(&serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "request_id": "hs-full",
            "operation": "daemon.handshake",
            "payload": {
                "client_protocol_min": PROTOCOL_VERSION,
                "client_protocol_max": PROTOCOL_VERSION,
                "client_operation_catalog_fingerprint": operation_catalog_fingerprint()
            }
        }))
        .unwrap();
        let hs = ep.handle(&hs_body, &headers).await;
        assert_eq!(hs.status, 200);
        let ticket = hs.json_value().unwrap()["outcome"]["value"]["compatibility_ticket"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(ticket.starts_with("full."));

        // 1. Record a claim with idempotency key.
        let rec_body = serde_json::to_vec(&serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "request_id": "rec-1",
            "operation": "record",
            "selector": { "kind": "active", "value": "" },
            "payload": {
                "subject": "service:billing-api",
                "predicate": "DEPENDS_ON",
                "object": "service:ledger-db",
                "summary": "billing-api reads invoice state from ledger-db",
                "idempotency_key": "idem-billing-1"
            },
            "compatibility_ticket": ticket
        }))
        .unwrap();
        let rec = ep.handle(&rec_body, &headers).await;
        assert_eq!(
            rec.status,
            200,
            "body: {}",
            String::from_utf8_lossy(&rec.body)
        );
        let rec_val = rec.json_value().unwrap();
        assert_eq!(rec_val["outcome"]["value"]["disposition"], "applied");
        assert_eq!(rec_val["outcome"]["value"]["revision"], 1);

        // Retry same idempotency_key replays without advancing revision.
        let rec2 = ep.handle(&rec_body, &headers).await;
        assert_eq!(rec2.status, 200);
        let rec2_val = rec2.json_value().unwrap();
        assert_eq!(rec2_val["outcome"]["value"]["disposition"], "replayed");
        assert_eq!(rec2_val["outcome"]["value"]["revision"], 1);

        // 2. Search retrieves the recorded claim via Sq8/Memory vector + RNK ranking.
        let search_body = serde_json::to_vec(&serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "request_id": "s-1",
            "operation": "search",
            "selector": { "kind": "active", "value": "" },
            "payload": { "query": "billing invoice ledger", "limit": 5 },
            "compatibility_ticket": ticket
        }))
        .unwrap();
        let sr = ep.handle(&search_body, &headers).await;
        assert_eq!(sr.status, 200);
        let sr_val = sr.json_value().unwrap();
        assert_eq!(
            sr_val["outcome"]["value"]["results"]
                .as_array()
                .unwrap()
                .len(),
            1
        );

        // 3. Propose + Commit a second claim.
        let prop_body = serde_json::to_vec(&serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "request_id": "p-1",
            "operation": "propose",
            "selector": { "kind": "active", "value": "" },
            "payload": {
                "subject": "service:checkout",
                "predicate": "DEPENDS_ON",
                "object": "service:billing-api",
                "summary": "checkout calls billing-api"
            },
            "compatibility_ticket": ticket
        }))
        .unwrap();
        let pr = ep.handle(&prop_body, &headers).await;
        assert_eq!(pr.status, 200);
        let plan_id = pr.json_value().unwrap()["outcome"]["value"]["plan_id"]
            .as_str()
            .unwrap()
            .to_string();

        let commit_body = serde_json::to_vec(&serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "request_id": "c-1",
            "operation": "commit",
            "selector": { "kind": "active", "value": "" },
            "payload": { "plan_id": plan_id },
            "compatibility_ticket": ticket
        }))
        .unwrap();
        let cm = ep.handle(&commit_body, &headers).await;
        assert_eq!(cm.status, 200);
        let cm_val = cm.json_value().unwrap();
        assert_eq!(cm_val["outcome"]["value"]["revision"], 2);
        let commit_id = cm_val["outcome"]["value"]["commit_id"]
            .as_str()
            .unwrap()
            .to_string();

        // 4. Revert preview + apply preview restores graph back to 1 claim.
        let prev_body = serde_json::to_vec(&serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "request_id": "rp-1",
            "operation": "revert_preview",
            "selector": { "kind": "active", "value": "" },
            "payload": { "target_commit_id": commit_id },
            "compatibility_ticket": ticket
        }))
        .unwrap();
        let prev = ep.handle(&prev_body, &headers).await;
        assert_eq!(
            prev.status,
            200,
            "prev: {}",
            String::from_utf8_lossy(&prev.body)
        );
        let preview_id = prev.json_value().unwrap()["outcome"]["value"]["preview_id"]
            .as_str()
            .unwrap()
            .to_string();

        let apply_body = serde_json::to_vec(&serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "request_id": "ap-1",
            "operation": "apply_preview",
            "selector": { "kind": "active", "value": "" },
            "payload": { "preview_id": preview_id },
            "compatibility_ticket": ticket
        }))
        .unwrap();
        let applied = ep.handle(&apply_body, &headers).await;
        assert_eq!(
            applied.status,
            200,
            "apply: {}",
            String::from_utf8_lossy(&applied.body)
        );

        let status_after = ep
            .handle(
                &serde_json::to_vec(&serde_json::json!({
                    "protocol_version": PROTOCOL_VERSION,
                    "request_id": "dp-1",
                    "operation": "data_plane_status",
                    "selector": { "kind": "active", "value": "" },
                    "payload": {},
                    "compatibility_ticket": ticket
                }))
                .unwrap(),
                &headers,
            )
            .await;
        assert_eq!(status_after.status, 200);
        let counts = &status_after.json_value().unwrap()["outcome"]["value"]["counts"];
        assert_eq!(counts["active_claims"], 1);
    }

    #[tokio::test]
    async fn unknown_envelope_field_returns_400_request_fields_unsupported() {
        let (_dir, ep, token) = test_endpoint();
        let body = serde_json::to_vec(&serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "request_id": "unk-1",
            "operation": "daemon.status",
            "payload": {},
            "sneaky_extra": 123
        }))
        .unwrap();
        let resp = ep.handle(&body, &auth_headers(&token)).await;
        assert_eq!(resp.status, 400);
        let json = resp.json_value().unwrap();
        assert_eq!(
            json["outcome"]["error"]["code"],
            "request_fields_unsupported"
        );
    }

    #[tokio::test]
    async fn full_inbox_and_resource_lifecycle_over_lmdb_and_sqlite_fts5() {
        use potpie_embed_onnx::{ConfigurableEmbedder, EmbedderMode};
        use potpie_store_api::LocalStoreOptions;
        use potpie_store_lmdb::{LmdbStore, Sq8VectorIndex, SqliteResourceStore};

        let dir = tempdir().unwrap();
        let home = dir.path();
        let catalog = LocalPotCatalog::new(home);
        catalog.create("default", true).unwrap();

        let opts = LocalStoreOptions::default();
        let lmdb = Arc::new(LmdbStore::open(home.join("graphs"), opts).unwrap());
        let vectors = Arc::new(Sq8VectorIndex::open(home.join("vectors"), opts).unwrap());
        let resources = Arc::new(SqliteResourceStore::open(home.join("resources"), opts).unwrap());
        let embedder = ConfigurableEmbedder::resolve(EmbedderMode::Local, None, None)
            .unwrap()
            .map(Arc::new);

        let runtime = Arc::new(
            EngineRuntime::with_optional_embedder(
                Arc::clone(&lmdb),
                Arc::clone(&lmdb),
                vectors,
                embedder,
                "lmdb",
            )
            .with_inbox(lmdb)
            .with_resources(resources),
        );
        let token = "tok-full-ops".to_string();
        let ep = OperationEndpoint::new(
            runtime,
            LocalPotCatalog::new(home),
            Arc::new(OperationCoordinator::new(LifecycleState::Ready)),
            HostIdentity {
                host_id: "inst-full".to_string(),
                pid: std::process::id(),
                version: Some("0.1.0".to_string()),
                build: None,
                backend_profile: "lmdb".to_string(),
                ui_url: "http://127.0.0.1:0/ui".to_string(),
            },
            &token,
            CompatibilityPolicy::per_boot("inst-full"),
            Arc::new(ShutdownSignal::new()),
        );
        let headers = auth_headers(&token);
        let hs = ep
            .handle(
                &serde_json::to_vec(&serde_json::json!({
                    "protocol_version": PROTOCOL_VERSION,
                    "request_id": "hs-full",
                    "operation": "daemon.handshake",
                    "payload": {
                        "client_protocol_min": PROTOCOL_VERSION,
                        "client_protocol_max": PROTOCOL_VERSION,
                        "client_operation_catalog_fingerprint": operation_catalog_fingerprint()
                    }
                }))
                .unwrap(),
                &headers,
            )
            .await;
        let ticket = hs.json_value().unwrap()["outcome"]["value"]["compatibility_ticket"]
            .as_str()
            .unwrap()
            .to_string();

        let call = |req_id: &str, op: &str, payload: serde_json::Value| {
            let op_name = op.to_string();
            let body = serde_json::to_vec(&serde_json::json!({
                "protocol_version": PROTOCOL_VERSION,
                "request_id": req_id,
                "operation": op,
                "selector": { "kind": "active", "value": "" },
                "payload": payload,
                "compatibility_ticket": ticket
            }))
            .unwrap();
            let ep_ref = &ep;
            let hdrs = &headers;
            async move {
                let r = ep_ref.handle(&body, hdrs).await;
                assert_eq!(
                    r.status,
                    200,
                    "{op_name} failed: {}",
                    String::from_utf8_lossy(&r.body)
                );
                r.json_value().unwrap()["outcome"]["value"].clone()
            }
        };

        // 1. All 7 inbox ops
        let added = call(
            "inb-1",
            "inbox_add",
            serde_json::json!({ "summary": "Gateway timeout bumped to 30s", "evidence": ["pr-42"] }),
        )
        .await;
        let item_id = added["item_id"].as_str().unwrap().to_string();
        assert_eq!(added["status"], "pending");

        let listed = call(
            "inb-2",
            "inbox_list",
            serde_json::json!({ "status": "pending" }),
        )
        .await;
        assert_eq!(listed["count"], 1);

        let shown = call(
            "inb-3",
            "inbox_show",
            serde_json::json!({ "item_id": item_id }),
        )
        .await;
        assert_eq!(shown["summary"], "Gateway timeout bumped to 30s");

        let claimed = call(
            "inb-4",
            "inbox_claim",
            serde_json::json!({ "item_id": item_id, "actor": "agent-1", "lease_secs": 120 }),
        )
        .await;
        assert_eq!(claimed["status"], "claimed");

        let applied = call(
            "inb-5",
            "inbox_mark_applied",
            serde_json::json!({ "item_id": item_id, "plan_id": "plan-1" }),
        )
        .await;
        assert_eq!(applied["status"], "applied");

        let item2 = call(
            "inb-6",
            "inbox_add",
            serde_json::json!({ "summary": "Duplicate finding" }),
        )
        .await;
        let rej = call(
            "inb-7",
            "inbox_mark_rejected",
            serde_json::json!({ "item_id": item2["item_id"], "reason": "already tracked" }),
        )
        .await;
        assert_eq!(rej["status"], "rejected");

        let item3 = call(
            "inb-8",
            "inbox_add",
            serde_json::json!({ "summary": "Obsolete note" }),
        )
        .await;
        let closed = call(
            "inb-9",
            "inbox_close",
            serde_json::json!({ "item_id": item3["item_id"] }),
        )
        .await;
        assert_eq!(closed["status"], "closed");

        // 2. All 8 resource ops + hybrid search
        let imp = call(
            "res-1",
            "resource_import",
            serde_json::json!({
                "slug": "auth-rfc",
                "title": "Auth Gateway RFC",
                "body": "# Tokens\nExpired JWTs return ERR_TOKEN_EXPIRED with HTTP 401.\n# Rotation\nRotate keys every 30 days."
            }),
        )
        .await;
        assert_eq!(imp["chunk_count"], 2);

        let got = call(
            "res-2",
            "resource_get",
            serde_json::json!({ "slug": "auth-rfc" }),
        )
        .await;
        assert_eq!(got["chunks"].as_array().unwrap().len(), 2);

        let rlist = call("res-3", "resource_list", serde_json::json!({})).await;
        assert_eq!(rlist["count"], 1);

        let rstatus = call("res-4", "resource_status", serde_json::json!({})).await;
        assert_eq!(rstatus["index"]["indexed_windows"], 2);

        let ridx_status = call("res-5", "resource_index_status", serde_json::json!({})).await;
        assert_eq!(ridx_status["backend"], "sqlite-wal-fts5+sq8");

        let ridx_build = call("res-6", "resource_index_build", serde_json::json!({})).await;
        assert_eq!(ridx_build["pending_windows"], 0);

        let ridx_rebuild = call("res-7", "resource_index_rebuild", serde_json::json!({})).await;
        assert_eq!(ridx_rebuild["indexed_windows"], 2);

        // Hybrid search returns resource hits alongside graph claims!
        let search = call(
            "res-search",
            "search",
            serde_json::json!({ "query": "ERR_TOKEN_EXPIRED" }),
        )
        .await;
        assert_eq!(search["coverage"], "complete");
        assert_eq!(search["resource_results"][0]["doc_slug"], "auth-rfc");

        let rm = call(
            "res-8",
            "resource_rm",
            serde_json::json!({ "slug": "auth-rfc" }),
        )
        .await;
        assert_eq!(rm["removed"], true);
    }
}
