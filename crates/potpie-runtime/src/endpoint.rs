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

use potpie_protocol::{
    decode_request, encode_failure, encode_success, http_status, is_confirmed, request_identity,
    BoundaryError, Call, Control, DaemonBuild, DaemonStatusResult, ErrorCategory, HandshakePayload,
    HandshakeResult, Operation, OperationRequest, RequestBody, ResponseValue, RetryPosture,
    Selector, Served, ShutdownResult, TicketScope, DEFAULT_MAX_REQUEST_BYTES, PROTOCOL_RANGE,
    PROTOCOL_VERSION,
};

use crate::config::{LocalPotCatalog, LocalStateError};
use crate::coordinator::OperationCoordinator;
use crate::protocol::{conflict_requirements, draft_catalog_fingerprint, implemented, served};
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

const fn scope_name(scope: TicketScope) -> &'static str {
    match scope {
        TicketScope::Full => "full",
        TicketScope::Control => "control",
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
            catalog_fingerprint: draft_catalog_fingerprint(),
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
                let scope = TicketScope::for_catalogs(
                    &payload.client_operation_catalog_fingerprint,
                    catalog_fingerprint,
                );
                let nonce = uuid::Uuid::new_v4().simple().to_string();
                let msg = format!(
                    "{instance_id}:{PROTOCOL_VERSION}:{catalog_fingerprint}:{}:{nonce}",
                    scope_name(scope)
                );
                let sig = hmac_sha256_hex(secret, msg.as_bytes());
                format!("{}.{nonce}.{sig}", scope_name(scope))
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
                let scope = [TicketScope::Full, TicketScope::Control]
                    .into_iter()
                    .find(|scope| scope_name(*scope) == scope_str)?;
                let msg = format!(
                    "{instance_id}:{PROTOCOL_VERSION}:{catalog_fingerprint}:{}:{nonce}",
                    scope_name(scope)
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

    /// Refuses a request whose ticket does not allow it, with an HTTP status.
    /// `control` is `None` for an engine operation.
    fn check(
        &self,
        control: Option<Control>,
        operation: &str,
        ticket: Option<&str>,
    ) -> Result<(), (u16, BoundaryError)> {
        if matches!(self, Self::Stateless) {
            if control == Some(Control::Shutdown) {
                let error = BoundaryError::new(
                    ErrorCategory::Authorization,
                    HOST_CONTROL_REFUSED,
                    "this host is not stopped through the protocol",
                );
                return Err((403, error.detail("operation", operation)));
            }
            return Ok(());
        }
        let Some(scope) = self.verify_ticket(ticket) else {
            let error = BoundaryError::protocol(
                "compatibility_ticket_invalid",
                "a ticket from a compatible handshake is required before this operation",
            );
            return Err((
                409,
                error
                    .next_action("perform an authenticated handshake")
                    .retry(RetryPosture::Safe),
            ));
        };
        if scope.allows(control) {
            return Ok(());
        }
        let error = BoundaryError::protocol(
            "operation_catalog_mismatch",
            "this daemon serves a different operation catalog; its ticket allows only daemon \
             status and shutdown",
        );
        Err((
            409,
            error
                .detail("operation", operation)
                .next_action("restart the daemon with 'potpie daemon restart'"),
        ))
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
    served: Served,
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
            served: served(),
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

    /// Answers one request body. `headers` has lower-case names.
    ///
    /// The order is part of the contract: size, authentication from the headers
    /// alone, decoding, protocol version, ticket, pot, confirmation, locks.
    pub async fn handle(
        &self,
        body: &[u8],
        headers: &BTreeMap<String, String>,
    ) -> EndpointResponse {
        if body.len() > self.max_request_bytes {
            let error = BoundaryError::protocol(
                "request_too_large",
                "the request body exceeds this host's limit",
            )
            .detail("max_bytes", self.max_request_bytes)
            .next_action("send less per request (for example fewer files per resource import)");
            return refuse_unread(413, (None, None), &error);
        }

        let supplied = headers.get("authorization").map_or("", String::as_str);
        if !constant_time_eq(supplied.as_bytes(), self.expected_auth_header.as_bytes()) {
            let error = BoundaryError::new(
                ErrorCategory::Authentication,
                "daemon_authentication_failed",
                "daemon authentication failed",
            );
            let mut response = refuse_unread(401, request_identity(body), &error);
            response
                .headers
                .insert("www-authenticate".to_owned(), "Bearer".to_owned());
            return response;
        }

        let request = match decode_request(body, &self.served) {
            Ok(request) => request,
            Err(error) => return refuse_unread(400, request_identity(body), &error),
        };
        let answer = if PROTOCOL_RANGE.contains(request.protocol_version) {
            let operation = request.operation().to_owned();
            self.execute(&request.request_id, &operation, request.body)
                .await
        } else {
            let error = BoundaryError::protocol(
                "protocol_version_incompatible",
                "request protocol version is incompatible",
            )
            .detail("supported_min", PROTOCOL_RANGE.min())
            .detail("supported_max", PROTOCOL_RANGE.max())
            .next_action("install compatible Potpie versions");
            Err((409, error))
        };
        let (version, request_id) = (request.protocol_version, request.request_id.as_str());
        match answer {
            Ok(value) => match encode_success(version, request_id, &value) {
                Ok(body) => respond(200, request_id, body),
                Err(_) => {
                    let error = BoundaryError::new(
                        ErrorCategory::DaemonInternal,
                        "daemon_response_encoding_failed",
                        "the daemon could not encode the operation response",
                    )
                    .detail("request_id", request_id);
                    respond(500, request_id, encode_failure(version, request_id, &error))
                }
            },
            Err((status, error)) => respond(
                status,
                request_id,
                encode_failure(version, request_id, &error),
            ),
        }
    }

    async fn execute(
        &self,
        request_id: &str,
        operation: &str,
        body: RequestBody,
    ) -> Result<ResponseValue, (u16, BoundaryError)> {
        match body {
            RequestBody::Handshake(payload) => {
                self.handshake(&payload).map(ResponseValue::Handshake)
            }
            RequestBody::Status {
                compatibility_ticket,
            } => {
                self.compatibility.check(
                    Some(Control::Status),
                    operation,
                    compatibility_ticket.as_deref(),
                )?;
                Ok(ResponseValue::Status(DaemonStatusResult {
                    instance_id: self.identity.host_id.clone(),
                    pid: i64::from(self.identity.pid),
                    lifecycle_state: self.coordinator.lifecycle_state(),
                    backend_profile: self.identity.backend_profile.clone(),
                    ui_url: self.identity.ui_url.clone(),
                    version: self.identity.version.clone(),
                    build: self.identity.build.clone(),
                }))
            }
            RequestBody::Shutdown {
                compatibility_ticket,
                ..
            } => {
                self.compatibility.check(
                    Some(Control::Shutdown),
                    operation,
                    compatibility_ticket.as_deref(),
                )?;
                self.shutdown_signal.trigger();
                Ok(ResponseValue::Shutdown(ShutdownResult { accepted: true }))
            }
            RequestBody::Operation(request) => {
                self.compatibility.check(
                    None,
                    operation,
                    request.compatibility_ticket.as_deref(),
                )?;
                self.run(request_id, request).await
            }
        }
    }

    fn handshake(
        &self,
        payload: &HandshakePayload,
    ) -> Result<HandshakeResult, (u16, BoundaryError)> {
        if !payload
            .range()
            .is_some_and(|client| client.overlaps(PROTOCOL_RANGE))
        {
            let error = BoundaryError::protocol(
                "protocol_version_incompatible",
                "client and daemon protocol ranges do not overlap",
            );
            return Err((409, error.next_action("install compatible Potpie versions")));
        }
        if payload
            .expected_instance_id
            .as_ref()
            .is_some_and(|expected| *expected != self.identity.host_id)
        {
            let error = BoundaryError::protocol(
                "daemon_instance_mismatch",
                "daemon instance identity does not match the request",
            );
            return Err((409, error.next_action("refresh discovery and reconnect")));
        }
        Ok(HandshakeResult {
            protocol_min: PROTOCOL_RANGE.min(),
            protocol_max: PROTOCOL_RANGE.max(),
            instance_id: self.identity.host_id.clone(),
            lifecycle_state: self.coordinator.lifecycle_state(),
            capabilities: self.capabilities(),
            operation_catalog_fingerprint: draft_catalog_fingerprint(),
            compatibility_ticket: self.compatibility.issue_ticket(payload),
        })
    }

    /// The name of everything this endpoint serves, sorted.
    fn capabilities(&self) -> Vec<String> {
        let controls = [Control::Handshake, Control::Status, Control::Shutdown]
            .into_iter()
            .filter(|control| *control != Control::Shutdown || self.compatibility.serves_shutdown())
            .map(Control::as_str);
        let mut names: Vec<String> = implemented()
            .map(Operation::as_str)
            .chain(controls)
            .map(str::to_owned)
            .collect();
        names.sort_unstable();
        names
    }

    async fn run(
        &self,
        request_id: &str,
        request: OperationRequest,
    ) -> Result<ResponseValue, (u16, BoundaryError)> {
        let failed = |error: BoundaryError| (http_status(error.category), error);
        let operation = match &request.call {
            Call::Catalog(payload) => Some(payload.operation()),
            // `served` registers an untyped operation by its catalog name.
            Call::Extension { name, .. } => Operation::from_name(name),
        }
        .ok_or_else(|| failed(internal(request_id)))?;

        let pot_id = self.resolve_selector(&request.selector).map_err(failed)?;
        if !is_confirmed(
            operation,
            &request.selector,
            request_id,
            request.destructive_intent.as_ref(),
        ) {
            return Err(failed(BoundaryError::new(
                ErrorCategory::Authorization,
                "destructive_intent_invalid",
                "destructive intent does not match the authorized request",
            )));
        }

        let locks = conflict_requirements(operation, pot_id.as_str());
        let _permit = self.coordinator.acquire(&locks).await.map_err(|_| {
            failed(
                BoundaryError::new(
                    ErrorCategory::ProtocolTransport,
                    "daemon_draining",
                    "daemon is not accepting new operations",
                )
                .retry(RetryPosture::Safe),
            )
        })?;

        // Store work blocks, so it runs off the async workers.
        let runtime = Arc::clone(&self.runtime);
        let actor_id = self.actor_id.clone();
        tokio::task::spawn_blocking(move || runtime.call(&pot_id, request.call, &actor_id))
            .await
            .map_err(|_| failed(internal(request_id)))?
            .map_err(failed)
    }

    fn resolve_selector(&self, selector: &Selector) -> Result<PotId, BoundaryError> {
        let pot_ref = match selector {
            Selector::Active => None,
            Selector::Explicit(value) => Some(value.as_str()),
            // The active pot may not be the repository's, so using it instead
            // could write to the wrong pot.
            Selector::Repository(_) => {
                return Err(BoundaryError::selection(
                    "context_selection_unavailable",
                    "this daemon cannot select a pot by repository yet",
                )
                .next_action("name the pot with '--pot <id-or-name>'"))
            }
        };
        match self.pots.resolve_live_pot(pot_ref) {
            Ok(record) => Ok(PotId(record.pot_id)),
            Err(LocalStateError::PotArchived(name)) => Err(BoundaryError::selection(
                "pot_archived",
                format!("Pot '{name}' is archived, so it cannot be used as a target."),
            )),
            Err(LocalStateError::PotNotFound(name)) => Err(BoundaryError::selection(
                "pot_not_found",
                format!("No pot matching '{name}'."),
            )
            .next_action("run 'potpie pot list'")),
            Err(LocalStateError::NoActivePot) => {
                Err(BoundaryError::selection("no_active_pot", "No active pot.")
                    .next_action("create a pot with 'potpie pot create <name>'"))
            }
            Err(_) => Err(BoundaryError::selection(
                "context_selection_unavailable",
                "Potpie could not read the pot catalog.",
            )
            .retry(RetryPosture::Safe)),
        }
    }
}

fn internal(request_id: &str) -> BoundaryError {
    BoundaryError::new(
        ErrorCategory::DaemonInternal,
        "daemon_internal_failure",
        "the daemon failed to process the request",
    )
    .detail("request_id", request_id)
    .next_action("inspect daemon logs")
}

/// Refuses a request that was not decoded, with whatever identity it had.
fn refuse_unread(
    status: u16,
    (version, request_id): (Option<i64>, Option<String>),
    error: &BoundaryError,
) -> EndpointResponse {
    let request_id = request_id.unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    let version = version.unwrap_or(PROTOCOL_VERSION);
    respond(
        status,
        &request_id,
        encode_failure(version, &request_id, error),
    )
}

fn respond(status: u16, request_id: &str, body: Vec<u8>) -> EndpointResponse {
    EndpointResponse {
        status,
        body,
        headers: BTreeMap::from([
            ("content-type".to_owned(), "application/json".to_owned()),
            ("x-request-id".to_owned(), request_id.to_owned()),
        ]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use potpie_protocol::LifecycleState;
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
        assert_eq!(json["outcome"]["error"]["code"], "request_too_large");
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
                "client_protocol_max": PROTOCOL_VERSION, "expected_instance_id": null,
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
            "selector": { "kind": "active", "value": null },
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
                "client_protocol_max": PROTOCOL_VERSION, "expected_instance_id": null,
                "client_operation_catalog_fingerprint": draft_catalog_fingerprint()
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
            "selector": { "kind": "active", "value": null },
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
            "selector": { "kind": "active", "value": null },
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
            "selector": { "kind": "active", "value": null },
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
            "selector": { "kind": "active", "value": null },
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
            "selector": { "kind": "active", "value": null },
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
            "selector": { "kind": "active", "value": null },
            "payload": { "preview_id": preview_id },
            "destructive_intent": {
                "confirmed": true,
                "operation": "apply_preview",
                "selector": { "kind": "active", "value": null },
                "request_id": "ap-1"
            },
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
                    "selector": { "kind": "active", "value": null },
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
    async fn unknown_envelope_field_returns_400() {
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
            "request_envelope_malformed"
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
                        "client_protocol_max": PROTOCOL_VERSION, "expected_instance_id": null,
                        "client_operation_catalog_fingerprint": draft_catalog_fingerprint()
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
            let selector = serde_json::json!({ "kind": "active", "value": null });
            let intent = Operation::from_name(op)
                .unwrap()
                .spec()
                .destructive
                .then(|| {
                    serde_json::json!({
                        "confirmed": true,
                        "operation": op,
                        "selector": selector,
                        "request_id": req_id
                    })
                });
            let body = serde_json::to_vec(&serde_json::json!({
                "protocol_version": PROTOCOL_VERSION,
                "request_id": req_id,
                "operation": op,
                "selector": selector,
                "payload": payload,
                "destructive_intent": intent,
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

        // 1. The inbox, in the protocol's own shapes
        let added = call(
            "inb-1",
            "inbox_add",
            serde_json::json!({
                "summary": "  Gateway timeout bumped to 30s ",
                "evidence": ["pr-42", " pr-42", ""]
            }),
        )
        .await;
        assert_eq!(added["action"], "add");
        assert_eq!(added["graph_contract_version"], "v2");
        assert_eq!(added["item"]["summary"], "Gateway timeout bumped to 30s");
        assert_eq!(added["item"]["evidence"], serde_json::json!(["pr-42"]));
        assert_eq!(
            added["item"]["created_by"],
            serde_json::json!({ "surface": "cli" })
        );
        let item_id = &added["item"]["item_id"];

        let claimed = call(
            "inb-2",
            "inbox_claim",
            serde_json::json!({ "item_id": item_id, "claimed_by": "agent-1" }),
        )
        .await;
        assert_eq!(claimed["ok"], true);
        assert_eq!(claimed["item"]["status"], "claimed");

        // Another agent may not close what agent-1 holds.
        let close = |req_id: &'static str, actor: &'static str| {
            call(
                req_id,
                "inbox_mark_applied",
                serde_json::json!({
                    "item_id": item_id, "closed_by": actor, "linked_plan_id": "plan-1"
                }),
            )
        };
        let stolen = close("inb-3", "agent-2").await;
        assert_eq!(stolen["ok"], false);
        assert_eq!(stolen["action"], "mark-applied");
        assert_eq!(
            stolen["detail"],
            format!(
                "inbox item is already claimed by 'agent-1' until {}",
                claimed["item"]["claim_expires_at"]
                    .as_str()
                    .unwrap()
                    .replacen(' ', "T", 1)
            )
        );
        let applied = close("inb-4", "agent-1").await;
        assert_eq!(applied["ok"], true);
        assert_eq!(applied["item"]["linked_plan_id"], "plan-1");
        let again = close("inb-5", "agent-1").await;
        assert_eq!(
            again["detail"],
            "inbox item is applied and cannot be changed"
        );

        let listed = call(
            "inb-6",
            "inbox_list",
            serde_json::json!({ "status": ["Applied, pending"], "limit": 9999 }),
        )
        .await;
        assert_eq!(listed["items"], serde_json::json!([applied["item"]]));
        assert_eq!(
            listed["filters"],
            serde_json::json!({ "limit": 500, "status": ["applied", "pending"] })
        );
        let shown = call(
            "inb-7",
            "inbox_show",
            serde_json::json!({ "item_id": "graph-inbox:none" }),
        )
        .await;
        assert_eq!(shown["ok"], false);
        assert_eq!(shown["item"], serde_json::Value::Null);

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

    #[tokio::test]
    async fn a_refusal_about_a_pot_is_an_answer_and_not_an_outage() {
        let (_dir, ep, token) = test_endpoint();
        ep.pots().create("old", false).unwrap();
        ep.pots().archive("old").unwrap();
        let ep = OperationEndpoint {
            compatibility: CompatibilityPolicy::Stateless,
            ..ep
        };
        let ask = |operation: &str, selector: serde_json::Value, intent: serde_json::Value| {
            serde_json::to_vec(&serde_json::json!({
                "protocol_version": PROTOCOL_VERSION,
                "request_id": "r-1",
                "operation": operation,
                "selector": selector,
                "payload": {},
                "destructive_intent": intent,
                "compatibility_ticket": null
            }))
            .unwrap()
        };
        let null = serde_json::Value::Null;
        let explicit = |value: &str| serde_json::json!({ "kind": "explicit", "value": value });
        let active = serde_json::json!({ "kind": "active", "value": null });
        let intent_for = |request_id: &str| {
            serde_json::json!({
                "confirmed": true,
                "operation": "reset_context",
                "selector": active,
                "request_id": request_id
            })
        };
        let repository = serde_json::json!({ "kind": "repository", "value": "github.com/a/b" });
        let cases = [
            (
                ask("catalog", explicit("none"), null.clone()),
                200,
                "pot_not_found",
            ),
            (
                ask("catalog", explicit("old"), null.clone()),
                200,
                "pot_archived",
            ),
            (
                ask("catalog", repository, null.clone()),
                200,
                "context_selection_unavailable",
            ),
            (
                ask("commit_status", active.clone(), null.clone()),
                200,
                "validation_error",
            ),
            (
                ask("nudge", active.clone(), null.clone()),
                400,
                "operation_unknown",
            ),
            (
                ask("reset_context", active.clone(), null),
                403,
                "destructive_intent_invalid",
            ),
            (
                ask("reset_context", active.clone(), intent_for("another")),
                403,
                "destructive_intent_invalid",
            ),
        ];
        for (body, status, code) in cases {
            let response = ep.handle(&body, &auth_headers(&token)).await;
            let answer = response.json_value().unwrap();
            assert_eq!(answer["outcome"]["error"]["code"], code, "{answer}");
            assert_eq!(response.status, status, "{answer}");
        }
        let confirmed = ask("reset_context", active.clone(), intent_for("r-1"));
        let response = ep.handle(&confirmed, &auth_headers(&token)).await;
        assert_eq!(response.json_value().unwrap()["outcome"]["ok"], true);
    }
}
