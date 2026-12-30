//! Transport-neutral typed operation endpoint (`POST /v1/operations`) matching
//! `potpie/runtime/endpoint.py`.
//!
//! Enforces the 6-stage pipeline in strict order:
//! 1. Request payload size limit (`413 request_too_large`)
//! 2. Constant-time bearer authentication from headers alone (`401`)
//! 3. Strict wire request decoding (`400`, rejecting unknown fields)
//! 4. Compatibility ticket verification & daemon control (`handshake`, `status`, `shutdown`)
//! 5. Pot selection (SEL-1 to SEL-8) and confirmation
//! 6. `potpie-engine`, which waits for its turn and refuses while it drains (`503`)

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use potpie_engine::{workbench, Engine};
use potpie_store::PotId;
use sha2::{Digest, Sha256};
use tokio::sync::Notify;

use potpie_core::protocol::{
    decode_request, encode_failure, encode_success, http_status, is_confirmed, request_identity,
    BoundaryError, Call, Control, DaemonBuild, DaemonStatusResult, ErrorCategory, HandshakePayload,
    HandshakeResult, Operation, OperationRequest, OperationResult, OperationSet, Payload,
    RequestBody, ResponseValue, RetryPosture, Selector, Served, ShutdownResult,
    CATALOG_FINGERPRINT, DEFAULT_MAX_REQUEST_BYTES, PROTOCOL_RANGE, PROTOCOL_VERSION,
};

use crate::runtime::config::LocalPotCatalog;
use crate::runtime::selection::{catalog_unavailable, require_registered, select};

/// Handshake marker for hosts without per-boot state.
pub const STATELESS_TICKET: &str = "stateless";
/// Error code for a forbidden daemon control request.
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

/// Server metadata reported during handshake and status.
#[derive(Debug, Clone)]
pub struct HostIdentity {
    /// Identity of the serving host.
    pub host_id: String,
    /// Operating system process ID.
    pub pid: u32,
    /// Program version, if supplied.
    pub version: Option<String>,
    /// Build provenance, if available.
    pub build: Option<DaemonBuild>,
    /// Storage profile reported to clients.
    pub backend_profile: String,
    /// Browser entry point of the local explorer.
    pub ui_url: String,
}

/// Transport response ready for the HTTP adapter.
#[derive(Debug, Clone)]
pub struct EndpointResponse {
    /// HTTP status code.
    pub status: u16,
    /// Encoded response bytes.
    pub body: Vec<u8>,
    /// Headers to copy to the HTTP response.
    pub headers: BTreeMap<String, String>,
}

impl EndpointResponse {
    /// Decodes the body for a caller that expects JSON.
    pub fn json_value(&self) -> Result<serde_json::Value, serde_json::Error> {
        serde_json::from_slice(&self.body)
    }
}

/// How a host decides that a caller has met it (PRO-11).
#[derive(Debug, Clone)]
pub enum CompatibilityPolicy {
    /// A local daemon signs each ticket with a key that only this boot has.
    PerBoot {
        /// Boot that issued the ticket.
        instance_id: String,
        /// Private key material unique to this boot.
        secret: [u8; 32],
    },
    /// Any replica of a managed host answers any request, so it needs no
    /// ticket. No caller can stop such a host.
    Stateless,
}

impl CompatibilityPolicy {
    /// Creates a fresh ticket authority for one daemon boot.
    pub fn per_boot(instance_id: impl Into<String>) -> Self {
        let mut secret = [0u8; 32];
        secret[..16].copy_from_slice(uuid::Uuid::new_v4().as_bytes());
        secret[16..].copy_from_slice(uuid::Uuid::new_v4().as_bytes());
        Self::PerBoot {
            instance_id: instance_id.into(),
            secret,
        }
    }

    /// Whether this endpoint accepts a shutdown control request.
    pub fn serves_shutdown(&self) -> bool {
        matches!(self, Self::PerBoot { .. })
    }

    /// The ticket that a handshake answers with. Released clients keep the
    /// `full.<nonce>.<signature>` form without reading it.
    pub fn issue_ticket(&self) -> String {
        match self {
            Self::Stateless => STATELESS_TICKET.to_owned(),
            Self::PerBoot {
                instance_id,
                secret,
            } => {
                let nonce = uuid::Uuid::new_v4().simple().to_string();
                format!("full.{nonce}.{}", sign(secret, instance_id, &nonce))
            }
        }
    }

    fn is_from_this_boot(&self, ticket: Option<&str>) -> bool {
        match self {
            Self::Stateless => true,
            Self::PerBoot {
                instance_id,
                secret,
            } => ticket
                .and_then(|ticket| ticket.strip_prefix("full.")?.split_once('.'))
                .is_some_and(|(nonce, signature)| {
                    let expected = sign(secret, instance_id, nonce);
                    constant_time_eq(signature.as_bytes(), expected.as_bytes())
                }),
        }
    }

    /// Refuses a request that this host must not run, with an HTTP status.
    /// `control` is `None` for an engine operation.
    fn check(
        &self,
        control: Option<Control>,
        operation: &str,
        ticket: Option<&str>,
    ) -> Result<(), (u16, BoundaryError)> {
        if control == Some(Control::Shutdown) && !self.serves_shutdown() {
            let error = BoundaryError::new(
                ErrorCategory::Authorization,
                HOST_CONTROL_REFUSED,
                "this host is not stopped through the protocol",
            );
            return Err((403, error.detail("operation", operation)));
        }
        if self.is_from_this_boot(ticket) {
            return Ok(());
        }
        let error = BoundaryError::protocol(
            "compatibility_ticket_invalid",
            "a ticket from a compatible handshake is required before this operation",
        );
        Err((
            409,
            error
                .next_action("perform an authenticated handshake")
                .retry(RetryPosture::Safe),
        ))
    }
}

fn sign(secret: &[u8; 32], instance_id: &str, nonce: &str) -> String {
    let message = format!("{instance_id}:{PROTOCOL_VERSION}:{nonce}");
    hmac_sha256_hex(secret, message.as_bytes())
}

/// Latch + notify pair for shutdown signals so notifications sent before a
/// waiter starts awaiting are never missed.
#[derive(Default)]
pub struct ShutdownSignal {
    requested: AtomicBool,
    notify: Notify,
}

impl ShutdownSignal {
    /// Creates a signal that has not fired.
    pub fn new() -> Self {
        Self::default()
    }

    /// Requests shutdown and wakes waiting tasks.
    pub fn trigger(&self) {
        self.requested.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }

    /// Returns whether shutdown was requested.
    pub fn is_triggered(&self) -> bool {
        self.requested.load(Ordering::Acquire)
    }

    /// Suspends until shutdown is requested.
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
pub struct OperationEndpoint {
    engine: Engine,
    pots: LocalPotCatalog,
    identity: HostIdentity,
    expected_auth_header: String,
    actor_id: String,
    compatibility: CompatibilityPolicy,
    max_request_bytes: usize,
    shutdown_signal: Arc<ShutdownSignal>,
    served: Served,
}

impl OperationEndpoint {
    /// Assembles the handler without binding a socket.
    pub fn new(
        engine: Engine,
        pots: LocalPotCatalog,
        identity: HostIdentity,
        bearer_token: &str,
        compatibility: CompatibilityPolicy,
        shutdown_signal: Arc<ShutdownSignal>,
    ) -> Self {
        Self {
            engine,
            pots,
            identity,
            expected_auth_header: format!("Bearer {bearer_token}"),
            actor_id: "local-daemon".to_string(),
            compatibility,
            max_request_bytes: DEFAULT_MAX_REQUEST_BYTES,
            shutdown_signal,
            served: Served::catalog(OperationSet::ENGINE),
        }
    }

    /// Overrides the maximum encoded request size in bytes.
    pub fn with_max_request_bytes(mut self, limit: usize) -> Self {
        self.max_request_bytes = limit;
        self
    }

    /// Returns the metadata used for control responses.
    pub fn identity(&self) -> &HostIdentity {
        &self.identity
    }

    /// Returns the catalog used to select local pots.
    pub fn pots(&self) -> &LocalPotCatalog {
        &self.pots
    }

    /// Borrows the shared engine that executes authorized calls.
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// The largest body that [`Self::handle`] reads.
    pub fn max_request_bytes(&self) -> usize {
        self.max_request_bytes
    }

    /// The answer to a body that is larger. Nothing of it ran.
    pub fn refuse_too_large(&self) -> EndpointResponse {
        let error = BoundaryError::protocol(
            "request_too_large",
            "the request body exceeds this host's limit",
        )
        .detail("max_bytes", self.max_request_bytes)
        .next_action("send less per request (for example fewer files per resource import)");
        refuse_unread(413, (None, None), &error)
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
            return self.refuse_too_large();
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
                    lifecycle_state: self.engine.coordinator().lifecycle_state(),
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
            lifecycle_state: self.engine.coordinator().lifecycle_state(),
            capabilities: self.capabilities(),
            operation_catalog_fingerprint: CATALOG_FINGERPRINT.to_owned(),
            compatibility_ticket: self.compatibility.issue_ticket(),
        })
    }

    /// The name of everything this endpoint serves, sorted.
    fn capabilities(&self) -> Vec<String> {
        let controls = [Control::Handshake, Control::Status, Control::Shutdown]
            .into_iter()
            .filter(|control| *control != Control::Shutdown || self.compatibility.serves_shutdown())
            .map(Control::as_str);
        let mut names: Vec<String> = OperationSet::ENGINE
            .iter()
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
        // `served` registers no operation without a type.
        let Call::Catalog(payload) = request.call else {
            return Err(failed(internal(request_id)));
        };
        let operation = payload.operation();

        // The contract is the same for every pot, so this selects none.
        if let Payload::Describe(request) = &payload {
            return workbench::describe(request)
                .map(|contract| ResponseValue::Operation(OperationResult::Describe(contract)))
                .map_err(failed);
        }

        let pot_id = self.select(&request.selector, operation).map_err(failed)?;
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

        let pot = self.pots.open(&self.engine, pot_id, &self.actor_id);
        let answer = pot.call(payload).await;
        answer
            .map(ResponseValue::Operation)
            .map_err(|error| match error.category {
                ErrorCategory::DaemonInternal => {
                    crate::runtime::telemetry::report_unexpected(&error.code);
                    failed(internal(request_id))
                }
                _ => failed(error),
            })
    }

    fn select(&self, selector: &Selector, operation: Operation) -> Result<PotId, BoundaryError> {
        let state = self.pots.load().map_err(|_| catalog_unavailable())?;
        // The CLI chooses the pot of a checkout itself, so whoever names a
        // repository to the local daemon means that one.
        let is_local = matches!(self.compatibility, CompatibilityPolicy::PerBoot { .. });
        if let (true, Selector::Repository(value)) = (is_local, selector) {
            match select(&state, selector, operation) {
                Err(error) if error.code == "context_selection_unavailable" => return Err(error),
                _ => require_registered(&state, value)?,
            }
        }
        select(&state, selector, operation).map(|pot| PotId(pot.pot_id.clone()))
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
    use potpie_engine::Stores;
    use potpie_store::memory::{MemoryGraphStore, MemoryPlanStore};
    use potpie_store::HashEmbedder;
    use tempfile::tempdir;

    fn test_endpoint() -> (tempfile::TempDir, OperationEndpoint, String) {
        let dir = tempdir().unwrap();
        let pots = LocalPotCatalog::new(dir.path());
        pots.create("default", true).unwrap();

        let engine = Engine::new(Stores {
            graph: Arc::new(MemoryGraphStore::new()),
            plans: Arc::new(MemoryPlanStore::new()),
            embedder: Some(Arc::new(HashEmbedder::default())),
            inbox: None,
            resources: None,
            profile: "memory",
        });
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
            engine,
            pots,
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
    async fn a_client_with_another_catalog_is_checked_by_name_and_field() {
        let (_dir, ep, token) = test_endpoint();
        let headers = auth_headers(&token);

        // Another catalog is no reason to refuse a client (PRO-13).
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

        // The controls work.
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

        let call = |operation: &str, payload: serde_json::Value, ticket: &str| {
            serde_json::to_vec(&serde_json::json!({
                "protocol_version": PROTOCOL_VERSION,
                "request_id": "op-1",
                "operation": operation,
                "selector": { "kind": "active", "value": null },
                "payload": payload,
                "compatibility_ticket": ticket
            }))
            .unwrap()
        };
        let served = call("catalog", serde_json::json!({}), &ticket);
        assert_eq!(ep.handle(&served, &headers).await.status, 200);

        // What this host does not know is refused by its name, before a write.
        let newer = serde_json::json!({ "record_type": "fix", "summary": "x", "newer": 1 });
        let newer = ep.handle(&call("record", newer, &ticket), &headers).await;
        let error = &newer.json_value().unwrap()["outcome"]["error"];
        assert_eq!(error["code"], "request_fields_unsupported");
        assert_eq!(error["details"]["fields"], serde_json::json!(["newer"]));
        let unknown = call("newer_operation", serde_json::json!({}), &ticket);
        let unknown = ep.handle(&unknown, &headers).await.json_value().unwrap();
        assert_eq!(unknown["outcome"]["error"]["code"], "operation_unknown");

        // The next boot has another key.
        let restarted = OperationEndpoint {
            compatibility: CompatibilityPolicy::per_boot("inst-test-1"),
            ..ep
        };
        let stale = restarted.handle(&served, &headers).await;
        assert_eq!(stale.status, 409);
        let stale = stale.json_value().unwrap();
        let code = &stale["outcome"]["error"]["code"];
        assert_eq!(code, "compatibility_ticket_invalid");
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
                "client_operation_catalog_fingerprint": CATALOG_FINGERPRINT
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
            "operation": "mutate",
            "selector": { "kind": "active", "value": null },
            "payload": { "mutation": {
                "op": "link_entities",
                "subject": "service:billing-api",
                "predicate": "DEPENDS_ON",
                "object": "service:ledger-db",
                "description": "billing-api reads invoice state from ledger-db",
                "idempotency_key": "idem-billing-1"
            } },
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
        assert_eq!(rec_val["outcome"]["value"]["status"], "applied");

        // Retry same idempotency_key replays without advancing revision.
        let rec2 = ep.handle(&rec_body, &headers).await;
        assert_eq!(rec2.status, 200);
        let rec2_val = rec2.json_value().unwrap();
        assert_eq!(
            rec2_val["outcome"]["value"]["mutation_id"],
            rec_val["outcome"]["value"]["mutation_id"]
        );

        // 2. Search retrieves the recorded claim via Sq8/Memory vector + RNK ranking.
        let search_body = serde_json::to_vec(&serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "request_id": "s-1",
            "operation": "search",
            "selector": { "kind": "active", "value": null },
            "payload": { "query": "billing invoice ledger", "max_items": 5 },
            "compatibility_ticket": ticket
        }))
        .unwrap();
        let sr = ep.handle(&search_body, &headers).await;
        assert_eq!(sr.status, 200);
        let sr_val = sr.json_value().unwrap();
        assert_eq!(
            sr_val["outcome"]["value"]["items"]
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
            "payload": { "mutation": {
                "op": "link_entities",
                "subject": "service:checkout",
                "predicate": "DEPENDS_ON",
                "object": "service:billing-api",
                "description": "checkout calls billing-api"
            } },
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
        let versions = &cm_val["outcome"]["value"]["new_subgraph_versions"];
        assert_eq!(versions["_global"], 2);
        let pot = PotId(ep.pots().active_pot().unwrap().unwrap().pot_id);
        let commit_id = ep
            .engine()
            .stores()
            .graph
            .journal_status(&pot)
            .unwrap()
            .head;

        // 4. Revert preview + apply preview restores graph back to 1 claim.
        let prev_body = serde_json::to_vec(&serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "request_id": "rp-1",
            "operation": "revert_preview",
            "selector": { "kind": "active", "value": null },
            "payload": { "commit_id": commit_id, "expected_head": commit_id },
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
        let preview_id = prev.json_value().unwrap()["outcome"]["value"]["document"]["preview"]
            ["preview_id"]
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
        assert_eq!(counts["claims"], 1);
    }

    /// The four calls of an agent, as a Rust host makes them and as a client
    /// of the daemon does.
    #[tokio::test]
    async fn a_direct_call_and_a_request_get_the_same_answer() {
        /// Without what depends on the time of the call.
        fn timeless(mut answer: serde_json::Value) -> serde_json::Value {
            let items = answer.get_mut("items").and_then(|one| one.as_array_mut());
            for item in items.into_iter().flatten() {
                item["score"].take();
                item["breakdown"].take();
            }
            answer
        }
        let (_dir, ep, token) = test_endpoint();
        let ep = OperationEndpoint {
            compatibility: CompatibilityPolicy::Stateless,
            ..ep
        };
        let pot = PotId(ep.pots().active_pot().unwrap().unwrap().pot_id);
        let pot = ep.engine().pot(pot, "local-daemon");
        let note = serde_json::json!({
            "record_type": "preference", "summary": "use uv for Python",
            "details": { "policy_kind": "tooling", "prescription": "use uv for Python" },
        });
        let first = Payload::Record(serde_json::from_value(note.clone()).unwrap());
        pot.call(first).await.unwrap();
        for (operation, payload) in [
            ("record", note),
            ("search", serde_json::json!({ "query": "uv" })),
            ("resolve", serde_json::json!({ "task": "set up Python" })),
            ("data_plane_status", serde_json::json!({})),
            ("search", serde_json::json!({ "query": " " })),
        ] {
            let body = serde_json::json!({
                "protocol_version": PROTOCOL_VERSION,
                "request_id": "r-1",
                "operation": operation,
                "selector": { "kind": "active", "value": null },
                "payload": payload,
                "destructive_intent": null,
                "compatibility_ticket": null
            });
            let body = serde_json::to_vec(&body).unwrap();
            let answer = ep.handle(&body, &auth_headers(&token)).await;
            let answer = answer.json_value().unwrap()["outcome"].take();
            let known = Operation::from_name(operation).unwrap();
            let payload = potpie_core::protocol::decode_payload(known, &payload.to_string());
            match pot.call(payload.unwrap()).await {
                Ok(direct) => {
                    let direct = serde_json::to_value(direct).unwrap();
                    assert_eq!(
                        timeless(direct),
                        timeless(answer["value"].clone()),
                        "{answer}"
                    );
                }
                Err(direct) => assert_eq!(answer["error"]["code"], direct.code),
            }
        }
    }

    /// SEL-8: a typo must not write to whatever pot is active.
    #[tokio::test]
    async fn a_named_repository_never_means_the_active_pot() {
        let (_dir, ep, _token) = test_endpoint();
        ep.pots().create("beta", false).unwrap();
        ep.pots()
            .update(|state| {
                let beta = state.pots.keys().nth(1).cloned().unwrap();
                let key = "example.invalid/team/beta".to_owned();
                state.repo_defaults.insert(key, beta);
                Ok(())
            })
            .unwrap();
        let ask = |ep: &OperationEndpoint, repository: &str| {
            let selector = Selector::Repository(repository.to_owned());
            match ep.select(&selector, Operation::Record) {
                Ok(pot) => ep.pots().resolve_live_pot(Some(pot.as_str())).unwrap().name,
                Err(error) => error.code,
            }
        };
        assert_eq!(ask(&ep, "https://example.invalid/team/beta"), "beta");
        for wrong in [
            "https://example.invalid/team/btea",
            "not-a-repo",
            "/no/such/folder",
        ] {
            assert_eq!(ask(&ep, wrong), "repository_not_registered", "{wrong}");
        }
        // The CLI sends the remote of a checkout to a managed host, and nobody
        // typed that one.
        let managed = OperationEndpoint {
            compatibility: CompatibilityPolicy::Stateless,
            ..ep
        };
        assert_eq!(
            ask(&managed, "https://example.invalid/team/btea"),
            "default"
        );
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
        use potpie_engine::embed::{ConfigurableEmbedder, EmbedderMode};
        use potpie_store::LocalStoreOptions;

        let dir = tempdir().unwrap();
        let home = dir.path();
        let catalog = LocalPotCatalog::new(home);
        catalog.create("default", true).unwrap();

        let embedder = ConfigurableEmbedder::resolve(EmbedderMode::Local, None, home).unwrap();
        let options = LocalStoreOptions::default();
        let stores = crate::runtime::local::open_stores(home, options, embedder).unwrap();
        let token = "tok-full-ops".to_string();
        let ep = OperationEndpoint::new(
            Engine::new(stores),
            LocalPotCatalog::new(home),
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
                        "client_operation_catalog_fingerprint": CATALOG_FINGERPRINT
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

        // 2. The documents, and a search that finds one
        let meta = serde_json::json!({ "sections": [
            { "slug": "tokens", "title": "Tokens", "summary": "How tokens expire",
              "chunks": [{ "seq": 0, "label": "Expiry" }] },
            { "slug": "rotation", "title": "Rotation", "summary": "When keys rotate",
              "chunks": [{ "seq": 0, "label": "Schedule" }] },
        ]});
        let imported = call(
            "res-1",
            "resource_import",
            serde_json::json!({
                "doc": "auth-rfc",
                "files": {
                    "meta.json": meta.to_string(),
                    "tokens/0000.txt": "Expired JWTs return ERR_TOKEN_EXPIRED with HTTP 401.",
                    "rotation/0000.txt": "Rotate keys every 30 days.",
                }
            }),
        )
        .await;
        assert_eq!(imported["manifest"]["revision"], 1);
        assert_eq!(imported["graph"]["ok"], true);
        assert_eq!(imported["missing_claim_keys"], serde_json::json!([]));
        assert_eq!(imported["index"]["chunks"], 2);

        let got = call(
            "res-2",
            "resource_get",
            serde_json::json!({ "resource_ids": ["potpie://res/auth-rfc/rotation/0000@rev1"] }),
        )
        .await;
        assert_eq!(got["status"], "success");
        assert_eq!(got["chunks"][0]["text"], "Rotate keys every 30 days.");

        let doc = serde_json::json!({ "doc": "auth-rfc" });
        let listed = call("res-3", "resource_list", doc.clone()).await;
        assert_eq!(listed["sections"][1]["slug"], "rotation");

        let none = serde_json::json!({});
        let status = call("res-4", "resource_status", none.clone()).await;
        assert_eq!(status["documents"], 1);
        let index = call("res-5", "resource_index_status", none.clone()).await;
        assert_eq!(
            (&index["chunks"], &index["ready"]),
            (&2.into(), &true.into())
        );
        let built = call("res-6", "resource_index_build", none.clone()).await;
        assert_eq!(built["remaining"], 0);
        let rebuilt = call("res-7", "resource_index_rebuild", none).await;
        assert_eq!(rebuilt["reports"][0]["chunks"], 2);

        let search = call(
            "res-search",
            "search",
            serde_json::json!({ "query": "ERR_TOKEN_EXPIRED" }),
        )
        .await;
        let items = search["items"].as_array().unwrap();
        let passage = items.iter().find(|item| item["include"] == "resources");
        assert_eq!(passage.unwrap()["payload"]["doc"], "auth-rfc");

        let removed = call("res-8", "resource_rm", doc).await;
        assert_eq!(removed["removed"], true, "{removed}");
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
                ask("describe", explicit("none"), null.clone()),
                200,
                "validation_error",
            ),
            (
                ask("nudge", active.clone(), null.clone()),
                200,
                "validation_error",
            ),
            (
                ask("nudged", active.clone(), null.clone()),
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
