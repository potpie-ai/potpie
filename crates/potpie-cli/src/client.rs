//! One client for each host: the daemon of this machine, over its socket, or a
//! managed host over HTTPS. PRO-13 and PRO-14 in `protocol.md` say what it does
//! with another version and with a lost reply.

use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::time::{Duration, Instant};

use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper::Request;
use hyper_util::rt::TokioIo;
use potpie_cli::runtime::config::{
    open_lock, read_daemon_connection, DaemonDiscovery, LocalStateError,
};
use potpie_cli::runtime::upgrade::{is_in_use, stores_folder, UpgradeError};
use potpie_core::protocol::{
    decode_response, BoundaryError, Call, DaemonStatusResult, DestructiveIntent, ErrorCategory,
    HandshakePayload, LifecycleState, Operation, OperationRequest, OperationResult, Payload,
    Request as WireRequest, RequestBody, ResponseValue, Safety, Selector, ShutdownResult,
    DEFAULT_MAX_REQUEST_BYTES, PROTOCOL_VERSION,
};
use serde_json::{json, Value};

use crate::hosts::ManagedHost;

const MANAGED_TIMEOUT: Duration = Duration::from_secs(30);
/// How long a daemon may take to say that it is there.
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
/// How long it may work on one operation, such as a large import.
const OPERATION_TIMEOUT: Duration = Duration::from_secs(15 * 60);
/// How long it may load its stores and its model. One that fails ends at once.
const START_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug)]
pub struct ClientError {
    pub code: String,
    pub message: String,
    pub detail: Option<Value>,
    pub next_action: Option<String>,
    pub exit_code: i32,
    /// Whether a change may have happened although the call failed (PRO-14).
    pub outcome_unknown: bool,
}

impl ClientError {
    pub fn validation(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            detail: None,
            next_action: None,
            exit_code: crate::EXIT_VALIDATION,
            outcome_unknown: false,
        }
    }

    pub fn unavailable(
        code: impl Into<String>,
        message: impl Into<String>,
        next_action: Option<String>,
    ) -> Self {
        Self {
            next_action,
            exit_code: crate::EXIT_UNAVAILABLE,
            ..Self::validation(code, message)
        }
    }

    pub fn auth(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            next_action: Some("run 'potpie daemon restart'".to_owned()),
            exit_code: crate::EXIT_AUTH,
            ..Self::validation(code, message)
        }
    }

    #[must_use]
    pub fn next(mut self, action: impl Into<String>) -> Self {
        self.next_action = Some(action.into());
        self
    }

    #[must_use]
    pub fn with_detail(mut self, detail: Value) -> Self {
        self.detail = Some(detail);
        self
    }

    /// What `--json` prints for an error (CLI-2).
    pub fn to_json(&self) -> Value {
        json!({
            "code": self.code,
            "message": self.message,
            "detail": self.detail,
            "recommended_next_action": self.next_action,
        })
    }

    /// What a person reads.
    pub fn lines(&self) -> Vec<String> {
        let next = self.next_action.iter().map(|next| format!("next: {next}"));
        std::iter::once(format!("error [{}]: {}", self.code, self.message))
            .chain(next)
            .collect()
    }

    pub fn from_protocol(mut error: BoundaryError) -> Self {
        let exit_code = match error.category {
            // An archived pot is a wrong target and not a missing permission.
            _ if error.code == "pot_archived" => crate::EXIT_VALIDATION,
            ErrorCategory::Authentication | ErrorCategory::Authorization => crate::EXIT_AUTH,
            ErrorCategory::Selection | ErrorCategory::Domain => crate::EXIT_VALIDATION,
            _ => crate::EXIT_UNAVAILABLE,
        };
        let detail = error.details.remove("detail").or_else(|| {
            let details = std::mem::take(&mut error.details);
            (!details.is_empty()).then_some(Value::Object(details))
        });
        Self {
            detail,
            next_action: error.recommended_next_action,
            exit_code,
            ..Self::validation(error.code, error.message)
        }
    }
}

impl From<BoundaryError> for ClientError {
    fn from(error: BoundaryError) -> Self {
        Self::from_protocol(error)
    }
}

impl From<LocalStateError> for ClientError {
    fn from(error: LocalStateError) -> Self {
        Self::from_protocol(error.into())
    }
}

impl From<UpgradeError> for ClientError {
    fn from(error: UpgradeError) -> Self {
        Self::unavailable(error.code, error.message, error.next_action)
    }
}

/// The answer of a host that does not have what a request needs (PRO-13).
fn outdated(host: &str, operation: &str, fields: Option<&Value>) -> ClientError {
    let named = fields
        .and_then(Value::as_array)
        .filter(|all| !all.is_empty());
    let missing = match named {
        Some(fields) => {
            let names: Vec<_> = fields.iter().filter_map(Value::as_str).collect();
            format!("'{}' for this call", names.join("', '"))
        }
        None => format!("the operation '{operation}'"),
    };
    let message = format!("{host} runs an older Potpie that does not support {missing}");
    ClientError::unavailable(
        "not_implemented",
        format!("Capability not implemented: {operation} — {message}"),
        Some(
            "update that host to this client's Potpie version; until then, everything it already \
             supports keeps working (for the local daemon, run 'potpie daemon restart')"
                .to_owned(),
        ),
    )
    .with_detail(message.into())
}

/// A request that a host may have received, without an answer to read.
fn lost(request: &WireRequest, code: &str, message: String) -> ClientError {
    let changes = match &request.body {
        RequestBody::Operation(operation) => match &operation.call {
            Call::Catalog(payload) => payload.operation().spec().safety != Safety::ContextRead,
            Call::Extension { .. } => true,
        },
        RequestBody::Shutdown { .. } => true,
        RequestBody::Handshake(_) | RequestBody::Status { .. } => false,
    };
    let next = match changes {
        true => "the change may or may not have happened; look before you run the command again",
        false => "run the command again",
    };
    ClientError {
        outcome_unknown: changes,
        ..ClientError::unavailable(code, message, Some(next.to_owned()))
    }
    .with_detail(json!({ "dispatched": true, "outcome_unknown": changes }))
}

/// The protocol of Potpie 2.0.1.
const OLD_PROTOCOL: i64 = 2;
/// Its daemon gives a ticket only for its own catalog. The first is the one
/// under Python 3.12 and 3.13, and the second the one under Python 3.14.
const OLD_CATALOGS: [&str; 2] = [
    "7265390c883e2004a1615a7cdc39e1f1dc2895feff0ac5f7d04570d0884c2a50",
    "3bdf041b79b8f62765fa344a1409d1d508f8d7bf14c686aa541e6c06186c99db",
];

/// The daemon of a home, after a handshake.
pub struct Daemon {
    protocol_version: i64,
    discovery: DaemonDiscovery,
    token: String,
    ticket: String,
    capabilities: Vec<String>,
}

impl Daemon {
    /// Connects to the daemon in `home`. With `auto_start` it starts one if
    /// none answers.
    pub async fn connect(home: &Path, auto_start: bool) -> Result<Self, ClientError> {
        let refused = match Self::try_connect(home).await {
            Ok(daemon) => return Ok(daemon),
            Err(error) => error,
        };
        // Another daemon helps neither with a file that nobody can read nor with
        // a process that has the stores and hangs.
        let is_hopeless = |error: &ClientError| {
            ["local_state_unreadable", "daemon_unresponsive"].contains(&error.code.as_str())
        };
        if !auto_start || is_hopeless(&refused) {
            return Err(refused);
        }
        // The daemon would stop at once, where nobody sees why.
        stores_folder(home)?;
        let deadline = Instant::now() + START_TIMEOUT;
        // Two starts at once would leave a second daemon that waits for the
        // first to stop, and then takes its place.
        let _starting = hold_start(home, deadline).await?;
        match Self::try_connect(home).await {
            Ok(daemon) => return Ok(daemon),
            Err(error) if is_hopeless(&error) => return Err(error),
            Err(_) => {}
        }
        let log = log_path(home);
        let logged = std::fs::metadata(&log).map_or(0, |log| log.len());
        let mut child = spawn_daemon_process(home)?;
        while Instant::now() < deadline {
            if let Ok(daemon) = Self::try_connect(home).await {
                if daemon.discovery.pid != child.id() {
                    // Someone else started that one. Ours still waits.
                    let _ = child.kill().and_then(|()| child.wait().map(drop));
                }
                return Ok(daemon);
            }
            if let Ok(Some(_)) = child.try_wait() {
                return Err(start_failed(home, &log, logged));
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        Err(ClientError::unavailable(
            "daemon_start_timeout",
            format!(
                "potpie-daemon (pid {}) is not ready after {} seconds",
                child.id(),
                START_TIMEOUT.as_secs()
            ),
            Some("read 'potpie daemon logs', then try 'potpie daemon status' again".to_owned()),
        ))
    }

    /// Connects to a daemon only to stop it, which also works for one that
    /// speaks the protocol of 2.0.1. Such a daemon serves nothing else here.
    pub async fn connect_to_stop(home: &Path) -> Result<Self, ClientError> {
        let refused = match Self::try_connect(home).await {
            Err(error) if error.code == "protocol_version_incompatible" => error,
            answered => return answered,
        };
        let mut daemon = Self::find(home)?;
        daemon.protocol_version = OLD_PROTOCOL;
        for catalog in OLD_CATALOGS {
            let handshake = HandshakePayload {
                client_protocol_min: OLD_PROTOCOL,
                client_protocol_max: OLD_PROTOCOL,
                client_operation_catalog_fingerprint: catalog.to_owned(),
                ..Default::default()
            };
            if daemon.shake_hands(handshake).await.is_ok() {
                return Ok(daemon);
            }
        }
        Err(refused)
    }

    async fn try_connect(home: &Path) -> Result<Self, ClientError> {
        let mut daemon = Self::find(home)?;
        daemon.shake_hands(HandshakePayload::default()).await?;
        Ok(daemon)
    }

    /// Reads where the daemon listens. It is not connected yet.
    fn find(home: &Path) -> Result<Self, ClientError> {
        let (discovery, token) = read_daemon_connection(home).map_err(|error| match error {
            LocalStateError::Io { .. } | LocalStateError::Discovery(_) => ClientError::unavailable(
                "daemon_not_running",
                format!("local daemon is not running: {error}"),
                Some("run 'potpie daemon start'".to_owned()),
            ),
            other => other.into(),
        })?;
        Ok(Self {
            protocol_version: PROTOCOL_VERSION,
            discovery,
            token,
            ticket: String::new(),
            capabilities: Vec::new(),
        })
    }

    async fn shake_hands(&mut self, handshake: HandshakePayload) -> Result<(), ClientError> {
        let handshake = RequestBody::Handshake(HandshakePayload {
            expected_instance_id: Some(self.discovery.instance_id.clone()),
            ..handshake
        });
        let ResponseValue::Handshake(answer) = self.exchange(handshake).await? else {
            return Err(wrong_answer());
        };
        self.ticket = answer.compatibility_ticket;
        self.capabilities = answer.capabilities;
        Ok(())
    }

    pub async fn status(&self) -> Result<DaemonStatusResult, ClientError> {
        let body = RequestBody::Status {
            compatibility_ticket: Some(self.ticket.clone()),
        };
        match self.exchange(body).await? {
            ResponseValue::Status(status) => Ok(status),
            _ => Err(wrong_answer()),
        }
    }

    pub async fn shutdown(&self, reason: &str) -> Result<ShutdownResult, ClientError> {
        let body = RequestBody::Shutdown {
            reason: reason.to_owned(),
            compatibility_ticket: Some(self.ticket.clone()),
        };
        match self.exchange(body).await? {
            ResponseValue::Shutdown(result) => Ok(result),
            _ => Err(wrong_answer()),
        }
    }

    async fn exchange(&self, body: RequestBody) -> Result<ResponseValue, ClientError> {
        let mut request = WireRequest::new(new_request_id(), body);
        request.protocol_version = self.protocol_version;
        self.send(&request)
            .await?
            .map_err(ClientError::from_protocol)
    }

    async fn send(
        &self,
        request: &WireRequest,
    ) -> Result<Result<ResponseValue, BoundaryError>, ClientError> {
        let http = Request::builder()
            .method("POST")
            .uri("/v1/operations")
            .header("host", "localhost")
            .header("content-type", "application/json")
            .header("authorization", format!("Bearer {}", self.token))
            .body(Full::new(Bytes::from(encode(request)?)))
            .map_err(|e| ClientError::validation("request_build_error", e.to_string()))?;
        let limit = match request.body {
            RequestBody::Operation(_) => OPERATION_TIMEOUT,
            _ => PROBE_TIMEOUT,
        };
        let (status, body) = tokio::time::timeout(limit, self.post(request, http))
            .await
            .unwrap_or_else(|_| Err(self.unresponsive(request, limit)))?;
        read_answer(request, status, &body)
    }

    /// The daemon got the request, and nothing came back in time.
    fn unresponsive(&self, request: &WireRequest, limit: Duration) -> ClientError {
        let (pid, seconds) = (self.discovery.pid, limit.as_secs());
        let message = format!("the daemon (pid {pid}) did not answer within {seconds} seconds");
        let error = lost(request, "daemon_unresponsive", message);
        match error.outcome_unknown {
            true => error,
            false => error.next(format!(
                "try again; if it stays so, end the process {pid} and run 'potpie daemon start'"
            )),
        }
    }

    async fn post(
        &self,
        request: &WireRequest,
        http: Request<Full<Bytes>>,
    ) -> Result<(u16, Bytes), ClientError> {
        let transport = &self.discovery.transport;
        let unreachable = |address: &str, error: std::io::Error| {
            ClientError::unavailable(
                "daemon_unreachable",
                format!("cannot connect to {address}: {error}"),
                Some("run 'potpie daemon start'".to_owned()),
            )
        };
        let body = match transport.kind.as_str() {
            #[cfg(unix)]
            "uds" => {
                let address = &transport.address;
                let stream = tokio::net::UnixStream::connect(address).await;
                post(stream.map_err(|e| unreachable(address, e))?, http).await?
            }
            "tcp" => {
                let port = transport.port.ok_or_else(|| {
                    ClientError::unavailable("discovery_invalid", "TCP transport has no port", None)
                })?;
                let address = format!("{}:{port}", transport.address);
                let stream = tokio::net::TcpStream::connect(&address).await;
                post(stream.map_err(|e| unreachable(&address, e))?, http).await?
            }
            other => {
                return Err(ClientError::unavailable(
                    "unsupported_transport",
                    format!("unsupported transport kind '{other}'"),
                    None,
                ));
            }
        };
        body.map_err(|e| lost(request, "daemon_connection_lost", e.to_string()))
    }

    /// Mint a single-use UI handoff code via `POST /ui/api/handoff`.
    pub async fn mint_ui_handoff(&self, ui_url: &str) -> Result<(String, u64), ClientError> {
        let asked = tokio::time::timeout(PROBE_TIMEOUT, self.ask_ui_handoff(ui_url));
        asked.await.unwrap_or_else(|_| {
            let message = format!("the explorer at {ui_url} did not answer");
            Err(ClientError::unavailable("ui_unreachable", message, None))
        })
    }

    async fn ask_ui_handoff(&self, ui_url: &str) -> Result<(String, u64), ClientError> {
        let authority = ui_url
            .strip_prefix("http://")
            .and_then(|s| s.split('/').next())
            .ok_or_else(|| {
                ClientError::unavailable(
                    "ui_unavailable",
                    format!("invalid ui_url '{ui_url}'"),
                    None,
                )
            })?;
        let stream = tokio::net::TcpStream::connect(authority)
            .await
            .map_err(|e| {
                ClientError::unavailable(
                    "ui_unreachable",
                    format!("cannot connect to {authority}: {e}"),
                    None,
                )
            })?;
        let io = TokioIo::new(stream);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
            .await
            .map_err(|e| ClientError::unavailable("ui_http_error", e.to_string(), None))?;
        tokio::spawn(async move {
            let _ = conn.await;
        });

        let req = Request::builder()
            .method("POST")
            .uri("/ui/api/handoff")
            .header("host", authority)
            .header("authorization", format!("Bearer {}", self.token))
            .body(Full::new(Bytes::new()))
            .map_err(|e| ClientError::unavailable("ui_http_error", e.to_string(), None))?;

        let resp = sender
            .send_request(req)
            .await
            .map_err(|e| ClientError::unavailable("ui_http_error", e.to_string(), None))?;
        let status = resp.status().as_u16();
        let bytes = resp
            .into_body()
            .collect()
            .await
            .map_err(|e| ClientError::unavailable("ui_http_error", e.to_string(), None))?
            .to_bytes();
        if status != 200 {
            return Err(ClientError::auth(
                "ui_handoff_failed",
                format!("UI handoff failed with HTTP {status}"),
            ));
        }
        let v: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|e| ClientError::unavailable("ui_http_error", e.to_string(), None))?;
        let code = v["code"].as_str().unwrap_or("").to_string();
        let expires = v["expires_in"].as_u64().unwrap_or(120);
        Ok((code, expires))
    }
}

/// Sends one HTTP request over a new connection. The outer error means that
/// nothing was sent, and the inner one that the answer is missing.
async fn post<S>(
    stream: S,
    request: Request<Full<Bytes>>,
) -> Result<Result<(u16, Bytes), hyper::Error>, ClientError>
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let (mut sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .map_err(|e| ClientError::unavailable("transport_error", e.to_string(), None))?;
    tokio::spawn(async move {
        let _ = connection.await;
    });
    let answer = async {
        let response = sender.send_request(request).await?;
        let status = response.status().as_u16();
        Ok((status, response.into_body().collect().await?.to_bytes()))
    };
    Ok(answer.await)
}

/// A host that is reached over HTTPS with a key.
pub struct Remote {
    host: ManagedHost,
    http: reqwest::Client,
}

impl Remote {
    pub fn new(host: ManagedHost) -> Result<Self, ClientError> {
        host.warn_if_insecure();
        // A redirect could take the key to an address that nobody checked.
        let http = reqwest::Client::builder()
            .timeout(MANAGED_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(concat!("potpie/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|e| ClientError::unavailable("host_transport_failed", e.to_string(), None))?;
        Ok(Self { host, http })
    }

    /// The same host over a new connection.
    pub fn again(&self) -> Result<Self, ClientError> {
        Self::new(self.host.clone())
    }

    /// Refuses a host that is not ready or speaks another protocol.
    pub async fn check(&self) -> Result<(), ClientError> {
        let body = RequestBody::Handshake(HandshakePayload::default());
        let request = WireRequest::new(new_request_id(), body);
        let answer = self.send(&request).await?;
        match answer.map_err(ClientError::from_protocol)? {
            ResponseValue::Handshake(answer) if answer.lifecycle_state == LifecycleState::Ready => {
                Ok(())
            }
            ResponseValue::Handshake(answer) => Err(ClientError::unavailable(
                "host_not_ready",
                format!(
                    "the managed host is not ready ({:?})",
                    answer.lifecycle_state
                ),
                Some("retry shortly".to_owned()),
            )),
            _ => Err(wrong_answer()),
        }
    }

    async fn send(
        &self,
        request: &WireRequest,
    ) -> Result<Result<ResponseValue, BoundaryError>, ClientError> {
        let mut http = self
            .http
            .post(self.host.operations_url())
            .header("content-type", "application/json")
            .header("x-request-id", &request.request_id)
            .body(encode(request)?);
        if !self.host.token.is_empty() {
            http = http.bearer_auth(&self.host.token);
        }
        let label = self.host.label();
        let unanswered = |error: reqwest::Error| {
            // The address is in the label. An error can repeat it with more.
            let error = error.without_url();
            if error.is_connect() || error.is_builder() {
                return ClientError::unavailable(
                    "host_unavailable",
                    format!("cannot connect to {label}: {error}"),
                    Some("check the host with 'potpie host list'".to_owned()),
                );
            }
            lost(
                request,
                "host_connection_lost",
                format!("{label} did not answer: {error}"),
            )
        };
        let response = http.send().await.map_err(unanswered)?;
        let status = response.status().as_u16();
        let body = response.bytes().await.map_err(unanswered)?;
        // A path that does not exist never reached an operation.
        if status == 404 && decode_response(&body, request).is_err() {
            return Err(ClientError::unavailable(
                "host_route_not_found",
                format!("{label} does not serve Potpie at this address"),
                Some("check the address with 'potpie host list'".to_owned()),
            ));
        }
        // A gateway in front of the host can refuse before any operation ran.
        if decode_response(&body, request).is_err() {
            if let Some(error) = refusal(status, &body, &label, self.host.signed_in) {
                return Err(error);
            }
        }
        read_answer(request, status, &body)
    }
}

/// What a gateway in front of a host says when it refuses a request before
/// an operation ran: `{"error": {"code", "message"}}` or `{"error": "<code>"}`,
/// as Pie writes them. None for any other body.
fn refusal(status: u16, body: &[u8], label: &str, signed_in: bool) -> Option<ClientError> {
    if status < 400 {
        return None;
    }
    let body: Value = serde_json::from_slice(body).ok()?;
    let error = &body["error"];
    let code = error["code"].as_str().or(error.as_str())?.to_owned();
    let said = error["message"].as_str().unwrap_or(&code);
    let message = format!("{label} refused the request: {said}");
    Some(match status {
        401 => ClientError::auth(code, message).next(match signed_in {
            true => "run 'potpie login' to sign in again",
            false => "store a valid key with 'potpie host set <url> --token -'",
        }),
        403 => ClientError {
            next_action: None,
            ..ClientError::auth(code, message)
        },
        _ => ClientError::unavailable(code, message, None),
    })
}

fn encode(request: &WireRequest) -> Result<Vec<u8>, ClientError> {
    let body = serde_json::to_vec(request)
        .map_err(|e| ClientError::validation("encode_error", e.to_string()))?;
    // A host can close the connection before a longer request is sent, and
    // then its answer is lost.
    if body.len() > DEFAULT_MAX_REQUEST_BYTES {
        return Err(too_large());
    }
    Ok(body)
}

/// A request that no host reads to its end, so nothing of it ran (PRO-14).
fn too_large() -> ClientError {
    ClientError::validation(
        "request_too_large",
        "the request is larger than the host accepts",
    )
    .next("send less in one request, such as fewer files in one resource import")
}

/// The answer to `request`. One that cannot be read says nothing about what
/// the host did.
fn read_answer(
    request: &WireRequest,
    status: u16,
    body: &[u8],
) -> Result<Result<ResponseValue, BoundaryError>, ClientError> {
    // It does not name the request, which the host did not read.
    if status == 413 {
        return Err(too_large());
    }
    let response = decode_response(body, request)
        .map_err(|error| lost(request, &error.code, error.message.clone()))?;
    if response.request_id != request.request_id {
        let message = "the host answered a different request".to_owned();
        return Err(lost(request, "response_malformed", message));
    }
    Ok(response.outcome)
}

pub enum Client {
    Daemon(Daemon),
    Remote(Remote),
}

impl Client {
    fn label(&self) -> String {
        match self {
            Self::Daemon(_) => "The local daemon".to_owned(),
            Self::Remote(remote) => remote.host.label(),
        }
    }

    /// Runs one operation, once. The host refuses a destructive one that the
    /// user has not confirmed.
    pub async fn run(
        &self,
        selector: Selector,
        payload: Payload,
        confirmed: bool,
    ) -> Result<OperationResult, ClientError> {
        let operation: Operation = payload.operation();
        let name = operation.as_str();
        let request_id = new_request_id();
        let ticket = match self {
            Self::Daemon(daemon) => {
                if !daemon.capabilities.iter().any(|served| served == name) {
                    return Err(outdated(&self.label(), name, None));
                }
                Some(daemon.ticket.clone())
            }
            Self::Remote(_) => None,
        };
        let body = RequestBody::Operation(OperationRequest {
            destructive_intent: confirmed.then(|| DestructiveIntent {
                confirmed,
                operation: name.to_owned(),
                selector: selector.clone(),
                request_id: request_id.clone(),
            }),
            selector,
            call: Call::Catalog(payload),
            compatibility_ticket: ticket,
        });
        let request = WireRequest::new(request_id, body);
        let answer = match self {
            Self::Daemon(daemon) => daemon.send(&request).await?,
            Self::Remote(remote) => remote.send(&request).await?,
        };
        match answer {
            Ok(ResponseValue::Operation(result)) => Ok(result),
            Ok(_) => Err(wrong_answer()),
            Err(error)
                if matches!(
                    error.code.as_str(),
                    "operation_unknown" | "request_fields_unsupported"
                ) =>
            {
                Err(outdated(&self.label(), name, error.details.get("fields")))
            }
            Err(error) => Err(error.into()),
        }
    }
}

fn new_request_id() -> String {
    format!("req-{}", uuid::Uuid::new_v4().simple())
}

pub fn wrong_answer() -> ClientError {
    ClientError::unavailable(
        "response_malformed",
        "the host answered a different request",
        None,
    )
}

/// The log that `potpie daemon logs` reads.
pub fn log_path(home: &Path) -> PathBuf {
    home.join("logs").join("potpied.log")
}

/// Starts `potpie-daemon` for `home`. Its output goes to its log.
fn spawn_daemon_process(home: &Path) -> Result<Child, ClientError> {
    let log = log_path(home);
    let open = std::fs::create_dir_all(home.join("logs")).and_then(|()| {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log)
    });
    let output = open.and_then(|file| Ok((file.try_clone()?, file)));
    let (stdout, stderr) = output.map_err(|e| {
        ClientError::unavailable(
            "daemon_start_failed",
            format!("cannot write {}: {e}", log.display()),
            None,
        )
    })?;
    let program = find_daemon_binary().unwrap_or_else(|| "potpie-daemon".into());
    let mut command = std::process::Command::new(&program);
    // The daemon outlives this terminal, and Ctrl-C is not for it.
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut command, 0);
    #[cfg(windows)]
    {
        const DETACHED_PROCESS: u32 = 0x8;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x200;
        let flags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP;
        std::os::windows::process::CommandExt::creation_flags(&mut command, flags);
        keep_own_streams();
    }
    command
        .arg("--home")
        .arg(home)
        .stdin(Stdio::null())
        .stdout(stdout)
        .stderr(stderr)
        .spawn()
        .map_err(|e| {
            ClientError::unavailable(
                "daemon_spawn_failed",
                format!("failed to start {}: {e}", program.display()),
                Some("ensure 'potpie-daemon' is installed alongside 'potpie'".to_owned()),
            )
        })
}

/// Waits until no other command starts a daemon for `home`.
async fn hold_start(home: &Path, deadline: Instant) -> Result<File, ClientError> {
    let path = home.join("daemon.start.lock");
    let failed = |reason: String| {
        let message = format!("cannot lock {}: {reason}", path.display());
        ClientError::unavailable("daemon_start_failed", message, None)
    };
    let file = open_lock(&path).map_err(|error| failed(error.to_string()))?;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(TryLockError::WouldBlock) if Instant::now() < deadline => {
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
            Err(error) => return Err(failed(error.to_string())),
        }
    }
}

/// Why a daemon ended before it was ready. It wrote that at the end of its log.
fn start_failed(home: &Path, log: &Path, logged: u64) -> ClientError {
    if is_in_use(home) {
        let pid = std::fs::read_to_string(home.join("daemon.pid")).unwrap_or_default();
        let process = match pid.trim() {
            "" => "the process that uses it".to_owned(),
            pid => format!("the process {pid}"),
        };
        return ClientError::unavailable(
            "home_in_use",
            format!(
                "another daemon or an upgrade uses {}, and discovery.json does not lead to it",
                home.display()
            ),
            Some(format!("end {process}, then run 'potpie daemon start'")),
        );
    }
    let written = std::fs::read(log).unwrap_or_default();
    let new = written.get(logged as usize..).unwrap_or_default();
    let new = String::from_utf8_lossy(new);
    let lines = || new.lines().map(str::trim).filter(|line| !line.is_empty());
    let said = lines().find_map(|line| line.split_once("failed to start: "));
    let said = said
        .map(|(_, reason)| reason)
        .or_else(|| lines().next_back());
    let said = said.unwrap_or("it wrote no reason to its log");
    ClientError::unavailable(
        "daemon_start_failed",
        format!("potpie-daemon could not start: {said}"),
        Some("repair that, or read 'potpie daemon logs'".to_owned()),
    )
}

/// Keeps the input and output of this process from the daemon. A new process on
/// Windows gets every handle that can be inherited, and whoever reads our output
/// through a pipe would then wait until the daemon ends.
#[cfg(windows)]
#[allow(unsafe_code)]
fn keep_own_streams() {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{SetHandleInformation, HANDLE_FLAG_INHERIT};
    let streams = [
        std::io::stdin().as_raw_handle(),
        std::io::stdout().as_raw_handle(),
        std::io::stderr().as_raw_handle(),
    ];
    for stream in streams {
        // SAFETY: the call only changes a flag of a handle that this process
        // owns. It fails without harm if there is no such stream.
        unsafe { SetHandleInformation(stream, HANDLE_FLAG_INHERIT, 0) };
    }
}

/// `potpie-daemon` next to this program, or on `PATH`.
pub fn find_daemon_binary() -> Option<PathBuf> {
    // A link on PATH can lead to the folder that has both programs.
    let own = std::env::current_exe().and_then(std::fs::canonicalize);
    let name = format!("potpie-daemon{}", std::env::consts::EXE_SUFFIX);
    let beside = own.ok().map(|own| own.with_file_name(name));
    beside
        .filter(|program| program.is_file())
        .or_else(|| on_path("potpie-daemon"))
        .and_then(|program| std::fs::canonicalize(program).ok())
}

/// The program that a terminal starts by that name.
pub fn on_path(name: &str) -> Option<PathBuf> {
    let name = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    let path = std::env::var_os("PATH").unwrap_or_default();
    let found = std::env::split_paths(&path).map(|folder| folder.join(&name));
    found.into_iter().find(|program| program.is_file())
}
