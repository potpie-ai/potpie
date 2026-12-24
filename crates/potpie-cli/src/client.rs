//! Async UDS/TCP client for `POST /v1/operations` + daemon auto-start.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper::Request;
use hyper_util::rt::TokioIo;
use potpie_protocol::{
    decode_response, BoundaryError, Call, DaemonStatusResult, DestructiveIntent, ErrorCategory,
    HandshakePayload, JsonMap, Operation, OperationRequest, OperationResult, Payload,
    Request as WireRequest, RequestBody, ResponseValue, Selector, ShutdownResult,
};
use potpie_runtime::config::{read_daemon_connection, DaemonDiscovery, LocalStateError};
use potpie_runtime::protocol::draft_catalog_fingerprint;

#[derive(Debug)]
pub struct ClientError {
    pub code: String,
    pub message: String,
    pub detail: Option<serde_json::Value>,
    pub next_action: Option<String>,
    pub exit_code: i32,
}

impl ClientError {
    pub fn validation(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            detail: None,
            next_action: None,
            exit_code: 1,
        }
    }

    pub fn unavailable(
        code: impl Into<String>,
        message: impl Into<String>,
        next_action: Option<String>,
    ) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            detail: None,
            next_action,
            exit_code: 2,
        }
    }

    pub fn auth(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            detail: None,
            next_action: Some("run 'potpie daemon restart'".to_string()),
            exit_code: 4,
        }
    }

    pub fn from_protocol(err: BoundaryError) -> Self {
        let exit_code = match err.category {
            ErrorCategory::Authentication | ErrorCategory::Authorization => 4,
            ErrorCategory::EngineLifecycle
            | ErrorCategory::ProtocolTransport
            | ErrorCategory::DaemonInternal => 2,
            _ => 1,
        };
        let detail = if err.details.is_empty() {
            None
        } else {
            Some(serde_json::Value::Object(err.details))
        };
        Self {
            code: err.code,
            message: err.message,
            detail,
            next_action: err.recommended_next_action,
            exit_code,
        }
    }
}

pub struct DaemonClient {
    discovery: DaemonDiscovery,
    token: String,
    ticket: String,
}

impl DaemonClient {
    /// Connect to a running daemon in `home`, optionally auto-starting `potpie-daemon`
    /// when `auto_start` is true and no daemon is reachable.
    pub async fn connect(home: &Path, auto_start: bool) -> Result<Self, ClientError> {
        if let Ok(client) = Self::try_connect_once(home).await {
            return Ok(client);
        }
        if !auto_start {
            return Err(ClientError::unavailable(
                "daemon_unavailable",
                format!("no reachable Potpie daemon in {}", home.display()),
                Some("run 'potpie daemon start'".to_string()),
            ));
        }

        spawn_daemon_process(home)?;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if let Ok(client) = Self::try_connect_once(home).await {
                return Ok(client);
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        Err(ClientError::unavailable(
            "daemon_start_timeout",
            "potpie-daemon did not become ready within 5 seconds",
            Some("run 'potpie daemon status' or inspect daemon logs".to_string()),
        ))
    }

    async fn try_connect_once(home: &Path) -> Result<Self, ClientError> {
        let (discovery, token) = read_daemon_connection(home).map_err(|e| match e {
            LocalStateError::Io { .. } | LocalStateError::Discovery(_) => ClientError::unavailable(
                "daemon_not_running",
                format!("local daemon is not running: {e}"),
                Some("run 'potpie daemon start'".to_string()),
            ),
            other => ClientError::unavailable("local_state_unreadable", other.to_string(), None),
        })?;

        let handshake = RequestBody::Handshake(HandshakePayload {
            expected_instance_id: Some(discovery.instance_id.clone()),
            client_operation_catalog_fingerprint: draft_catalog_fingerprint(),
            ..Default::default()
        });
        let ResponseValue::Handshake(answer) = exchange(&discovery, &token, handshake).await?
        else {
            return Err(wrong_answer());
        };
        let ticket = answer.compatibility_ticket;

        Ok(Self {
            discovery,
            token,
            ticket,
        })
    }

    pub async fn daemon_status(&self) -> Result<DaemonStatusResult, ClientError> {
        let body = RequestBody::Status {
            compatibility_ticket: Some(self.ticket.clone()),
        };
        match exchange(&self.discovery, &self.token, body).await? {
            ResponseValue::Status(status) => Ok(status),
            _ => Err(wrong_answer()),
        }
    }

    pub async fn daemon_shutdown(&self, reason: &str) -> Result<ShutdownResult, ClientError> {
        let body = RequestBody::Shutdown {
            reason: reason.to_owned(),
            compatibility_ticket: Some(self.ticket.clone()),
        };
        match exchange(&self.discovery, &self.token, body).await? {
            ResponseValue::Shutdown(result) => Ok(result),
            _ => Err(wrong_answer()),
        }
    }

    /// Runs an operation that uses its typed payload and result.
    pub async fn run(
        &self,
        pot: Option<&str>,
        payload: Payload,
    ) -> Result<OperationResult, ClientError> {
        let operation = payload.operation();
        match self
            .send(operation, pot, Call::Catalog(payload), false)
            .await?
        {
            ResponseValue::Operation(result) => Ok(result),
            _ => Err(wrong_answer()),
        }
    }

    /// Runs an operation. The daemon refuses a destructive one, which needs
    /// [`Self::call_confirmed`].
    pub async fn call(
        &self,
        operation: Operation,
        pot: Option<&str>,
        payload: serde_json::Value,
    ) -> Result<serde_json::Value, ClientError> {
        self.send_untyped(operation, pot, payload, false).await
    }

    /// Runs a destructive operation that the user has confirmed.
    pub async fn call_confirmed(
        &self,
        operation: Operation,
        pot: Option<&str>,
        payload: serde_json::Value,
    ) -> Result<serde_json::Value, ClientError> {
        self.send_untyped(operation, pot, payload, true).await
    }

    async fn send_untyped(
        &self,
        operation: Operation,
        pot: Option<&str>,
        payload: serde_json::Value,
        confirmed: bool,
    ) -> Result<serde_json::Value, ClientError> {
        let payload: JsonMap = serde_json::from_value(payload)
            .map_err(|e| ClientError::validation("invalid_json", e.to_string()))?;
        let call = Call::Extension {
            name: operation.as_str().to_owned(),
            payload,
        };
        match self.send(operation, pot, call, confirmed).await? {
            ResponseValue::Extension(value) => Ok(value),
            _ => Err(wrong_answer()),
        }
    }

    async fn send(
        &self,
        operation: Operation,
        pot: Option<&str>,
        call: Call,
        confirmed: bool,
    ) -> Result<ResponseValue, ClientError> {
        let selector = match pot.map(str::trim).filter(|name| !name.is_empty()) {
            Some(name) => Selector::Explicit(name.to_owned()),
            None => Selector::Active,
        };
        let request_id = new_request_id();
        let body = RequestBody::Operation(OperationRequest {
            destructive_intent: confirmed.then(|| DestructiveIntent {
                confirmed,
                operation: operation.as_str().to_owned(),
                selector: selector.clone(),
                request_id: request_id.clone(),
            }),
            selector,
            call,
            compatibility_ticket: Some(self.ticket.clone()),
        });
        let request = WireRequest::new(request_id, body);
        send_request(&self.discovery, &self.token, &request).await
    }

    /// Mint a single-use UI handoff code via `POST /ui/api/handoff`.
    pub async fn mint_ui_handoff(&self, ui_url: &str) -> Result<(String, u64), ClientError> {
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

fn new_request_id() -> String {
    format!("req-{}", uuid::Uuid::new_v4().simple())
}

pub fn wrong_answer() -> ClientError {
    ClientError::unavailable(
        "response_malformed",
        "the daemon answered a different request",
        None,
    )
}

async fn exchange(
    discovery: &DaemonDiscovery,
    token: &str,
    body: RequestBody,
) -> Result<ResponseValue, ClientError> {
    send_request(discovery, token, &WireRequest::new(new_request_id(), body)).await
}

async fn send_request(
    discovery: &DaemonDiscovery,
    token: &str,
    request: &WireRequest,
) -> Result<ResponseValue, ClientError> {
    let bytes = serde_json::to_vec(request)
        .map_err(|e| ClientError::validation("encode_error", e.to_string()))?;

    let req = Request::builder()
        .method("POST")
        .uri("/v1/operations")
        .header("host", "localhost")
        .header("content-type", "application/json")
        .header("authorization", format!("Bearer {token}"))
        .body(Full::new(Bytes::from(bytes)))
        .map_err(|e| ClientError::validation("request_build_error", e.to_string()))?;

    let resp = match discovery.transport.kind.as_str() {
        #[cfg(unix)]
        "uds" => {
            let stream = tokio::net::UnixStream::connect(&discovery.transport.address)
                .await
                .map_err(|e| {
                    ClientError::unavailable(
                        "daemon_unreachable",
                        format!("cannot connect to UDS {}: {e}", discovery.transport.address),
                        Some("run 'potpie daemon start'".to_string()),
                    )
                })?;
            let io = TokioIo::new(stream);
            let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
                .await
                .map_err(|e| ClientError::unavailable("transport_error", e.to_string(), None))?;
            tokio::spawn(async move {
                let _ = conn.await;
            });
            sender
                .send_request(req)
                .await
                .map_err(|e| ClientError::unavailable("transport_error", e.to_string(), None))?
        }
        "tcp" => {
            let port = discovery.transport.port.ok_or_else(|| {
                ClientError::unavailable("discovery_invalid", "TCP transport missing port", None)
            })?;
            let addr = format!("{}:{port}", discovery.transport.address);
            let stream = tokio::net::TcpStream::connect(&addr).await.map_err(|e| {
                ClientError::unavailable(
                    "daemon_unreachable",
                    format!("cannot connect to {addr}: {e}"),
                    Some("run 'potpie daemon start'".to_string()),
                )
            })?;
            let io = TokioIo::new(stream);
            let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
                .await
                .map_err(|e| ClientError::unavailable("transport_error", e.to_string(), None))?;
            tokio::spawn(async move {
                let _ = conn.await;
            });
            sender
                .send_request(req)
                .await
                .map_err(|e| ClientError::unavailable("transport_error", e.to_string(), None))?
        }
        other => {
            return Err(ClientError::unavailable(
                "unsupported_transport",
                format!("unsupported transport kind '{other}'"),
                None,
            ));
        }
    };

    let body = resp
        .into_body()
        .collect()
        .await
        .map_err(|e| ClientError::unavailable("transport_error", e.to_string(), None))?
        .to_bytes();

    let response = decode_response(&body, request)
        .map_err(|error| ClientError::unavailable(error.code, error.message, None))?;
    if response.request_id != request.request_id {
        return Err(wrong_answer());
    }
    response.outcome.map_err(ClientError::from_protocol)
}

/// Locate and spawn `potpie-daemon` detached with `--home <home>`.
pub fn spawn_daemon_process(home: &Path) -> Result<(), ClientError> {
    let bin = find_daemon_binary();
    std::process::Command::new(&bin)
        .arg("--home")
        .arg(home)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| {
            ClientError::unavailable(
                "daemon_spawn_failed",
                format!("failed to start {}: {e}", bin.display()),
                Some("ensure 'potpie-daemon' is installed alongside 'potpie'".to_string()),
            )
        })?;
    Ok(())
}

fn find_daemon_binary() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("potpie-daemon");
            if sibling.exists() {
                return sibling;
            }
        }
    }
    PathBuf::from("potpie-daemon")
}
