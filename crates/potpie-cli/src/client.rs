//! Async UDS/TCP client for `POST /v1/operations` + daemon auto-start.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper::Request;
use hyper_util::rt::TokioIo;
use potpie_runtime::config::{read_daemon_connection, DaemonDiscovery, LocalStateError};
use potpie_runtime::protocol::{
    operation_catalog_fingerprint, ContextSelector, EngineOperation, ProtocolError,
    PROTOCOL_VERSION,
};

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

    pub fn from_protocol(err: ProtocolError) -> Self {
        let exit_code = match err.category.as_str() {
            "authentication" | "authorization" => 4,
            "engine_lifecycle" => 2,
            _ => match err.code.as_str() {
                "daemon_unavailable" | "daemon_draining" | "daemon_stopped" | "internal_error" => 2,
                _ => 1,
            },
        };
        let detail = if err.details.is_empty() {
            None
        } else {
            Some(serde_json::to_value(&err.details).unwrap_or(serde_json::Value::Null))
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

        let hs_req = serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "request_id": format!("req-{}", uuid::Uuid::new_v4().simple()),
            "operation": "daemon.handshake",
            "payload": {
                "client_protocol_min": PROTOCOL_VERSION,
                "client_protocol_max": PROTOCOL_VERSION,
                "expected_instance_id": discovery.instance_id,
                "client_operation_catalog_fingerprint": operation_catalog_fingerprint(),
            }
        });
        let resp = send_wire(&discovery, &token, &hs_req).await?;
        let val = unwrap_outcome(resp)?;
        let ticket = val
            .get("compatibility_ticket")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                ClientError::unavailable(
                    "handshake_malformed",
                    "daemon handshake omitted compatibility_ticket",
                    None,
                )
            })?
            .to_string();

        Ok(Self {
            discovery,
            token,
            ticket,
        })
    }

    pub async fn daemon_status(&self) -> Result<serde_json::Value, ClientError> {
        let req = serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "request_id": format!("req-{}", uuid::Uuid::new_v4().simple()),
            "operation": "daemon.status",
            "payload": {},
            "compatibility_ticket": self.ticket,
        });
        unwrap_outcome(send_wire(&self.discovery, &self.token, &req).await?)
    }

    pub async fn daemon_shutdown(&self, reason: &str) -> Result<serde_json::Value, ClientError> {
        let req = serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "request_id": format!("req-{}", uuid::Uuid::new_v4().simple()),
            "operation": "daemon.shutdown",
            "payload": { "reason": reason },
            "compatibility_ticket": self.ticket,
        });
        unwrap_outcome(send_wire(&self.discovery, &self.token, &req).await?)
    }

    pub async fn call(
        &self,
        op: EngineOperation,
        pot: Option<&str>,
        payload: serde_json::Value,
    ) -> Result<serde_json::Value, ClientError> {
        let selector = match pot {
            Some(p) if !p.trim().is_empty() => ContextSelector {
                kind: "pot_name".to_string(),
                value: p.trim().to_string(),
            },
            _ => ContextSelector {
                kind: "active".to_string(),
                value: String::new(),
            },
        };
        let req = serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "request_id": format!("req-{}", uuid::Uuid::new_v4().simple()),
            "operation": op.as_str(),
            "selector": selector,
            "payload": payload,
            "compatibility_ticket": self.ticket,
        });
        unwrap_outcome(send_wire(&self.discovery, &self.token, &req).await?)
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

async fn send_wire(
    discovery: &DaemonDiscovery,
    token: &str,
    body_val: &serde_json::Value,
) -> Result<serde_json::Value, ClientError> {
    let bytes = serde_json::to_vec(body_val)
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

    serde_json::from_slice(&body).map_err(|e| {
        ClientError::unavailable(
            "response_malformed",
            format!("invalid JSON from daemon: {e}"),
            None,
        )
    })
}

fn unwrap_outcome(resp: serde_json::Value) -> Result<serde_json::Value, ClientError> {
    let outcome = resp.get("outcome").ok_or_else(|| {
        ClientError::unavailable(
            "response_malformed",
            "daemon response missing outcome",
            None,
        )
    })?;
    if outcome.get("ok").and_then(serde_json::Value::as_bool) == Some(true) {
        return Ok(outcome
            .get("value")
            .cloned()
            .unwrap_or(serde_json::Value::Null));
    }
    if let Some(err_val) = outcome.get("error") {
        if let Ok(proto_err) = serde_json::from_value::<ProtocolError>(err_val.clone()) {
            return Err(ClientError::from_protocol(proto_err));
        }
    }
    Err(ClientError::unavailable(
        "daemon_error",
        format!("daemon returned failure: {outcome}"),
        None,
    ))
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
