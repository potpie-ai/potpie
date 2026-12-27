//! The local daemon that the `potpie-daemon` program runs.
//!
//! Serves:
//! 1. `POST /v1/operations` over owner-only (`0600`) Unix domain socket (default)
//!    or loopback TCP (`--tcp`) via `crate::runtime::endpoint::OperationEndpoint`.
//! 2. `/ui` and `/ui/api/*` over loopback HTTP (`127.0.0.1`) with DNS-rebinding
//!    guard, same-origin check, and bearer/cookie handoff auth.
//! 3. `discovery.json`, `daemon.credential` (`0600`), and `daemon.pid` in
//!    `$CONTEXT_ENGINE_HOME`, cleaned up strictly by `instance_id` on exit.

/// Writes a line of the daemon's log, with its time.
#[macro_export]
macro_rules! log {
    ($($text:tt)*) => {
        eprintln!(
            "{} {}",
            // One word, as `potpie daemon logs --since` reads it.
            potpie_core::protocol::Timestamp::now().to_string().replace(' ', "T"),
            format_args!($($text)*)
        )
    };
}

mod follower;
pub mod ui;

use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use crate::runtime::config::{
    generate_bearer_token, remove_daemon_records, write_daemon_records, ConfigStore,
    DaemonDiscovery, DiscoveryTransport, LocalPotCatalog, LocalStateError,
};
#[cfg(unix)]
use crate::runtime::config::{private_folder, select_uds_path};
use crate::runtime::endpoint::{
    CompatibilityPolicy, HostIdentity, OperationEndpoint, ShutdownSignal,
};
use crate::runtime::ledger::Stream;
use crate::runtime::local::{
    build_embedder_from_config, local_store_options_from_config, open_stores,
};
use crate::runtime::upgrade::hold_as_daemon;
use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::Router;
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use potpie_core::protocol::{LifecycleState, OperationResult, Payload};
use potpie_engine::embed::ConfigurableEmbedder;
use potpie_engine::Engine;
use potpie_store::{DurabilityMode, Embedder, PotId, StoreError};
use tokio::net::TcpListener;
use tokio::sync::{oneshot, Notify};
use tower::Service;

use crate::daemon::follower::Following;
use crate::daemon::ui::{build_ui_router, UiAuth, UiState};

/// Startup settings for a single local daemon.
#[derive(Clone)]
pub struct DaemonConfig {
    /// Directory containing the catalog, stores, and private connection files.
    pub home: PathBuf,
    /// When set, bind `POST /v1/operations` to this loopback TCP address instead of UDS.
    pub tcp_addr: Option<SocketAddr>,
    /// Loopback bind address for `/ui` (default `127.0.0.1:0` for ephemeral port).
    pub ui_addr: SocketAddr,
    /// Optional built Vite SPA directory (`ui/dist`).
    pub ui_dist_dir: Option<PathBuf>,
    /// How LMDB commits survive a crash.
    pub durability: DurabilityMode,
    /// The ledger stream to follow, if there is one.
    pub ledger: Option<Stream>,
}

impl DaemonConfig {
    /// Selects strict durability and an ephemeral loopback UI port without starting a listener.
    pub fn for_home(home: impl Into<PathBuf>) -> Self {
        Self {
            home: home.into(),
            tcp_addr: None,
            ui_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            ui_dist_dir: None,
            durability: DurabilityMode::Strict,
            ledger: None,
        }
    }
}

/// Handle to a running daemon inside this process (used by `potpie-daemon` CLI and tests).
pub struct RunningDaemon {
    /// Unique ID of this boot, used to reject stale discovery records.
    pub instance_id: String,
    /// Resolved home of the running instance.
    pub home: PathBuf,
    /// Connection metadata published for local clients.
    pub discovery: DaemonDiscovery,
    /// Bearer credential for this boot. Keep it out of logs.
    pub token: String,
    /// Base URL of the local graph explorer.
    pub ui_url: String,
    /// Actual bound address, including the assigned port.
    pub ui_addr: SocketAddr,
    /// Signal shared by control requests and the process supervisor.
    pub shutdown_signal: Arc<ShutdownSignal>,
    engine: Engine,
    ops_stop: Option<oneshot::Sender<()>>,
    ui_stop: Option<oneshot::Sender<()>>,
    ops_task: tokio::task::JoinHandle<()>,
    ui_task: tokio::task::JoinHandle<()>,
    uds_path: Option<PathBuf>,
    following: Option<Following>,
    stop_embedding: oneshot::Sender<()>,
    embedding: tokio::task::JoinHandle<()>,
    /// Tells an upgrade that the stores are open (`UPG-2`).
    _in_use: std::fs::File,
}

impl RunningDaemon {
    /// Start the daemon: open `LmdbStore`, bind UI and operations listeners,
    /// mark coordinator `Ready`, and publish `discovery.json` + `daemon.credential`.
    pub async fn start(config: DaemonConfig) -> Result<Self, String> {
        let mut config = config;
        for (what, address) in [("--tcp", config.tcp_addr), ("the UI", Some(config.ui_addr))] {
            // The credential and the graph would cross the network in the open.
            if let Some(other) = address.filter(|address| !address.ip().is_loopback()) {
                return Err(format!(
                    "{what} can listen only on this machine, and {other} is not a loopback address"
                ));
            }
        }
        // Clients in other folders read this path in `discovery.json`.
        config.home = std::path::absolute(&config.home).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(&config.home)
            .map_err(|e| format!("failed to create home dir {}: {e}", config.home.display()))?;

        let in_use = hold_as_daemon(&config.home).map_err(|e| e.to_string())?;

        let instance_id = format!("potpie-{}", uuid::Uuid::new_v4().simple());
        let token = generate_bearer_token();

        let cfg_store = ConfigStore::new(&config.home);
        let mut store_opts = local_store_options_from_config(&cfg_store)
            .map_err(|e| format!("failed to read the settings: {e}"))?;
        store_opts.durability = config.durability;
        let embedder = build_embedder_from_config(&cfg_store)
            .map_err(|e| format!("failed to initialize embedder: {e}"))?;
        let shared_session = matches!(embedder, Some(ConfigurableEmbedder::Onnx(_)));
        let mut stores = open_stores(&config.home, store_opts, embedder)
            .map_err(|e| format!("failed to open the stores: {e}"))?;
        if shared_session {
            stores.embedder = stores.embedder.map(|model| {
                Arc::new(SharedSession {
                    model,
                    turn: tokio::sync::Mutex::new(()),
                }) as Arc<dyn Embedder>
            });
        }
        let waiting = Arc::new(Waiting::default());
        let queue = waiting.clone();
        let engine = Engine::starting(stores, LifecycleState::Starting)
            .defer_embeddings(move |id| queue.add(Batch::Claims(id)));

        let pots = LocalPotCatalog::new(&config.home);
        // Ensure a default pot exists if catalog is completely empty so first-run works immediately.
        let unreadable = |e: LocalStateError| format!("failed to read the pots: {e}");
        if pots.list_pots().map_err(unreadable)?.is_empty() {
            pots.create("default", true)
                .map_err(|e| format!("failed to create the default pot: {e}"))?;
        }
        let known = pots.list_pots().map_err(unreadable)?;

        let ledger = config.ledger.filter(|stream| {
            let is_there = known
                .iter()
                .any(|pot| pot.pot_id == stream.pot && !pot.archived);
            if !is_there {
                log!("potpie-daemon does not follow a ledger: LEDGER_POT_ID names no pot");
            }
            is_there
        });

        let live = known.iter().filter(|pot| !pot.archived);
        let live: Vec<_> = live
            .map(|pot| engine.pot(pot.pot_id.as_str().into(), "daemon"))
            .collect();
        for pot in &live {
            pot.take_over_vectors()
                .map_err(|e| format!("failed to prepare the vectors: {e}"))?;
        }

        let shutdown_signal = Arc::new(ShutdownSignal::new());

        // Bind UI listener first so its actual port is known for HostIdentity and same-origin guard.
        let ui_listener = TcpListener::bind(config.ui_addr)
            .await
            .map_err(|e| format!("failed to bind UI listener on {}: {e}", config.ui_addr))?;
        let ui_bound_addr = ui_listener
            .local_addr()
            .map_err(|e| format!("failed to read UI local_addr: {e}"))?;
        let ui_url = format!("http://127.0.0.1:{}/ui", ui_bound_addr.port());

        let identity = HostIdentity {
            host_id: instance_id.clone(),
            pid: std::process::id(),
            version: Some(env!("CARGO_PKG_VERSION").to_string()),
            build: None,
            backend_profile: "lmdb".to_string(),
            ui_url: ui_url.clone(),
        };

        let endpoint = Arc::new(OperationEndpoint::new(
            engine.clone(),
            pots.clone(),
            identity,
            &token,
            CompatibilityPolicy::per_boot(&instance_id),
            Arc::clone(&shutdown_signal),
        ));

        // Start UI HTTP server.
        let ui_auth = Arc::new(UiAuth::new(&token));
        let ui_router = build_ui_router(UiState {
            endpoint: Arc::clone(&endpoint),
            auth: ui_auth,
            bound_port: ui_bound_addr.port(),
            dist_dir: config.ui_dist_dir.clone(),
        });
        let (ui_stop_tx, ui_stop_rx) = oneshot::channel::<()>();
        let ui_task = tokio::spawn(async move {
            let _ = axum::serve(ui_listener, ui_router)
                .with_graceful_shutdown(async move {
                    let _ = ui_stop_rx.await;
                })
                .await;
        });

        // Start operations server (`POST /v1/operations`) on UDS or TCP.
        let ops_router = Router::new()
            .route("/v1/operations", post(handle_operations))
            .layer(DefaultBodyLimit::max(endpoint.max_request_bytes()))
            .with_state(Arc::clone(&endpoint));
        let (ops_stop_tx, ops_stop_rx) = oneshot::channel::<()>();

        let (transport, uds_path, ops_task) = if let Some(tcp_addr) = config.tcp_addr {
            let tcp_listener = TcpListener::bind(tcp_addr)
                .await
                .map_err(|e| format!("failed to bind operations TCP on {tcp_addr}: {e}"))?;
            let bound = tcp_listener
                .local_addr()
                .map_err(|e| format!("failed to get ops local_addr: {e}"))?;
            let task = tokio::spawn(async move {
                let _ = axum::serve(tcp_listener, ops_router)
                    .with_graceful_shutdown(async move {
                        let _ = ops_stop_rx.await;
                    })
                    .await;
            });
            (
                DiscoveryTransport {
                    kind: "tcp".to_string(),
                    address: bound.ip().to_string(),
                    port: Some(bound.port()),
                },
                None,
                task,
            )
        } else {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let sock_path = select_uds_path(&config.home);
                if let Some(parent) = sock_path.parent() {
                    private_folder(parent, &config.home)
                        .map_err(|e| format!("failed to prepare the socket's folder: {e}"))?;
                }
                if sock_path.exists() {
                    let _ = std::fs::remove_file(&sock_path);
                }
                let uds_listener = tokio::net::UnixListener::bind(&sock_path)
                    .map_err(|e| format!("failed to bind UDS at {}: {e}", sock_path.display()))?;
                let _ =
                    std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600));
                let task = tokio::spawn(serve_uds(uds_listener, ops_router, ops_stop_rx));
                (
                    DiscoveryTransport {
                        kind: "uds".to_string(),
                        address: sock_path.to_string_lossy().into_owned(),
                        port: None,
                    },
                    Some(sock_path),
                    task,
                )
            }
            #[cfg(not(unix))]
            {
                let tcp_listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
                    .await
                    .map_err(|e| format!("failed to bind loopback TCP: {e}"))?;
                let bound = tcp_listener
                    .local_addr()
                    .map_err(|e| format!("failed to get local_addr: {e}"))?;
                let task = tokio::spawn(async move {
                    let _ = axum::serve(tcp_listener, ops_router)
                        .with_graceful_shutdown(async move {
                            let _ = ops_stop_rx.await;
                        })
                        .await;
                });
                (
                    DiscoveryTransport {
                        kind: "tcp".to_string(),
                        address: bound.ip().to_string(),
                        port: Some(bound.port()),
                    },
                    None,
                    task,
                )
            }
        };

        engine.coordinator().set_ready();
        clear_archived(&engine, &pots).await;

        let discovery = DaemonDiscovery::new(
            &config.home,
            instance_id.clone(),
            std::process::id(),
            transport,
        );
        write_daemon_records(&config.home, &discovery, &token)
            .map_err(|e| format!("failed to write daemon records: {e}"))?;

        let following = ledger.map(|stream| {
            let pot = pots.open(&engine, stream.pot.as_str().into(), "ledger");
            Following::start(config.home.clone(), stream, pot)
        });

        let (stop_embedding, stop) = oneshot::channel();
        for pot in live {
            waiting.add(Batch::Claims(pot.pot_id().clone()));
            waiting.add(Batch::Passages(pot.pot_id().clone()));
        }
        let embedding = tokio::spawn(waiting.run(engine.clone(), stop));

        Ok(Self {
            instance_id,
            home: config.home,
            discovery,
            token,
            ui_url,
            ui_addr: ui_bound_addr,
            shutdown_signal,
            engine,
            ops_stop: Some(ops_stop_tx),
            ui_stop: Some(ui_stop_tx),
            ops_task,
            ui_task,
            uds_path,
            following,
            stop_embedding,
            embedding,
            _in_use: in_use,
        })
    }

    /// Wait until `daemon.shutdown` or an external stop signal triggers shutdown,
    /// then drain all in-flight operations and remove owned discovery/socket files.
    pub async fn wait_and_shutdown(self) {
        self.shutdown_signal.wait().await;
        self.shutdown().await;
    }

    /// Trigger graceful drain (`OperationCoordinator::drain_and_stop`), stop
    /// HTTP/UDS listeners, and clean up owned daemon records.
    pub async fn shutdown(mut self) {
        if let Some(following) = self.following.take() {
            following.stop().await;
        }
        // Finish only the current batch. The next startup finds every mark
        // left behind, including those of writes still in flight (IDX-9).
        let _ = self.stop_embedding.send(());
        self.engine.coordinator().drain_and_stop().await;
        let _ = self.embedding.await;
        if let Some(tx) = self.ops_stop.take() {
            let _ = tx.send(());
        }
        if let Some(tx) = self.ui_stop.take() {
            let _ = tx.send(());
        }
        let _ = self.ops_task.await;
        let _ = self.ui_task.await;
        if let Some(ref sock) = self.uds_path {
            let _ = std::fs::remove_file(sock);
        }
        remove_daemon_records(&self.home, &self.instance_id);
    }
}

/// Ends what an archiving that stopped halfway left (`SEL-7`).
async fn clear_archived(engine: &Engine, pots: &LocalPotCatalog) {
    for id in pots.uncleared().unwrap_or_default() {
        let pot = engine.pot(id.as_str().into(), "daemon");
        let reset = pot.call(Payload::ResetContext(Default::default())).await;
        let done = match reset {
            Ok(OperationResult::ResetContext(done)) if done.reset => pots.cleared(&id),
            Ok(_) => continue,
            Err(error) => {
                let why = error.message;
                log!("potpie-daemon could not clear the archived pot {id}: {why}");
                continue;
            }
        };
        if let Err(error) = done {
            log!("potpie-daemon could not note that the pot {id} is clear: {error}");
        }
    }
}

/// ONNX serializes inference, but its mutex lets a drain take the session
/// repeatedly ahead of a waiting search. Admit small chunks in FIFO order.
/// Both operations and the worker run inference on blocking threads.
struct SharedSession {
    model: Arc<dyn Embedder>,
    turn: tokio::sync::Mutex<()>,
}

impl Embedder for SharedSession {
    fn embedder_id(&self) -> &str {
        self.model.embedder_id()
    }

    fn dimensions(&self) -> usize {
        self.model.dimensions()
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, StoreError> {
        let _turn = self.turn.blocking_lock();
        self.model.embed(text)
    }

    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, StoreError> {
        let mut vectors = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(4) {
            let _turn = self.turn.blocking_lock();
            vectors.extend(self.model.embed_batch(chunk)?);
        }
        Ok(vectors)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Batch {
    Claims(PotId),
    Passages(PotId),
}

/// The claims themselves wait in the store (IDX-1). A burst of commits needs
/// only one wake per pot, even while an earlier batch of that pot runs.
#[derive(Default)]
struct Waiting {
    batches: Mutex<BTreeSet<Batch>>,
    ready: Notify,
}

impl Waiting {
    fn add(&self, batch: Batch) {
        if self.batches.lock().unwrap().insert(batch) {
            self.ready.notify_one();
        }
    }

    async fn run(self: Arc<Self>, engine: Engine, mut stop: oneshot::Receiver<()>) {
        let Some(worker) = engine.stores().embedder.clone() else {
            return;
        };
        loop {
            tokio::select! {
                _ = &mut stop => return,
                _ = self.ready.notified() => {}
            }
            // Take a round before doing any work. A commit racing the last
            // batch schedules the next round, and a busy pot cannot starve others.
            let round = std::mem::take(&mut *self.batches.lock().unwrap());
            for batch in round {
                if !matches!(stop.try_recv(), Err(oneshot::error::TryRecvError::Empty)) {
                    return;
                }
                let engine = engine.clone();
                let embedder = worker.clone();
                let work = batch.clone();
                let result = tokio::task::spawn_blocking(move || {
                    let stores = engine.stores();
                    match work {
                        Batch::Claims(id) => stores.graph.embed_claims(&id, &*embedder, 256),
                        Batch::Passages(id) => match &stores.resources {
                            Some(docs) => docs.embed_pending(&id, &*embedder, 32),
                            None => Ok((0, 0)),
                        },
                    }
                })
                .await;
                match result {
                    Ok(Ok((done, left))) if done > 0 && left > 0 => self.add(batch),
                    Ok(Ok(_)) => {}
                    Ok(Err(error)) => log!("potpie-daemon left {batch:?} pending: {error}"),
                    Err(error) => log!("potpie-daemon could not run {batch:?}: {error}"),
                }
            }
        }
    }
}

async fn handle_operations(
    State(endpoint): State<Arc<OperationEndpoint>>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let mut lower_headers = BTreeMap::new();
    for (k, v) in &headers {
        if let Ok(val) = v.to_str() {
            lower_headers.insert(k.as_str().to_ascii_lowercase(), val.to_string());
        }
    }
    let resp = match body {
        Ok(body) => endpoint.handle(&body, &lower_headers).await,
        Err(cut) if cut.status() == StatusCode::PAYLOAD_TOO_LARGE => endpoint.refuse_too_large(),
        Err(cut) => return cut.into_response(),
    };
    let status = StatusCode::from_u16(resp.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let mut builder = Response::builder().status(status);
    for (k, v) in resp.headers {
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(&v),
        ) {
            builder = builder.header(hn, hv);
        }
    }
    builder
        .body(axum::body::Body::from(resp.body))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

#[cfg(unix)]
async fn serve_uds(
    listener: tokio::net::UnixListener,
    router: Router,
    mut stop_rx: oneshot::Receiver<()>,
) {
    loop {
        tokio::select! {
            _ = &mut stop_rx => break,
            accept_res = listener.accept() => {
                let Ok((stream, _)) = accept_res else {
                    continue;
                };
                let svc_router = router.clone();
                tokio::spawn(async move {
                    let io = TokioIo::new(stream);
                    let hyper_svc = service_fn(move |req: hyper::Request<hyper::body::Incoming>| {
                        let mut r = svc_router.clone();
                        async move {
                            let (parts, body) = req.into_parts();
                            let axum_req = axum::http::Request::from_parts(parts, axum::body::Body::new(body));
                            r.call(axum_req).await
                        }
                    });
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(io, hyper_svc)
                        .await;
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::{BodyExt, Full};
    use hyper::Request;
    use potpie_core::protocol::{CATALOG_FINGERPRINT, PROTOCOL_VERSION};
    use tempfile::tempdir;

    async fn http_tcp(
        addr: SocketAddr,
        method: &str,
        uri: &str,
        host_header: &str,
        extra_headers: &[(&str, &str)],
        body: Vec<u8>,
    ) -> (u16, HeaderMap, Vec<u8>) {
        let stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let io = TokioIo::new(stream);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await.unwrap();
        tokio::spawn(async move {
            let _ = conn.await;
        });

        let mut builder = Request::builder()
            .method(method)
            .uri(uri)
            .header("host", host_header);
        for (k, v) in extra_headers {
            builder = builder.header(*k, *v);
        }
        let req = builder.body(Full::new(Bytes::from(body))).unwrap();
        let resp = sender.send_request(req).await.unwrap();
        let status = resp.status().as_u16();
        let headers = resp.headers().clone();
        let bytes = resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec();
        (status, headers, bytes)
    }

    #[cfg(unix)]
    async fn http_uds(
        sock: &std::path::Path,
        token: &str,
        body: serde_json::Value,
    ) -> (u16, serde_json::Value) {
        let stream = tokio::net::UnixStream::connect(sock).await.unwrap();
        let io = TokioIo::new(stream);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await.unwrap();
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let req = Request::builder()
            .method("POST")
            .uri("/v1/operations")
            .header("host", "localhost")
            .header("content-type", "application/json")
            .header("authorization", format!("Bearer {token}"))
            .body(Full::new(Bytes::from(serde_json::to_vec(&body).unwrap())))
            .unwrap();
        let resp = sender.send_request(req).await.unwrap();
        let status = resp.status().as_u16();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    #[tokio::test]
    async fn daemon_uds_roundtrip_and_ui_security_and_handoff() {
        let dir = tempdir().unwrap();
        let daemon = RunningDaemon::start(DaemonConfig::for_home(dir.path()))
            .await
            .unwrap();
        let ui_addr = daemon.ui_addr;
        let token = daemon.token.clone();

        // 1. UDS handshake + record + search.
        #[cfg(unix)]
        {
            let sock = PathBuf::from(&daemon.discovery.transport.address);
            let (st, hs) = http_uds(
                &sock,
                &token,
                serde_json::json!({
                    "protocol_version": PROTOCOL_VERSION,
                    "request_id": "hs-1",
                    "operation": "daemon.handshake",
                    "payload": {
                        "client_protocol_min": PROTOCOL_VERSION,
                        "client_protocol_max": PROTOCOL_VERSION,
                        "expected_instance_id": null,
                        "client_operation_catalog_fingerprint": CATALOG_FINGERPRINT
                    }
                }),
            )
            .await;
            assert_eq!(st, 200);
            let ticket = hs["outcome"]["value"]["compatibility_ticket"]
                .as_str()
                .unwrap()
                .to_string();

            let (st, rec) = http_uds(
                &sock,
                &token,
                serde_json::json!({
                    "protocol_version": PROTOCOL_VERSION,
                    "request_id": "rec-1",
                    "operation": "mutate",
                    "selector": { "kind": "active", "value": null },
                    "payload": { "mutation": {
                        "op": "link_entities",
                        "subject": "service:gateway",
                        "predicate": "DEPENDS_ON",
                        "object": "service:auth",
                        "description": "gateway authenticates requests through auth service"
                    } },
                    "compatibility_ticket": ticket
                }),
            )
            .await;
            assert_eq!(st, 200, "rec: {rec}");
            assert_eq!(rec["outcome"]["value"]["status"], "applied");
        }

        // 2. UI DNS rebinding guard blocks non-loopback Host header (403).
        let (st, _, _) = http_tcp(
            ui_addr,
            "GET",
            "/ui/api/pots",
            "evil.example:8080",
            &[("authorization", &format!("Bearer {token}"))],
            vec![],
        )
        .await;
        assert_eq!(st, 403);

        // 3. UI same-origin check blocks foreign Origin (403).
        let host = format!("127.0.0.1:{}", ui_addr.port());
        let (st, _, _) = http_tcp(
            ui_addr,
            "GET",
            "/ui/api/pots",
            &host,
            &[
                ("authorization", &format!("Bearer {token}")),
                ("origin", "http://evil.example"),
            ],
            vec![],
        )
        .await;
        assert_eq!(st, 403);

        // 4. UI unauthenticated request returns 401.
        let (st, _, _) = http_tcp(ui_addr, "GET", "/ui/api/pots", &host, &[], vec![]).await;
        assert_eq!(st, 401);

        // 5. Handoff mint -> single-use redemption -> HttpOnly cookie unlocks /ui/api/graph.
        let (st, _, body) = http_tcp(
            ui_addr,
            "POST",
            "/ui/api/handoff",
            &host,
            &[("authorization", &format!("Bearer {token}"))],
            vec![],
        )
        .await;
        assert_eq!(st, 200);
        let handoff: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let code = handoff["code"].as_str().unwrap();

        // The page goes on with the pot that the address names.
        let asked = format!("/ui?host=local&pot=a%26b&k={code}");
        let (st, hdrs, _) = http_tcp(ui_addr, "GET", &asked, &host, &[], vec![]).await;
        assert_eq!(st, 303);
        assert_eq!(hdrs["location"], "/ui?host=local&pot=a%26b");
        let set_cookie = hdrs
            .get("set-cookie")
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        assert!(set_cookie.contains("HttpOnly"));
        assert!(set_cookie.contains("SameSite=Strict"));
        let cookie_pair = set_cookie.split(';').next().unwrap();

        // Second redemption of same single-use code fails with 401.
        let (st, _, _) =
            http_tcp(ui_addr, "GET", &format!("/ui?k={code}"), &host, &[], vec![]).await;
        assert_eq!(st, 401);

        // Session cookie accesses /ui/api/graph and sees the recorded edge.
        let (st, _, body) = http_tcp(
            ui_addr,
            "GET",
            "/ui/api/graph",
            &host,
            &[("cookie", cookie_pair)],
            vec![],
        )
        .await;
        assert_eq!(st, 200);
        let graph: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(graph["edges"].as_array().unwrap().len(), 1);
        assert_eq!(graph["edges"][0]["predicate"], "DEPENDS_ON");

        // Older pages still get every count. The picker asks for names first
        // and gets the chosen pot's active count with its status.
        let (st, _, body) = http_tcp(
            ui_addr,
            "GET",
            "/ui/api/pots",
            &host,
            &[("cookie", cookie_pair)],
            vec![],
        )
        .await;
        assert_eq!(st, 200);
        let pots: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(pots["pots"][0]["counts"]["claims"], 1, "{pots}");
        assert_eq!(pots["counts_complete"], true);

        let (st, _, body) = http_tcp(
            ui_addr,
            "GET",
            "/ui/api/status?with_active_count=true",
            &host,
            &[("cookie", cookie_pair)],
            vec![],
        )
        .await;
        assert_eq!(st, 200);
        let status: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(status["active_claim_count"], 1);

        // Graceful shutdown cleans up discovery.json and credential.
        daemon.shutdown().await;
        assert!(!dir.path().join("discovery.json").exists());
        assert!(!dir.path().join("daemon.credential").exists());
    }

    #[tokio::test]
    async fn embedding_follows_new_pots_and_recovers_missed_wakes() {
        let dir = tempdir().unwrap();
        let start = || RunningDaemon::start(DaemonConfig::for_home(dir.path()));
        let daemon = start().await.unwrap();
        let (new, _) = LocalPotCatalog::new(dir.path())
            .create("new", true)
            .unwrap();
        let id = PotId::from(new.pot_id.as_str());
        let record = |engine: &Engine, summary: &str| {
            let pot = engine.pot(id.clone(), "test");
            let note = serde_json::json!({
                "record_type": "preference", "summary": summary,
                "details": {"policy_kind": "tooling", "prescription": summary},
            });
            async move {
                pot.record(serde_json::from_value(note).unwrap())
                    .await
                    .unwrap()
            }
        };
        let caught_up = |engine: &Engine| {
            let pot = engine.pot(id.clone(), "test");
            tokio::time::timeout(std::time::Duration::from_secs(10), async move {
                while pot.status().await.unwrap().detail.is_some() {
                    tokio::task::yield_now().await;
                }
            })
        };
        assert!(record(&daemon.engine, "use uv").await.accepted);
        caught_up(&daemon.engine).await.unwrap();
        // Simulate losing the notification after the commit (IDX-9).
        let silent = daemon.engine.clone().defer_embeddings(|_| {});
        assert!(record(&silent, "use ruff").await.accepted);
        assert!(silent.stores().graph.pending_claim_count(&id).unwrap() > 0);
        drop(silent);
        daemon.shutdown().await;
        let daemon = start().await.unwrap();
        caught_up(&daemon.engine).await.unwrap();
        daemon.shutdown().await;
    }

    #[tokio::test]
    async fn the_pot_list_does_not_show_an_unread_pot_as_empty() {
        let dir = tempdir().unwrap();
        let daemon = RunningDaemon::start(DaemonConfig::for_home(dir.path()))
            .await
            .unwrap();
        let pots = LocalPotCatalog::new(dir.path());
        let (empty, _) = pots.create("empty", true).unwrap();
        let (unread, _) = pots.create("unread", false).unwrap();
        // The store can't open a pot when a file is in the place of its folder.
        let graphs = crate::runtime::upgrade::stores_folder(dir.path())
            .unwrap()
            .join("graphs");
        let folder = potpie_core::identity::pot_dir_name(&unread.pot_id);
        std::fs::write(graphs.join(folder), "").unwrap();

        let (status, _, body) = http_tcp(
            daemon.ui_addr,
            "GET",
            "/ui/api/pots?names_only=true",
            &daemon.ui_addr.to_string(),
            &[("authorization", &format!("Bearer {}", daemon.token))],
            vec![],
        )
        .await;
        assert_eq!(status, 200);
        let names: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let rows = names["pots"].as_array().unwrap();
        assert!(rows.iter().any(|p| p["name"] == "empty"));
        assert!(rows.iter().any(|p| p["name"] == "unread"));
        assert_eq!(names["active"]["id"], empty.pot_id);
        assert!(rows.iter().all(|p| p.get("counts").is_none()));
        assert_eq!(names["counts_complete"], false);
        assert!(!graphs
            .join(potpie_core::identity::pot_dir_name(&empty.pot_id))
            .exists());

        let (status, _, body) = http_tcp(
            daemon.ui_addr,
            "GET",
            "/ui/api/pots",
            &daemon.ui_addr.to_string(),
            &[("authorization", &format!("Bearer {}", daemon.token))],
            vec![],
        )
        .await;
        assert_eq!(status, 200);
        let listed: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let row = |name: &str| {
            let rows = listed["pots"].as_array().unwrap();
            rows.iter().find(|row| row["name"] == name).unwrap()
        };
        assert_eq!(row("empty")["counts"]["claims"], 0, "{listed}");
        assert!(row("unread").get("counts").is_none(), "{listed}");
        assert_eq!(listed["counts_complete"], false);
        daemon.shutdown().await;
    }

    #[tokio::test]
    async fn a_daemon_starts_only_with_state_that_it_can_read() {
        let start = |home: &std::path::Path| RunningDaemon::start(DaemonConfig::for_home(home));
        for file in ["pots.json", "config.json"] {
            let dir = tempdir().unwrap();
            start(dir.path()).await.unwrap().shutdown().await;
            std::fs::write(dir.path().join(file), "{").unwrap();
            let refused = start(dir.path()).await.err().unwrap();
            assert!(refused.contains(file), "{refused}");
            assert!(!dir.path().join("discovery.json").exists());
        }
    }

    #[tokio::test]
    async fn a_daemon_listens_only_on_this_machine() {
        let dir = tempdir().unwrap();
        let open = SocketAddr::from(([0, 0, 0, 0], 0));
        let mut config = DaemonConfig::for_home(dir.path());
        config.tcp_addr = Some(open);
        assert!(RunningDaemon::start(config).await.is_err());
        let mut config = DaemonConfig::for_home(dir.path());
        config.ui_addr = open;
        assert!(RunningDaemon::start(config).await.is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn the_socket_takes_what_the_protocol_allows() {
        let dir = tempdir().unwrap();
        let daemon = RunningDaemon::start(DaemonConfig::for_home(dir.path()))
            .await
            .unwrap();
        let sock = PathBuf::from(&daemon.discovery.transport.address);
        // The quotes of the JSON string count too.
        let text = |bytes: usize| "x".repeat(bytes - 2).into();
        let limit = 64 << 20;
        let (status, read) = http_uds(&sock, &daemon.token, text(limit)).await;
        assert_eq!(status, 400);
        assert_ne!(read["outcome"]["error"]["code"], "request_too_large");
        let (status, refused) = http_uds(&sock, &daemon.token, text(limit + 1)).await;
        assert_eq!(status, 413);
        assert_eq!(refused["outcome"]["error"]["code"], "request_too_large");
        daemon.shutdown().await;
    }

    /// SEL-7: the archiving stopped after the pot was retired.
    #[tokio::test]
    async fn a_daemon_clears_a_pot_whose_archiving_stopped() {
        let dir = tempdir().unwrap();
        let pots = LocalPotCatalog::new(dir.path());
        let (pot, _) = pots.create("shop", true).unwrap();
        let start = || RunningDaemon::start(DaemonConfig::for_home(dir.path()));
        let counts = |daemon: &RunningDaemon| {
            let pot = daemon.engine.pot(pot.pot_id.as_str().into(), "test");
            async move { pot.status().await.unwrap().counts["claims"] }
        };
        let daemon = start().await.unwrap();
        let note = serde_json::json!({
            "record_type": "preference", "summary": "use uv for Python",
            "details": { "policy_kind": "tooling", "prescription": "use uv for Python" },
        });
        let writer = pots.open(&daemon.engine, pot.pot_id.as_str().into(), "test");
        let record = || writer.record(serde_json::from_value(note.clone()).unwrap());
        record().await.unwrap();
        pots.archive("shop").unwrap();
        // This caller chose the pot while it was live.
        assert_eq!(record().await.unwrap_err().code, "pot_archived");
        assert!(counts(&daemon).await > 0);
        drop(writer);
        daemon.shutdown().await;

        let daemon = start().await.unwrap();
        assert_eq!(counts(&daemon).await, 0);
        assert!(pots.uncleared().unwrap().is_empty());
        daemon.shutdown().await;
    }

    #[tokio::test]
    async fn a_daemon_follows_its_ledger_and_stops_while_the_ledger_hangs() {
        let merge = serde_json::json!({
            "event_id": "github:6:pr:7:merge", "source_id": "github:6", "provider": "github",
            "kind": "pr.merged", "occurred_at": "2026-01-01T10:00:00+00:00",
            "payload": {
                "repository": "example/pay", "number": 42, "pr_id": 7,
                "citation": "https://github.com/example/pay/pull/42",
            },
        });
        let page = serde_json::json!({
            "events": [merge], "next_cursor": "1", "has_more": true,
        });
        // It answers the first request, and none after that.
        let asked = Arc::new(tokio::sync::Semaphore::new(0));
        let count = Arc::clone(&asked);
        let ledger = Router::new().fallback(move || {
            let (page, count) = (page.clone(), Arc::clone(&count));
            async move {
                count.add_permits(1);
                if count.available_permits() > 1 {
                    std::future::pending::<()>().await;
                }
                axum::Json(page)
            }
        });
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, ledger).await });

        let dir = tempdir().unwrap();
        let (pot, _) = LocalPotCatalog::new(dir.path())
            .create("pot", true)
            .unwrap();
        let mut config = DaemonConfig::for_home(dir.path());
        config.ledger = Some(Stream {
            endpoint,
            token: "secret".to_owned(),
            source: "github:6".to_owned(),
            feed: pot.pot_id.clone(),
            pot: pot.pot_id.clone(),
        });
        let daemon = RunningDaemon::start(config).await.unwrap();
        let engine = daemon.engine.clone();
        // The second request comes after the first page is in the pot.
        let second = asked.acquire_many(2);
        let limit = std::time::Duration::from_secs(10);
        drop(tokio::time::timeout(limit, second).await.unwrap().unwrap());
        let status = engine.pot(pot.pot_id.as_str().into(), "test");
        assert_eq!(status.status().await.unwrap().counts["claims"], 1);
        tokio::time::timeout(limit, daemon.shutdown())
            .await
            .expect("the daemon waits for a ledger that hangs");
    }
}
