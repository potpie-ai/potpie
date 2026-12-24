//! Loopback `/ui` and `/ui/api/*` surface matching `potpie/daemon/http/ui/{auth,router,commits}.py`.
//!
//! Security defenses (identical to Python daemon):
//! - `loopback_host_guard`: rejects any request whose `Host` header is not in
//!   `{127.0.0.1, ::1, localhost}` (DNS rebinding defense -> 403).
//! - `require_same_origin`: rejects any `Origin` or `Referer` whose host is not
//!   loopback or whose port != the actual bound UI socket port (-> 403).
//! - `UiAuth`: accepts either `Authorization: Bearer <daemon_token>` (constant-time)
//!   or a per-daemon `HttpOnly; SameSite=Strict; Path=/ui` session cookie obtained
//!   via `POST /ui/api/handoff` (bearer-only) and redeemed once on `GET /ui?k=<code>`.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{Query, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Redirect, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use potpie_core::identity::entity_key_prefix;
use potpie_core::inspection::{Overview, Walk};
use potpie_core::journal::RestoreMode;
use potpie_core::ontology::EntityLabel;
use potpie_protocol::requests::{
    CatalogRequest, CommitShowRequest, CommitsRequest, DataPlaneStatusRequest, HistoryRequest,
    JournalStatusRequest, ReadRequest, RevertPreviewRequest, RollbackPreviewRequest,
    SearchEntitiesRequest,
};
use potpie_protocol::{BoundaryError, OperationResult, Payload};
use potpie_runtime::config::{LocalPotCatalog, LocalStateError};
use potpie_runtime::endpoint::{constant_time_eq, OperationEndpoint};
use potpie_runtime::service::now_utc_micros;
use potpie_runtime::view::document;
use potpie_store_api::{
    ClaimQuery, Embedder, GraphAnalytics, GraphInspection, GraphJournal, GraphMutationDoor,
    GraphSnapshot, PlanStore, PotId, VectorIndex,
};
use serde::Deserialize;

pub const HANDOFF_TTL: Duration = Duration::from_secs(120);
pub const SESSION_TTL: Duration = Duration::from_secs(12 * 60 * 60);

const DENIED_MSG: &str = "unauthorized: the graph explorer needs a session -- run 'potpie ui' to open it again, or send the daemon token as a bearer token";

/// In-memory per-daemon UI credential & handoff manager.
pub struct UiAuth {
    expected_bearer: String,
    cookie_name: String,
    inner: Mutex<UiAuthTables>,
}

#[derive(Default)]
struct UiAuthTables {
    codes: BTreeMap<String, Instant>,
    sessions: BTreeMap<String, Instant>,
}

impl UiAuth {
    pub fn new(daemon_token: &str) -> Self {
        let suffix = &uuid::Uuid::new_v4().simple().to_string()[..16];
        Self {
            expected_bearer: format!("Bearer {daemon_token}"),
            cookie_name: format!("potpie_ui_session_{suffix}"),
            inner: Mutex::new(UiAuthTables::default()),
        }
    }

    pub fn cookie_name(&self) -> &str {
        &self.cookie_name
    }

    pub fn has_bearer(&self, headers: &HeaderMap) -> bool {
        let Some(val) = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
        else {
            return false;
        };
        constant_time_eq(val.as_bytes(), self.expected_bearer.as_bytes())
    }

    pub fn has_session(&self, headers: &HeaderMap) -> bool {
        let Some(cookie_hdr) = headers.get(header::COOKIE).and_then(|v| v.to_str().ok()) else {
            return false;
        };
        let mut supplied: Option<&str> = None;
        for part in cookie_hdr.split(';') {
            let trimmed = part.trim();
            if let Some((k, v)) = trimmed.split_once('=') {
                if k.trim() == self.cookie_name {
                    supplied = Some(v.trim());
                    break;
                }
            }
        }
        let Some(token) = supplied else {
            return false;
        };
        if token.is_empty() {
            return false;
        }
        let now = Instant::now();
        let Ok(mut guard) = self.inner.lock() else {
            return false;
        };
        guard.sessions.retain(|_, exp| *exp > now);
        // Scan all active sessions in constant time per key so dict timing cannot leak prefixes.
        let mut matched = false;
        for known in guard.sessions.keys() {
            if constant_time_eq(known.as_bytes(), token.as_bytes()) {
                matched = true;
            }
        }
        matched
    }

    pub fn mint_code(&self) -> (String, u64) {
        let code = format!(
            "{}{}",
            uuid::Uuid::new_v4().simple(),
            uuid::Uuid::new_v4().simple()
        );
        let now = Instant::now();
        if let Ok(mut guard) = self.inner.lock() {
            guard.codes.retain(|_, exp| *exp > now);
            guard.codes.insert(code.clone(), now + HANDOFF_TTL);
        }
        (code, HANDOFF_TTL.as_secs())
    }

    pub fn redeem_code(&self, code: &str) -> Option<String> {
        let now = Instant::now();
        let mut guard = self.inner.lock().ok()?;
        guard.codes.retain(|_, exp| *exp > now);
        let expiry = guard.codes.remove(code)?;
        if expiry <= now {
            return None;
        }
        let session = format!(
            "{}{}",
            uuid::Uuid::new_v4().simple(),
            uuid::Uuid::new_v4().simple()
        );
        guard.sessions.retain(|_, exp| *exp > now);
        guard.sessions.insert(session.clone(), now + SESSION_TTL);
        Some(session)
    }

    pub fn session_cookie_header(&self, session: &str) -> String {
        format!(
            "{}={session}; Max-Age={}; HttpOnly; SameSite=Strict; Path=/ui",
            self.cookie_name,
            SESSION_TTL.as_secs()
        )
    }
}

/// Validates that a `Host` header value refers strictly to loopback.
pub fn is_loopback_host(host: Option<&str>) -> bool {
    let Some(raw) = host else {
        return false;
    };
    let raw = raw.trim();
    if raw.is_empty() {
        return false;
    }
    let hostname = if let Some(rest) = raw.strip_prefix('[') {
        let Some((addr, after)) = rest.split_once(']') else {
            return false;
        };
        if !after.is_empty() {
            let Some(port_str) = after.strip_prefix(':') else {
                return false;
            };
            if port_str.parse::<u16>().is_err() {
                return false;
            }
        }
        addr
    } else if let Some((h, port_str)) = raw.rsplit_once(':') {
        if port_str.parse::<u16>().is_err() {
            return false;
        }
        h
    } else {
        raw
    };
    matches!(
        hostname.to_ascii_lowercase().as_str(),
        "127.0.0.1" | "::1" | "localhost"
    )
}

fn check_same_origin(headers: &HeaderMap, bound_port: u16) -> Result<(), Response> {
    let origin = headers
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
        .or_else(|| {
            headers
                .get(header::REFERER)
                .and_then(|v| v.to_str().ok())
                .and_then(|r| {
                    let (scheme, rest) = r.split_once("://")?;
                    let authority = rest.split('/').next()?;
                    if authority.is_empty() {
                        None
                    } else {
                        Some(format!("{scheme}://{authority}"))
                    }
                })
        });

    let Some(stated) = origin else {
        return Ok(());
    };
    let trimmed = stated.trim_end_matches('/');
    let Some((scheme, authority)) = trimmed.split_once("://") else {
        return Err(json_error(
            StatusCode::FORBIDDEN,
            format!("cross-origin request refused (origin {stated})"),
        ));
    };
    if !is_loopback_host(Some(authority)) {
        return Err(json_error(
            StatusCode::FORBIDDEN,
            format!("cross-origin request refused (origin {stated})"),
        ));
    }
    let port = parse_authority_port(scheme, authority);
    if port != Some(bound_port) {
        return Err(json_error(
            StatusCode::FORBIDDEN,
            format!("cross-origin request refused (origin {stated})"),
        ));
    }
    Ok(())
}

fn parse_authority_port(scheme: &str, authority: &str) -> Option<u16> {
    if let Some(rest) = authority.strip_prefix('[') {
        let (_, after) = rest.split_once(']')?;
        if let Some(port_str) = after.strip_prefix(':') {
            return port_str.parse::<u16>().ok();
        }
    } else if let Some((_, port_str)) = authority.rsplit_once(':') {
        return port_str.parse::<u16>().ok();
    }
    match scheme.to_ascii_lowercase().as_str() {
        "http" => Some(80),
        "https" => Some(443),
        _ => None,
    }
}

pub struct UiState<G, P, V, E> {
    pub endpoint: Arc<OperationEndpoint<G, P, V, E>>,
    pub auth: Arc<UiAuth>,
    pub bound_port: u16,
    pub dist_dir: Option<PathBuf>,
}

impl<G, P, V, E> Clone for UiState<G, P, V, E> {
    fn clone(&self) -> Self {
        Self {
            endpoint: Arc::clone(&self.endpoint),
            auth: Arc::clone(&self.auth),
            bound_port: self.bound_port,
            dist_dir: self.dist_dir.clone(),
        }
    }
}

pub fn build_ui_router<G, P, V, E>(state: UiState<G, P, V, E>) -> Router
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
    let api_router = Router::new()
        .route("/handoff", post(ui_handoff::<G, P, V, E>))
        .route("/pots", get(ui_pots::<G, P, V, E>))
        .route("/status", get(ui_status::<G, P, V, E>))
        .route("/catalog", get(ui_catalog::<G, P, V, E>))
        .route("/search", get(ui_search::<G, P, V, E>))
        .route("/graph", get(ui_graph::<G, P, V, E>))
        .route("/neighborhood", get(ui_neighborhood::<G, P, V, E>))
        .route("/read", get(ui_read::<G, P, V, E>))
        .route("/commits", get(ui_commits::<G, P, V, E>))
        .route("/commit", get(ui_commit_show::<G, P, V, E>))
        .route("/journal", get(ui_journal::<G, P, V, E>))
        .route("/mutation-history", get(ui_mutation_history::<G, P, V, E>))
        .route("/rollback/preview", post(ui_rollback_preview::<G, P, V, E>))
        .route("/telemetry/session", post(ui_telemetry_session))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            require_api_auth_and_origin::<G, P, V, E>,
        ));

    Router::new()
        .route("/", get(|| async { Redirect::temporary("/ui") }))
        .route("/ui", get(ui_shell::<G, P, V, E>))
        .route("/ui/", get(ui_shell::<G, P, V, E>))
        .route("/ui/assets/{*path}", get(ui_asset::<G, P, V, E>))
        .nest("/ui/api", api_router)
        .layer(middleware::from_fn(loopback_host_guard))
        .with_state(state)
}

async fn loopback_host_guard(req: Request, next: Next) -> Response {
    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok());
    if !is_loopback_host(host) {
        return json_error(
            StatusCode::FORBIDDEN,
            "request refused: the graph explorer answers on loopback only",
        );
    }
    next.run(req).await
}

async fn require_api_auth_and_origin<G, P, V, E>(
    State(state): State<UiState<G, P, V, E>>,
    req: Request,
    next: Next,
) -> Response {
    if let Err(resp) = check_same_origin(req.headers(), state.bound_port) {
        return resp;
    }
    let has_cred = state.auth.has_bearer(req.headers()) || state.auth.has_session(req.headers());
    if !has_cred {
        let mut resp = json_error(StatusCode::UNAUTHORIZED, DENIED_MSG);
        resp.headers_mut()
            .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
        return resp;
    }
    next.run(req).await
}

#[derive(Deserialize)]
struct ShellQuery {
    k: Option<String>,
}

async fn ui_shell<G, P, V, E>(
    State(state): State<UiState<G, P, V, E>>,
    Query(q): Query<ShellQuery>,
) -> Response {
    if let Some(code) = q.k.as_deref() {
        if let Some(session) = state.auth.redeem_code(code) {
            let mut resp = Redirect::to("/ui").into_response();
            if let Ok(val) = HeaderValue::from_str(&state.auth.session_cookie_header(&session)) {
                resp.headers_mut().insert(header::SET_COOKIE, val);
            }
            return resp;
        }
        return json_error(
            StatusCode::UNAUTHORIZED,
            "handoff code expired or already redeemed -- run 'potpie ui' again",
        );
    }

    if let Some(ref dist) = state.dist_dir {
        let index_path = dist.join("index.html");
        if let Ok(bytes) = std::fs::read(&index_path) {
            return Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
                .body(Body::from(bytes))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
        }
    }

    const FALLBACK_HTML: &str = r#"<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Potpie Graph Explorer</title></head>
<body><h1>Potpie Graph Explorer</h1><p>API ready at <code>/ui/api/pots</code>.</p></body>
</html>"#;
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
        .body(Body::from(FALLBACK_HTML))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

async fn ui_asset<G, P, V, E>(
    State(state): State<UiState<G, P, V, E>>,
    axum::extract::Path(rel): axum::extract::Path<String>,
) -> Response {
    let Some(ref dist) = state.dist_dir else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let assets_root = dist.join("assets");
    let rel_path = Path::new(&rel);
    if rel_path.components().any(|c| {
        matches!(
            c,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        )
    }) {
        return StatusCode::BAD_REQUEST.into_response();
    }
    let full = assets_root.join(rel_path);
    match std::fs::read(&full) {
        Ok(bytes) => {
            let ct = match full.extension().and_then(|e| e.to_str()).unwrap_or("") {
                "js" | "mjs" => "application/javascript; charset=utf-8",
                "css" => "text/css; charset=utf-8",
                "svg" => "image/svg+xml",
                "png" => "image/png",
                "json" => "application/json",
                "woff2" => "font/woff2",
                _ => "application/octet-stream",
            };
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, ct)
                .body(Body::from(bytes))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn ui_handoff<G, P, V, E>(
    State(state): State<UiState<G, P, V, E>>,
    headers: HeaderMap,
) -> Response {
    if !state.auth.has_bearer(&headers) {
        let mut resp = json_error(
            StatusCode::UNAUTHORIZED,
            "unauthorized: minting a browser session needs the daemon token",
        );
        resp.headers_mut()
            .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
        return resp;
    }
    let (code, expires_in) = state.auth.mint_code();
    Json(serde_json::json!({ "code": code, "expires_in": expires_in })).into_response()
}

fn resolve_ui_pot(pots: &LocalPotCatalog, pot: Option<&str>) -> Result<PotId, Response> {
    match pots.resolve_live_pot(pot) {
        Ok(rec) => Ok(PotId(rec.pot_id)),
        Err(LocalStateError::PotArchived(name)) => Err(json_error(
            StatusCode::CONFLICT,
            format!("pot '{name}' is archived"),
        )),
        Err(LocalStateError::PotNotFound(name)) => Err(json_error(
            StatusCode::NOT_FOUND,
            format!("no pot matching '{name}'"),
        )),
        Err(LocalStateError::NoActivePot) => Err(json_error(StatusCode::CONFLICT, "no active pot")),
        Err(e) => Err(json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string())),
    }
}

fn proto_to_ui_error(err: BoundaryError) -> Response {
    let status = match err.code.as_str() {
        "pot_not_found" | "entity_not_found" | "commit_not_found" | "not_found" => {
            StatusCode::NOT_FOUND
        }
        "validation_error" => StatusCode::BAD_REQUEST,
        _ => StatusCode::CONFLICT,
    };
    (status, Json(serde_json::json!({ "detail": err }))).into_response()
}

async fn ui_pots<G, P, V, E>(State(state): State<UiState<G, P, V, E>>) -> Response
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
    let listed = match state.endpoint.pots().list_pots() {
        Ok(l) => l,
        Err(e) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let mut rows = Vec::new();
    let mut active = serde_json::Value::Null;
    for p in listed.into_iter().filter(|p| !p.archived) {
        let counts = state
            .endpoint
            .runtime()
            .graph()
            .counts(&PotId(p.pot_id.clone()))
            .ok();
        let mut row = serde_json::json!({
            "id": p.pot_id,
            "name": p.name,
            "origin": "local",
            "active": p.active,
        });
        if let Some(c) = counts {
            row["entities"] = serde_json::json!(c.entity_count);
            row["claims"] = serde_json::json!(c.active_claim_count);
        }
        if p.active {
            active = serde_json::json!({ "id": p.pot_id, "name": p.name, "origin": "local" });
        }
        rows.push(row);
    }
    Json(serde_json::json!({
        "pots": rows,
        "active": active,
        "active_origin": "local",
        "unavailable": {},
        "counts_complete": true,
    }))
    .into_response()
}

#[derive(Deserialize)]
struct PotQuery {
    pot: Option<String>,
}

async fn ui_status<G, P, V, E>(
    State(state): State<UiState<G, P, V, E>>,
    Query(q): Query<PotQuery>,
) -> Response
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
    let pot_id = match resolve_ui_pot(state.endpoint.pots(), q.pot.as_deref()) {
        Ok(id) => id,
        Err(r) => return r,
    };
    let request = Payload::DataPlaneStatus(DataPlaneStatusRequest {});
    match state.endpoint.runtime().execute(&pot_id, request, "ui") {
        Ok(OperationResult::DataPlaneStatus(status)) => Json(serde_json::json!({
            "pot_id": status.pot_id,
            "origin": "local",
            "backend_profile": status.backend_profile,
            "backend_ready": status.backend_ready,
            "counts": status.counts,
        }))
        .into_response(),
        Ok(_) => unreachable!("a status request has a status result"),
        Err(e) => proto_to_ui_error(e),
    }
}

async fn ui_catalog<G, P, V, E>(
    State(state): State<UiState<G, P, V, E>>,
    Query(q): Query<PotQuery>,
) -> Response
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
    let pot_id = match resolve_ui_pot(state.endpoint.pots(), q.pot.as_deref()) {
        Ok(id) => id,
        Err(r) => return r,
    };
    let request = Payload::Catalog(CatalogRequest::default());
    match state.endpoint.runtime().execute(&pot_id, request, "ui") {
        Ok(catalog) => Json(catalog).into_response(),
        Err(e) => proto_to_ui_error(e),
    }
}

#[derive(Deserialize)]
struct UiSearchQuery {
    q: String,
    #[serde(rename = "type")]
    entity_type: Option<String>,
    predicate: Option<String>,
    subgraph: Option<String>,
    /// `key:value[,key:value]`. The page ignores an entry it cannot read.
    scope: Option<String>,
    truth: Option<String>,
    environment: Option<String>,
    external_id: Option<String>,
    limit: Option<i64>,
    pot: Option<String>,
}

async fn ui_search<G, P, V, E>(
    State(state): State<UiState<G, P, V, E>>,
    Query(q): Query<UiSearchQuery>,
) -> Response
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
    let pot_id = match resolve_ui_pot(state.endpoint.pots(), q.pot.as_deref()) {
        Ok(id) => id,
        Err(r) => return r,
    };
    let entries = q.scope.iter().flat_map(|scope| scope.split(','));
    let scope = entries.filter_map(|entry| {
        let (key, value) = entry.split_once(':')?;
        let (key, value) = (key.trim(), value.trim());
        (!key.is_empty() && !value.is_empty()).then(|| (key.to_owned(), value.into()))
    });
    let request = Payload::SearchEntities(SearchEntitiesRequest {
        query: q.q,
        r#type: q.entity_type,
        predicate: q.predicate,
        subgraph: q.subgraph,
        scope: scope.collect(),
        truth: q.truth,
        environment: q.environment,
        external_id: q.external_id,
        limit: q.limit.unwrap_or(15).clamp(1, 100),
        supporting_claims: 5,
        ..Default::default()
    });
    match state.endpoint.runtime().execute(&pot_id, request, "ui") {
        Ok(found) => Json(found).into_response(),
        Err(e) => proto_to_ui_error(e),
    }
}

#[derive(Deserialize)]
struct UiGraphQuery {
    pot: Option<String>,
    include_invalid: Option<bool>,
}

async fn ui_graph<G, P, V, E>(
    State(state): State<UiState<G, P, V, E>>,
    Query(q): Query<UiGraphQuery>,
) -> Response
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
    let pot_id = match resolve_ui_pot(state.endpoint.pots(), q.pot.as_deref()) {
        Ok(id) => id,
        Err(r) => return r,
    };
    let slice = match state.endpoint.runtime().graph().overview(
        &pot_id,
        &Overview::new(q.include_invalid.unwrap_or(false), None, now_utc_micros()),
    ) {
        Ok(s) => s,
        Err(e) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    Json(slice_to_explorer_graph(&pot_id, &slice)).into_response()
}

#[derive(Deserialize)]
struct UiNeighborhoodQuery {
    key: String,
    depth: Option<u8>,
    pot: Option<String>,
}

async fn ui_neighborhood<G, P, V, E>(
    State(state): State<UiState<G, P, V, E>>,
    Query(q): Query<UiNeighborhoodQuery>,
) -> Response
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
    let pot_id = match resolve_ui_pot(state.endpoint.pots(), q.pot.as_deref()) {
        Ok(id) => id,
        Err(r) => return r,
    };
    let depth = i64::from(q.depth.unwrap_or(1));
    let slice = match state.endpoint.runtime().graph().neighborhood(
        &pot_id,
        &Walk::new(&q.key, depth, "both", &[], i64::MAX, now_utc_micros()),
    ) {
        Ok(s) => s,
        Err(e) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    Json(slice_to_explorer_graph(&pot_id, &slice)).into_response()
}

#[derive(Deserialize)]
struct UiReadQuery {
    subgraph: String,
    view: String,
    query: Option<String>,
    /// `key:value[,key:value]`.
    scope: Option<String>,
    environment: Option<String>,
    depth: Option<i64>,
    direction: Option<String>,
    limit: Option<i64>,
    pot: Option<String>,
}

async fn ui_read<G, P, V, E>(
    State(state): State<UiState<G, P, V, E>>,
    Query(q): Query<UiReadQuery>,
) -> Response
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
    let pot_id = match resolve_ui_pot(state.endpoint.pots(), q.pot.as_deref()) {
        Ok(id) => id,
        Err(r) => return r,
    };
    let scope = q.scope.as_deref().unwrap_or_default().split(',');
    let scope = scope
        .filter_map(|pair| pair.split_once(':'))
        .map(|(key, value)| (key.trim(), value.trim()))
        .filter(|(key, value)| !key.is_empty() && !value.is_empty())
        .map(|(key, value)| (key.to_owned(), value.into()));
    let request = ReadRequest {
        subgraph: q.subgraph,
        view: q.view,
        query: q.query,
        scope: scope.collect(),
        environment: q.environment,
        depth: q.depth,
        direction: q.direction,
        limit: q.limit.unwrap_or(12).min(100),
        detail: "full".to_owned(),
        relations: "full".to_owned(),
        ..Default::default()
    };
    match state
        .endpoint
        .runtime()
        .execute(&pot_id, Payload::Read(request), "ui")
    {
        Ok(OperationResult::Read(result)) => Json(document(&result)).into_response(),
        Ok(_) => unreachable!("a read answers with its own result"),
        Err(e) => proto_to_ui_error(e),
    }
}

#[derive(Deserialize)]
struct UiCommitsQuery {
    pot: Option<String>,
    limit: Option<u32>,
    cursor: Option<String>,
}

async fn ui_commits<G, P, V, E>(
    State(state): State<UiState<G, P, V, E>>,
    Query(q): Query<UiCommitsQuery>,
) -> Response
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
    let pot_id = match resolve_ui_pot(state.endpoint.pots(), q.pot.as_deref()) {
        Ok(id) => id,
        Err(r) => return r,
    };
    let request = CommitsRequest {
        limit: q.limit.unwrap_or(50) as i64,
        cursor: q.cursor,
        ..Default::default()
    };
    match state
        .endpoint
        .runtime()
        .execute(&pot_id, Payload::Commits(request), "ui")
    {
        Ok(OperationResult::Commits(result)) => Json(result.document).into_response(),
        Ok(_) => unreachable!("a journal operation answers with its own result"),
        Err(e) => proto_to_ui_error(e),
    }
}

#[derive(Deserialize)]
struct UiCommitShowQuery {
    commit_id: String,
    pot: Option<String>,
}

async fn ui_commit_show<G, P, V, E>(
    State(state): State<UiState<G, P, V, E>>,
    Query(q): Query<UiCommitShowQuery>,
) -> Response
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
    let pot_id = match resolve_ui_pot(state.endpoint.pots(), q.pot.as_deref()) {
        Ok(id) => id,
        Err(r) => return r,
    };
    let request = CommitShowRequest {
        commit_id: q.commit_id,
        ..Default::default()
    };
    match state
        .endpoint
        .runtime()
        .execute(&pot_id, Payload::CommitShow(request), "ui")
    {
        Ok(OperationResult::CommitShow(result)) => Json(result.document).into_response(),
        Ok(_) => unreachable!("a journal operation answers with its own result"),
        Err(e) => proto_to_ui_error(e),
    }
}

async fn ui_journal<G, P, V, E>(
    State(state): State<UiState<G, P, V, E>>,
    Query(q): Query<PotQuery>,
) -> Response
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
    let pot_id = match resolve_ui_pot(state.endpoint.pots(), q.pot.as_deref()) {
        Ok(id) => id,
        Err(r) => return r,
    };
    match state.endpoint.runtime().execute(
        &pot_id,
        Payload::JournalStatus(JournalStatusRequest {}),
        "ui",
    ) {
        Ok(OperationResult::JournalStatus(result)) => Json(result.document).into_response(),
        Ok(_) => unreachable!("a journal operation answers with its own result"),
        Err(e) => proto_to_ui_error(e),
    }
}

async fn ui_mutation_history<G, P, V, E>(
    State(state): State<UiState<G, P, V, E>>,
    Query(q): Query<UiCommitsQuery>,
) -> Response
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
    let pot_id = match resolve_ui_pot(state.endpoint.pots(), q.pot.as_deref()) {
        Ok(id) => id,
        Err(r) => return r,
    };
    let request = HistoryRequest {
        limit: q.limit.unwrap_or(50).min(200) as i64,
        include_claims: false,
        ..Default::default()
    };
    match state
        .endpoint
        .runtime()
        .execute(&pot_id, Payload::History(request), "ui")
    {
        Ok(OperationResult::History(result)) => Json(result).into_response(),
        Ok(_) => unreachable!("a history answers with its own result"),
        Err(e) => proto_to_ui_error(e),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UiPreviewBody {
    target_commit_id: String,
    expected_head: String,
    mode: RestoreMode,
    pot: Option<String>,
}

async fn ui_rollback_preview<G, P, V, E>(
    State(state): State<UiState<G, P, V, E>>,
    Json(body): Json<UiPreviewBody>,
) -> Response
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
    let pot_id = match resolve_ui_pot(state.endpoint.pots(), body.pot.as_deref()) {
        Ok(id) => id,
        Err(r) => return r,
    };
    let (target, expected_head) = (body.target_commit_id, body.expected_head);
    let payload = match body.mode {
        RestoreMode::Revert => Payload::RevertPreview(RevertPreviewRequest {
            commit_id: target,
            expected_head,
        }),
        RestoreMode::Rollback => Payload::RollbackPreview(RollbackPreviewRequest {
            target_commit_id: target,
            expected_head,
        }),
    };
    match state.endpoint.runtime().execute(&pot_id, payload, "ui") {
        Ok(OperationResult::RevertPreview(result) | OperationResult::RollbackPreview(result)) => {
            Json(result.document).into_response()
        }
        Ok(_) => unreachable!("a preview answers with its own result"),
        Err(e) => proto_to_ui_error(e),
    }
}

async fn ui_telemetry_session() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "ok": true }))
}

fn slice_to_explorer_graph(
    pot_id: &PotId,
    slice: &potpie_store_api::GraphSlice,
) -> serde_json::Value {
    let nodes: Vec<serde_json::Value> = slice
        .entities
        .iter()
        .map(|n| {
            let key = n.key.as_str();
            let display_type = entity_key_prefix(key)
                .and_then(EntityLabel::from_prefix)
                .map(|l| l.spec().name)
                .or_else(|| n.labels.first().map(|l| l.spec().name))
                .unwrap_or("Entity");
            let caption = ["summary", "title", "name", "description"]
                .iter()
                .find_map(|k| n.properties.get(*k).and_then(serde_json::Value::as_str))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| key.rsplit(':').next().unwrap_or(key));
            let summary = n
                .properties
                .get("summary")
                .or_else(|| n.properties.get("description"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            serde_json::json!({
                "id": key,
                "key": key,
                "labels": n.labels,
                "type": display_type,
                "caption": caption,
                "summary": summary,
                "properties": n.properties,
            })
        })
        .collect();

    let edges: Vec<serde_json::Value> = slice
        .claims
        .iter()
        .map(|c| {
            serde_json::json!({
                "id": c.record_id,
                "source": c.subject_key,
                "target": c.object_key,
                "predicate": c.predicate,
            })
        })
        .collect();

    serde_json::json!({
        "pot_id": pot_id.as_str(),
        "nodes": nodes,
        "edges": edges,
        "truncated": slice.truncated,
    })
}

fn json_error(status: StatusCode, detail: impl Into<String>) -> Response {
    (status, Json(serde_json::json!({ "detail": detail.into() }))).into_response()
}
