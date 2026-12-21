//! Unified PyO3 (`abi3-py312`) Python extension for Potpie (`potpie_rs._native`).
//!
//! Enforces `#![forbid(unsafe_code)]`, releases the Python GIL (`py.detach`)
//! around every storage, ranking, endpoint, and runtime call, and mounts
//! `parsing_rs` as the `_native.parsing` submodule so Potpie ships ONE compiled
//! Rust wheel (`C3`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use potpie_core::identity::{
    make_claim_key, mint_entity_key, normalize_external_id, pot_dir_name, slugify,
    validate_entity_key, EntityKeyInput,
};
use potpie_core::ontology::{EdgeType, EntityLabel, RecordType, GRAPH_CONTRACT_VERSION, ONTOLOGY_VERSION};
use potpie_embed_onnx::{ConfigurableEmbedder, EmbedderMode};
use potpie_runtime::config::{ConfigStore, LocalPotCatalog, LocalStateError};
use potpie_runtime::coordinator::{LifecycleState, OperationCoordinator};
use potpie_runtime::endpoint::{
    CompatibilityPolicy, HostIdentity, OperationEndpoint, ShutdownSignal,
};
use potpie_runtime::protocol::{
    operation_catalog_fingerprint, EngineOperation, ProtocolError, PROTOCOL_VERSION,
};
use potpie_runtime::service::{
    build_embedder_from_config, local_store_options_from_config, EngineRuntime,
};
use potpie_store_api::{DurabilityMode, PotId};
use potpie_store_lmdb::{LmdbStore, Sq8VectorIndex, SqliteResourceStore};
use potpie_store_memory::{
    MemoryGraphStore, MemoryInboxStore, MemoryPlanStore, MemoryResourceStore, MemoryVectorIndex,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

enum RuntimeBackend {
    Lmdb {
        runtime: Arc<EngineRuntime<LmdbStore, LmdbStore, Sq8VectorIndex, ConfigurableEmbedder>>,
        pots: LocalPotCatalog,
    },
    Memory {
        runtime: Arc<
            EngineRuntime<
                MemoryGraphStore,
                MemoryPlanStore,
                MemoryVectorIndex,
                ConfigurableEmbedder,
            >,
        >,
    },
}

impl RuntimeBackend {
    fn dispatch(
        &self,
        pot_id: &PotId,
        op: EngineOperation,
        payload: &serde_json::Value,
        actor_id: &str,
    ) -> Result<serde_json::Value, ProtocolError> {
        match self {
            Self::Lmdb { runtime, .. } => runtime.dispatch(pot_id, op, payload, actor_id),
            Self::Memory { runtime } => runtime.dispatch(pot_id, op, payload, actor_id),
        }
    }

    fn backend_profile(&self) -> &'static str {
        match self {
            Self::Lmdb { .. } => "lmdb",
            Self::Memory { .. } => "memory",
        }
    }
}

/// High-level Rust Context Engine exposed to Python with GIL release (`C2`).
///
/// Storage backends remain closed Rust traits (`potpie-store-api`), so Rust
/// never re-enters the Python GIL inside atomic LMDB / claim-closure sections.
#[pyclass(name = "NativeEngine")]
pub struct NativeEngine {
    backend: RwLock<Option<Arc<RuntimeBackend>>>,
    profile: &'static str,
    home: Option<String>,
}

impl NativeEngine {
    fn active_backend(&self) -> Option<Arc<RuntimeBackend>> {
        self.backend.read().ok().and_then(|g| g.clone())
    }
}

#[pymethods]
impl NativeEngine {
    /// Open a persistent per-pot LMDB + SQ8 + SQLite-FTS5 engine rooted at `home_dir`.
    #[staticmethod]
    #[pyo3(signature = (home_dir, durability = "strict", max_open_pots = 64, memory_budget_mb = None, embedder = None))]
    fn open(
        py: Python<'_>,
        home_dir: String,
        durability: &str,
        max_open_pots: usize,
        memory_budget_mb: Option<usize>,
        embedder: Option<String>,
    ) -> PyResult<Self> {
        let dur = match durability {
            "strict" => DurabilityMode::Strict,
            "bulk" => DurabilityMode::Bulk,
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid durability '{other}'; expected 'strict' or 'bulk'"
                )));
            }
        };
        let embedder_mode_override = match embedder.as_deref() {
            Some(raw) => Some(EmbedderMode::parse(raw).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "invalid embedder '{raw}'; expected 'auto', 'onnx', 'local', or 'none'"
                ))
            })?),
            None => None,
        };
        let home = PathBuf::from(home_dir);
        let home_str = home.display().to_string();
        let backend = py.detach(move || -> Result<RuntimeBackend, String> {
            std::fs::create_dir_all(&home)
                .map_err(|e| format!("failed to create home dir {}: {e}", home.display()))?;
            let cfg_store = ConfigStore::new(&home);
            let mut opts = local_store_options_from_config(&cfg_store);
            opts.durability = dur;
            opts.max_open_pots = max_open_pots.max(1);
            if memory_budget_mb.is_some() {
                opts.memory_budget_mb = memory_budget_mb;
            }
            let store = Arc::new(
                LmdbStore::open(home.join("graphs"), opts)
                    .map_err(|e| format!("failed to open LmdbStore: {e}"))?,
            );
            let vectors = Arc::new(
                Sq8VectorIndex::open(home.join("vectors"), opts)
                    .map_err(|e| format!("failed to open Sq8VectorIndex: {e}"))?,
            );
            let resources = Arc::new(
                SqliteResourceStore::open(home.join("resources"), opts)
                    .map_err(|e| format!("failed to open SqliteResourceStore: {e}"))?,
            );
            let emb = match embedder_mode_override {
                Some(mode) => ConfigurableEmbedder::resolve(mode, None, None)
                    .map_err(|e| format!("failed to initialize embedder: {e}"))?,
                None => build_embedder_from_config(&cfg_store)
                    .map_err(|e| format!("failed to initialize embedder: {e}"))?,
            }
            .map(Arc::new);
            let runtime = Arc::new(
                EngineRuntime::with_optional_embedder(
                    Arc::clone(&store),
                    Arc::clone(&store),
                    vectors,
                    emb,
                    "lmdb",
                )
                .with_inbox(store)
                .with_resources(resources),
            );
            let pots = LocalPotCatalog::new(&home);
            Ok(RuntimeBackend::Lmdb { runtime, pots })
        });
        let backend = backend.map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            profile: backend.backend_profile(),
            backend: RwLock::new(Some(Arc::new(backend))),
            home: Some(home_str),
        })
    }

    /// Create an ephemeral in-memory reference oracle engine (`potpie-store-memory`).
    #[staticmethod]
    fn in_memory() -> Self {
        let runtime = Arc::new(
            EngineRuntime::with_optional_embedder(
                Arc::new(MemoryGraphStore::new()),
                Arc::new(MemoryPlanStore::new()),
                Arc::new(MemoryVectorIndex::new()),
                Some(Arc::new(ConfigurableEmbedder::local_hash())),
                "memory",
            )
            .with_inbox(Arc::new(MemoryInboxStore::new()))
            .with_resources(Arc::new(MemoryResourceStore::new())),
        );
        let backend = RuntimeBackend::Memory { runtime };
        Self {
            profile: backend.backend_profile(),
            backend: RwLock::new(Some(Arc::new(backend))),
            home: None,
        }
    }

    #[getter]
    fn backend_profile(&self) -> &'static str {
        self.profile
    }

    #[getter]
    fn is_closed(&self) -> bool {
        self.backend.read().map(|g| g.is_none()).unwrap_or(true)
    }

    /// Close this engine handle and drop underlying storage handles (including
    /// LMDB environments) immediately so the same home can be reopened cleanly.
    fn close(&self, py: Python<'_>) {
        let dropped = self.backend.write().ok().and_then(|mut g| g.take());
        py.detach(move || drop(dropped));
    }

    /// Dispatch any `EngineOperation` by name with JSON payload, releasing the GIL.
    ///
    /// Returns `(ok, json_str)`:
    /// - `(True, value_json)` on success
    /// - `(False, protocol_error_json)` on typed domain/lifecycle error
    #[pyo3(signature = (pot_id, operation, payload_json = "{}", actor_id = "python"))]
    fn dispatch(
        &self,
        py: Python<'_>,
        pot_id: String,
        operation: String,
        payload_json: &str,
        actor_id: &str,
    ) -> PyResult<(bool, String)> {
        let Some(backend) = self.active_backend() else {
            let err = ProtocolError {
                code: "engine_closed".to_string(),
                message: "context engine has been closed".to_string(),
                details: BTreeMap::new(),
                recommended_next_action: Some("create a new engine instance".to_string()),
                retry_posture: "not_applicable".to_string(),
                category: "engine_lifecycle".to_string(),
            };
            return Ok((false, serde_json::to_string(&err).unwrap_or_default()));
        };

        let Some(op) = EngineOperation::from_name(&operation) else {
            let err = ProtocolError::domain(
                "operation_unknown",
                format!("unknown engine operation '{operation}'"),
            );
            return Ok((false, serde_json::to_string(&err).unwrap_or_default()));
        };

        let payload_owned = payload_json.to_string();
        let actor_owned = actor_id.to_string();
        let result = py.detach(move || {
            let payload: serde_json::Value = match serde_json::from_str(&payload_owned) {
                Ok(v) => v,
                Err(e) => {
                    let err = ProtocolError::domain(
                        "validation_error",
                        format!("invalid JSON payload: {e}"),
                    );
                    return (false, serde_json::to_string(&err).unwrap_or_default());
                }
            };
            match backend.dispatch(&PotId(pot_id), op, &payload, &actor_owned) {
                Ok(val) => (true, serde_json::to_string(&val).unwrap_or_default()),
                Err(err) => (false, serde_json::to_string(&err).unwrap_or_default()),
            }
        });
        Ok(result)
    }

    /// Local pot catalog helper: create a pot in `$CONTEXT_ENGINE_HOME/pots.json`.
    #[pyo3(signature = (name, set_active = true))]
    fn create_pot(&self, py: Python<'_>, name: String, set_active: bool) -> PyResult<String> {
        let Some(backend) = self.active_backend() else {
            return Err(PyRuntimeError::new_err("context engine has been closed"));
        };
        py.detach(move || match backend.as_ref() {
            RuntimeBackend::Lmdb { pots, .. } => {
                let (summary, created) = pots.create(&name, set_active).map_err(local_err_msg)?;
                serde_json::to_string(&serde_json::json!({
                    "pot": summary,
                    "created": created,
                }))
                .map_err(|e| e.to_string())
            }
            RuntimeBackend::Memory { .. } => {
                Err("pot catalog is only available on persistent LMDB engines".to_string())
            }
        })
        .map_err(PyValueError::new_err)
    }

    /// List all pots in `$CONTEXT_ENGINE_HOME/pots.json`.
    fn list_pots(&self, py: Python<'_>) -> PyResult<String> {
        let Some(backend) = self.active_backend() else {
            return Err(PyRuntimeError::new_err("context engine has been closed"));
        };
        py.detach(move || match backend.as_ref() {
            RuntimeBackend::Lmdb { pots, .. } => {
                let list = pots.list_pots().map_err(local_err_msg)?;
                serde_json::to_string(&list).map_err(|e| e.to_string())
            }
            RuntimeBackend::Memory { .. } => Ok("[]".to_string()),
        })
        .map_err(PyValueError::new_err)
    }

    /// Set the active pot by name or ID.
    fn use_pot(&self, py: Python<'_>, pot_ref: String) -> PyResult<String> {
        let Some(backend) = self.active_backend() else {
            return Err(PyRuntimeError::new_err("context engine has been closed"));
        };
        py.detach(move || match backend.as_ref() {
            RuntimeBackend::Lmdb { pots, .. } => {
                let summary = pots.use_pot(&pot_ref).map_err(local_err_msg)?;
                serde_json::to_string(&summary).map_err(|e| e.to_string())
            }
            RuntimeBackend::Memory { .. } => {
                Err("pot catalog is only available on persistent LMDB engines".to_string())
            }
        })
        .map_err(PyValueError::new_err)
    }

    /// Archive a pot by name or ID.
    fn archive_pot(&self, py: Python<'_>, pot_ref: String) -> PyResult<String> {
        let Some(backend) = self.active_backend() else {
            return Err(PyRuntimeError::new_err("context engine has been closed"));
        };
        py.detach(move || match backend.as_ref() {
            RuntimeBackend::Lmdb { pots, .. } => {
                let summary = pots.archive(&pot_ref).map_err(local_err_msg)?;
                serde_json::to_string(&summary).map_err(|e| e.to_string())
            }
            RuntimeBackend::Memory { .. } => {
                Err("pot catalog is only available on persistent LMDB engines".to_string())
            }
        })
        .map_err(PyValueError::new_err)
    }

    /// Home directory path for persistent engines, or `None` for in-memory engines.
    #[getter]
    fn home_dir(&self) -> Option<String> {
        self.home.clone()
    }
}

/// Transport-neutral `POST /v1/operations` endpoint for Python embedding hosts
/// (FastAPI / Starlette / aiohttp), implementing C2 and C4 with GIL release.
#[pyclass(name = "NativeEndpoint")]
pub struct NativeEndpoint {
    endpoint: Arc<
        OperationEndpoint<LmdbStore, LmdbStore, Sq8VectorIndex, ConfigurableEmbedder>,
    >,
    rt: Arc<tokio::runtime::Runtime>,
}

#[pymethods]
impl NativeEndpoint {
    /// Construct an `OperationEndpoint` backed by `LmdbStore` at `home_dir`.
    /// Set `stateless = True` for managed multi-replica hosts (`PerRequestCompatibility`
    /// refusing `daemon.shutdown` with 403) or `False` for local per-boot HMAC tickets.
    #[staticmethod]
    #[pyo3(signature = (home_dir, bearer_token, host_id = "managed-host", stateless = true, max_request_bytes = None))]
    fn open(
        py: Python<'_>,
        home_dir: String,
        bearer_token: String,
        host_id: &str,
        stateless: bool,
        max_request_bytes: Option<usize>,
    ) -> PyResult<Self> {
        if bearer_token.len() < 32 {
            return Err(PyValueError::new_err(
                "bearer_token must be at least 32 bytes (256 bits)",
            ));
        }
        let host_id = host_id.to_string();
        let home = PathBuf::from(home_dir);
        let built = py.detach(move || -> Result<Self, String> {
            std::fs::create_dir_all(&home)
                .map_err(|e| format!("failed to create home dir {}: {e}", home.display()))?;
            let cfg_store = ConfigStore::new(&home);
            let opts = local_store_options_from_config(&cfg_store);
            let store = Arc::new(
                LmdbStore::open(home.join("graphs"), opts)
                    .map_err(|e| format!("failed to open LmdbStore: {e}"))?,
            );
            let vectors = Arc::new(
                Sq8VectorIndex::open(home.join("vectors"), opts)
                    .map_err(|e| format!("failed to open Sq8VectorIndex: {e}"))?,
            );
            let resources = Arc::new(
                SqliteResourceStore::open(home.join("resources"), opts)
                    .map_err(|e| format!("failed to open SqliteResourceStore: {e}"))?,
            );
            let emb = build_embedder_from_config(&cfg_store)
                .map_err(|e| format!("failed to initialize embedder: {e}"))?
                .map(Arc::new);
            let runtime = Arc::new(
                EngineRuntime::with_optional_embedder(
                    Arc::clone(&store),
                    Arc::clone(&store),
                    vectors,
                    emb,
                    "lmdb",
                )
                .with_inbox(store)
                .with_resources(resources),
            );
            let pots = LocalPotCatalog::new(&home);
            let coord = Arc::new(OperationCoordinator::new(LifecycleState::Ready));
            let identity = HostIdentity {
                host_id: host_id.clone(),
                pid: std::process::id(),
                version: Some(env!("CARGO_PKG_VERSION").to_string()),
                build: None,
                backend_profile: "lmdb".to_string(),
                ui_url: "none".to_string(),
            };
            let policy = if stateless {
                CompatibilityPolicy::Stateless
            } else {
                CompatibilityPolicy::per_boot(&host_id)
            };
            let mut ep = OperationEndpoint::new(
                runtime,
                pots,
                coord,
                identity,
                &bearer_token,
                policy,
                Arc::new(ShutdownSignal::new()),
            );
            if let Some(limit) = max_request_bytes {
                ep = ep.with_max_request_bytes(limit);
            }
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .map_err(|e| format!("failed to create tokio runtime: {e}"))?;
            Ok(Self {
                endpoint: Arc::new(ep),
                rt: Arc::new(rt),
            })
        });
        built.map_err(PyRuntimeError::new_err)
    }

    /// Handle one raw `POST /v1/operations` HTTP request, releasing the GIL.
    ///
    /// Returns `(status_code, response_headers_dict, response_body_bytes)`.
    fn handle<'py>(
        &self,
        py: Python<'py>,
        body: &[u8],
        headers: BTreeMap<String, String>,
    ) -> PyResult<(u16, BTreeMap<String, String>, Bound<'py, PyBytes>)> {
        let lower_headers: BTreeMap<String, String> = headers
            .into_iter()
            .map(|(k, v)| (k.to_ascii_lowercase(), v))
            .collect();
        let body_owned = body.to_vec();
        let endpoint = Arc::clone(&self.endpoint);
        let rt = Arc::clone(&self.rt);
        let resp = py.detach(move || rt.block_on(endpoint.handle(&body_owned, &lower_headers)));
        let py_bytes = PyBytes::new(py, &resp.body);
        Ok((resp.status, resp.headers, py_bytes))
    }

    /// Gracefully drain in-flight operations and stop accepting new requests.
    fn drain_and_stop(&self, py: Python<'_>) {
        let coord = Arc::clone(self.endpoint.coordinator());
        let rt = Arc::clone(&self.rt);
        py.detach(move || rt.block_on(coord.drain_and_stop()));
    }
}

fn local_err_msg(e: LocalStateError) -> String {
    e.to_string()
}

// ---------------------------------------------------------------------------
// Pure `potpie-core` helpers exposed directly to Python
// ---------------------------------------------------------------------------

#[pyfunction]
fn py_slugify(text: &str) -> PyResult<String> {
    slugify(text).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn py_normalize_external_id(text: &str) -> PyResult<String> {
    normalize_external_id(text).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (label, kind, value, extra_parts = None))]
fn py_mint_entity_key(
    label: &str,
    kind: &str,
    value: &str,
    extra_parts: Option<Vec<String>>,
) -> PyResult<String> {
    let lbl = EntityLabel::from_name(label)
        .ok_or_else(|| PyValueError::new_err(format!("unknown entity label '{label}'")))?;
    let extras = extra_parts.unwrap_or_default();
    let extra_refs: Vec<&str> = extras.iter().map(String::as_str).collect();
    let input = match kind {
        "name" => EntityKeyInput::Name(value),
        "external_id" => EntityKeyInput::ExternalId(value),
        "content" => EntityKeyInput::Content(value),
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid kind '{other}'; expected 'name', 'external_id', or 'content'"
            )));
        }
    };
    mint_entity_key(lbl, input, &extra_refs).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn py_validate_entity_key(label: &str, key: &str) -> PyResult<bool> {
    let lbl = EntityLabel::from_name(label)
        .ok_or_else(|| PyValueError::new_err(format!("unknown entity label '{label}'")))?;
    Ok(validate_entity_key(lbl, key))
}

#[pyfunction]
fn py_pot_dir_name(pot_id: &str) -> String {
    pot_dir_name(pot_id)
}

#[pyfunction]
#[pyo3(signature = (pot_id, subgraph, subject_key, predicate, object_component, discriminator = None, environment = None))]
fn py_make_claim_key(
    pot_id: &str,
    subgraph: &str,
    subject_key: &str,
    predicate: &str,
    object_component: &str,
    discriminator: Option<&str>,
    environment: Option<&str>,
) -> String {
    make_claim_key(
        pot_id,
        subgraph,
        subject_key,
        predicate,
        object_component,
        discriminator,
        environment,
    )
}

#[pyfunction]
fn py_operation_catalog_fingerprint() -> String {
    operation_catalog_fingerprint()
}

#[pyfunction]
fn py_ontology_catalog_json() -> String {
    let labels: Vec<serde_json::Value> = EntityLabel::ALL
        .iter()
        .map(|l| {
            let s = l.spec();
            serde_json::json!({ "name": s.name, "key_prefix": s.key_prefix })
        })
        .collect();
    let edges: Vec<serde_json::Value> = EdgeType::ALL
        .iter()
        .map(|e| {
            let s = e.spec();
            serde_json::json!({ "name": s.name, "singleton": s.singleton, "category": s.category })
        })
        .collect();
    let records: Vec<&str> = RecordType::ALL.iter().map(|r| r.spec().name).collect();
    serde_json::to_string(&serde_json::json!({
        "contract_version": GRAPH_CONTRACT_VERSION,
        "ontology_version": ONTOLOGY_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "entity_labels": labels,
        "edge_types": edges,
        "record_types": records,
    }))
    .unwrap_or_else(|_| "{}".to_string())
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("PROTOCOL_VERSION", PROTOCOL_VERSION)?;
    m.add("GRAPH_CONTRACT_VERSION", GRAPH_CONTRACT_VERSION)?;
    m.add("ONTOLOGY_VERSION", ONTOLOGY_VERSION)?;

    m.add_class::<NativeEngine>()?;
    m.add_class::<NativeEndpoint>()?;

    m.add_function(wrap_pyfunction!(py_slugify, m)?)?;
    m.add_function(wrap_pyfunction!(py_normalize_external_id, m)?)?;
    m.add_function(wrap_pyfunction!(py_mint_entity_key, m)?)?;
    m.add_function(wrap_pyfunction!(py_validate_entity_key, m)?)?;
    m.add_function(wrap_pyfunction!(py_pot_dir_name, m)?)?;
    m.add_function(wrap_pyfunction!(py_make_claim_key, m)?)?;
    m.add_function(wrap_pyfunction!(py_operation_catalog_fingerprint, m)?)?;
    m.add_function(wrap_pyfunction!(py_ontology_catalog_json, m)?)?;

    // Mount the full `parsing_rs` module inside this single compiled extension (C3).
    parsing_rs::register_parsing_submodule(m, "parsing")?;
    Ok(())
}
