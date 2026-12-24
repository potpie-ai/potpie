//! Local Potpie home state (`config.json`, `pots.json`, `discovery.json`,
//! `daemon.credential`, `daemon.pid`) with atomic `0600` writes and fail-closed
//! JSON parsing matching `potpie/config/*`, `potpie/pots/local_store.py`, and
//! `potpie/daemon/discovery.py`.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use uuid::Uuid;

use crate::protocol::{PROTOCOL_MAX_VERSION, PROTOCOL_MIN_VERSION};

pub const DISCOVERY_SCHEMA_VERSION: u32 = 1;
pub const DISCOVERY_FILENAME: &str = "discovery.json";
pub const CREDENTIAL_FILENAME: &str = "daemon.credential";
pub const PID_FILENAME: &str = "daemon.pid";
pub const CONFIG_FILENAME: &str = "config.json";
pub const POTS_FILENAME: &str = "pots.json";
pub const AUTHENTICATION_SCHEME: &str = "bearer";
pub const CONSERVATIVE_UDS_PATH_LIMIT: usize = 90;

#[derive(Debug, Error)]
pub enum LocalStateError {
    #[error("local state I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("corrupt or unreadable local JSON at {path}: {message}")]
    CorruptJson { path: PathBuf, message: String },
    #[error("invalid setting {key:?}: {message}")]
    InvalidSetting { key: String, message: String },
    #[error("pot not found: {0}")]
    PotNotFound(String),
    #[error("pot is archived and cannot accept writes or selection: {0}")]
    PotArchived(String),
    #[error("no active pot selected; run `potpie pot use <name>` or `potpie setup`")]
    NoActivePot,
    #[error("invalid daemon discovery or credential: {0}")]
    Discovery(String),
}

/// Resolve `$CONTEXT_ENGINE_HOME` or default `~/.potpie`.
pub fn default_home() -> PathBuf {
    if let Ok(val) = env::var("CONTEXT_ENGINE_HOME") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(home) = env::var("HOME") {
        return PathBuf::from(home).join(".potpie");
    }
    PathBuf::from(".potpie")
}

/// Atomically write bytes to `path` via sibling temp file + `sync_all` + rename,
/// setting `0600` permissions on Unix when `private` is true.
pub fn atomic_write_file(path: &Path, bytes: &[u8], private: bool) -> Result<(), LocalStateError> {
    let parent = path.parent().ok_or_else(|| LocalStateError::Io {
        path: path.to_path_buf(),
        source: std::io::Error::new(std::io::ErrorKind::InvalidInput, "path lacks parent"),
    })?;
    fs::create_dir_all(parent).map_err(|e| LocalStateError::Io {
        path: parent.to_path_buf(),
        source: e,
    })?;

    #[cfg(unix)]
    if private {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
    }

    let tmp_name = format!(
        ".{}.{}.tmp",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("state"),
        Uuid::new_v4().simple()
    );
    let tmp_path = parent.join(tmp_name);

    let write_res = (|| -> Result<(), std::io::Error> {
        let mut f = fs::File::create(&tmp_path)?;
        #[cfg(unix)]
        if private {
            use std::os::unix::fs::PermissionsExt;
            f.set_permissions(fs::Permissions::from_mode(0o600))?;
        }
        f.write_all(bytes)?;
        f.sync_all()?;
        fs::rename(&tmp_path, path)?;
        #[cfg(unix)]
        if private {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
        }
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(LocalStateError::Io {
            path: path.to_path_buf(),
            source: e,
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Settings Registry (all 17 keys from potpie/config/settings.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SettingSpec {
    pub key: &'static str,
    pub description: &'static str,
    pub default_value: Option<&'static str>,
    pub env_var: Option<&'static str>,
    pub choices: &'static [&'static str],
    pub pot_scoped: bool,
}

pub const SETTINGS: [SettingSpec; 18] = [
    SettingSpec {
        key: "profile",
        description: "Runtime profile written by setup.",
        default_value: None,
        env_var: None,
        choices: &[],
        pot_scoped: false,
    },
    SettingSpec {
        key: "backend",
        description: "Graph backend profile: lmdb, memory, or falkordb.",
        default_value: Some("lmdb"),
        env_var: Some("CONTEXT_ENGINE_BACKEND"),
        choices: &["lmdb", "memory", "falkordb"],
        pot_scoped: false,
    },
    SettingSpec {
        key: "home",
        description: "Potpie home directory.",
        default_value: None,
        env_var: Some("CONTEXT_ENGINE_HOME"),
        choices: &[],
        pot_scoped: false,
    },
    SettingSpec {
        key: "embedder",
        description: "Embedding mode: auto, local, onnx, or none.",
        default_value: Some("auto"),
        env_var: Some("CONTEXT_ENGINE_EMBEDDER"),
        choices: &["auto", "local", "onnx", "none"],
        pot_scoped: false,
    },
    SettingSpec {
        key: "storage.memory_budget_mb",
        description:
            "Optional RAM cap in MiB for vector scans (streams 4 MiB chunks via pread above this).",
        default_value: None,
        env_var: Some("CONTEXT_ENGINE_MEMORY_BUDGET_MB"),
        choices: &[],
        pot_scoped: false,
    },
    SettingSpec {
        key: "embedding_model",
        description: "Embedding model name.",
        default_value: Some("all-MiniLM-L6-v2"),
        env_var: Some("CONTEXT_ENGINE_EMBEDDING_MODEL"),
        choices: &[],
        pot_scoped: false,
    },
    SettingSpec {
        key: "embedding_cache",
        description: "Where embedding model weights are cached.",
        default_value: None,
        env_var: Some("CONTEXT_ENGINE_EMBEDDING_CACHE"),
        choices: &[],
        pot_scoped: false,
    },
    SettingSpec {
        key: "embedding_device",
        description: "Where the embedding model runs: auto, cpu, or cuda.",
        default_value: Some("auto"),
        env_var: Some("CONTEXT_ENGINE_EMBEDDING_DEVICE"),
        choices: &["auto", "cpu", "cuda"],
        pot_scoped: false,
    },
    SettingSpec {
        key: "ledger.binding",
        description: "Event ledger binding.",
        default_value: None,
        env_var: None,
        choices: &[],
        pot_scoped: false,
    },
    SettingSpec {
        key: "ledger.org",
        description: "Event ledger organization.",
        default_value: None,
        env_var: None,
        choices: &[],
        pot_scoped: false,
    },
    SettingSpec {
        key: "ledger.url",
        description: "Event ledger URL.",
        default_value: None,
        env_var: None,
        choices: &[],
        pot_scoped: false,
    },
    SettingSpec {
        key: "resource_index",
        description: "Retrieval index over stored document chunks.",
        default_value: Some("sqlite_fts5"),
        env_var: Some("CONTEXT_ENGINE_RESOURCE_INDEX"),
        choices: &["sqlite_fts5", "none"],
        pot_scoped: false,
    },
    SettingSpec {
        key: "search.code",
        description: "Search the pot's local checkouts alongside project memory.",
        default_value: Some("off"),
        env_var: Some("POTPIE_SEARCH_CODE"),
        choices: &["on", "off", "auto"],
        pot_scoped: true,
    },
    SettingSpec {
        key: "search.code.profile",
        description: "Code index backend: workspace_scan or none.",
        default_value: Some("workspace_scan"),
        env_var: None,
        choices: &["workspace_scan", "none"],
        pot_scoped: false,
    },
    SettingSpec {
        key: "search.code.max_share",
        description: "Largest share of a search result budget code may take.",
        default_value: Some("0.33"),
        env_var: None,
        choices: &[],
        pot_scoped: true,
    },
    SettingSpec {
        key: "search.code.resolve_max_share",
        description: "Largest share of a resolve result budget code may take.",
        default_value: Some("0.25"),
        env_var: None,
        choices: &[],
        pot_scoped: true,
    },
    SettingSpec {
        key: "search.fusion",
        description: "How sources merge: score or weighted_rrf.",
        default_value: Some("score"),
        env_var: None,
        choices: &["score", "weighted_rrf"],
        pot_scoped: true,
    },
    SettingSpec {
        key: "graph.protocols",
        description: "Opt-in protocol ontology.",
        default_value: Some("off"),
        env_var: None,
        choices: &["on", "off"],
        pot_scoped: false,
    },
];

pub fn find_setting(key: &str) -> Option<&'static SettingSpec> {
    SETTINGS.iter().find(|s| s.key == key)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LocalConfigFile {
    #[serde(default)]
    pub global: BTreeMap<String, String>,
    #[serde(default)]
    pub pots: BTreeMap<String, BTreeMap<String, String>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedSetting {
    pub key: String,
    pub value: Option<String>,
    pub source: String,
}

/// Manages `<home>/config.json` with 5-layer precedence (`request > pot > env > global > default`).
#[derive(Debug, Clone)]
pub struct ConfigStore {
    home: PathBuf,
}

impl ConfigStore {
    pub fn new(home: impl Into<PathBuf>) -> Self {
        Self { home: home.into() }
    }

    pub fn path(&self) -> PathBuf {
        self.home.join(CONFIG_FILENAME)
    }

    pub fn load(&self) -> Result<LocalConfigFile, LocalStateError> {
        let p = self.path();
        if !p.exists() {
            return Ok(LocalConfigFile::default());
        }
        let raw = fs::read(&p).map_err(|e| LocalStateError::Io {
            path: p.clone(),
            source: e,
        })?;
        // Support both flat legacy `{ "backend": "lmdb" }` and layered `{ "global": ..., "pots": ... }`.
        let val: serde_json::Value =
            serde_json::from_slice(&raw).map_err(|e| LocalStateError::CorruptJson {
                path: p.clone(),
                message: e.to_string(),
            })?;
        let obj = val
            .as_object()
            .ok_or_else(|| LocalStateError::CorruptJson {
                path: p.clone(),
                message: "config.json must be a JSON object".into(),
            })?;
        if obj.contains_key("global") || obj.contains_key("pots") {
            serde_json::from_value(val).map_err(|e| LocalStateError::CorruptJson {
                path: p,
                message: e.to_string(),
            })
        } else {
            let mut cfg = LocalConfigFile::default();
            for (k, v) in obj {
                if let Some(s) = v.as_str() {
                    cfg.global.insert(k.clone(), s.to_string());
                }
            }
            Ok(cfg)
        }
    }

    pub fn save(&self, cfg: &LocalConfigFile) -> Result<(), LocalStateError> {
        let bytes = serde_json::to_vec_pretty(cfg).map_err(|e| LocalStateError::CorruptJson {
            path: self.path(),
            message: e.to_string(),
        })?;
        atomic_write_file(&self.path(), &bytes, true)
    }

    pub fn set(&self, key: &str, value: &str, pot_id: Option<&str>) -> Result<(), LocalStateError> {
        let spec = find_setting(key).ok_or_else(|| LocalStateError::InvalidSetting {
            key: key.to_string(),
            message: "unknown configuration key".into(),
        })?;
        if !spec.choices.is_empty() && !spec.choices.contains(&value) {
            return Err(LocalStateError::InvalidSetting {
                key: key.to_string(),
                message: format!("allowed values: {}", spec.choices.join(", ")),
            });
        }
        if pot_id.is_some() && !spec.pot_scoped {
            return Err(LocalStateError::InvalidSetting {
                key: key.to_string(),
                message: "setting is global-only and cannot be set per pot".into(),
            });
        }
        let mut cfg = self.load()?;
        if let Some(pid) = pot_id {
            cfg.pots
                .entry(pid.to_string())
                .or_default()
                .insert(key.to_string(), value.to_string());
        } else {
            cfg.global.insert(key.to_string(), value.to_string());
        }
        self.save(&cfg)
    }

    pub fn unset(&self, key: &str, pot_id: Option<&str>) -> Result<bool, LocalStateError> {
        let mut cfg = self.load()?;
        let removed = if let Some(pid) = pot_id {
            cfg.pots.get_mut(pid).and_then(|m| m.remove(key)).is_some()
        } else {
            cfg.global.remove(key).is_some()
        };
        if removed {
            self.save(&cfg)?;
        }
        Ok(removed)
    }

    /// 5-layer resolution: `request > pot > env > global > default`.
    pub fn resolve(
        &self,
        key: &str,
        pot_id: Option<&str>,
        request_override: Option<&str>,
    ) -> Result<ResolvedSetting, LocalStateError> {
        let spec = find_setting(key).ok_or_else(|| LocalStateError::InvalidSetting {
            key: key.to_string(),
            message: "unknown configuration key".into(),
        })?;
        if let Some(v) = request_override {
            return Ok(ResolvedSetting {
                key: key.to_string(),
                value: Some(v.to_string()),
                source: "request".to_string(),
            });
        }
        let cfg = self.load()?;
        if let Some(pid) = pot_id {
            if let Some(v) = cfg.pots.get(pid).and_then(|m| m.get(key)) {
                return Ok(ResolvedSetting {
                    key: key.to_string(),
                    value: Some(v.clone()),
                    source: format!("pot:{pid}"),
                });
            }
        }
        if let Some(env_name) = spec.env_var {
            if let Ok(v) = env::var(env_name) {
                let trimmed = v.trim();
                if !trimmed.is_empty() {
                    return Ok(ResolvedSetting {
                        key: key.to_string(),
                        value: Some(trimmed.to_string()),
                        source: format!("env:{env_name}"),
                    });
                }
            }
        }
        if let Some(v) = cfg.global.get(key) {
            return Ok(ResolvedSetting {
                key: key.to_string(),
                value: Some(v.clone()),
                source: "global".to_string(),
            });
        }
        Ok(ResolvedSetting {
            key: key.to_string(),
            value: spec.default_value.map(str::to_string),
            source: "default".to_string(),
        })
    }

    pub fn list_resolved(
        &self,
        pot_id: Option<&str>,
    ) -> Result<Vec<ResolvedSetting>, LocalStateError> {
        let mut out = Vec::with_capacity(SETTINGS.len());
        for spec in SETTINGS {
            out.push(self.resolve(spec.key, pot_id, None)?);
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Local Pot Catalog (<home>/pots.json)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PotRecord {
    pub pot_id: String,
    pub name: String,
    #[serde(default)]
    pub archived: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PotsFile {
    #[serde(default)]
    pub pots: BTreeMap<String, PotRecord>,
    #[serde(default)]
    pub active: Option<String>,
    #[serde(default)]
    pub sources: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub repo_defaults: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PotSummary {
    pub pot_id: String,
    pub name: String,
    pub archived: bool,
    pub active: bool,
}

#[derive(Debug, Clone)]
pub struct LocalPotCatalog {
    home: PathBuf,
}

impl LocalPotCatalog {
    pub fn new(home: impl Into<PathBuf>) -> Self {
        Self { home: home.into() }
    }

    pub fn path(&self) -> PathBuf {
        self.home.join(POTS_FILENAME)
    }

    pub fn load(&self) -> Result<PotsFile, LocalStateError> {
        let p = self.path();
        if !p.exists() {
            return Ok(PotsFile::default());
        }
        let raw = fs::read(&p).map_err(|e| LocalStateError::Io {
            path: p.clone(),
            source: e,
        })?;
        serde_json::from_slice(&raw).map_err(|e| LocalStateError::CorruptJson {
            path: p,
            message: e.to_string(),
        })
    }

    pub fn save(&self, state: &PotsFile) -> Result<(), LocalStateError> {
        let bytes = serde_json::to_vec_pretty(state).map_err(|e| LocalStateError::CorruptJson {
            path: self.path(),
            message: e.to_string(),
        })?;
        atomic_write_file(&self.path(), &bytes, true)
    }

    pub fn list_pots(&self) -> Result<Vec<PotSummary>, LocalStateError> {
        let state = self.load()?;
        let active = state.active.as_deref();
        Ok(state
            .pots
            .values()
            .map(|r| PotSummary {
                pot_id: r.pot_id.clone(),
                name: r.name.clone(),
                archived: r.archived,
                active: active == Some(r.pot_id.as_str()),
            })
            .collect())
    }

    pub fn active_pot(&self) -> Result<Option<PotSummary>, LocalStateError> {
        let state = self.load()?;
        let Some(active_id) = state.active else {
            return Ok(None);
        };
        Ok(state.pots.get(&active_id).map(|r| PotSummary {
            pot_id: r.pot_id.clone(),
            name: r.name.clone(),
            archived: r.archived,
            active: true,
        }))
    }

    /// Create or idempotently reuse a live pot by name (never reuses an archived pot).
    pub fn create(
        &self,
        name: &str,
        set_active: bool,
    ) -> Result<(PotSummary, bool), LocalStateError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(LocalStateError::InvalidSetting {
                key: "pot.name".into(),
                message: "pot name cannot be empty".into(),
            });
        }
        let mut state = self.load()?;
        if let Some(existing_id) = state
            .pots
            .values()
            .find(|r| r.name == trimmed && !r.archived)
            .map(|r| r.pot_id.clone())
        {
            if set_active {
                state.active = Some(existing_id.clone());
                self.save(&state)?;
            }
            let r = &state.pots[&existing_id];
            return Ok((
                PotSummary {
                    pot_id: r.pot_id.clone(),
                    name: r.name.clone(),
                    archived: r.archived,
                    active: state.active.as_deref() == Some(r.pot_id.as_str()),
                },
                false,
            ));
        }

        let hex = Uuid::new_v4().simple().to_string();
        let pot_id = format!("pot_{}", &hex[..12]);
        let rec = PotRecord {
            pot_id: pot_id.clone(),
            name: trimmed.to_string(),
            archived: false,
        };
        state.pots.insert(pot_id.clone(), rec.clone());
        if set_active || state.active.is_none() {
            state.active = Some(pot_id.clone());
        }
        self.save(&state)?;
        Ok((
            PotSummary {
                pot_id: rec.pot_id.clone(),
                name: rec.name,
                archived: false,
                active: state.active.as_deref() == Some(rec.pot_id.as_str()),
            },
            true,
        ))
    }

    pub fn use_pot(&self, pot_ref: &str) -> Result<PotSummary, LocalStateError> {
        let mut state = self.load()?;
        let found = find_pot_in_state(&state, pot_ref)?;
        if found.archived {
            return Err(LocalStateError::PotArchived(found.pot_id.clone()));
        }
        let id = found.pot_id.clone();
        state.active = Some(id.clone());
        self.save(&state)?;
        let r = &state.pots[&id];
        Ok(PotSummary {
            pot_id: r.pot_id.clone(),
            name: r.name.clone(),
            archived: false,
            active: true,
        })
    }

    pub fn archive(&self, pot_ref: &str) -> Result<PotSummary, LocalStateError> {
        let mut state = self.load()?;
        let id = find_pot_in_state(&state, pot_ref)?.pot_id.clone();
        if let Some(rec) = state.pots.get_mut(&id) {
            rec.archived = true;
        }
        if state.active.as_deref() == Some(id.as_str()) {
            state.active = None;
        }
        self.save(&state)?;
        let r = &state.pots[&id];
        Ok(PotSummary {
            pot_id: r.pot_id.clone(),
            name: r.name.clone(),
            archived: true,
            active: false,
        })
    }

    /// Resolve an explicit pot reference (pot_id or name), or fall back to active pot.
    /// Enforces archived-pot guard.
    pub fn resolve_live_pot(&self, pot_ref: Option<&str>) -> Result<PotRecord, LocalStateError> {
        let state = self.load()?;
        let rec = match pot_ref.map(str::trim).filter(|s| !s.is_empty()) {
            Some(r) => find_pot_in_state(&state, r)?.clone(),
            None => {
                let active = state
                    .active
                    .as_deref()
                    .ok_or(LocalStateError::NoActivePot)?;
                state
                    .pots
                    .get(active)
                    .cloned()
                    .ok_or_else(|| LocalStateError::PotNotFound(active.to_string()))?
            }
        };
        if rec.archived {
            return Err(LocalStateError::PotArchived(rec.pot_id));
        }
        Ok(rec)
    }
}

fn find_pot_in_state<'a>(
    state: &'a PotsFile,
    pot_ref: &str,
) -> Result<&'a PotRecord, LocalStateError> {
    if let Some(exact) = state.pots.get(pot_ref) {
        return Ok(exact);
    }
    if let Some(live) = state
        .pots
        .values()
        .find(|r| r.name == pot_ref && !r.archived)
    {
        return Ok(live);
    }
    if let Some(arch) = state
        .pots
        .values()
        .find(|r| r.name == pot_ref && r.archived)
    {
        return Ok(arch);
    }
    Err(LocalStateError::PotNotFound(pot_ref.to_string()))
}

// ---------------------------------------------------------------------------
// Daemon Discovery, Credential, and PID files (schema_version: 1)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveryTransport {
    pub kind: String, // "uds" | "tcp"
    pub address: String,
    pub port: Option<u16>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveryProtocol {
    pub min: u32,
    pub max: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveryAuthentication {
    pub scheme: String,
    pub credential_file: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonDiscovery {
    pub schema_version: u32,
    pub instance_id: String,
    pub pid: u32,
    pub transport: DiscoveryTransport,
    pub protocol: DiscoveryProtocol,
    pub authentication: DiscoveryAuthentication,
}

impl DaemonDiscovery {
    pub fn new(home: &Path, instance_id: String, pid: u32, transport: DiscoveryTransport) -> Self {
        let cred = home.join(CREDENTIAL_FILENAME);
        Self {
            schema_version: DISCOVERY_SCHEMA_VERSION,
            instance_id,
            pid,
            transport,
            protocol: DiscoveryProtocol {
                min: PROTOCOL_MIN_VERSION,
                max: PROTOCOL_MAX_VERSION,
            },
            authentication: DiscoveryAuthentication {
                scheme: AUTHENTICATION_SCHEME.to_string(),
                credential_file: cred.to_string_lossy().into_owned(),
            },
        }
    }
}

/// Generate a 256-bit (64 hex chars) per-boot bearer secret.
pub fn generate_bearer_token() -> String {
    let a = Uuid::new_v4();
    let b = Uuid::new_v4();
    format!("{}{}", a.simple(), b.simple())
}

/// Compute a private UDS path respecting the 90-byte conservative `sun_path` limit.
pub fn select_uds_path(home: &Path, instance_id: &str) -> PathBuf {
    let candidate = home.join("daemon.sock");
    if candidate.as_os_str().len() <= CONSERVATIVE_UDS_PATH_LIMIT {
        return candidate;
    }
    let digest = Sha256::digest(home.to_string_lossy().as_bytes());
    let mut hex = String::with_capacity(16);
    for &b in &digest[..8] {
        hex.push_str(&format!("{b:02x}"));
    }
    let short_id = &instance_id[..instance_id.len().min(8)];
    env::temp_dir()
        .join("potpie-runtime")
        .join(format!("{hex}-{short_id}.sock"))
}

pub fn write_daemon_records(
    home: &Path,
    discovery: &DaemonDiscovery,
    bearer_token: &str,
) -> Result<(), LocalStateError> {
    if bearer_token.len() < 32 {
        return Err(LocalStateError::Discovery(
            "bearer token must contain at least 256 bits".into(),
        ));
    }
    let cred_path = home.join(CREDENTIAL_FILENAME);
    let disc_path = home.join(DISCOVERY_FILENAME);
    let pid_path = home.join(PID_FILENAME);

    atomic_write_file(&cred_path, format!("{bearer_token}\n").as_bytes(), true)?;
    atomic_write_file(&pid_path, format!("{}\n", discovery.pid).as_bytes(), true)?;
    let disc_bytes = serde_json::to_vec(discovery).map_err(|e| LocalStateError::CorruptJson {
        path: disc_path.clone(),
        message: e.to_string(),
    })?;
    atomic_write_file(&disc_path, &disc_bytes, true)?;
    Ok(())
}

pub fn read_daemon_connection(home: &Path) -> Result<(DaemonDiscovery, String), LocalStateError> {
    let disc_path = home.join(DISCOVERY_FILENAME);
    if !disc_path.exists() {
        return Err(LocalStateError::Discovery(
            "daemon discovery.json is missing; daemon is not running".into(),
        ));
    }
    let raw = fs::read(&disc_path).map_err(|e| LocalStateError::Io {
        path: disc_path.clone(),
        source: e,
    })?;
    let discovery: DaemonDiscovery =
        serde_json::from_slice(&raw).map_err(|e| LocalStateError::CorruptJson {
            path: disc_path.clone(),
            message: e.to_string(),
        })?;
    if discovery.schema_version != DISCOVERY_SCHEMA_VERSION {
        return Err(LocalStateError::Discovery(format!(
            "unsupported discovery schema_version {}",
            discovery.schema_version
        )));
    }
    let cred_path = home.join(CREDENTIAL_FILENAME);
    let token = fs::read_to_string(&cred_path)
        .map_err(|e| LocalStateError::Io {
            path: cred_path,
            source: e,
        })?
        .trim()
        .to_string();
    if token.len() < 32 {
        return Err(LocalStateError::Discovery(
            "daemon credential is invalid".into(),
        ));
    }
    Ok((discovery, token))
}

pub fn remove_daemon_records(home: &Path, expected_instance_id: &str) {
    let Ok((disc, _)) = read_daemon_connection(home) else {
        return;
    };
    if disc.instance_id != expected_instance_id {
        return;
    }
    let _ = fs::remove_file(home.join(DISCOVERY_FILENAME));
    let _ = fs::remove_file(home.join(CREDENTIAL_FILENAME));
    let _ = fs::remove_file(home.join(PID_FILENAME));
    if disc.transport.kind == "uds" {
        let _ = fs::remove_file(Path::new(&disc.transport.address));
    }
}
