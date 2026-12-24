//! Local Potpie home state (`config.json`, `pots.json`, `discovery.json`,
//! `daemon.credential`, `daemon.pid`) with atomic `0600` writes and fail-closed
//! JSON parsing. The Python releases wrote the same files.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use uuid::Uuid;

use potpie_protocol::{JsonMap, PROTOCOL_RANGE};

pub const DISCOVERY_SCHEMA_VERSION: u32 = 1;
pub const DISCOVERY_FILENAME: &str = "discovery.json";
pub const CREDENTIAL_FILENAME: &str = "daemon.credential";
pub const PID_FILENAME: &str = "daemon.pid";
pub const CONFIG_FILENAME: &str = "config.json";
pub const POTS_FILENAME: &str = "pots.json";
pub const AUTHENTICATION_SCHEME: &str = "bearer";
#[cfg(unix)]
const CONSERVATIVE_UDS_PATH_LIMIT: usize = 90;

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
    #[error(
        "'{0}' is another pot's id; a name that shadows an id makes every reference to that \
         pot ambiguous."
    )]
    PotNameIsId(String),
    #[error("no active pot selected; run `potpie pot use <name>` or `potpie setup`")]
    NoActivePot,
    #[error("{0}")]
    Home(crate::upgrade::UpgradeError),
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
    env::home_dir().unwrap_or_default().join(".potpie")
}

/// Opens a lock file, and makes it if there is none. Windows locks a file only
/// for a process that can read it or write over it, so appending is not enough.
pub fn open_lock(path: &Path) -> io::Result<fs::File> {
    let mut options = fs::File::options();
    options.read(true).append(true).create(true).open(path)
}

/// Holds the lock of a file of the home, `<file>.lock`, until it is dropped.
fn hold_lock(path: &Path) -> Result<fs::File, LocalStateError> {
    let lock_path = path.with_extension("json.lock");
    let folder = path.parent().unwrap_or(path);
    let opened = fs::create_dir_all(folder).and_then(|()| open_lock(&lock_path));
    let held = opened.and_then(|file| file.lock().map(|()| file));
    held.map_err(|source| LocalStateError::Io {
        path: lock_path,
        source,
    })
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
// Settings Registry (all 17 keys of the Python releases)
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
        description: "Graph backend profile. This release has one, lmdb.",
        default_value: Some("lmdb"),
        env_var: Some("CONTEXT_ENGINE_BACKEND"),
        choices: &["lmdb"],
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
        description: "Where the embedding model runs. This release uses the CPU.",
        default_value: Some("auto"),
        env_var: Some("CONTEXT_ENGINE_EMBEDDING_DEVICE"),
        choices: &["auto", "cpu"],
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
        choices: &["sqlite_fts5"],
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

    fn save(&self, cfg: &LocalConfigFile) -> Result<(), LocalStateError> {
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
        if let Some(pot_id) = pot_id {
            return self.change_pot_settings(pot_id, |settings| {
                settings.insert(key.to_owned(), value.into());
            });
        }
        self.update(|global| global.insert(key.to_owned(), value.to_owned()))?;
        Ok(())
    }

    /// Reads the global settings, changes them and replaces the file, under the
    /// lock that an upgrade takes too.
    fn update<T>(
        &self,
        change: impl FnOnce(&mut BTreeMap<String, String>) -> T,
    ) -> Result<T, LocalStateError> {
        let _lock = hold_lock(&self.path())?;
        // The upgrade finds the old graph through the settings (UPG-12).
        crate::upgrade::refuse_old(&self.home)?;
        let mut cfg = self.load()?;
        let changed = change(&mut cfg.global);
        self.save(&cfg)?;
        Ok(changed)
    }

    /// The settings that one pot has of its own. They are in its row of
    /// `pots.json`, where the Python release keeps them.
    pub fn pot_settings(&self, pot_id: &str) -> Result<BTreeMap<String, String>, LocalStateError> {
        let state = LocalPotCatalog::new(&self.home).load()?;
        let settings = state
            .pots
            .get(pot_id)
            .and_then(|pot| pot.other.get("settings"));
        let settings = settings.and_then(|settings| settings.as_object());
        let text = |value: &serde_json::Value| match value {
            serde_json::Value::String(text) => text.clone(),
            other => other.to_string(),
        };
        Ok(settings
            .into_iter()
            .flatten()
            .filter(|(_, value)| !value.is_null())
            .map(|(key, value)| (key.clone(), text(value)))
            .collect())
    }

    fn change_pot_settings<T>(
        &self,
        pot_id: &str,
        change: impl FnOnce(&mut JsonMap) -> T,
    ) -> Result<T, LocalStateError> {
        let catalog = LocalPotCatalog::new(&self.home);
        catalog.update(|state| {
            let pot = state.pots.get_mut(pot_id).filter(|pot| !pot.archived);
            let pot = pot.ok_or_else(|| LocalStateError::PotNotFound(pot_id.to_owned()))?;
            let settings = pot
                .other
                .entry("settings")
                .or_insert(serde_json::Value::Null);
            if settings.is_null() {
                *settings = JsonMap::new().into();
            }
            // A value that nobody can read is not replaced.
            let settings = settings.as_object_mut();
            settings
                .map(change)
                .ok_or_else(|| LocalStateError::CorruptJson {
                    path: catalog.path(),
                    message: format!("the settings of pot {pot_id:?} are not a JSON object"),
                })
        })
    }

    pub fn unset(&self, key: &str, pot_id: Option<&str>) -> Result<bool, LocalStateError> {
        if let Some(pot_id) = pot_id {
            return self.change_pot_settings(pot_id, |settings| settings.remove(key).is_some());
        }
        self.update(|global| global.remove(key).is_some())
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
            if let Some(v) = self.pot_settings(pid)?.remove(key) {
                return Ok(ResolvedSetting {
                    key: key.to_string(),
                    value: Some(v),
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
    /// Fields this build does not use, such as `settings`. A save keeps them.
    #[serde(flatten)]
    pub other: JsonMap,
}

/// `pots.json`, which the Python release reads and writes too. Pots keep the
/// order in which they were created.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PotsFile {
    #[serde(default)]
    pub pots: IndexMap<String, PotRecord>,
    #[serde(default)]
    pub active: Option<String>,
    #[serde(default)]
    pub sources: IndexMap<String, Vec<SourceRecord>>,
    #[serde(default)]
    pub repo_defaults: IndexMap<String, String>,
    #[serde(flatten)]
    pub other: JsonMap,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceRecord {
    pub source_id: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub location: Option<String>,
    #[serde(flatten)]
    pub other: JsonMap,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PotSummary {
    pub pot_id: String,
    pub name: String,
    pub archived: bool,
    pub active: bool,
}

/// A field of an archived pot until its data is gone.
const CLEARING: &str = "clearing";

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
        let path = self.path();
        let raw = match fs::read(&path) {
            Ok(raw) => raw,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(PotsFile::default()),
            Err(source) => return Err(LocalStateError::Io { path, source }),
        };
        if raw.trim_ascii().is_empty() {
            return Ok(PotsFile::default());
        }
        serde_json::from_slice(&raw).map_err(|e| LocalStateError::CorruptJson {
            path,
            message: e.to_string(),
        })
    }

    /// Reads the catalog, changes it and replaces it under the lock that the
    /// Python release takes too. An error leaves the file as it was.
    pub(crate) fn update<T>(
        &self,
        change: impl FnOnce(&mut PotsFile) -> Result<T, LocalStateError>,
    ) -> Result<T, LocalStateError> {
        // A linked catalog stays a link, and its lock is next to the target.
        let path = fs::canonicalize(self.path()).unwrap_or_else(|_| self.path());
        let _lock = hold_lock(&path)?;
        let mut state = self.load()?;
        let changed = change(&mut state)?;
        let bytes =
            serde_json::to_vec_pretty(&state).map_err(|e| LocalStateError::CorruptJson {
                path: path.clone(),
                message: e.to_string(),
            })?;
        atomic_write_file(&path, &bytes, true)?;
        Ok(changed)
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
        self.update(|state| {
            let existing = state
                .pots
                .values()
                .find(|r| r.name == trimmed && !r.archived)
                .map(|r| r.pot_id.clone());
            let created = existing.is_none();
            if created {
                refuse_id(state, trimmed)?;
            }
            let pot_id = existing.unwrap_or_else(|| {
                let hex = Uuid::new_v4().simple().to_string();
                format!("pot_{}", &hex[..12])
            });
            if created {
                let record = PotRecord {
                    pot_id: pot_id.clone(),
                    name: trimmed.to_string(),
                    archived: false,
                    other: JsonMap::new(),
                };
                state.pots.insert(pot_id.clone(), record);
            }
            if set_active || (created && state.active.is_none()) {
                state.active = Some(pot_id.clone());
            }
            Ok((summary(state, &pot_id), created))
        })
    }

    pub fn use_pot(&self, pot_ref: &str) -> Result<PotSummary, LocalStateError> {
        self.update(|state| {
            let found = find_pot_in_state(state, pot_ref)?;
            if found.archived {
                return Err(LocalStateError::PotArchived(found.pot_id.clone()));
            }
            let id = found.pot_id.clone();
            state.active = Some(id.clone());
            Ok(summary(state, &id))
        })
    }

    /// Retires a pot before its data is removed, so that nothing new gets in.
    /// [`Self::cleared`] ends the archiving (SEL-7).
    pub fn archive(&self, pot_ref: &str) -> Result<PotSummary, LocalStateError> {
        self.update(|state| {
            let id = find_pot_in_state(state, pot_ref)?.pot_id.clone();
            let pot = &mut state.pots[&id];
            pot.archived = true;
            pot.other.insert(CLEARING.to_owned(), true.into());
            if state.active.as_ref() == Some(&id) {
                state.active = None;
            }
            Ok(summary(state, &id))
        })
    }

    /// Notes that an archived pot has no data left.
    pub fn cleared(&self, pot_id: &str) -> Result<(), LocalStateError> {
        self.update(|state| {
            if let Some(pot) = state.pots.get_mut(pot_id) {
                pot.other.remove(CLEARING);
            }
            Ok(())
        })
    }

    /// The archived pots that can still have data, because their archiving
    /// stopped halfway.
    pub fn uncleared(&self) -> Result<Vec<String>, LocalStateError> {
        let pots = self.load()?.pots.into_iter();
        let left = pots.filter(|(_, pot)| pot.archived && pot.other.contains_key(CLEARING));
        Ok(left.map(|(id, _)| id).collect())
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

pub(crate) fn summary(state: &PotsFile, pot_id: &str) -> PotSummary {
    let record = &state.pots[pot_id];
    PotSummary {
        pot_id: record.pot_id.clone(),
        name: record.name.clone(),
        archived: record.archived,
        active: state.active.as_deref() == Some(pot_id),
    }
}

/// A reference finds an ID first, so a pot with the ID of another as its name
/// could not be reached by name.
pub(crate) fn refuse_id(state: &PotsFile, name: &str) -> Result<(), LocalStateError> {
    match state.pots.contains_key(name) {
        true => Err(LocalStateError::PotNameIsId(name.to_owned())),
        false => Ok(()),
    }
}

/// An ID wins over a name, and a live pot with a name over an archived one.
pub(crate) fn find_pot_in_state<'a>(
    state: &'a PotsFile,
    pot_ref: &str,
) -> Result<&'a PotRecord, LocalStateError> {
    let named = |archived: bool| {
        let mut pots = state.pots.values();
        pots.find(|pot| pot.name == pot_ref && pot.archived == archived)
    };
    let found = state.pots.get(pot_ref);
    let found = found.or_else(|| named(false)).or_else(|| named(true));
    found.ok_or_else(|| LocalStateError::PotNotFound(pot_ref.to_owned()))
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
    pub min: i64,
    pub max: i64,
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
                min: PROTOCOL_RANGE.min(),
                max: PROTOCOL_RANGE.max(),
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
#[cfg(unix)]
pub fn select_uds_path(home: &Path) -> PathBuf {
    let candidate = home.join("daemon.sock");
    if candidate.as_os_str().len() <= CONSERVATIVE_UDS_PATH_LIMIT {
        return candidate;
    }
    let digest = Sha256::digest(home.to_string_lossy().as_bytes());
    let mut hex = String::with_capacity(16);
    for &b in &digest[..8] {
        hex.push_str(&format!("{b:02x}"));
    }
    env::temp_dir()
        .join(format!("potpie-runtime-{}", owner(home)))
        .join(format!("{hex}.sock"))
}

/// The user who owns `home`. Others can write to the folder for temporary files.
#[cfg(unix)]
fn owner(home: &Path) -> u32 {
    use std::os::unix::fs::MetadataExt;
    fs::metadata(home).map_or(0, |found| found.uid())
}

/// Makes the folder of a socket, and refuses one that another user can change.
#[cfg(unix)]
pub fn private_folder(folder: &Path, home: &Path) -> io::Result<()> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
    if folder == home {
        return Ok(());
    }
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(folder)?;
    // `symlink_metadata`, because a link could lead to a folder of someone else.
    let found = fs::symlink_metadata(folder)?;
    if !found.is_dir() || found.uid() != owner(home) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("{} belongs to another user", folder.display()),
        ));
    }
    fs::set_permissions(folder, fs::Permissions::from_mode(0o700))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn the_folder_of_a_socket_is_closed_to_other_users() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("sockets");
        fs::create_dir(&folder).unwrap();
        fs::set_permissions(&folder, fs::Permissions::from_mode(0o777)).unwrap();
        private_folder(&folder, dir.path()).unwrap();
        let mode = fs::metadata(&folder).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o700);

        let link = dir.path().join("link");
        std::os::unix::fs::symlink(&folder, &link).unwrap();
        assert!(private_folder(&link, dir.path()).is_err());
    }

    #[test]
    fn a_catalog_change_keeps_unknown_fields_and_pot_order() {
        let home = tempfile::tempdir().unwrap();
        let written = r#"{
            "schema": 7,
            "pots": {
                "pot_z": {"pot_id": "pot_z", "name": "z", "settings": {"search.code": "on"}},
                "pot_a": {"pot_id": "pot_a", "name": "a", "archived": true}
            },
            "active": null,
            "sources": {"pot_z": [{"source_id": "s", "kind": "repo", "name": "n",
                                   "location": "github.com/a/b", "synced": [1]}]},
            "repo_defaults": {"github.com/a/b": "pot_z"}
        }"#;
        fs::write(home.path().join(POTS_FILENAME), written).unwrap();
        let catalog = LocalPotCatalog::new(home.path());
        let before = catalog.load().unwrap();

        let (created, _) = catalog.create("new", false).unwrap();
        catalog.use_pot("z").unwrap();

        let after = catalog.load().unwrap();
        assert_eq!(after.other["schema"], 7);
        assert_eq!(before.sources["pot_z"][0].other["synced"][0], 1);
        assert_eq!(after.sources, before.sources);
        assert_eq!(after.repo_defaults, before.repo_defaults);
        assert_eq!(after.active.as_deref(), Some("pot_z"));
        assert_eq!(after.pots["pot_z"].other["settings"]["search.code"], "on");
        let order: Vec<_> = after.pots.keys().map(String::as_str).collect();
        assert_eq!(order, ["pot_z", "pot_a", &created.pot_id]);
    }

    #[test]
    fn competing_settings_all_land() {
        let home = tempfile::tempdir().unwrap();
        let keys = [
            "embedding_cache",
            "embedding_model",
            "profile",
            "ledger.org",
        ];
        std::thread::scope(|scope| {
            for key in keys {
                let store = ConfigStore::new(home.path());
                scope.spawn(move || {
                    for turn in 0..10 {
                        store.set(key, &turn.to_string(), None).unwrap();
                    }
                });
            }
        });
        let stored = ConfigStore::new(home.path()).load().unwrap().global;
        assert_eq!(
            stored,
            keys.map(|key| (key.to_owned(), "9".to_owned())).into()
        );
    }

    #[test]
    fn competing_catalog_changes_all_land() {
        let home = tempfile::tempdir().unwrap();
        std::thread::scope(|scope| {
            for worker in 0..8 {
                let catalog = LocalPotCatalog::new(home.path());
                scope.spawn(move || {
                    for pot in 0..5 {
                        catalog.create(&format!("{worker}-{pot}"), true).unwrap();
                    }
                });
            }
        });
        let state = LocalPotCatalog::new(home.path()).load().unwrap();
        assert_eq!(state.pots.len(), 40);
    }
}
