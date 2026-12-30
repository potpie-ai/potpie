//! Local Potpie home state (`config.json`, `pots.json`, `discovery.json`,
//! `daemon.credential`, `daemon.pid`) with atomic `0600` writes and fail-closed
//! JSON parsing. The Python releases wrote the same files.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::net::IpAddr;
use std::path::{Path, PathBuf};

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use uuid::Uuid;

use potpie_core::protocol::{JsonMap, PROTOCOL_RANGE};

/// Supported format of the local connection record.
pub const DISCOVERY_SCHEMA_VERSION: u32 = 1;
/// File clients read to locate a daemon.
pub const DISCOVERY_FILENAME: &str = "discovery.json";
/// Private file containing this boot's bearer token.
pub const CREDENTIAL_FILENAME: &str = "daemon.credential";
/// File containing the daemon process ID.
pub const PID_FILENAME: &str = "daemon.pid";
/// File containing global and pot-specific settings.
pub const CONFIG_FILENAME: &str = "config.json";
/// Local catalog of pots and source registrations.
pub const POTS_FILENAME: &str = "pots.json";
/// Credential scheme used by the operations endpoint.
pub const AUTHENTICATION_SCHEME: &str = "bearer";
#[cfg(unix)]
const CONSERVATIVE_UDS_PATH_LIMIT: usize = 90;

/// `$XDG_CONFIG_HOME/potpie`, or `~/.config/potpie`.
pub fn config_dir() -> PathBuf {
    let set = std::env::var_os("XDG_CONFIG_HOME").filter(|folder| !folder.is_empty());
    let home = || std::env::home_dir().unwrap_or_default().join(".config");
    set.map_or_else(home, PathBuf::from).join("potpie")
}

/// A failure reading, validating, or updating the local home.
#[derive(Debug, Error)]
pub enum LocalStateError {
    /// A filesystem operation failed.
    #[error("local state I/O error at {path}: {source}")]
    Io {
        /// File or directory involved.
        path: PathBuf,
        /// Underlying operating system error.
        #[source]
        source: std::io::Error,
    },
    /// The file does not decode as the expected JSON record.
    #[error("corrupt or unreadable local JSON at {path}: {message}")]
    CorruptJson {
        /// File that failed to decode.
        path: PathBuf,
        /// Reason decoding failed.
        message: String,
    },
    /// Someone else can have written or read it.
    #[error("{path} is not safe to use: {message}")]
    Unsafe {
        /// File that failed the safety check.
        path: PathBuf,
        /// Ownership or permission problem.
        message: String,
    },
    /// The registry rejects this setting.
    #[error("invalid setting {key:?}: {message}")]
    InvalidSetting {
        /// Requested setting name.
        key: String,
        /// Value or scope constraint that failed.
        message: String,
    },
    /// No pot matches the supplied name or ID.
    #[error("pot not found: {0}")]
    PotNotFound(String),
    /// The selected pot has been retired.
    #[error("pot is archived and cannot accept writes or selection: {0}")]
    PotArchived(String),
    /// A proposed name would shadow a pot ID.
    #[error(
        "'{0}' is another pot's id; a name that shadows an id makes every reference to that \
         pot ambiguous."
    )]
    PotNameIsId(String),
    /// No pot was named and the home has no active pot.
    #[error("no active pot selected; run `potpie pot use <name>` or `potpie setup`")]
    NoActivePot,
    /// The home needs conversion or recovery.
    #[error("{0}")]
    Home(crate::runtime::upgrade::UpgradeError),
    /// The connection record or credential is unusable.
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

/// Atomically write bytes to `path` via sibling temp file + `sync_all` + rename.
/// With `private`, only this user can open the file and its folder. The folder
/// is one that Potpie owns; see [`replace_private`] for a file that can be a link.
pub fn atomic_write_file(path: &Path, bytes: &[u8], private: bool) -> Result<(), LocalStateError> {
    replace(path, bytes, private, private)
}

/// Replaces a private file, and keeps a link a link. The folder that a link
/// leads to can hold other things, so its permissions stay as they are.
pub fn replace_private(path: &Path, bytes: &[u8]) -> Result<(), LocalStateError> {
    let target = fs::canonicalize(path).unwrap_or_else(|_| path.to_owned());
    let folder = |path: &Path| {
        path.parent()
            .and_then(|folder| fs::canonicalize(folder).ok())
    };
    let is_ours = target == path || folder(path) == folder(&target);
    #[cfg(unix)]
    if let Some(folder) = target.parent().filter(|_| !is_ours) {
        use std::os::unix::fs::MetadataExt;
        let mode = fs::metadata(folder).map_or(0, |found| found.mode());
        // Without the sticky bit, anyone could put another file in its place.
        if mode & 0o002 != 0 && mode & 0o1000 == 0 {
            return Err(LocalStateError::Unsafe {
                path: target.clone(),
                message: format!("every user can change its folder {}", folder.display()),
            });
        }
    }
    replace(&target, bytes, true, is_ours)
}

fn replace(
    path: &Path,
    bytes: &[u8],
    private: bool,
    close_folder: bool,
) -> Result<(), LocalStateError> {
    let parent = path.parent().ok_or_else(|| LocalStateError::Io {
        path: path.to_path_buf(),
        source: std::io::Error::new(std::io::ErrorKind::InvalidInput, "path lacks parent"),
    })?;
    fs::create_dir_all(parent).map_err(|e| LocalStateError::Io {
        path: parent.to_path_buf(),
        source: e,
    })?;

    #[cfg(unix)]
    if close_folder {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
    }
    #[cfg(not(unix))]
    let _ = close_folder;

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
        #[cfg(windows)]
        if private {
            close_to_others(&tmp_path)?;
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

/// Lets only the owner, the system and administrators open a file. Without this
/// a file gets the rights of its folder, and a home outside of the user's own
/// folder can be open to everyone on the machine.
#[cfg(windows)]
#[allow(unsafe_code)]
fn close_to_others(path: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::{LocalFree, ERROR_INVALID_FUNCTION, ERROR_NOT_SUPPORTED};
    use windows_sys::Win32::Security::Authorization::{
        ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
    };
    use windows_sys::Win32::Security::{
        SetFileSecurityW, DACL_SECURITY_INFORMATION, PROTECTED_DACL_SECURITY_INFORMATION,
    };
    let rights = "D:P(A;;FA;;;OW)(A;;FA;;;SY)(A;;FA;;;BA)";
    let rights: Vec<u16> = rights.encode_utf16().chain([0]).collect();
    let name: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    let mut descriptor = std::ptr::null_mut();
    // SAFETY: both texts end with a zero and outlive the calls. The first call
    // allocates `descriptor`, which is freed once and not used after that.
    let done = unsafe {
        let parsed = ConvertStringSecurityDescriptorToSecurityDescriptorW(
            rights.as_ptr(),
            SDDL_REVISION_1,
            &mut descriptor,
            std::ptr::null_mut(),
        );
        if parsed == 0 {
            return Err(io::Error::last_os_error());
        }
        let what = DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION;
        let set = SetFileSecurityW(name.as_ptr(), what, descriptor);
        let error = io::Error::last_os_error();
        LocalFree(descriptor);
        if set == 0 {
            Err(error)
        } else {
            Ok(())
        }
    };
    // A file system such as exFAT has no such rights.
    let none = [ERROR_INVALID_FUNCTION, ERROR_NOT_SUPPORTED].map(|code| Some(code as i32));
    match done {
        Err(error) if none.contains(&error.raw_os_error()) => Ok(()),
        done => done,
    }
}

// ---------------------------------------------------------------------------
// Settings Registry (all 17 keys of the Python releases)
// ---------------------------------------------------------------------------

/// Validation and lookup rules for one configuration key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SettingSpec {
    /// Name accepted by `potpie config`.
    pub key: &'static str,
    /// What the setting controls.
    pub description: &'static str,
    /// Fallback when no layer supplies a value.
    pub default_value: Option<&'static str>,
    /// Environment override, if supported.
    pub env_var: Option<&'static str>,
    /// Allowed spellings, or an empty slice for free text.
    pub choices: &'static [&'static str],
    /// Whether this key accepts a local pot override.
    pub pot_scoped: bool,
}

/// Registry shared by configuration validation and help.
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

/// Looks up an exact key without reading the home.
pub fn find_setting(key: &str) -> Option<&'static SettingSpec> {
    SETTINGS.iter().find(|s| s.key == key)
}

/// Settings persisted in one home.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LocalConfigFile {
    /// Settings shared across the home.
    #[serde(default)]
    pub global: BTreeMap<String, String>,
    /// Overrides grouped by pot ID.
    #[serde(default)]
    pub pots: BTreeMap<String, BTreeMap<String, String>>,
}

/// One effective setting and its provenance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedSetting {
    /// Registry name.
    pub key: String,
    /// Winning value, absent when no layer sets it.
    pub value: Option<String>,
    /// Layer that supplied the value.
    pub source: String,
}

/// Manages `<home>/config.json` with 5-layer precedence (`request > pot > env > global > default`).
#[derive(Debug, Clone)]
pub struct ConfigStore {
    home: PathBuf,
}

impl ConfigStore {
    /// Selects a home without creating its settings file.
    pub fn new(home: impl Into<PathBuf>) -> Self {
        Self { home: home.into() }
    }

    /// Returns the settings file in this home.
    pub fn path(&self) -> PathBuf {
        self.home.join(CONFIG_FILENAME)
    }

    /// Reads saved settings, returning defaults for an absent file.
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

    /// Validates the key and scope before saving a global or pot override.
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
        crate::runtime::upgrade::refuse_old(&self.home)?;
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

    /// Removes the selected override and reports whether it existed.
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

    /// Resolves every registered key for the selected scope.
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

/// Persistent identity and lifecycle state of one pot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PotRecord {
    /// Stable ID used to address the pot's stores.
    pub pot_id: String,
    /// User-facing name, which can change.
    pub name: String,
    /// Whether normal selection must refuse the pot.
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
    /// Records indexed by stable pot ID.
    #[serde(default)]
    pub pots: IndexMap<String, PotRecord>,
    /// ID selected outside repository routing.
    #[serde(default)]
    pub active: Option<String>,
    /// Registrations grouped by pot ID.
    #[serde(default)]
    pub sources: IndexMap<String, Vec<SourceRecord>>,
    /// Default pot ID for each repository identity.
    #[serde(default)]
    pub repo_defaults: IndexMap<String, String>,
    /// Unrecognized catalog fields preserved across edits.
    #[serde(flatten)]
    pub other: JsonMap,
}

/// A location registered with a pot, without its contents.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceRecord {
    /// ID used to inspect or remove the registration.
    pub source_id: String,
    /// Provider or source category.
    #[serde(default)]
    pub kind: String,
    /// Display name within the pot.
    #[serde(default)]
    pub name: String,
    /// Path, remote, or provider reference when available.
    #[serde(default)]
    pub location: Option<String>,
    /// Provider metadata preserved on save.
    #[serde(flatten)]
    pub other: JsonMap,
}

/// Catalog entry annotated with the current selection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PotSummary {
    /// Stable ID suitable for subsequent calls.
    pub pot_id: String,
    /// Current display name.
    pub name: String,
    /// Whether the pot is retired.
    pub archived: bool,
    /// Whether this is the home's active pot.
    pub active: bool,
}

/// A field of an archived pot until its data is gone.
const CLEARING: &str = "clearing";

/// File-backed directory of local pots and repository defaults.
#[derive(Debug, Clone)]
pub struct LocalPotCatalog {
    home: PathBuf,
}

impl LocalPotCatalog {
    /// Selects the catalog under a home without reading it.
    pub fn new(home: impl Into<PathBuf>) -> Self {
        Self { home: home.into() }
    }

    /// Returns the path to the pot catalog.
    pub fn path(&self) -> PathBuf {
        self.home.join(POTS_FILENAME)
    }

    /// Reads and validates the catalog before exposing its records.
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
        let corrupt = |message| LocalStateError::CorruptJson {
            path: path.clone(),
            message,
        };
        let state: PotsFile =
            serde_json::from_slice(&raw).map_err(|error| corrupt(error.to_string()))?;
        // The rest of the program takes either for the other.
        match state.pots.iter().find(|(id, pot)| **id != pot.pot_id) {
            Some((id, pot)) => Err(corrupt(format!(
                "the pot {id:?} has the ID {:?} in its own record",
                pot.pot_id
            ))),
            None => Ok(state),
        }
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
        replace_private(&self.path(), &bytes)?;
        Ok(changed)
    }

    /// Summarizes the catalog in stored order.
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

    /// Returns the current selection if one exists.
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

    /// Resolves a live name or ID and saves it as the active pot.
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

/// How a local client reaches the operations listener.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveryTransport {
    /// Socket type, `uds` or `tcp`.
    pub kind: String, // "uds" | "tcp"
    /// Unix socket path or loopback IP address.
    pub address: String,
    /// TCP port, absent for a Unix socket.
    pub port: Option<u16>,
}

/// Protocol versions accepted by the daemon.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveryProtocol {
    /// Lowest supported version, inclusive.
    pub min: i64,
    /// Highest supported version, inclusive.
    pub max: i64,
}

/// How to obtain credentials for this boot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveryAuthentication {
    /// Authentication mechanism advertised to clients.
    pub scheme: String,
    /// Path to the private token, not the token itself.
    pub credential_file: String,
}

/// Published identity and connection parameters of a local daemon.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonDiscovery {
    /// Version of the discovery file layout.
    pub schema_version: u32,
    /// Boot ID clients check during handshake.
    pub instance_id: String,
    /// Process that owns the listener.
    pub pid: u32,
    /// Address of the operations endpoint.
    pub transport: DiscoveryTransport,
    /// Supported operation protocol range.
    pub protocol: DiscoveryProtocol,
    /// Credential scheme and location.
    pub authentication: DiscoveryAuthentication,
}

impl DaemonDiscovery {
    /// Builds a discovery record for a bound listener.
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

/// Where the socket of `home` goes. A system limits the length of its path, so a
/// long home gets a private folder for temporary files instead.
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
    let inside = |folder: PathBuf| {
        folder
            .join(format!("potpie-runtime-{}", owner(home)))
            .join(format!("{hex}.sock"))
    };
    let chosen = inside(env::temp_dir());
    match chosen.as_os_str().len() <= CONSERVATIVE_UDS_PATH_LIMIT {
        true => chosen,
        // TMPDIR can be long too.
        false => inside("/tmp".into()),
    }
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

/// Publishes the credential, process ID, and discovery record for a running daemon.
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

fn is_this_machine(address: &str) -> bool {
    let parsed: Result<IpAddr, _> = address.parse();
    address == "localhost" || parsed.is_ok_and(|address| address.is_loopback())
}

/// Reads a file that only this user can have written or read. `None` means
/// that there is none.
fn read_private(path: &Path) -> Result<Option<Vec<u8>>, LocalStateError> {
    let failed = |source| LocalStateError::Io {
        path: path.to_owned(),
        source,
    };
    let mut file = match fs::File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(failed(error)),
    };
    // The file that is open, because the name can lead elsewhere by now.
    let found = file.metadata().map_err(failed)?;
    let refuse = |message: String| {
        let path = path.to_owned();
        Err(LocalStateError::Unsafe { path, message })
    };
    if !found.is_file() {
        return refuse("it is not a file".to_owned());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if found.uid() != rustix::process::geteuid().as_raw() {
            return refuse("it belongs to another user".to_owned());
        }
        if found.mode() & 0o077 != 0 {
            return refuse(format!(
                "other users can open it; run 'chmod 600 {}'",
                path.display()
            ));
        }
    }
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).map_err(failed)?;
    Ok(Some(bytes))
}

/// Reads and checks the local connection files before returning the bearer token.
pub fn read_daemon_connection(home: &Path) -> Result<(DaemonDiscovery, String), LocalStateError> {
    let disc_path = home.join(DISCOVERY_FILENAME);
    let Some(raw) = read_private(&disc_path)? else {
        return Err(LocalStateError::Discovery(
            "daemon discovery.json is missing; daemon is not running".into(),
        ));
    };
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
    if discovery.transport.kind == "tcp" && !is_this_machine(&discovery.transport.address) {
        return Err(LocalStateError::Unsafe {
            path: disc_path,
            message: "it names another machine, and the credential must not go there".into(),
        });
    }
    let token = read_private(&home.join(CREDENTIAL_FILENAME))?;
    let token = String::from_utf8_lossy(&token.unwrap_or_default())
        .trim()
        .to_owned();
    if token.len() < 32 {
        return Err(LocalStateError::Discovery(
            "daemon credential is invalid".into(),
        ));
    }
    Ok((discovery, token))
}

/// Removes connection files only for the expected daemon instance.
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

    #[cfg(unix)]
    #[test]
    fn a_socket_path_fits_whatever_the_folders_are() {
        let long = format!("/{}", "long/".repeat(30));
        let chosen = select_uds_path(Path::new(&long));
        assert!(chosen.as_os_str().len() <= CONSERVATIVE_UDS_PATH_LIMIT);
        assert_ne!(chosen, select_uds_path(&Path::new(&long).join("other")));
    }

    /// The daemon's token goes only where its own files say, and only if nobody
    /// else can have written them.
    #[test]
    fn the_files_of_a_daemon_are_checked_before_use() {
        let home = tempfile::tempdir().unwrap();
        let publish = |address: &str| {
            let transport = DiscoveryTransport {
                kind: "tcp".into(),
                address: address.into(),
                port: Some(9),
            };
            let discovery = DaemonDiscovery::new(home.path(), "i".into(), 1, transport);
            write_daemon_records(home.path(), &discovery, &"k".repeat(64)).unwrap();
        };
        let is_unsafe = || {
            let read = read_daemon_connection(home.path());
            matches!(read, Err(LocalStateError::Unsafe { .. }))
        };
        publish("127.0.0.1");
        assert!(read_daemon_connection(home.path()).is_ok());
        for other in ["192.0.2.1", "0.0.0.0", "localhost.example"] {
            publish(other);
            assert!(is_unsafe(), "{other}");
        }
        publish("::1");
        #[cfg(unix)]
        for name in [CREDENTIAL_FILENAME, DISCOVERY_FILENAME] {
            use std::os::unix::fs::PermissionsExt;
            let set = |mode| {
                let mode = fs::Permissions::from_mode(mode);
                fs::set_permissions(home.path().join(name), mode).unwrap();
            };
            set(0o644);
            assert!(is_unsafe(), "{name}");
            set(0o600);
            assert!(!is_unsafe());
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_catalog_leaves_its_folder_as_it_was() {
        use std::os::unix::fs::PermissionsExt;
        let (home, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o7777;
        let set = |mode| {
            fs::set_permissions(other.path(), fs::Permissions::from_mode(mode)).unwrap();
        };
        let target = other.path().join("pots.json");
        fs::write(&target, "{}").unwrap();
        let catalog = LocalPotCatalog::new(home.path());
        std::os::unix::fs::symlink(&target, catalog.path()).unwrap();
        set(0o755);
        catalog.create("one", true).unwrap();
        assert_eq!((mode(other.path()), mode(&target)), (0o755, 0o600));
        assert!(catalog.path().is_symlink());
        // Everyone could replace the file there.
        set(0o777);
        assert!(catalog.create("two", true).is_err());
        assert_eq!(mode(other.path()), 0o777);

        // The home itself is Potpie's.
        fs::set_permissions(home.path(), fs::Permissions::from_mode(0o755)).unwrap();
        fs::remove_file(catalog.path()).unwrap();
        catalog.create("one", true).unwrap();
        assert_eq!(mode(home.path()), 0o700);
    }

    #[test]
    fn a_catalog_with_two_ids_for_a_pot_is_refused() {
        let home = tempfile::tempdir().unwrap();
        let catalog = LocalPotCatalog::new(home.path());
        let written = r#"{"pots": {"pot_one": {"pot_id": "pot_two", "name": "default"}}}"#;
        fs::write(catalog.path(), written).unwrap();
        let corrupt = |error| matches!(error, LocalStateError::CorruptJson { .. });
        assert!(corrupt(catalog.create("default", true).unwrap_err()));
        let renamed = catalog.rename("default", "other").unwrap_err();
        assert_eq!(renamed.code, "local_state_unreadable");
        assert_eq!(fs::read_to_string(catalog.path()).unwrap(), written);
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
