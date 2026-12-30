//! The upgrade of a home that an older release wrote (`UPG-1` to `UPG-17` in
//! `spec/rust-port/core-invariants.md`). [`Attempt`] converts the data of a
//! Python release, and [`native`] that of an older native one.
//!
//! `HomeUpgrade.tla` models the steps of `Attempt`: read and convert, check
//! again, switch, move the old stores away, convert what came too late, and
//! delete the backup unless [`leftovers`] finds what only it has.

mod alive;
mod convert;
mod leftovers;
mod native;
mod sources;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File, TryLockError};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use potpie_core::identity::pot_dir_name;
use potpie_store::{LocalStoreOptions, PotId, ResourceStore, StoreError};
use potpie_store_local::adopt::WholePot;
use potpie_store_local::upgrade::same_bytes;
use potpie_store_local::{LmdbStore, SqliteResourceStore};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::runtime::config::{
    atomic_write_file, open_lock, ConfigStore, LocalPotCatalog, LocalStateError, PotsFile,
    CONFIG_FILENAME, POTS_FILENAME,
};
use native::FORMAT_4;
pub use sources::Env;
use sources::{Graph, PotDocuments};

/// The format that this release writes.
pub const FORMAT: u64 = 5;
const FORMAT_FILE: &str = "format.json";
const STORES: &str = "stores";
const PARTIAL: &str = "stores.partial";
/// The stores of format 4 while the new ones take their name.
const REPLACED: &str = "stores.replaced";
/// The stores that a late write made old, while their successor takes their place.
const STALE: &str = "stores.stale";
/// A file in the new stores while nobody has opened them for work. Stores
/// without it are never removed for another upgrade (`UPG-10`).
const UNUSED: &str = "unused";
/// The pot that keeps the records of an old graph that belonged to no pot (`UPG-14`).
const NO_POT: &str = "records-of-no-pot";
const LOCK_WAIT: Duration = Duration::from_secs(120);
/// What the backup and the new stores need beside the old files.
const SPARE_BYTES: u64 = 50_000_000;

/// The files of old stores, which move to the backup. Those with `true` are
/// what the upgrade reads. An old release would make them again, so something
/// that it cannot open takes their place.
const OLD: [(&str, bool, Fence); 15] = [
    ("context_graph", false, Fence::File),
    ("graph.json", true, Fence::Folder),
    ("ladybug.db", false, Fence::Folder),
    ("ladybug.db.wal", false, Fence::None),
    ("graph_plans.sqlite", true, Fence::Folder),
    ("graph_plans.sqlite-wal", true, Fence::None),
    ("graph_plans.sqlite-shm", false, Fence::None),
    ("graph_plans.sqlite.initialized", false, Fence::None),
    ("graph_plans.json", true, Fence::Folder),
    ("graph_inbox.json", true, Fence::Folder),
    ("resources", true, Fence::File),
    ("graph_commits.sqlite", false, Fence::None),
    ("rollback_previews.sqlite", false, Fence::None),
    ("nudge_sessions.json", false, Fence::None),
    ("index", false, Fence::None),
];

/// The files that the backup gets a copy of, because the new home goes on with
/// them.
const SETTINGS: [&str; 3] = [FORMAT_FILE, CONFIG_FILENAME, POTS_FILENAME];

#[derive(Clone, Copy, PartialEq)]
enum Fence {
    None,
    File,
    Folder,
}

const FENCE: &str = "A newer Potpie upgraded this home, and only that one can open it. \
                     'potpie setup' of the newer Potpie says whether there is a backup.\n";
/// The text of the first native releases.
const OLDER_FENCE: &str = "A newer Potpie upgraded this home. The old data is in the folder \
                           'backups'. Use the newer Potpie, or run 'potpie setup \
                           --restore-backup'.\n";
const FENCE_FILE: &str = "UPGRADED.txt";

/// Why a home cannot be opened or upgraded.
#[derive(Debug, Clone, PartialEq)]
pub struct UpgradeError {
    /// Stable error identifier for recovery tooling.
    pub code: &'static str,
    /// Explanation suitable for the operator.
    pub message: String,
    /// Suggested recovery step, when known.
    pub next_action: Option<String>,
}

impl UpgradeError {
    pub(crate) fn new(code: &'static str, message: String) -> Self {
        Self {
            code,
            message,
            next_action: None,
        }
    }

    pub(crate) fn next(mut self, action: impl Into<String>) -> Self {
        self.next_action = Some(action.into());
        self
    }
}

impl fmt::Display for UpgradeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)?;
        match &self.next_action {
            Some(action) => write!(f, "; {action}"),
            None => Ok(()),
        }
    }
}

impl std::error::Error for UpgradeError {}

impl From<StoreError> for UpgradeError {
    fn from(error: StoreError) -> Self {
        Self::new("upgrade_failed", error.to_string())
    }
}

impl From<LocalStateError> for UpgradeError {
    fn from(error: LocalStateError) -> Self {
        if let LocalStateError::Home(error) = error {
            return error;
        }
        Self::new("local_state_unreadable", error.to_string())
    }
}

fn io(path: &Path, error: std::io::Error) -> UpgradeError {
    UpgradeError::new("upgrade_failed", format!("{}: {error}", path.display()))
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<Option<T>, UpgradeError> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(io(path, error)),
    };
    serde_json::from_slice(&bytes).map(Some).map_err(|error| {
        let message = format!("{}: {error}", path.display());
        UpgradeError::new("local_state_unreadable", message)
    })
}

/// `format.json`. Fields that this release does not know stay in it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Marker {
    format: u64,
    #[serde(default)]
    written_by: String,
    /// The new stores do not have their name yet, or the ones of format 4 are
    /// not deleted yet (`UPG-16`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    replacing: bool,
    /// The upgrade from a Python release, whose backup is still there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    upgrade: Option<Switched>,
    #[serde(flatten)]
    other: Map<String, Value>,
}

/// What the switch leaves for the steps after it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Switched {
    from: u64,
    /// The folder under `backups`.
    backup: String,
    /// The hash of each old file that the upgrade read.
    read: BTreeMap<String, String>,
    /// What the upgrade would have read, but was not there.
    #[serde(default)]
    absent: Vec<String>,
    /// The old graph files that are not in the home, by the name in `read`.
    outside: BTreeMap<String, PathBuf>,
    /// The hash of what a caller can write, for each pot (`UPG-8`).
    start: BTreeMap<String, [String; 2]>,
    /// The old files with a write that came too late, once it is known
    /// (`UPG-5`).
    late: Option<Vec<String>>,
    /// The hash of each old file that the conversion does not read. A build that
    /// kept every backup did not need it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unread: Option<BTreeMap<String, String>>,
    /// What is only in the old home (`UPG-17`). That build did not say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    only: Option<Vec<String>>,
    /// The backup is on its way out, and nobody can go back to it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    deleting: bool,
    /// The hash of each file in the finished backup.
    #[serde(default)]
    kept: Option<BTreeMap<String, String>>,
    /// Someone goes back to the old home.
    #[serde(default)]
    restoring: bool,
    /// The variables that said where the old graph is, so that a conversion
    /// after the switch reads the same one (`UPG-5`). An address, which can
    /// hold a password, is read again instead.
    #[serde(default)]
    env: BTreeMap<String, String>,
}

/// The state of a home.
enum Found {
    Fresh,
    Old(u64),
    Current(Box<Marker>),
}

fn find(home: &Path) -> Result<Found, UpgradeError> {
    let path = home.join(FORMAT_FILE);
    let Some(marker) = read_json::<Marker>(&path)? else {
        if let Err(lost) = refuse_switched(home) {
            // Someone else can have made the marker and then the stores since.
            return if path.exists() { find(home) } else { Err(lost) };
        }
        let is_old = OLD.iter().any(|(name, ..)| home.join(name).exists()) || names_old(home)?;
        if is_old {
            return Ok(Found::Old(1));
        }
        refuse_nameless(home)?;
        return Ok(Found::Fresh);
    };
    match marker.format {
        FORMAT => Ok(Found::Current(Box::new(marker))),
        // Stores that are in format 5 already come out of its step as they were.
        FORMAT_4 => {
            // An upgrade to format 4 that stopped while it put a late write in
            // place has no folder `stores` either, and goes on (`UPG-5`).
            let upgrade = marker.upgrade.as_ref();
            if upgrade.is_none_or(|one| one.late.is_some()) {
                refuse_nameless(home)?;
            }
            Ok(Found::Old(FORMAT_4))
        }
        old @ 1..FORMAT_4 => {
            refuse_switched(home)?;
            Ok(Found::Old(old))
        }
        newer => {
            let written_by = &marker.written_by;
            let message = format!(
                "the data in {} is in format {newer}, written by {written_by}; this release \
                 reads format {FORMAT}",
                home.display()
            );
            Err(UpgradeError::new("home_too_new", message).next("upgrade Potpie"))
        }
    }
}

/// Refuses a home that was in this format and does not say so any more
/// (`UPG-10`). Its stores can have the only copy of a write.
fn refuse_switched(home: &Path) -> Result<(), UpgradeError> {
    let stores = home.join(STORES);
    let is_used = stores.exists() && !stores.join(UNUSED).exists();
    if !is_used && !OLD.iter().any(|(name, ..)| is_fence(&home.join(name))) {
        return Ok(());
    }
    // The step from format 4 accepts the stores of both formats.
    let next = match stores.exists() {
        true => format!(
            "keep the folder 'stores', and put format.json back. Without a copy of it, write \
             {{\"format\": {FORMAT_4}}} to it and run 'potpie setup' to go on with that data"
        ),
        false => "put format.json and the folder 'stores' back from a copy of the home".to_owned(),
    };
    Err(format_lost(home).next(next))
}

/// Refuses a home that lost `format.json`, or has an older one, while its new
/// stores do not have their name yet.
fn refuse_nameless(home: &Path) -> Result<(), UpgradeError> {
    if home.join(STORES).exists() || !home.join(PARTIAL).join(UNUSED).exists() {
        return Ok(());
    }
    Err(format_lost(home).next(
        "keep the folders 'stores.partial' and 'stores.replaced', and put format.json back from \
         a copy of the home",
    ))
}

fn format_lost(home: &Path) -> UpgradeError {
    let message = format!(
        "{} was in format {FORMAT_4} or later, but {} is lost or older than its data",
        home.display(),
        home.join(FORMAT_FILE).display()
    );
    UpgradeError::new("home_format_lost", message)
}

/// Whether the settings name an old backend and there are pots. The graph can
/// then be anywhere.
fn names_old(home: &Path) -> Result<bool, UpgradeError> {
    let settings = ConfigStore::new(home).load()?.global;
    let backend = settings.get("backend");
    let is_old = backend.is_some_and(|name| !matches!(&**name, "" | "lmdb" | "memory"));
    Ok(is_old && home.join("pots.json").exists())
}

fn upgrade_first(home: &Path, from: u64) -> UpgradeError {
    let (release, next) = match from {
        FORMAT_4 => (
            "an older release",
            "run 'potpie setup', which upgrades it and deletes the old stores; to go back to \
             that release later, copy the home first",
        ),
        _ => (
            "a Python release",
            "run 'potpie setup', which upgrades it and keeps a backup only of data that the new \
             stores do not have; to go back to that release later, copy the home first",
        ),
    };
    let message = format!("{} was written by {release} of Potpie", home.display());
    UpgradeError::new("home_needs_upgrade", message).next(next)
}

/// Refuses a home whose settings an upgrade still has to read (`UPG-12`).
pub(crate) fn refuse_old(home: &Path) -> Result<(), LocalStateError> {
    let refused = match find(home) {
        Ok(Found::Old(from)) => upgrade_first(home, from),
        Ok(Found::Current(marker)) if marker.is_restoring() => restore_first(),
        Ok(_) => return Ok(()),
        Err(error) => error,
    };
    Err(LocalStateError::Home(refused))
}

/// Makes sure that the stores of `home` can be opened (`UPG-1`), and returns
/// their folder.
pub fn stores_folder(home: &Path) -> Result<PathBuf, UpgradeError> {
    settle(home, None, &|name| std::env::var(name).ok())
}

/// `stores_folder`, with what an upgrade that has to read an old graph again
/// needs (`UPG-5`).
fn settle(home: &Path, reader: Option<&Path>, env: Env<'_>) -> Result<PathBuf, UpgradeError> {
    fs::create_dir_all(home).map_err(|error| io(home, error))?;
    match find(home)? {
        Found::Current(marker) if marker.is_settled() => {}
        Found::Old(from) => return Err(upgrade_first(home, from)),
        Found::Fresh | Found::Current(_) => {
            let _alone = lock(&home.join("migration.lock"), LOCK_WAIT)?;
            // Someone else can have done it in the meantime.
            match find(home)? {
                Found::Old(from) => return Err(upgrade_first(home, from)),
                Found::Fresh => Marker::new().write(home)?,
                Found::Current(marker) if marker.is_restoring() => return Err(restore_first()),
                Found::Current(marker) => drop(finish(home, *marker, reader, env)?),
            }
        }
    }
    Ok(home.join(STORES))
}

fn restore_first() -> UpgradeError {
    let message = "the old home is only partly back".to_owned();
    UpgradeError::new("restore_unfinished", message)
        .next("run 'potpie setup --restore-backup' again")
}

impl Marker {
    fn new() -> Self {
        Self {
            format: FORMAT,
            written_by: format!("potpie {}", env!("CARGO_PKG_VERSION")),
            ..Self::default()
        }
    }

    fn is_settled(&self) -> bool {
        let upgrade = self.upgrade.as_ref();
        let is_over = |one: &Switched| one.late.is_some() && !one.restoring && !one.deleting;
        !self.replacing && upgrade.is_none_or(is_over)
    }

    fn is_restoring(&self) -> bool {
        self.upgrade.as_ref().is_some_and(|one| one.restoring)
    }

    fn write(&self, home: &Path) -> Result<(), UpgradeError> {
        let path = home.join(FORMAT_FILE);
        let bytes = serde_json::to_vec_pretty(self).map_err(|error| {
            UpgradeError::new("upgrade_failed", format!("{}: {error}", path.display()))
        })?;
        atomic_write_file(&path, &bytes, true)?;
        sync_folder(home)
    }
}

/// Makes the names in a folder safe against a power failure.
fn sync_folder(folder: &Path) -> Result<(), UpgradeError> {
    if cfg!(unix) {
        let opened = File::open(folder).and_then(|folder| folder.sync_all());
        opened.map_err(|error| io(folder, error))?;
    }
    Ok(())
}

fn sync_all(path: &Path) -> Result<(), UpgradeError> {
    if path.is_dir() {
        for one in fs::read_dir(path).map_err(|error| io(path, error))? {
            sync_all(&one.map_err(|error| io(path, error))?.path())?;
        }
        return sync_folder(path);
    }
    let opened = File::options().read(true).write(true).open(path);
    opened
        .and_then(|file| file.sync_all())
        .map_err(|error| io(path, error))
}

fn remove(path: &Path) -> Result<(), UpgradeError> {
    let done = match fs::symlink_metadata(path) {
        Err(_) => return Ok(()),
        Ok(found) if found.is_dir() => fs::remove_dir_all(path),
        Ok(_) => fs::remove_file(path),
    };
    done.map_err(|error| io(path, error))
}

/// Whether there is something. An error is not the same as nothing.
fn is_there(path: &Path) -> Result<bool, UpgradeError> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(io(path, error)),
    }
}

/// Removes new stores that the home does not use. They lose their name first,
/// because half of them could look like stores in use.
fn remove_stores(home: &Path) -> Result<(), UpgradeError> {
    let (stores, partial) = (home.join(STORES), home.join(PARTIAL));
    remove(&partial)?;
    if is_there(&stores)? {
        fs::rename(&stores, &partial).map_err(|error| io(&stores, error))?;
        sync_folder(home)?;
        remove(&partial)?;
    }
    Ok(())
}

fn mark_unused(stores: &Path) -> Result<(), UpgradeError> {
    let path = stores.join(UNUSED);
    fs::write(&path, b"").map_err(|error| io(&path, error))?;
    sync_all(&path)?;
    sync_folder(stores)
}

/// Takes the lock of a file, which the Python releases take in the same way.
fn lock(path: &Path, wait: Duration) -> Result<File, UpgradeError> {
    let file = open_lock(path).map_err(|error| io(path, error))?;
    let end = Instant::now() + wait;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(TryLockError::WouldBlock) if Instant::now() < end => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(TryLockError::WouldBlock) => {
                let message = format!("another Potpie process holds {}", path.display());
                return Err(UpgradeError::new("home_in_use", message)
                    .next("stop it, such as with 'potpie daemon stop', and try again"));
            }
            Err(TryLockError::Error(error)) => return Err(io(path, error)),
        }
    }
}

/// The lock that says that a daemon has the stores open.
pub fn hold_as_daemon(home: &Path) -> Result<File, UpgradeError> {
    lock(&home.join("daemon.runtime.lock"), Duration::from_secs(5))
}

/// Whether a daemon or an upgrade has the stores of `home`.
pub fn is_in_use(home: &Path) -> bool {
    let path = home.join("daemon.runtime.lock");
    let file = path.exists().then(|| open_lock(&path).ok()).flatten();
    file.is_some_and(|file| matches!(file.try_lock(), Err(TryLockError::WouldBlock)))
}

/// Nobody else changes the home while this lives (`UPG-2`).
fn alone(home: &Path) -> Result<Vec<File>, UpgradeError> {
    let mut held = vec![
        lock(&home.join("migration.lock"), LOCK_WAIT)?,
        hold_as_daemon(home)?,
    ];
    // Releases before 2.0.2 took no lock, but wrote down their process.
    alive::refuse_daemon(home)?;
    for name in [
        "graph.json",
        "graph_plans.json",
        "graph_inbox.json",
        CONFIG_FILENAME,
        POTS_FILENAME,
    ] {
        let path = home.join(format!("{name}.lock"));
        held.push(lock(&path, Duration::from_secs(30))?);
    }
    Ok(held)
}

/// What an upgrade did.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Report {
    /// Home format before conversion.
    pub from_format: u64,
    /// Number of pots converted.
    pub pots: usize,
    /// Number of entity rows copied.
    pub entities: usize,
    /// Number of claim rows copied.
    pub claims: usize,
    /// Number of mutation plans copied.
    pub plans: usize,
    /// Number of queued work items copied.
    pub inbox_items: usize,
    /// Number of documents migrated.
    pub documents: usize,
    /// Plans that were open and need a new proposal (`UPG-7`).
    pub to_propose_again: usize,
    /// Backup of the standard store locations, including files nested inside
    /// moved directories. Nothing if the upgrade deleted the old data (`UPG-16`
    /// and `UPG-17`). Other paths stay in place. On Unix, a symbolic link in the
    /// backup still depends on its target. Back up targets and custom graph
    /// paths separately, including any Ladybug `.wal` file or FalkorDB Lite
    /// `appendonlydir` directory.
    pub backup: Option<PathBuf>,
    /// Old files with a write during the upgrade, which then converted the old
    /// stores again (`UPG-5`). It does not read each of these files.
    pub late_writes: Vec<String>,
    /// What is only in the backup (`UPG-17`).
    pub only_in_backup: Vec<String>,
    /// Conversion details that may require operator attention.
    pub notes: Vec<String>,
}

impl Report {
    /// Formats the conversion counts and follow-up actions for setup.
    pub fn summary(&self) -> String {
        let old = match &self.backup {
            Some(backup) => stays(backup, &self.only_in_backup),
            None => "The old stores are deleted, and an older release cannot open this home".into(),
        };
        let mut text = format!(
            "upgraded from format {} to {FORMAT}: {} pots, {} entities, {} claims, {} plans, \
             {} inbox items and {} documents. {}",
            self.from_format,
            self.pots,
            self.entities,
            self.claims,
            self.plans,
            self.inbox_items,
            self.documents,
            old
        );
        if self.to_propose_again > 0 {
            let count = self.to_propose_again;
            text += &format!(". {count} open plans need a new proposal");
        }
        if !self.late_writes.is_empty() {
            let late = self.late_writes.join(", ");
            // It does not say that these are converted. The upgrade does not
            // read each of them (`UPG-17`).
            text += &format!(
                ". Because of a write to these files meanwhile, the upgrade converted the old \
                 stores again: {late}"
            );
        }
        for note in &self.notes {
            text += &format!(". {note}");
        }
        text
    }
}

fn stays(backup: &Path, only: &[String]) -> String {
    // An upgrade that an earlier release began does not know the reason.
    if only.is_empty() {
        return format!("The old data is in {}", backup.display());
    }
    format!(
        "The backup {} stays, because only it has: {}",
        backup.display(),
        only.join("; ")
    )
}

/// Says why the home still has a backup, if its upgrade had a reason.
pub fn kept_backup(home: &Path) -> Option<String> {
    let marker = read_json::<Marker>(&home.join(FORMAT_FILE)).ok()??;
    let upgrade = marker.upgrade?;
    let only = upgrade.only.filter(|only| !only.is_empty())?;
    let backup = home.join("backups").join(&upgrade.backup);
    backup.is_dir().then(|| stays(&backup, &only))
}

/// Upgrades a home of an older release. Nothing if it needs none.
///
/// `reader` is the Python that reads FalkorDB and Ladybug graphs.
pub fn upgrade(
    home: &Path,
    reader: Option<&Path>,
    env: Env<'_>,
) -> Result<Option<Report>, UpgradeError> {
    fs::create_dir_all(home).map_err(|error| io(home, error))?;
    if !matches!(find(home)?, Found::Old(_)) {
        return settle(home, reader, env).map(|_| None);
    }
    let home = &fs::canonicalize(home).map_err(|error| io(home, error))?;
    let _alone = alone(home)?;
    let Found::Old(from) = find(home)? else {
        return Ok(None);
    };
    if from == FORMAT_4 {
        return native::upgrade(home, reader, env).map(Some);
    }
    let ready = Attempt::convert(home, home, from, reader, env)
        .and_then(|attempt| attempt.compare().map(|()| attempt))
        .and_then(|attempt| attempt.check().map(|()| attempt));
    if ready.is_err() {
        // It can be as large as the old home. The next attempt removes it too.
        let _ = remove(&home.join(PARTIAL));
    }
    ready?.switch(reader, env).map(Some)
}

/// New stores beside an old home that is still the current one.
struct Attempt<'a> {
    home: &'a Path,
    graph: Graph,
    pots: BTreeMap<String, (WholePot, PotDocuments)>,
    switched: Switched,
    report: Report,
}

impl<'a> Attempt<'a> {
    /// Reads the old stores in `source`, which is the home, or its backup when
    /// a late write came (`UPG-5`), and builds new stores beside the current ones.
    fn convert(
        home: &'a Path,
        source: &Path,
        from: u64,
        reader: Option<&Path>,
        env: Env<'_>,
    ) -> Result<Self, UpgradeError> {
        match source == home {
            // The home does not use what an earlier attempt left.
            true => remove_stores(home)?,
            // The current stores stay until their successor is complete.
            false => remove(&home.join(PARTIAL))?,
        }
        let seen = std::cell::RefCell::new(BTreeMap::new());
        let recorded = |name: &str| {
            let mut value = env(name);
            if let Some(path) = value.as_mut().filter(|_| name.ends_with("_PATH")) {
                // A later command can run in another folder.
                if let Ok(whole) = std::path::absolute(path.trim()) {
                    *path = whole.to_string_lossy().into_owned();
                }
            }
            if let Some(value) = value.as_ref().filter(|_| !name.ends_with("_URL")) {
                seen.borrow_mut().insert(name.to_owned(), value.clone());
            }
            value
        };
        let graph = Graph::of(source, &recorded)?.moved(home, source);
        let others = other_graphs(source, &graph);
        let is_missing = !graph.exists() && graph != Graph::Nothing;
        if is_missing && others.iter().any(|path| can_be_meant(path)) {
            let message = format!(
                "the settings name a graph that is not there, but {}",
                others
                    .iter()
                    .filter(|path| can_be_meant(path))
                    .map(|path| format!("{} belongs to another backend", path.display()))
                    .collect::<Vec<_>>()
                    .join(", and ")
            );
            return Err(UpgradeError::new("old_graph_unclear", message).next(
                "name the backend that has your data, such as with \
                 'CONTEXT_ENGINE_BACKEND=embedded potpie setup'. With 'in_memory', the upgrade \
                 starts with an empty graph",
            ));
        }
        if let Graph::FalkorLite { file, .. } = &graph {
            alive::stop_graph_server(file)?;
        }
        for file in &others {
            // It saves its graph now, and not when somebody deletes the file. One
            // that does not stop has a graph that counts as not read.
            let _ = alive::stop_graph_server(file);
        }
        let old = OLD.iter().map(|(name, ..)| source.join(name));
        let needed: u64 = old
            .chain(graph.files())
            .map(|path| sources::size(&path))
            .sum();
        let free = fs4::available_space(home).map_err(|error| io(home, error))?;
        // A copy for the reader, the document that it writes and the new stores.
        check_space(needed.saturating_mul(4), free)?;

        let Hashes {
            read,
            absent,
            outside,
        } = hashes(source, &graph)?;
        let unread = leftovers::unread(source, &read)?;
        let staging = home.join(PARTIAL);
        let scratch = staging.join("scratch");
        fs::create_dir_all(&scratch).map_err(|error| io(&scratch, error))?;
        restrict(&staging)?;
        let mut document = graph.read(&scratch, reader)?;
        let strays = std::mem::take(&mut document.strays);
        let names = std::mem::take(&mut document.others);
        // A graph on a server stays there, so the backup has nothing more.
        let on_server = match graph {
            Graph::FalkorServer { .. } => std::mem::take(&mut document.partial),
            _ => Vec::new(),
        };
        let mut records = sources::records(source, document, &scratch)?;
        let mut plans = records.plans.iter();
        if !graph.exists() && plans.any(|plan| plan["status"] == "committed") {
            // A variable of the old daemon can name the place, and be missing here.
            let files = graph.files();
            records.partial.extend(files.first().map(|file| {
                let file = file.display();
                format!(
                    "a way back to the graph {file}, which was not there, but committed plans \
                     wrote to it"
                )
            }));
        }
        remove(&scratch)?;
        let refuse = |message| UpgradeError::new("old_home_unreadable", message);
        let convert::Converted {
            mut pots,
            to_propose_again,
            shortened,
            partial,
        } = convert::pots(records).map_err(refuse)?;
        let catalog = LocalPotCatalog::new(home).load()?;
        for id in catalog.pots.keys() {
            pots.entry(id.clone()).or_default();
        }
        // Where each pot's documents are. A folder of documents that no pot
        // names becomes a pot of that name, because the old folder name is all
        // that is left of its pot's ID.
        let mut folders: BTreeMap<String, String> = pots
            .keys()
            .map(|id| (id.clone(), pot_dir_name(id)))
            .collect();
        let mut notes = Vec::new();
        let mut new_pot = |id: &str, folder: String, what: String| match folders.contains_key(id) {
            true => Err(UpgradeError::new(
                "old_home_unreadable",
                format!("{what}, and a pot named {id} is there already"),
            )),
            false => {
                folders.insert(id.to_owned(), folder);
                notes.push(format!("{what}, and is in the pot {id} now"));
                Ok(())
            }
        };
        for name in sources::unknown_documents(source, pots.keys())? {
            new_pot(
                &name,
                name.clone(),
                format!("resources/{name} belongs to no pot"),
            )?;
            pots.entry(name).or_default();
        }
        if !strays.is_empty() {
            let count = strays.len();
            let what = format!("{count} records of the graph belonged to no pot");
            new_pot(NO_POT, pot_dir_name(NO_POT), what)?;
            let pot = pots.entry(NO_POT.to_owned()).or_default();
            for (at, record) in strays.into_iter().enumerate() {
                pot.legacy.insert(format!("stray/{at:09}"), record);
            }
        }

        let mut report = Report {
            from_format: from,
            to_propose_again,
            ..Report::default()
        };
        let mut made = BTreeMap::new();
        for (id, pot) in pots {
            let old = sources::documents(source, &folders[&id])?;
            report.pots += 1;
            report.entities += pot.entities.len();
            report.claims += pot.claims.len();
            report.plans += pot.plans.len();
            report.inbox_items += pot.inbox.len();
            report.documents += old.documents.len();
            made.insert(id, (pot, old));
        }
        let start = write_stores(&staging, &made, |_, _, _| Ok(()))?;
        let old = leftovers::Old {
            home: source,
            graph: &graph,
            others: &others,
            names: &names,
            partial: &partial,
            folders: &folders,
            pots: &made,
        };
        let only = leftovers::find(&old, reader, env, &scratch)?;
        mark_unused(&staging)?;
        sync_all(&staging)?;
        if shortened > 0 {
            let note = format!(
                "{shortened} names had more than 511 bytes and are shorter now; each full name is \
                 in a property that starts with 'legacy_'"
            );
            report.notes.push(note);
        }
        report.notes.extend(notes);
        report.only_in_backup.clone_from(&only);
        if let Graph::FalkorServer { name, .. } = &graph {
            let note = format!(
                "the graph {name} stays on its FalkorDB server, and nothing reads it any more"
            );
            report.notes.push(note);
            let only = on_server
                .iter()
                .map(|what| format!("only that server has {what}"));
            report.notes.extend(only);
        }
        Ok(Self {
            home,
            graph,
            pots: made,
            switched: Switched {
                from,
                backup: format!("{}-f{from}-to-f{FORMAT}", stamp()),
                read,
                absent,
                outside,
                start,
                late: None,
                unread: Some(unread),
                only: Some(only),
                deleting: false,
                kept: None,
                restoring: false,
                env: seen.into_inner(),
            },
            report,
        })
    }

    /// Compares the new stores, now that they are synced, with what was read
    /// (`UPG-6`). It writes them a second time and reads that copy back. The
    /// first ones must then have the same bytes, so this covers each table and
    /// index, also one that no read shows.
    fn compare(&self) -> Result<(), UpgradeError> {
        let staging = self.home.join(PARTIAL);
        let scratch = staging.join("scratch");
        remove(&scratch)?;
        // An old graph can be packed, and its size does not say this one.
        let free = fs4::available_space(self.home).map_err(|error| io(self.home, error))?;
        check_space(sources::size(&staging), free)?;
        write_stores(&scratch, &self.pots, |graphs, texts, id| {
            let (pot, old) = &self.pots[id];
            let pot_id = PotId(id.to_owned());
            if !pot.is_empty() {
                same(id, "records", graphs.whole(&pot_id)? == *pot)?;
            }
            if !old.documents.is_empty() || !old.highest.is_empty() {
                same(id, "documents", texts.export(&pot_id)? == old.documents)?;
                let mut highest: BTreeMap<_, _> = old.highest.iter().cloned().collect();
                for (slug, revisions) in &old.documents {
                    let last = revisions.last().map_or(0, |last| last.manifest.revision);
                    let known = highest.entry(slug.clone()).or_default();
                    *known = last.max(*known);
                }
                let kept = texts.highest(&pot_id)?;
                same(id, "revision counts", kept.into_iter().eq(highest))?;
            }
            Ok(())
        })?;
        for kind in ["graphs", "documents"] {
            let (new, again) = (staging.join(kind), scratch.join(kind));
            let Some(file) = difference(&new, &again)? else {
                continue;
            };
            let name = file.strip_prefix(&staging).unwrap_or(&file).display();
            let is_in = |id: &&String| file.starts_with(new.join(pot_dir_name(id)));
            let pot = self.pots.keys().find(is_in);
            let pot = pot.map_or(String::new(), |id| format!(" of pot {id}"));
            let message = format!("the file {name}{pot} is not as the conversion wrote it");
            return Err(UpgradeError::new("upgrade_incomplete", message)
                .next("the old data is as it was; try again, and report this if it comes back"));
        }
        remove(&scratch)?;
        sync_all(&staging)
    }

    /// Nothing wrote to the old stores since they were read (`UPG-5`).
    fn check(&self) -> Result<(), UpgradeError> {
        if hashes(self.home, &self.graph)?.read == self.switched.read {
            return Ok(());
        }
        let message = "an old release changed the home during its upgrade".to_owned();
        Err(UpgradeError::new("home_in_use", message)
            .next("stop every older Potpie, and run 'potpie setup' again"))
    }

    /// Makes the new stores the current ones (`UPG-4`).
    fn switch(self, reader: Option<&Path>, env: Env<'_>) -> Result<Report, UpgradeError> {
        let Self {
            home,
            switched,
            mut report,
            ..
        } = self;
        let backup = home.join("backups").join(&switched.backup);
        fs::create_dir_all(&backup).map_err(|error| io(&backup, error))?;
        restrict(&home.join("backups"))?;
        restrict(&backup)?;
        for name in SETTINGS {
            sources::copy(&home.join(name), &backup.join(name))?;
        }
        sync_all(&backup)?;
        sync_folder(&home.join("backups"))?;
        let stores = home.join(STORES);
        fs::rename(home.join(PARTIAL), &stores).map_err(|error| io(&stores, error))?;
        sync_folder(home)?;

        let old: Marker = read_json(&home.join(FORMAT_FILE))?.unwrap_or_default();
        let marker = Marker {
            upgrade: Some(switched),
            other: old.other,
            ..Marker::new()
        };
        marker.write(home)?;
        let (late, carried) = finish(home, marker, reader, env)?;
        if let Some(carried) = carried {
            report = Report {
                notes: report.notes,
                ..carried
            };
        }
        report.late_writes = late;
        report.backup = is_there(&backup)?.then_some(backup);
        Ok(report)
    }
}

/// Ends an upgrade after its switch. It can start again at any step. It returns
/// the old files that got a write after the upgrade read them, which the new
/// stores then have too, and the report of the conversion that put it there.
fn finish(
    home: &Path,
    mut marker: Marker,
    reader: Option<&Path>,
    env: Env<'_>,
) -> Result<(Vec<String>, Option<Report>), UpgradeError> {
    if marker.replacing {
        native::replace(home)?;
        marker.replacing = false;
        marker.write(home)?;
    }
    let Some(switched) = &mut marker.upgrade else {
        return Ok((Vec::new(), None));
    };
    if switched.deleting {
        delete_backup(home, marker)?;
        return Ok((Vec::new(), None));
    }
    if let Some(late) = &switched.late {
        return Ok((late.clone(), None));
    }
    let (stores, partial) = (home.join(STORES), home.join(PARTIAL));
    // A conversion of a late write stopped between its two renames.
    if !is_there(&stores)? && partial.join(UNUSED).exists() {
        fs::rename(&partial, &stores).map_err(|error| io(&stores, error))?;
        sync_folder(home)?;
    }
    remove(&home.join(STALE))?;
    let backup = home.join("backups").join(&switched.backup);
    for (name, _, fence) in OLD {
        let (here, there) = (home.join(name), backup.join(name));
        if fs::symlink_metadata(&here).is_ok() && !is_fence(&here) {
            // An old release can have made it again before the fence was there.
            let there = match fs::symlink_metadata(&there) {
                Ok(_) => sources::beside(&there, ".late"),
                Err(_) => there,
            };
            move_away(&here, &there)?;
        }
        let made = match fence {
            Fence::None => Ok(()),
            _ if here.exists() => Ok(()),
            Fence::File => fs::write(&here, FENCE),
            Fence::Folder => {
                fs::create_dir_all(&here).and_then(|()| fs::write(here.join(FENCE_FILE), FENCE))
            }
        };
        made.map_err(|error| io(&here, error))?;
    }
    sync_folder(&backup)?;
    sync_folder(home)?;
    let (mut kept, late) = late_files(&backup, switched)?;
    // Nothing reaches the old files any more, except a process that still has
    // one open. Each round reads what it wrote.
    let mut carried = None;
    let mut still = late.clone();
    for _ in 0..3 {
        if still.is_empty() {
            break;
        }
        carried = Some(carry(home, &backup, switched, reader, env)?);
        (kept, still) = late_files(&backup, switched)?;
    }
    if !still.is_empty() {
        let message = format!(
            "an old release still writes to {} in {}",
            still.join(", "),
            backup.display()
        );
        return Err(UpgradeError::new("home_in_use", message)
            .next("stop every older Potpie, and run 'potpie setup' again"));
    }
    settings(home)?;
    remove(&stores.join(UNUSED))?;
    sync_folder(&stores)?;
    switched.kept = Some(kept);
    switched.late = Some(late.clone());
    // All that is in it is in the new stores, which were compared with it.
    switched.deleting = switched.only.as_ref().is_some_and(Vec::is_empty);
    let deletes = switched.deleting;
    marker.write(home)?;
    if deletes {
        delete_backup(home, marker)?;
    }
    Ok((late, carried))
}

/// The hash of each file of the backup, and the old files that changed or
/// came after the upgrade read them.
fn late_files(
    backup: &Path,
    switched: &Switched,
) -> Result<(BTreeMap<String, String>, Vec<String>), UpgradeError> {
    let mut kept = BTreeMap::new();
    for name in OLD.map(|(name, ..)| name).into_iter().chain(SETTINGS) {
        sources::hash(&backup.join(name), name, &mut kept)?;
    }
    let mut now = kept.clone();
    for (name, ..) in OLD {
        if backup.join(format!("{name}.late")).exists() {
            now.insert(format!("{name}.late"), "made again".to_owned());
        }
    }
    for (name, path) in &switched.outside {
        sources::hash(path, name, &mut now)?;
    }
    // Only what was read counts, and what came to it.
    let folder = |name: &str| name.rsplit_once('/').map(|(folder, _)| folder.to_owned());
    let read_folders: Vec<_> = switched
        .read
        .keys()
        .filter_map(|name| folder(name))
        .collect();
    let is_new = |name: &&String| {
        name.ends_with(".late")
            || name.starts_with("resources/")
            || switched.absent.iter().any(|one| is_part(name, one))
            || folder(name).is_some_and(|one| one != "context_graph" && read_folders.contains(&one))
    };
    let mut late: Vec<String> = Vec::new();
    late.extend(
        switched
            .read
            .iter()
            .filter(|(name, sum)| now.get(*name) != Some(*sum))
            .map(|(name, _)| name.clone()),
    );
    late.extend(
        now.keys()
            .filter(|name| !switched.read.contains_key(*name))
            .filter(is_new)
            .cloned(),
    );
    if let Some(before) = &switched.unread {
        let now = leftovers::unread(backup, &switched.read)?;
        let is_changed = |name: &&String| before.get(*name) != now.get(*name);
        let names = before.keys().chain(now.keys());
        late.extend(names.filter(is_changed).cloned());
    }
    late.sort();
    late.dedup();
    Ok((kept, late))
}

/// UPG-5: An old release wrote after the upgrade read its files. Nobody has
/// opened the new stores yet, so they are made again from the backup, which
/// has that write, and take the place of the first ones.
fn carry(
    home: &Path,
    backup: &Path,
    switched: &mut Switched,
    reader: Option<&Path>,
    env: Env<'_>,
) -> Result<Report, UpgradeError> {
    let made_again = OLD.iter().map(|(name, ..)| *name);
    if let Some(name) = made_again
        .into_iter()
        .find(|name| backup.join(format!("{name}.late")).exists())
    {
        let message = format!(
            "an old release made {name} again after the upgrade moved it, so {name} and \
             {name}.late in {} both have writes",
            backup.display()
        );
        return Err(UpgradeError::new("home_in_use", message).next(
            "stop every older Potpie, put the writes of the second file into the first, \
             delete the second, and run 'potpie setup' again",
        ));
    }
    let recorded = &switched.env;
    let same = |name: &str| match name.ends_with("_URL") {
        true => env(name),
        false => recorded.get(name).cloned(),
    };
    let attempt = Attempt::convert(home, backup, switched.from, reader, &same)?;
    attempt.compare()?;
    let (stores, stale) = (home.join(STORES), home.join(STALE));
    fs::rename(&stores, &stale).map_err(|error| io(&stores, error))?;
    sync_folder(home)?;
    fs::rename(home.join(PARTIAL), &stores).map_err(|error| io(&stores, error))?;
    sync_folder(home)?;
    remove(&stale)?;
    let Switched {
        read,
        absent,
        outside,
        start,
        env,
        unread,
        only,
        ..
    } = attempt.switched;
    // A release that did not write this down promised to keep the backup.
    if switched.only.is_some() {
        switched.unread = unread;
        switched.only = only;
    }
    switched.env = env;
    switched.read = read;
    switched.absent = absent;
    switched.outside = outside;
    switched.start = start;
    Ok(attempt.report)
}

/// Deletes the backup. `format.json` says already that nobody can go back to it,
/// and names it until it is gone.
fn delete_backup(home: &Path, mut marker: Marker) -> Result<(), UpgradeError> {
    if let Some(switched) = marker.upgrade.take() {
        let backups = home.join("backups");
        remove(&backups.join(&switched.backup))?;
        if is_there(&backups)? {
            sync_folder(&backups)?;
            // It stays if another upgrade has a backup there.
            let _ = fs::remove_dir(&backups);
        }
    }
    marker.write(home)
}

fn is_fence(path: &Path) -> bool {
    match path.is_dir() {
        true => path.join(FENCE_FILE).exists(),
        false => fs::read(path).is_ok_and(|bytes| {
            [FENCE, OLDER_FENCE]
                .iter()
                .any(|one| bytes == one.as_bytes())
        }),
    }
}

/// Moves a file, a folder or a link. A link keeps its target.
fn move_away(from: &Path, to: &Path) -> Result<(), UpgradeError> {
    #[cfg(unix)]
    if let Ok(target) = fs::read_link(from) {
        let folder = from.parent().unwrap_or(from);
        let made = std::os::unix::fs::symlink(folder.join(target), to);
        return made
            .and_then(|()| fs::remove_file(from))
            .map_err(|error| io(from, error));
    }
    #[cfg(unix)]
    keep_targets(from, from)?;
    fs::rename(from, to).map_err(|error| io(from, error))
}

/// Makes each relative link in `folder` that leaves `moving` an absolute one,
/// so that it has the same target after `moving` moved.
#[cfg(unix)]
fn keep_targets(moving: &Path, folder: &Path) -> Result<(), UpgradeError> {
    if !folder.is_dir() {
        return Ok(());
    }
    for name in sources::names(folder)? {
        let path = folder.join(name);
        let Ok(target) = fs::read_link(&path) else {
            keep_targets(moving, &path)?;
            continue;
        };
        let stays = fs::canonicalize(moving).map_err(|error| io(moving, error))?;
        let whole = fs::canonicalize(&path).ok();
        let whole = whole.filter(|whole| target.is_relative() && !whole.starts_with(stays));
        if let Some(whole) = whole {
            let new = sources::beside(&path, ".relinked");
            remove(&new)?;
            let made =
                std::os::unix::fs::symlink(whole, &new).and_then(|()| fs::rename(&new, &path));
            made.map_err(|error| io(&path, error))?;
        }
    }
    Ok(())
}

/// Gives the settings the values that this release knows.
fn settings(home: &Path) -> Result<(), UpgradeError> {
    let path = home.join(CONFIG_FILENAME);
    let Some(mut file) = read_json::<Map<String, Value>>(&path)? else {
        return Ok(());
    };
    let before = file.clone();
    // The same two layouts that `ConfigStore::load` reads.
    if file.contains_key("pots") {
        file.entry("global").or_insert_with(|| Map::new().into());
    }
    let settings = match file.contains_key("global") {
        true => file.get_mut("global").and_then(Value::as_object_mut),
        false => Some(&mut file),
    };
    let Some(settings) = settings else {
        return Ok(());
    };
    settings.insert("backend".to_owned(), "lmdb".into());
    let embedder = settings.get("embedder").and_then(Value::as_str);
    let is_model = embedder.is_some_and(|name| {
        matches!(
            name,
            "sentence-transformers" | "sentence_transformers" | "fastembed" | "minilm"
        )
    });
    if is_model {
        settings.insert("embedder".to_owned(), "auto".into());
    }
    // It has the model in a form that only the Python release can load.
    settings.remove("embedding_cache");
    // These name an index and a device that this release does not have.
    for key in ["resource_index", "embedding_device"] {
        settings.remove(key);
    }
    if file != before {
        let bytes = serde_json::to_vec_pretty(&file)
            .map_err(|error| UpgradeError::new("upgrade_failed", error.to_string()))?;
        atomic_write_file(&path, &bytes, true)?;
    }
    Ok(())
}

/// What a restore did.
#[derive(Debug, Clone, PartialEq)]
pub struct Restored {
    /// Home format put back by the restore.
    pub format: u64,
    /// The settings and pots of the new home, if they are not the old ones.
    pub set_aside: Vec<PathBuf>,
}

/// Puts the old home back (`UPG-8`).
pub fn restore(home: &Path) -> Result<Restored, UpgradeError> {
    let home = &fs::canonicalize(home).map_err(|error| io(home, error))?;
    let _alone = alone(home)?;
    let nothing = || {
        let message = format!(
            "{} has no backup to restore; only the upgrade from a Python release keeps one, for \
             data that the new stores do not have",
            home.display()
        );
        UpgradeError::new("no_backup", message)
    };
    let mut marker = match find(home)? {
        Found::Current(marker) => marker,
        // Only the release that made the backup knows what its stores had then.
        Found::Old(FORMAT_4) => {
            return Err(nothing()
                .next("the release that wrote this home can restore the backup that it made"))
        }
        _ => return Err(nothing()),
    };
    if !marker.is_settled() && !marker.is_restoring() {
        finish(home, *marker, None, &|name| std::env::var(name).ok())?;
        let Found::Current(finished) = find(home)? else {
            return Err(nothing());
        };
        marker = finished;
    }
    let Some(switched) = marker.upgrade.clone() else {
        return Err(nothing());
    };
    let backup = home.join("backups").join(&switched.backup);
    if !backup.is_dir() {
        let message = format!("the backup {} is gone", backup.display());
        return Err(UpgradeError::new("no_backup", message));
    }
    check_backup(home, &backup, &switched)?;
    if !switched.restoring {
        refuse_new_writes(home, &backup, &switched)?;
        if let Some(upgrade) = &mut marker.upgrade {
            upgrade.restoring = true;
        }
        marker.write(home)?;
    }
    for (name, ..) in OLD {
        let (here, there) = (home.join(name), backup.join(name));
        if is_there(&there)? {
            remove(&here)?;
            move_away(&there, &here)?;
        } else if is_fence(&here) {
            remove(&here)?;
        }
    }
    let mut set_aside = Vec::new();
    for name in [CONFIG_FILENAME, POTS_FILENAME] {
        set_aside.extend(put_back(home, &backup, name)?);
    }
    // The new stores stay until the old home is whole and current.
    check_backup(home, &backup, &switched)?;
    sync_folder(&backup)?;
    mark_unused(&home.join(STORES))?;
    // Last, because it says which home is the current one.
    match read_file(&backup.join(FORMAT_FILE))? {
        Some(bytes) => atomic_write_file(&home.join(FORMAT_FILE), &bytes, true)?,
        None => remove(&home.join(FORMAT_FILE))?,
    }
    sync_folder(home)?;
    remove_stores(home)?;
    Ok(Restored {
        format: switched.from,
        set_aside,
    })
}

/// Refuses a backup that is not as the upgrade left it. A restore that goes on
/// has some of its files in the home already.
fn check_backup(home: &Path, backup: &Path, switched: &Switched) -> Result<(), UpgradeError> {
    let mut now = BTreeMap::new();
    for name in SETTINGS {
        sources::hash(&backup.join(name), name, &mut now)?;
    }
    for (name, ..) in OLD {
        let (here, there) = (home.join(name), backup.join(name));
        if is_there(&there)? {
            sources::hash(&there, name, &mut now)?;
        } else if !is_fence(&here) {
            sources::hash(&here, name, &mut now)?;
        }
    }
    let kept = switched.kept.as_ref().unwrap_or(&switched.read);
    // An old release that ran since can have made files in the home, and SQLite
    // makes these two when somebody looks into the backup.
    let is_added = |name: &&String| {
        let path = backup.join(name);
        let is_empty = || fs::metadata(&path).is_ok_and(|found| found.len() == 0);
        !kept.contains_key(*name)
            && path.exists()
            && !name.ends_with("-shm")
            && !(name.ends_with("-wal") && is_empty())
    };
    if let Some(name) = now.keys().find(is_added) {
        let message = format!(
            "{name} is in the backup {}, but the old home did not have it",
            backup.display()
        );
        return Err(UpgradeError::new("backup_damaged", message).next(
            "move that file out of the backup, or keep the upgraded home, which did not change",
        ));
    }
    let mut kept = kept.iter().filter(|(name, _)| !name.starts_with(OUTSIDE));
    let changed = kept.find(|(name, sum)| now.get(*name) != Some(*sum));
    // A file outside of the home stayed where it was, and can have new writes.
    let mut outside = switched.outside.iter().filter(|(_, path)| !path.exists());
    let gone = outside.find(|(name, _)| switched.read.keys().any(|one| one.starts_with(*name)));
    let Some(name) = changed.map(|(name, _)| name).or(gone.map(|(name, _)| name)) else {
        return Ok(());
    };
    let message = format!(
        "{name} is missing from the backup {} or is not as the upgrade left it",
        backup.display()
    );
    Err(UpgradeError::new("backup_damaged", message)
        .next("put that file back from a copy, or keep the upgraded home, which did not change"))
}

/// Puts a file of the backup in the home. The one that it replaces stays in the
/// backup, if it differs.
fn put_back(home: &Path, backup: &Path, name: &str) -> Result<Option<PathBuf>, UpgradeError> {
    // A link stays a link.
    let here = home.join(name);
    let here = fs::canonicalize(&here).unwrap_or(here);
    let (now, old) = (read_file(&here)?, read_file(&backup.join(name))?);
    if now == old {
        return Ok(None);
    }
    let aside = backup.join(format!("{name}.format{FORMAT}"));
    if let Some(now) = &now {
        atomic_write_file(&aside, now, true)?;
    }
    match old {
        Some(old) => atomic_write_file(&here, &old, true)?,
        None => remove(&here)?,
    }
    Ok(now.map(|_| aside))
}

fn read_file(path: &Path) -> Result<Option<Vec<u8>>, UpgradeError> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(io(path, error)),
    }
}

fn refuse_new_writes(home: &Path, backup: &Path, switched: &Switched) -> Result<(), UpgradeError> {
    let stores = home.join(STORES);
    // The names on the disk, before a look at a pot makes a folder for it.
    let mut stored = BTreeSet::new();
    for folder in ["graphs", "documents"] {
        let names = sources::names(&stores.join(folder))?;
        stored.extend(names.into_iter().filter(|name| !name.starts_with('_')));
    }
    let mut pots: BTreeSet<_> = LocalPotCatalog::new(home)
        .load()?
        .pots
        .into_keys()
        .collect();
    let before: PotsFile = read_json(&backup.join(POTS_FILENAME))?.unwrap_or_default();
    let lost = before.pots.keys().find(|id| !pots.contains(*id)).cloned();
    pots.extend(switched.start.keys().cloned());
    let known: BTreeSet<_> = pots.iter().map(|id| pot_dir_name(id)).collect();
    let unknown = stored.into_iter().find(|name| !known.contains(name));
    if let Some(name) = lost.or(unknown) {
        let message = format!("pots.json does not name the pot {name}, which can have new writes");
        return Err(UpgradeError::new("catalog_incomplete", message)
            .next("put pots.json back from a copy, and keep the folder 'stores'"));
    }

    let options = LocalStoreOptions::default();
    let graphs = LmdbStore::open(stores.join("graphs"), options)?;
    let texts = SqliteResourceStore::open(stores.join("documents"), options)?;
    for id in pots {
        let pot_id = PotId(id.clone());
        let now = content(&graphs, &texts, &pot_id)?;
        let is_same = match switched.start.get(&id) {
            Some(start) => *start == now,
            // A new pot.
            None => graphs.whole(&pot_id)?.is_unwritten() && texts.export(&pot_id)?.is_empty(),
        };
        if !is_same {
            let message = format!("pot {id} has new writes, which the old home does not have");
            return Err(UpgradeError::new("home_has_new_writes", message)
                .next("keep this home, and run 'potpie doctor' if something is wrong"));
        }
    }
    Ok(())
}

fn content(
    graphs: &LmdbStore,
    texts: &SqliteResourceStore,
    pot_id: &PotId,
) -> Result<[String; 2], UpgradeError> {
    Ok([graphs.content_hash(pot_id)?, texts.content_hash(pot_id)?])
}

/// Writes `pots` into new stores in `folder`. Two calls write the same bytes,
/// except in `lock.mdb` (`UPG-6`), so nothing here may depend on the time, on
/// chance or on the order of a hash map. `look` sees each pot after its write.
/// Returns what [`Switched::start`] holds.
fn write_stores(
    folder: &Path,
    pots: &BTreeMap<String, (WholePot, PotDocuments)>,
    look: impl Fn(&LmdbStore, &SqliteResourceStore, &str) -> Result<(), UpgradeError>,
) -> Result<BTreeMap<String, [String; 2]>, UpgradeError> {
    let options = LocalStoreOptions::default();
    let graphs = LmdbStore::open(folder.join("graphs"), options)?;
    let texts = SqliteResourceStore::open(folder.join("documents"), options)?;
    let mut start = BTreeMap::new();
    for (id, (pot, old)) in pots {
        let pot_id = PotId(id.clone());
        if !pot.is_empty() {
            graphs.adopt(&pot_id, pot)?;
        }
        if !old.documents.is_empty() || !old.highest.is_empty() {
            texts.adopt(&pot_id, &old.documents, &old.highest, pot.revision)?;
        }
        start.insert(id.clone(), content(&graphs, &texts, &pot_id)?);
        look(&graphs, &texts, id)?;
    }
    Ok(start)
}

/// The first file under `new` or `again` that is not the same in both, by its
/// path under `new`. The lock file of LMDB names processes, and holds no data.
fn difference(new: &Path, again: &Path) -> Result<Option<PathBuf>, UpgradeError> {
    if new.is_dir() && again.is_dir() {
        let mut names = sources::names(new)?;
        names.extend(sources::names(again)?);
        names.sort();
        names.dedup();
        for name in names.iter().filter(|name| *name != "lock.mdb") {
            let found = difference(&new.join(name), &again.join(name))?;
            if found.is_some() {
                return Ok(found);
            }
        }
        return Ok(None);
    }
    let are_files = new.is_file() && again.is_file();
    let is_same = are_files && same_bytes(new, again).map_err(|error| io(new, error))?;
    Ok((!is_same).then(|| new.to_owned()))
}

fn same(pot: &str, what: &str, is_same: bool) -> Result<(), UpgradeError> {
    if is_same {
        return Ok(());
    }
    let message = format!("the {what} of pot {pot} differ after the conversion");
    Err(UpgradeError::new("upgrade_incomplete", message))
}

fn check_space(needed: u64, free: u64) -> Result<(), UpgradeError> {
    let needed = needed.saturating_add(SPARE_BYTES);
    if needed <= free {
        return Ok(());
    }
    let megabytes = |bytes: u64| bytes.div_ceil(1_000_000);
    let message = format!(
        "the upgrade needs {} MB, and {} MB is free",
        megabytes(needed),
        megabytes(free)
    );
    Err(UpgradeError::new("disk_full", message).next("free some space and try again"))
}

/// Starts the name of a file that does not move to the backup.
const OUTSIDE: &str = "outside:";

/// What the upgrade reads, as in [`Switched`].
struct Hashes {
    read: BTreeMap<String, String>,
    absent: Vec<String>,
    outside: BTreeMap<String, PathBuf>,
}

/// Whether `name` is `whole`, or a file in that folder.
fn is_part(name: &str, whole: &str) -> bool {
    let rest = name.strip_prefix(whole);
    rest.is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

/// The hashes of what the upgrade reads, by the name in the home. A graph file
/// that is not in one of the usual places gets a name of its own.
fn hashes(home: &Path, graph: &Graph) -> Result<Hashes, UpgradeError> {
    let mut read = BTreeMap::new();
    let mut outside = BTreeMap::new();
    let mut names = Vec::new();
    for (name, is_read, _) in OLD {
        if is_read {
            sources::hash(&home.join(name), name, &mut read)?;
            names.push(name.to_owned());
        }
    }
    for file in graph.files() {
        let is_old = |path: &&Path| OLD.iter().any(|(name, ..)| path.starts_with(name));
        let path = file.strip_prefix(home).ok().filter(is_old).map(|path| {
            let parts = path.components();
            let parts = parts.map(|part| part.as_os_str().to_string_lossy().into_owned());
            parts.collect::<Vec<_>>().join("/")
        });
        let name = path.unwrap_or_else(|| {
            let name = format!("{OUTSIDE}{}", file.display());
            outside.insert(name.clone(), file.clone());
            name
        });
        sources::hash(&file, &name, &mut read)?;
        names.push(name);
    }
    names.retain(|name| !read.keys().any(|one| is_part(one, name)));
    Ok(Hashes {
        read,
        absent: names,
        outside,
    })
}

/// Whether the file at `path` can be the graph that a user means. Release 2.0.2
/// made an empty `graph.json` beside any other backend.
fn can_be_meant(path: &Path) -> bool {
    let stored = || read_json::<convert::Document>(path);
    !path.ends_with("graph.json")
        || stored().is_ok_and(|stored| stored.is_some_and(|stored| stored.has_records()))
}

/// Says which other graphs the home has.
fn other_graphs(home: &Path, graph: &Graph) -> Vec<PathBuf> {
    let folder = home.join("context_graph");
    let places = [
        folder.join("falkordb.db"),
        folder.join("ladybug.db"),
        home.join("ladybug.db"),
        home.join("graph.json"),
    ];
    let used = graph.files();
    places
        .into_iter()
        .filter(|path| path.exists() && !used.contains(path))
        .collect()
}

fn restrict(folder: &Path) -> Result<(), UpgradeError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let private = fs::Permissions::from_mode(0o700);
        fs::set_permissions(folder, private).map_err(|error| io(folder, error))?;
    }
    let _ = folder;
    Ok(())
}

/// The time as the Python releases write it in the name of a backup.
fn stamp() -> String {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    let micros = now.map_or(0, |now| now.as_micros() as i64);
    let text = potpie_core::claims::UtcMicros(micros).to_iso8601();
    let mut digits: Vec<char> = text.chars().filter(char::is_ascii_digit).collect();
    digits.resize(24, '0');
    let digits: String = digits.into_iter().collect();
    format!("{}T{}Z", &digits[..8], &digits[8..20])
}

#[cfg(test)]
mod tests;
