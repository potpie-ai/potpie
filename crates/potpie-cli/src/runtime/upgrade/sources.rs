//! Where an old home keeps its data, and how to read it without a change
//! (`UPG-3`).

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::SystemTime;

use potpie_core::document::{Manifest, Revision as DocumentRevision};
use potpie_core::identity::pot_dir_name;
use potpie_store::Documents;
use rusqlite::{Connection, OpenFlags};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::convert::{Document, Records};
use super::{io, read_json, UpgradeError, OLD};
use crate::runtime::config::ConfigStore;

const READER: &str = include_str!("read_old_graph.py");

/// Finds an environment variable, so that a test can have its own.
pub type Env<'a> = &'a dyn Fn(&str) -> Option<String>;

/// The graph that the settings of an old home name.
#[derive(Debug, Clone, PartialEq)]
pub enum Graph {
    Nothing,
    Embedded(PathBuf),
    FalkorLite { file: PathBuf, name: String },
    FalkorServer { url: String, name: String },
    Ladybug(PathBuf),
}

impl Graph {
    pub fn of(home: &Path, env: Env<'_>) -> Result<Self, UpgradeError> {
        let first = |names: &[&str]| {
            let found = names.iter().find_map(|name| env(name));
            found
                .map(|value| value.trim().to_owned())
                .filter(|value| !value.is_empty())
        };
        let settings = ConfigStore::new(home).load()?.global;
        let stored = settings.get("backend");
        let backend = first(&["CONTEXT_ENGINE_BACKEND"])
            .or(stored
                .map(|name| name.trim().to_owned())
                .filter(|name| !name.is_empty()))
            .or(first(&["GRAPH_DB_BACKEND"]));
        let intel_mac = cfg!(all(target_os = "macos", target_arch = "x86_64"));
        let default = if cfg!(windows) || intel_mac {
            "ladybug"
        } else {
            "falkordb"
        };
        let backend = backend.map_or(default.to_owned(), |name| name.to_ascii_lowercase());
        let folder = home.join("context_graph");
        let name = graph_name(env);
        let lite = |name| Self::FalkorLite {
            file: first(&["CONTEXT_ENGINE_FALKORDB_LITE_PATH", "FALKORDB_LITE_PATH"])
                .map_or(folder.join("falkordb.db"), PathBuf::from),
            name,
        };
        Ok(match backend.as_str() {
            "in_memory" | "memory" => Self::Nothing,
            "embedded" => Self::Embedded(home.join("graph.json")),
            "ladybug" => {
                let chosen = first(&["CONTEXT_ENGINE_LADYBUG_PATH", "LADYBUG_PATH"]);
                let places = [folder.join("ladybug.db"), home.join("ladybug.db")];
                let [usual, older] = places;
                Self::Ladybug(match chosen {
                    Some(path) => PathBuf::from(path),
                    None if !usual.exists() && older.exists() => older,
                    None => usual,
                })
            }
            "falkordb_lite" | "falkordblite" => lite(name),
            "falkordb" => {
                let mode = first(&["CONTEXT_ENGINE_FALKORDB_MODE", "FALKORDB_MODE"]);
                match mode.as_deref().map(str::to_ascii_lowercase).as_deref() {
                    None | Some("lite") => lite(name),
                    _ => Self::FalkorServer {
                        url: first(&["CONTEXT_ENGINE_FALKORDB_URL", "FALKORDB_URL"])
                            .unwrap_or_else(|| "redis://localhost:6379".to_owned()),
                        name,
                    },
                }
            }
            other => {
                let message = format!("the backend '{other}' has no upgrade");
                return Err(UpgradeError::new("backend_not_supported", message)
                    .next("move the data to another backend with the release that wrote it"));
            }
        })
    }

    /// The graph in a file with one of the usual names.
    pub fn at(file: &Path, env: Env<'_>) -> Option<Self> {
        match file.file_name()?.to_str()? {
            "falkordb.db" => Some(Self::FalkorLite {
                file: file.to_owned(),
                name: graph_name(env),
            }),
            "ladybug.db" => Some(Self::Ladybug(file.to_owned())),
            "graph.json" => Some(Self::Embedded(file.to_owned())),
            _ => None,
        }
    }

    /// This graph as the old stores in `source` have it: `home`, or its backup
    /// once they moved there (`UPG-5`). A variable names the place in the home,
    /// and can spell the home in another way, such as through a link.
    pub fn moved(mut self, home: &Path, source: &Path) -> Self {
        let (Self::Embedded(file) | Self::FalkorLite { file, .. } | Self::Ladybug(file)) =
            &mut self
        else {
            return self;
        };
        let is_home = |folder: &&Path| fs::canonicalize(folder).is_ok_and(|one| one == home);
        let inside = file.ancestors().find(is_home);
        let inside = inside.and_then(|folder| file.strip_prefix(folder).ok());
        if let Some(inside) = inside.map(Path::to_owned) {
            // Another file of the home does not move.
            *file = match OLD.iter().any(|(name, ..)| inside.starts_with(name)) {
                true => source.join(inside),
                false => home.join(inside),
            };
        }
        self
    }

    /// The files of the graph. Not each of them has to exist.
    pub fn files(&self) -> Vec<PathBuf> {
        match self {
            Self::Nothing | Self::FalkorServer { .. } => Vec::new(),
            Self::Embedded(file) => vec![file.clone()],
            Self::FalkorLite { file, .. } => {
                vec![file.clone(), file.with_file_name("appendonlydir")]
            }
            Self::Ladybug(file) => vec![file.clone(), beside(file, ".wal")],
        }
    }

    pub fn exists(&self) -> bool {
        matches!(self, Self::FalkorServer { .. }) || self.files().iter().any(|one| one.exists())
    }

    /// Reads the graph by way of `scratch`, an empty folder.
    pub fn read(&self, scratch: &Path, reader: Option<&Path>) -> Result<Document, UpgradeError> {
        if !self.exists() {
            return Ok(Document::default());
        }
        let (kind, module, mut arguments) = match self {
            Self::Nothing => return Ok(Document::default()),
            Self::Embedded(file) => {
                let mut document: Document = read_json(file)?.unwrap_or_default();
                note_rounded(file, "graph.json", &mut document.partial)?;
                return Ok(document);
            }
            Self::FalkorLite { file, name } => {
                let copy = self.copy(file, scratch)?;
                let module = "redislite.falkordb_client";
                (
                    "falkordb-lite",
                    module,
                    vec![copy.into_os_string(), name.into()],
                )
            }
            Self::FalkorServer { url, name } => {
                ("falkordb-server", "falkordb", vec![url.into(), name.into()])
            }
            Self::Ladybug(file) => {
                let copy = self.copy(file, scratch)?;
                ("ladybug", "ladybug", vec![copy.into_os_string()])
            }
        };
        let python = find_reader(reader, module)?;
        let output = scratch.join("document.json");
        arguments.push(output.clone().into_os_string());
        let mut child = Command::new(&python)
            .args(["-I", "-", kind])
            .args(arguments)
            .current_dir(scratch)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| io(&python, error))?;
        if let Some(mut input) = child.stdin.take() {
            // A child that stops early says why itself.
            let _ = input.write_all(READER.as_bytes());
        }
        let done = child
            .wait_with_output()
            .map_err(|error| io(&python, error))?;
        if !done.status.success() {
            let said = String::from_utf8_lossy(&done.stderr);
            let last = said
                .trim()
                .lines()
                .last()
                .unwrap_or("it said nothing")
                .to_owned();
            let message = format!("{} could not read the old graph: {last}", python.display());
            return Err(UpgradeError::new("old_graph_unreadable", message)
                .next("name the Python environment of the release that wrote it with --reader"));
        }
        let mut document: Document = read_json(&output)?.ok_or_else(|| {
            UpgradeError::new(
                "old_graph_unreadable",
                "the reader wrote no document".to_owned(),
            )
        })?;
        note_rounded(&output, "the graph", &mut document.partial)?;
        Ok(document)
    }

    fn copy(&self, file: &Path, scratch: &Path) -> Result<PathBuf, UpgradeError> {
        let name = |path: &Path| path.file_name().unwrap_or_default().to_owned();
        for one in self.files() {
            copy(&one, &scratch.join(name(&one)))?;
        }
        Ok(scratch.join(name(file)))
    }
}

fn graph_name(env: Env<'_>) -> String {
    let names = ["CONTEXT_ENGINE_FALKORDB_GRAPH_NAME", "FALKORDB_GRAPH_NAME"];
    let name = names.iter().find_map(|name| env(name));
    let name = name.map(|name| name.trim().to_owned());
    name.filter(|name| !name.is_empty())
        .unwrap_or_else(|| "context_graph".to_owned())
}

pub fn beside(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_owned();
    name.push(suffix);
    path.with_file_name(name)
}

/// Copies a file or a folder, if it is there. Links are followed.
pub fn copy(from: &Path, to: &Path) -> Result<(), UpgradeError> {
    if from.is_dir() {
        fs::create_dir_all(to).map_err(|error| io(to, error))?;
        for one in fs::read_dir(from).map_err(|error| io(from, error))? {
            let one = one.map_err(|error| io(from, error))?;
            copy(&one.path(), &to.join(one.file_name()))?;
        }
    } else if from.exists() {
        fs::copy(from, to).map_err(|error| io(from, error))?;
    }
    Ok(())
}

/// The size of a file or a folder.
pub fn size(path: &Path) -> u64 {
    if path.is_dir() {
        let inside = fs::read_dir(path).into_iter().flatten().flatten();
        return inside.map(|one| size(&one.path())).sum();
    }
    fs::metadata(path).map_or(0, |found| found.len())
}

/// Adds the hash of each file under `path` to `hashes`, by `name`.
pub fn hash(
    path: &Path,
    name: &str,
    hashes: &mut BTreeMap<String, String>,
) -> Result<(), UpgradeError> {
    if path.is_dir() {
        for one in fs::read_dir(path).map_err(|error| io(path, error))? {
            let one = one.map_err(|error| io(path, error))?;
            let inner = one.file_name().to_string_lossy().into_owned();
            let path = one.path();
            // Lock files say nothing, and an old release makes them on a read.
            let is_lock = inner.ends_with(".lock") || inner.ends_with(".sock");
            if !is_lock || path.is_dir() {
                hash(&path, &format!("{name}/{inner}"), hashes)?;
            }
        }
    } else if path.is_file() {
        let mut file = fs::File::open(path).map_err(|error| io(path, error))?;
        let mut sum = Sha256::new();
        let mut buffer = vec![0; 1 << 16];
        loop {
            let read = file.read(&mut buffer).map_err(|error| io(path, error))?;
            if read == 0 {
                break;
            }
            sum.update(&buffer[..read]);
        }
        hashes.insert(name.to_owned(), format!("{:x}", sum.finalize()));
    } else if fs::symlink_metadata(path).is_ok_and(|found| found.is_symlink()) {
        // Its data can be on a disk that is not there now.
        let message = format!(
            "{} is a link to something that is not there",
            path.display()
        );
        return Err(UpgradeError::new("old_home_unreadable", message)
            .next("make its target available, or delete the link, and try again"));
    }
    Ok(())
}

/// A Python that can import `module`: the named one, or that of an installed
/// Potpie.
pub(super) fn find_reader(named: Option<&Path>, module: &str) -> Result<PathBuf, UpgradeError> {
    let can_read = |python: &PathBuf| {
        let check = Command::new(python)
            .args(["-I", "-c", &format!("import {module}")])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        check.is_ok_and(|status| status.success())
    };
    // It runs in another folder. A bare name is looked up on PATH. The path is not
    // resolved, because the link in an environment says which packages it has.
    let is_path = |named: &Path| named.components().count() > 1;
    let named = named.map(|named| match is_path(named) {
        true => std::path::absolute(named).unwrap_or_else(|_| named.to_owned()),
        false => named.to_owned(),
    });
    let named = named.as_deref();
    let places = match named {
        Some(named) => vec![named.to_owned()],
        None => installed_pythons(),
    };
    places.into_iter().find(can_read).ok_or_else(|| {
        let message = match named {
            Some(named) => format!("{} cannot import {module}", named.display()),
            None => format!("no installed Python release of Potpie has {module}"),
        };
        // FalkorDBLite 1.0 cannot load the graphs of 2.0.0 and 2.0.1, and Windows
        // has no FalkorDBLite, so only elsewhere does the install keep it below 1.0.
        let (install, python) = match cfg!(windows) {
            true => (
                "uv venv old && uv pip install --python old potpie==2.1.0",
                r"old\Scripts\python.exe",
            ),
            false => (
                "uv venv old && echo 'falkordblite<1' > old/constraints.txt && \
                 uv pip install --python old -c old/constraints.txt potpie==2.1.0",
                "old/bin/python",
            ),
        };
        UpgradeError::new("old_release_needed", message).next(format!(
            "install the release that wrote this home in an environment of its own, such as \
             '{install}', and run 'potpie setup --reader {python}'",
        ))
    })
}

fn installed_pythons() -> Vec<PathBuf> {
    let variable = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty());
    let mut found = Vec::new();
    for folder in variable("PATH").iter().flat_map(std::env::split_paths) {
        found.extend(script_python(&folder.join("potpie")));
    }
    let (bin, python) = match cfg!(windows) {
        true => ("Scripts", "python.exe"),
        false => ("bin", "python"),
    };
    let mut tools: Vec<PathBuf> = variable("UV_TOOL_DIR")
        .map(PathBuf::from)
        .into_iter()
        .collect();
    tools.extend(variable("APPDATA").map(|data| PathBuf::from(data).join("uv/tools")));
    if let Some(home) = std::env::home_dir() {
        for place in [
            ".local/share/uv/tools",
            ".local/share/pipx/venvs",
            ".local/pipx/venvs",
            "pipx/venvs",
        ] {
            tools.push(home.join(place));
        }
    }
    for tool in tools {
        found.push(tool.join("potpie").join(bin).join(python));
    }
    found.retain(|one| one.exists());
    found
}

/// The interpreter of a command that an installer wrote. A native `potpie` has
/// none.
fn script_python(script: &Path) -> Option<PathBuf> {
    let mut start = [0; 1024];
    let read = fs::File::open(script).ok()?.read(&mut start).ok()?;
    let start = String::from_utf8_lossy(&start[..read]).into_owned();
    let mut lines = start.strip_prefix("#!")?.lines();
    let first = lines.next()?.trim();
    if first.contains("python") {
        return Some(PathBuf::from(first));
    }
    // A long path does not fit into the first line, and is in the second one.
    let second = lines.next()?.strip_prefix("'''exec' ")?;
    let path = second.trim_start_matches(['"', '\'']);
    let path = path.split(['"', '\'']).next()?;
    path.contains("python").then(|| PathBuf::from(path))
}

/// The plans and the inbox. `scratch` gets a copy of the plan database.
pub fn records(home: &Path, mut graph: Document, scratch: &Path) -> Result<Records, UpgradeError> {
    let mut partial = std::mem::take(&mut graph.partial);
    for name in ["graph_plans.json", "graph_inbox.json"] {
        note_rounded(&home.join(name), name, &mut partial)?;
    }
    let mut plans = BTreeMap::new();
    let mut add = |plan: Value, is_rounded: bool| {
        let id = key(&plan, "plan_id");
        let name = id.1.clone();
        let old = plans.insert(id.clone(), plan);
        if old.is_some_and(|old| plans[&id] != old) {
            partial.push(format!("two versions of the plan {name}"));
        }
        if is_rounded {
            partial.push(rounded(&format!("the plan {name}")));
        }
    };
    let nested: Option<Value> = read_json(&home.join("graph_plans.json"))?;
    collect(nested.as_ref(), "plan_id", &mut |plan| {
        add(plan.clone(), false)
    });
    let database = home.join("graph_plans.sqlite");
    if database.exists() {
        // A database that was not closed is repaired when it is opened.
        copy_database(home, "graph_plans.sqlite", scratch)?;
        let read = || -> rusqlite::Result<Vec<String>> {
            let flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX;
            let opened = Connection::open_with_flags(scratch.join("graph_plans.sqlite"), flags)?;
            let mut rows = opened.prepare("SELECT record FROM plans")?;
            let rows = rows.query_map([], |row| row.get(0))?.collect();
            rows
        };
        let unreadable = |why: String| {
            let message = format!("{}: {why}", database.display());
            UpgradeError::new("old_plans_unreadable", message)
        };
        for text in read().map_err(|error| unreadable(error.to_string()))? {
            let plan: Value =
                serde_json::from_str(&text).map_err(|error| unreadable(error.to_string()))?;
            add(plan, has_long_integer(text.as_bytes()).unwrap_or(true));
        }
    }
    let mut inbox = Vec::new();
    let nested: Option<Value> = read_json(&home.join("graph_inbox.json"))?;
    collect(nested.as_ref(), "item_id", &mut |item| {
        inbox.push(item.clone())
    });
    Ok(Records {
        graph,
        plans: plans.into_values().collect(),
        inbox,
        partial,
    })
}

/// Whether some JSON has an integer of more than 64 bits. Python keeps it, and
/// `serde_json` reads the nearest float.
pub fn has_long_integer(mut json: impl Read) -> std::io::Result<bool> {
    let is_long = |number: &[u8]| {
        let text = std::str::from_utf8(number).unwrap_or("");
        let digits = text.strip_prefix('-').unwrap_or(text);
        !digits.is_empty()
            && digits.bytes().all(|one| one.is_ascii_digit())
            && text.parse::<i64>().is_err()
            && text.parse::<u64>().is_err()
    };
    let mut buffer = vec![0; 1 << 16];
    let mut number = Vec::new();
    let (mut in_text, mut is_escaped) = (false, false);
    loop {
        let read = json.read(&mut buffer)?;
        if read == 0 {
            return Ok(is_long(&number));
        }
        for byte in &buffer[..read] {
            match byte {
                _ if is_escaped => is_escaped = false,
                b'\\' if in_text => is_escaped = true,
                b'"' => in_text = !in_text,
                _ if in_text => {}
                b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E' => number.push(*byte),
                _ if number.is_empty() => {}
                _ if is_long(&number) => return Ok(true),
                _ => number.clear(),
            }
        }
    }
}

pub fn rounded(place: &str) -> String {
    format!("the exact value of an integer of more than 64 bits in {place}")
}

fn note_rounded(file: &Path, place: &str, partial: &mut Vec<String>) -> Result<(), UpgradeError> {
    if file.exists() {
        let opened = fs::File::open(file).and_then(has_long_integer);
        if opened.map_err(|error| io(file, error))? {
            partial.push(rounded(place));
        }
    }
    Ok(())
}

/// Copies a SQLite database with the writes that are only in its log.
pub fn copy_database(home: &Path, name: &str, to: &Path) -> Result<(), UpgradeError> {
    for suffix in ["", "-wal", "-journal"] {
        let name = format!("{name}{suffix}");
        copy(&home.join(&name), &to.join(&name))?;
    }
    Ok(())
}

fn key(record: &Value, id: &str) -> (String, String) {
    let text = |name: &str| record[name].as_str().unwrap_or("").to_owned();
    (text("pot_id"), text(id))
}

/// Finds the records in maps of maps.
fn collect(value: Option<&Value>, id: &str, found: &mut impl FnMut(&Value)) {
    match value {
        // Both kinds of record have a pot and status. Let the converter
        // check the ID, including an old inbox_id, before descending into
        // a record's payload and mistaking it for another container.
        Some(record @ Value::Object(fields))
            if fields.contains_key(id)
                || (record["pot_id"].is_string() && fields.contains_key("status")) =>
        {
            found(record)
        }
        Some(Value::Object(fields)) => fields
            .values()
            .for_each(|one| collect(Some(one), id, found)),
        Some(Value::Array(list)) => list.iter().for_each(|one| collect(Some(one), id, found)),
        _ => {}
    }
}

/// The documents of a pot, and the highest revision that each slug ever had.
pub struct PotDocuments {
    pub documents: Documents,
    pub highest: Vec<(String, u32)>,
}

/// The documents under `resources/<folder>`, which is the folder of a pot as
/// [`pot_dir_name`] names it.
pub fn documents(home: &Path, folder: &str) -> Result<PotDocuments, UpgradeError> {
    let root = home.join("resources");
    let counters = root.join(".revision-counters").join(folder);
    let folder = root.join(folder);
    let mut documents = Documents::new();
    for (slug, current) in live_documents(&folder)? {
        let mut revisions = BTreeMap::new();
        let versions = current.join(".versions");
        for older in names(&versions)? {
            let path = versions.join(older);
            // A file there is no revision, and no release read one (`UPG-17`).
            if path.is_dir() {
                let one = revision(&path)?;
                revisions.insert(one.manifest.revision, one);
            }
        }
        let last = revision(&current)?;
        revisions.insert(last.manifest.revision, last);
        documents.insert(slug, revisions.into_values().collect());
    }
    let mut highest = Vec::new();
    for name in names(&counters)? {
        let path = counters.join(&name);
        let Some(slug) = name.strip_suffix(".txt").filter(|_| path.is_file()) else {
            continue;
        };
        // One that is not a number counts as not read (`UPG-17`).
        let text = fs::read(&path).map_err(|error| io(&path, error))?;
        if let Ok(count) = String::from_utf8_lossy(&text).trim().parse() {
            highest.push((slug.to_owned(), count));
        }
    }
    Ok(PotDocuments { documents, highest })
}

/// The folders of a pot's documents, as the old release saw them. A folder
/// whose name starts with a dot is what an import left. When an import stopped
/// while it replaced a document, the newest `.<slug>.trash.<id>` is that
/// document, as the old release's `_recover_scratch` decided. A `.staging.`
/// copy never is.
pub fn live_documents(folder: &Path) -> Result<Vec<(String, PathBuf)>, UpgradeError> {
    let mut live = BTreeMap::new();
    let mut trash: BTreeMap<String, (SystemTime, PathBuf)> = BTreeMap::new();
    for name in names(folder)? {
        let path = folder.join(&name);
        if !path.is_dir() {
            continue;
        }
        let Some(hidden) = name.strip_prefix('.') else {
            live.insert(name, path);
            continue;
        };
        let Some((slug, _)) = hidden.rsplit_once(".trash.") else {
            continue;
        };
        let changed = fs::metadata(&path)
            .and_then(|meta| meta.modified())
            .map_err(|error| io(&path, error))?;
        let newest = trash.get(slug).is_some_and(|(at, _)| *at >= changed);
        if !slug.is_empty() && !newest {
            trash.insert(slug.to_owned(), (changed, path));
        }
    }
    for (slug, (_, path)) in trash {
        live.entry(slug).or_insert(path);
    }
    Ok(live.into_iter().collect())
}

/// The folders under `resources`, and of its revision counters, that belong
/// to none of `pots`.
pub fn unknown_documents<'a>(
    home: &Path,
    pots: impl Iterator<Item = &'a String>,
) -> Result<Vec<String>, UpgradeError> {
    let known: Vec<_> = pots.map(|pot| pot_dir_name(pot)).collect();
    let root = home.join("resources");
    let mut found = names(&root)?;
    found.extend(names(&root.join(".revision-counters"))?);
    found.sort();
    found.dedup();
    found.retain(|name| !name.starts_with('.') && !known.contains(name));
    Ok(found)
}

pub fn names(folder: &Path) -> Result<Vec<String>, UpgradeError> {
    if !folder.is_dir() {
        return Ok(Vec::new());
    }
    let mut names = Vec::new();
    for one in fs::read_dir(folder).map_err(|error| io(folder, error))? {
        let one = one.map_err(|error| io(folder, error))?;
        names.push(one.file_name().to_string_lossy().into_owned());
    }
    names.sort();
    Ok(names)
}

pub fn revision(folder: &Path) -> Result<DocumentRevision, UpgradeError> {
    let meta = folder.join("meta.json");
    let manifest: Manifest = read_json(&meta)?.ok_or_else(|| {
        UpgradeError::new(
            "old_document_unreadable",
            format!("{} is missing", meta.display()),
        )
    })?;
    let mut texts = BTreeMap::new();
    for section in &manifest.sections {
        for chunk in &section.chunks {
            let path = text_file(folder, &section.slug, chunk.seq);
            let text = fs::read_to_string(&path).map_err(|error| io(&path, error))?;
            texts.insert((section.slug.clone(), chunk.seq), text);
        }
    }
    Ok(DocumentRevision { manifest, texts })
}

/// The file of one text of a revision.
pub fn text_file(folder: &Path, section: &str, seq: u32) -> PathBuf {
    folder.join(section).join(format!("{seq:04}.txt"))
}
