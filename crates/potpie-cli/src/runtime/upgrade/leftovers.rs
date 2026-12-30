//! What a Python home has that its new stores do not (`UPG-17`).

use rusqlite::Connection;

use super::*;
use sources::PotDocuments;

/// What an old home gave to the conversion.
pub struct Old<'a> {
    /// The old home, or its backup.
    pub home: &'a Path,
    pub graph: &'a Graph,
    /// The files of graphs that the settings do not name.
    pub others: &'a [PathBuf],
    /// The graphs in the same database that the settings do not name.
    pub names: &'a [String],
    /// What the conversion did not keep in full.
    pub partial: &'a [String],
    /// The folder of each pot's documents.
    pub folders: &'a BTreeMap<String, String>,
    pub pots: &'a BTreeMap<String, (WholePot, PotDocuments)>,
}

/// The rule for the backup: it stays while this finds anything. `scratch` gets
/// copies of old files, and is removed.
pub fn find(
    old: &Old<'_>,
    reader: Option<&Path>,
    env: Env<'_>,
    scratch: &Path,
) -> Result<Vec<String>, UpgradeError> {
    let home = old.home;
    fs::create_dir_all(scratch).map_err(|error| io(scratch, error))?;
    let mut found = old.partial.to_vec();
    // A graph on a server stays there.
    if !matches!(old.graph, Graph::FalkorServer { .. }) {
        let names = old.names.iter();
        found.extend(names.map(|name| format!("the graph {name}, which the settings do not name")));
    }
    found.extend(graphs(home, old.others, reader, env, scratch)?);
    found.extend(files(home, old.graph, scratch)?);
    // Each other folder in these two belongs to one of the pots.
    for folder in ["resources", COUNTERS] {
        for name in sources::names(&home.join(folder))? {
            let name_here = format!("{folder}/{name}");
            let is_known = [COUNTERS, LOCKS].contains(&&*name_here) || !name.starts_with('.');
            let is_read = is_known && home.join(&name_here).is_dir();
            if !is_read && !is_service_file(&home.join(&name_here)) {
                found.push(not_read(&name_here));
            }
        }
    }
    let mut among_locks = BTreeSet::new();
    for name in sources::names(&home.join(LOCKS))? {
        list(&home.join(LOCKS).join(name), &mut among_locks)?;
    }
    found.extend(among_locks.iter().map(|file| {
        let name = file.strip_prefix(home).unwrap_or(file);
        not_read(&name.to_string_lossy())
    }));
    for (id, (_, read)) in old.pots {
        found.extend(documents(home, &old.folders[id], read)?);
    }
    remove(scratch)?;
    Ok(found)
}

/// The highest revision that each document ever had, also a deleted one.
const COUNTERS: &str = "resources/.revision-counters";

/// A lock for each pot and each document.
const LOCKS: &str = "resources/.locks";

fn not_read(name: &str) -> String {
    format!("{name}, which the upgrade did not read")
}

/// Databases of an old release that the conversion does not read.
const DATABASES: [&str; 2] = ["graph_commits.sqlite", "rollback_previews.sqlite"];

/// Where the graph of a backend can be that the settings do not name.
const GRAPHS: [&str; 3] = ["context_graph", "ladybug.db", "ladybug.db.wal"];

/// Files that hold no data of an old release: locks, sockets, what its graph
/// server writes for itself, and what the Finder leaves. A folder with such a
/// name can hold anything.
fn is_service_file(path: &Path) -> bool {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let mut ends = [".lock", ".sock", ".pid", ".settings", ".DS_Store"].iter();
    ends.any(|end| name.ends_with(end)) && !path.is_dir()
}

/// The old graphs that the settings do not name, by the name in the home, but
/// not those without a record. Release 2.0.2 made an empty one beside any other
/// backend. `scratch` gets copies of their files.
fn graphs(
    home: &Path,
    others: &[PathBuf],
    reader: Option<&Path>,
    env: Env<'_>,
    scratch: &Path,
) -> Result<Vec<String>, UpgradeError> {
    let mut found = Vec::new();
    for (at, file) in others.iter().enumerate() {
        let folder = scratch.join(format!("other-{at}"));
        fs::create_dir_all(&folder).map_err(|error| io(&folder, error))?;
        // A graph that nobody can read counts as one with records.
        let is_empty = Graph::at(file, env).is_some_and(|graph| {
            alive::stop_graph_server(file).is_ok()
                && graph
                    .read(&folder, reader)
                    .is_ok_and(|document| document.is_empty())
        });
        if !is_empty {
            let name = file.strip_prefix(home).unwrap_or(file).display();
            found.push(format!("{name}, the graph of another backend"));
        }
    }
    Ok(found)
}

/// The hashes of the old files under `folder` that only this module looks at. A
/// write to one of them after that look must not get lost either.
pub fn unread(
    folder: &Path,
    read: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, String>, UpgradeError> {
    let mut found = BTreeMap::new();
    for name in DATABASES.into_iter().chain(GRAPHS) {
        sources::hash(&folder.join(name), name, &mut found)?;
    }
    found.retain(|name, _| !read.contains_key(name) && !is_service_file(&folder.join(name)));
    Ok(found)
}

/// The files that move to the backup and that the upgrade did not read, except
/// indexes and what a session was shown, which are made again.
fn files(home: &Path, graph: &Graph, scratch: &Path) -> Result<Vec<String>, UpgradeError> {
    let mut found = Vec::new();
    for name in DATABASES {
        if home.join(name).exists() && !has_no_rows(home, name, scratch)? {
            found.push(format!("{name}, which has records"));
        }
    }
    let folder = home.join("context_graph");
    let used = graph.files();
    // The reader of a database reads its log too. A log alone can hold all that
    // is left of one.
    for (log, database) in [
        ("ladybug.db.wal", "ladybug.db"),
        ("graph_plans.sqlite-wal", "graph_plans.sqlite"),
    ] {
        let is_read = home.join(database).exists() || used.contains(&home.join(log));
        if !is_read && sources::size(&home.join(log)) > 0 {
            found.push(not_read(log));
        }
    }
    for name in sources::names(&folder)? {
        let file = folder.join(&name);
        // `other_graphs` looks for the first name of each line.
        let belongs_to = match &*name {
            "falkordb.db" | "appendonlydir" => "falkordb.db",
            "ladybug.db" | "ladybug.db.wal" => "ladybug.db",
            _ => "",
        };
        let is_known = used.contains(&file)
            || is_service_file(&file)
            || (!belongs_to.is_empty() && folder.join(belongs_to).exists());
        if !is_known && sources::size(&file) > 0 {
            found.push(not_read(&format!("context_graph/{name}")));
        }
    }
    // The index of the documents is made again. Another file there is not.
    let index = home.join("index");
    for name in sources::names(&index)? {
        let is_known = name == "qdrant"
            || name.starts_with("resources.sqlite3")
            || is_service_file(&index.join(&name))
            || used.contains(&index.join(&name));
        if !is_known {
            found.push(not_read(&format!("index/{name}")));
        }
    }
    Ok(found)
}

fn has_no_rows(home: &Path, name: &str, scratch: &Path) -> Result<bool, UpgradeError> {
    sources::copy_database(home, name, scratch)?;
    let count = || -> rusqlite::Result<i64> {
        let database = Connection::open(scratch.join(name))?;
        let sql = "SELECT name FROM sqlite_master WHERE type = 'table'";
        let mut tables = database.prepare(sql)?;
        let tables = tables.query_map([], |row| row.get::<_, String>(0))?;
        let mut rows = 0;
        for table in tables {
            let sql = format!("SELECT COUNT(*) FROM \"{}\"", table?.replace('"', "\"\""));
            rows += database.query_row(&sql, [], |row| row.get::<_, i64>(0))?;
        }
        Ok(rows)
    };
    // One that nobody can read counts as one with records.
    Ok(count().is_ok_and(|rows| rows == 0))
}

/// The files of the documents of a pot, and of their counters, that are not in
/// what the upgrade read.
fn documents(home: &Path, folder: &str, read: &PotDocuments) -> Result<Vec<String>, UpgradeError> {
    let counters = home.join(COUNTERS).join(folder);
    let folder = home.join("resources").join(folder);
    let mut there = BTreeSet::new();
    for name in sources::names(&counters)? {
        // An import that stopped left `<slug>.tmp.<id>`. No release read it.
        let is_read = match name.strip_suffix(".txt") {
            Some(slug) => read.highest.iter().any(|(one, _)| one == slug),
            None => name.rsplit_once(".tmp.").is_some_and(|(_, id)| {
                id.len() == 32 && id.bytes().all(|one| one.is_ascii_hexdigit())
            }),
        };
        let path = counters.join(&name);
        if !is_read && !is_service_file(&path) {
            there.insert(path);
        }
    }
    let live = sources::live_documents(&folder)?;
    for name in sources::names(&folder)? {
        // Beside its document, what an import left is no data. Each release
        // with documents puts the revision that it replaces into `.versions` of
        // the new one, and only then moves the old folder to `.trash.` and
        // deletes it. It never showed a `.staging.` copy, and deletes that too.
        let is_left = name.contains(".staging.") || name.contains(".trash.");
        let path = folder.join(&name);
        let is_left = is_left && name.starts_with('.') && path.is_dir();
        let is_live = live.iter().any(|(_, one)| *one == path);
        if !is_live && !is_left {
            list(&path, &mut there)?;
        }
    }
    for (slug, current) in live {
        let mut roots = vec![current.clone()];
        let versions = current.join(".versions");
        for older in sources::names(&versions)? {
            let path = versions.join(older);
            match path.is_dir() {
                true => roots.push(path),
                false => list(&path, &mut there)?,
            }
        }
        for root in roots {
            let revision = sources::revision(&root)?;
            let revisions = read.documents.get(&slug);
            if !revisions.is_some_and(|all| all.contains(&revision)) {
                // Two folders can claim the same number, and one was read.
                there.insert(root);
                continue;
            }
            for name in sources::names(&root)? {
                let path = root.join(name);
                // The older revisions are roots of their own.
                if path != versions || !path.is_dir() {
                    list(&path, &mut there)?;
                }
            }
            there.remove(&root.join("meta.json"));
            for (section, seq) in revision.texts.keys() {
                there.remove(&sources::text_file(&root, section, *seq));
            }
        }
    }
    let names = there.into_iter().map(|file| {
        let name = file.strip_prefix(home).unwrap_or(&file);
        not_read(&name.to_string_lossy())
    });
    Ok(names.collect())
}

/// The files under `folder`, or `folder` itself if it is a file.
fn list(folder: &Path, files: &mut BTreeSet<PathBuf>) -> Result<(), UpgradeError> {
    if !folder.is_dir() {
        if !is_service_file(folder) {
            files.insert(folder.to_owned());
        }
        return Ok(());
    }
    for name in sources::names(folder)? {
        list(&folder.join(name), files)?;
    }
    Ok(())
}
