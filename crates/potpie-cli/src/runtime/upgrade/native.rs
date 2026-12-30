//! The step from format 4, which the first native releases wrote, to format 5
//! (`UPG-15` and `UPG-16`). Both keep their data in `stores`.

use potpie_store::ResourceIndex;
use potpie_store_local::upgrade::{compare_pot, is_blank, rewrite_pot, write_blank, Difference};
use potpie_store_local::{journal, resources, vector};

use super::*;

/// The format of the first native releases.
pub const FORMAT_4: u64 = 4;

/// Upgrades a home in format 4. The caller is alone in it (`UPG-2`), and every
/// release that wrote this format takes the same lock before it opens a store.
/// So nobody can write to the old stores, and there is no late write.
pub fn upgrade(home: &Path, reader: Option<&Path>, env: Env<'_>) -> Result<Report, UpgradeError> {
    upgrade_with(home, reader, env, convert)
}

/// `convert` writes the new stores, and a test can damage them in it.
pub fn upgrade_with(
    home: &Path,
    reader: Option<&Path>,
    env: Env<'_>,
    convert: impl Fn(&Path) -> Result<Report, UpgradeError>,
) -> Result<Report, UpgradeError> {
    let marker = read_json::<Marker>(&home.join(FORMAT_FILE))?.unwrap_or_default();
    if marker.is_restoring() {
        return Err(restore_with_older());
    }
    // An upgrade to format 4 can have stopped before its last step. If a write
    // came late to it (`UPG-5`), this release converts the backup again, and
    // the stores are in format 5 already, which the step accepts.
    let (late, carried) = finish(home, marker, reader, env)?;
    let ready = convert(home).and_then(|report| read_back(home).map(|()| report));
    if ready.is_err() {
        let _ = remove(&home.join(PARTIAL));
    }
    let mut report = ready?;
    if carried.is_some() {
        report.late_writes = late;
    }
    // This switches the home. `finish` can start again after a stop. The
    // settings stay as they are, because format 4 has the same ones.
    let old: Marker = read_json(&home.join(FORMAT_FILE))?.unwrap_or_default();
    let marker = Marker {
        replacing: true,
        // The way back to a Python release stays open as long as before.
        upgrade: old.upgrade,
        other: old.other,
        ..Marker::new()
    };
    marker.write(home)?;
    finish(home, marker, reader, env)?;
    Ok(report)
}

pub fn restore_with_older() -> UpgradeError {
    let message = "a restore of the home from before format 4 is not over".to_owned();
    UpgradeError::new("restore_unfinished", message)
        .next("run 'potpie setup --restore-backup' of the release that started it")
}

/// Writes the new stores beside the old ones, which it only reads.
pub fn convert(home: &Path) -> Result<Report, UpgradeError> {
    let (stores, staging) = (home.join(STORES), home.join(PARTIAL));
    remove(&staging)?;
    // A home that nobody used yet gets the same steps as any other.
    fs::create_dir_all(&stores).map_err(|error| io(&stores, error))?;
    let free = fs4::available_space(home).map_err(|error| io(home, error))?;
    // A document database is copied and then converted beside its copy.
    let needed = sources::size(&stores) + sources::size(&stores.join("documents"));
    check_space(needed, free)?;
    fs::create_dir(&staging).map_err(|error| io(&staging, error))?;
    restrict(&staging)?;

    let mut report = Report {
        from_format: FORMAT_4,
        ..Report::default()
    };
    let mut pots: BTreeSet<String> = LocalPotCatalog::new(home)
        .load()?
        .pots
        .into_keys()
        .collect();
    for name in sources::names(&stores)? {
        let (from, to) = (stores.join(&name), staging.join(&name));
        match &*name {
            UNUSED => {}
            "graphs" => {
                // A file can come before the first pot, or be there without one.
                fs::create_dir_all(&to).map_err(|error| io(&to, error))?;
                for pot in sources::names(&from)? {
                    let (from, to) = (from.join(&pot), to.join(&pot));
                    copy_beside(&from, &to)?;
                    if is_blank(&from) {
                        write_blank(&to)?;
                    } else if from.join("data.mdb").exists() {
                        // The journal tables are packed on the way. Every commit keeps
                        // its header and its changes.
                        let done = rewrite_pot(&from, &to, &journal::upgrade_v4)?;
                        report.entities += done.entities;
                        report.claims += done.claims;
                        report.plans += done.plans;
                        report.inbox_items += done.inbox_items;
                        pots.extend(done.pot_id);
                    }
                }
            }
            _ => copy_beside(&from, &to)?,
        }
    }
    // Both convert the copies, before anything opens a database or a vector file.
    resources::upgrade_v4(&staging.join("documents"))?;
    vector::upgrade_v4(&staging)?;

    {
        let options = LocalStoreOptions::default();
        let graphs = LmdbStore::open(staging.join("graphs"), options)?;
        let texts = SqliteResourceStore::open(staging.join("documents"), options)?;
        for id in pots {
            let folder = pot_dir_name(&id);
            let has = |kind: &str| stores.join(kind).join(&folder).exists();
            report.pots += 1;
            // A look at a pot makes its folder. One without data gets none.
            if !has("graphs") && !has("documents") {
                continue;
            }
            let pot_id = PotId(id);
            report.documents += texts.resource_index_status(&pot_id)?.documents;
            // The stores themselves have to open too, not only their files.
            content(&graphs, &texts, &pot_id)?;
        }
    }
    mark_unused(&staging)?;
    sync_all(&staging)?;
    Ok(report)
}

/// A write of the embedder's name that did not finish. Format 4 never reads it.
/// It can be old, and beside the name that is in use.
const UNNAMED: &str = "vectors.meta.json.tmp";

/// What one comparison of the vectors in a folder reads.
const VECTORS: [&str; 5] = [
    "vectors.f32",
    "vectors.meta.json",
    "vectors.r8",
    "vectors.slots",
    "vectors.sq8",
];

/// Copies what the rewrite of a pot does not make: everything but the files of
/// LMDB, and [`UNNAMED`].
fn copy_beside(from: &Path, to: &Path) -> Result<(), UpgradeError> {
    if !from.is_dir() {
        return sources::copy(from, to);
    }
    fs::create_dir_all(to).map_err(|error| io(to, error))?;
    for name in sources::names(from)? {
        let (from, to) = (from.join(&name), to.join(&name));
        match &*name {
            "data.mdb" | "lock.mdb" | UNNAMED => {}
            // The conversion of the vectors reads the floats and drops their
            // name, so a second name does for a copy.
            "vectors.f32" if fs::hard_link(&from, &to).is_ok() => {}
            _ => copy_beside(&from, &to)?,
        }
    }
    Ok(())
}

/// Opens the new stores again, now that they are synced, and compares all that
/// they hold with the old ones.
pub fn read_back(home: &Path) -> Result<(), UpgradeError> {
    let (stores, staging) = (home.join(STORES), home.join(PARTIAL));
    compare(home, &stores, &staging)?;
    sync_all(&staging)
}

fn compare(home: &Path, from: &Path, to: &Path) -> Result<(), UpgradeError> {
    let mut has_compared_vectors = false;
    for name in sources::names(from)? {
        let (old, new) = (from.join(&name), to.join(&name));
        let found = match &*name {
            UNUSED | UNNAMED | "lock.mdb" => None,
            // These belong to the database, and SQLite reads them with it.
            "documents.sqlite-wal" | "documents.sqlite-shm" | "documents.sqlite-journal" => None,
            // Any of these can be missing, and counts as an empty one then.
            name if VECTORS.contains(&name) => {
                if has_compared_vectors {
                    continue;
                }
                has_compared_vectors = true;
                vector::compare_v4(from, to)?
            }
            // To open a database that is not there would make an empty one.
            _ if !new.exists() => Some(Difference {
                table: "files".to_owned(),
                key: name,
            }),
            "data.mdb" if is_blank(from) => in_scratch(home, |scratch| {
                write_blank(scratch)?;
                Ok(compare_pot(scratch, to)?)
            })?,
            "data.mdb" => compare_pot(from, to)?,
            // A look at the old one could move its log into it.
            "documents.sqlite" => in_scratch(home, |scratch| {
                sources::copy_database(from, &name, scratch)?;
                Ok(resources::compare_v4(&scratch.join(&name), &new)?)
            })?,
            _ if old.is_dir() => {
                compare(home, &old, &new)?;
                None
            }
            _ => {
                let is_same = same_bytes(&old, &new).map_err(|error| io(&new, error))?;
                (!is_same).then(|| Difference {
                    table: "files".to_owned(),
                    key: name,
                })
            }
        };
        if let Some(found) = found {
            let folder = from.file_name().unwrap_or_default().to_string_lossy();
            let pots = LocalPotCatalog::new(home).load()?.pots.into_keys();
            let pot = pots.into_iter().find(|id| *folder == pot_dir_name(id));
            let message = format!(
                "the new stores do not give back what the old ones have: pot {}, {found}",
                pot.unwrap_or_else(|| folder.into_owned())
            );
            return Err(UpgradeError::new("upgrade_incomplete", message)
                .next("the home is as it was; try again, and report this if it comes back"));
        }
    }
    Ok(())
}

/// Runs `compare` with a folder for what it has to open to write.
fn in_scratch(
    home: &Path,
    compare: impl FnOnce(&Path) -> Result<Option<Difference>, UpgradeError>,
) -> Result<Option<Difference>, UpgradeError> {
    let scratch = home.join(PARTIAL).join("scratch");
    fs::create_dir(&scratch).map_err(|error| io(&scratch, error))?;
    let found = compare(&scratch)?;
    remove(&scratch)?;
    Ok(found)
}

/// Gives the new stores their name and deletes the old ones. `format.json` has
/// switched the home already, and says so until this is over.
pub fn replace(home: &Path) -> Result<(), UpgradeError> {
    let [stores, partial, replaced] = [STORES, PARTIAL, REPLACED].map(|name| home.join(name));
    // While the new ones do not have their name, a folder `stores` is the old one.
    if is_there(&partial)? {
        if is_there(&stores)? {
            // Left by a step that lost its `format.json`. `stores` has its data.
            remove(&replaced)?;
            fs::rename(&stores, &replaced).map_err(|error| io(&stores, error))?;
            sync_folder(home)?;
        }
        fs::rename(&partial, &stores).map_err(|error| io(&partial, error))?;
        sync_folder(home)?;
    }
    // From here on, nothing may take the new stores for ones without a use. This
    // fails if they are not there, and then the old ones stay.
    remove(&stores.join(UNUSED))?;
    sync_folder(&stores)?;
    remove(&replaced)?;
    sync_folder(home)
}
