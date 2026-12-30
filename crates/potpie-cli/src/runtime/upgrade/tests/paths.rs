//! Graphs at a path of their own, and links in an old home.

use std::os::unix::fs::{symlink, PermissionsExt};

use super::*;

/// Takes the place of the Python that reads a graph. The old graph files of
/// these tests are JSON documents. One that stands beside the main file, as the
/// log of Ladybug and of FalkorDB does, comes first.
pub(super) fn reader(folder: &Path) -> PathBuf {
    let path = folder.join("reader");
    let script = "#!/bin/sh\nfor output; do :; done\n[ \"$2\" = -c ] && exit 0\ncat > /dev/null\n\
                  for one in \"$4.wal\" \"${4%/*}/appendonlydir/log\" \"$4\"; do\n\
                  [ -f \"$one\" ] && exec cp \"$one\" \"$output\"\ndone\nexit 1\n";
    fs::write(&path, script).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    path
}

fn late_item(home: &Path) {
    let path = home.join("graph_inbox.json");
    let mut inbox: Value = read_json(&path).unwrap().unwrap();
    let id = "graph-inbox:c3c015b8548a";
    inbox["items"][POT_3][id]["summary"] = "late".into();
    fs::write(&path, inbox.to_string()).unwrap();
}

/// The settings can name a graph file in a folder that moves to the backup.
#[test]
fn a_graph_at_a_path_of_its_own_is_converted() {
    let outside = tempfile::tempdir().unwrap();
    let reader = reader(outside.path());
    let backends = [
        ("ladybug", "LADYBUG_PATH", "custom.db.wal"),
        ("falkordb", "FALKORDB_LITE_PATH", "appendonlydir/log"),
    ];
    for (backend, variable, log) in backends {
        for (is_linked, has_log, is_late) in [
            (false, false, false),
            (false, true, false),
            (true, true, false),
            (false, true, true),
            (true, true, true),
        ] {
            let at = format!("{backend}: linked {is_linked}, log {has_log}, late {is_late}");
            let dir = home("2.1.0");
            let home = fs::canonicalize(dir.path()).unwrap();
            let folder = home.join("context_graph");
            fs::create_dir_all(folder.join("appendonlydir")).unwrap();
            let graph = folder.join(if has_log { log } else { "custom.db" });
            fs::write(folder.join("custom.db"), b"without the log").unwrap();
            fs::rename(home.join("graph.json"), graph).unwrap();
            let settings = serde_json::json!({ "backend": backend }).to_string();
            fs::write(home.join(CONFIG_FILENAME), settings).unwrap();
            // As in a user's shell, where the home can be a link.
            let link = outside.path().join("home");
            let _ = fs::remove_file(&link);
            symlink(&home, &link).unwrap();
            let named = if is_linked { &link } else { &home };
            let named = named.join("context_graph/custom.db");
            let env = |name: &str| (name == variable).then(|| named.display().to_string());

            let attempt = Attempt::convert(&home, &home, 3, Some(&reader), &env).unwrap();
            attempt.compare().unwrap();
            attempt.check().unwrap();
            if is_late {
                late_item(&home);
            }
            let report = attempt.switch(Some(&reader), &env).unwrap();
            assert_eq!(report.claims, 9, "{at}");
            assert_eq!(report.late_writes.len(), usize::from(is_late), "{at}");
            assert_eq!(report.only_in_backup, Vec::<String>::new(), "{at}");
            assert!(!home.join("backups").exists(), "{at}");
        }
    }
}

/// The upgrade follows a link in the old home, and never deletes its target.
#[test]
fn a_linked_folder_is_converted_and_its_target_stays() {
    for (is_nested, is_late, has_stray) in [
        (false, false, false),
        (false, true, false),
        (true, false, false),
        (true, true, false),
        (false, false, true),
    ] {
        let at = format!("nested {is_nested}, late {is_late}, stray {has_stray}");
        let dir = home("2.1.0");
        let parent = tempfile::tempdir().unwrap();
        let home = fs::canonicalize(parent.path()).unwrap().join("home");
        sources::copy(dir.path(), &home).unwrap();
        let pot = pot_dir_name(POT_3);
        let (link, target) = match is_nested {
            false => (home.join("resources"), "../data"),
            true => (home.join("resources").join(&pot), "../../data"),
        };
        let data = home.with_file_name("data");
        fs::rename(&link, &data).unwrap();
        symlink(target, &link).unwrap();
        if has_stray {
            fs::write(data.join("mine.txt"), b"by hand").unwrap();
        }
        let before = files(&data);
        let attempt = Attempt::convert(&home, &home, 3, None, &no_env).unwrap();
        attempt.compare().unwrap();
        attempt.check().unwrap();
        if is_late {
            late_item(&home);
        }
        let report = attempt.switch(None, &no_env).unwrap();
        assert_eq!(report.documents, 1, "{at}");
        assert_eq!(report.late_writes.len(), usize::from(is_late), "{at}");
        assert_eq!(home.join("backups").exists(), has_stray, "{at}");
        let only = &report.only_in_backup;
        assert_eq!(only.iter().any(|one| one.contains("mine.txt")), has_stray);
        assert_eq!(files(&data), before, "{at}");
    }
}

/// The target can be on a disk that is not there now.
#[test]
fn a_link_to_nothing_stops_the_upgrade() {
    let pot = pot_dir_name(POT_3);
    for name in [
        "resources",
        &format!("resources/{pot}"),
        "graph.json",
        "context_graph",
    ] {
        let dir = home("2.1.0");
        let link = dir.path().join(name);
        remove(&link).unwrap();
        symlink("/nonexistent/data", &link).unwrap();
        let refused = upgrade(dir.path(), None, &no_env).unwrap_err();
        assert_eq!(refused.code, "old_home_unreadable", "{name}: {refused}");
        assert!(refused.message.contains(name), "{refused}");
        assert!(matches!(find(dir.path()).unwrap(), Found::Old(3)));
        assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
    }
}
