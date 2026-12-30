//! Graphs at a path of their own, and links in an old home.

use std::os::unix::fs::{symlink, PermissionsExt};

use super::*;

/// Takes the place of the Python that reads a graph. The old graph files of
/// these tests are JSON documents. One that stands beside the main file, as the
/// log of Ladybug and of FalkorDB does, comes first.
fn reader(folder: &Path) -> PathBuf {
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
