use std::path::{Path, PathBuf};

use ignore::WalkBuilder;

pub use ignore::Error as WorkspaceWalkError;

/// Enumerate regular workspace files under one ignore policy, reporting traversal errors.
pub fn workspace_files(root: &Path) -> Result<Vec<PathBuf>, WorkspaceWalkError> {
    let mut paths = Vec::new();
    for entry in WalkBuilder::new(root)
        .hidden(false)
        .ignore(true)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .require_git(false)
        .parents(true)
        .follow_links(false)
        .build()
    {
        let entry = entry?;
        if entry.file_type().is_some_and(|kind| kind.is_file())
            && !entry
                .path()
                .strip_prefix(root)
                .unwrap_or(entry.path())
                .components()
                .any(|part| part.as_os_str() == ".git")
        {
            paths.push(entry.into_path());
        }
    }
    paths.sort_unstable();
    Ok(paths)
}

#[cfg(all(test, unix))]
#[test]
fn workspace_files_reports_unreadable_subdirectories() {
    use std::fs::{self, Permissions};
    use std::os::unix::fs::PermissionsExt;

    let root = tempfile::tempdir().unwrap();
    let blocked = root.path().join("blocked");
    fs::create_dir(&blocked).unwrap();
    fs::write(root.path().join("visible.txt"), "visible").unwrap();
    fs::set_permissions(&blocked, Permissions::from_mode(0o000)).unwrap();
    let unreadable = fs::read_dir(&blocked).is_err();
    let result = workspace_files(root.path());
    fs::set_permissions(&blocked, Permissions::from_mode(0o700)).unwrap();
    if unreadable {
        assert!(result.is_err());
    }
}
