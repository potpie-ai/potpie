use std::path::{Path, PathBuf};

use ignore::WalkBuilder;

/// Enumerate regular workspace files under one ignore policy.
pub fn workspace_files(root: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<_> = WalkBuilder::new(root)
        .hidden(false)
        .ignore(true)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .require_git(false)
        .parents(true)
        .follow_links(false)
        .build()
        .filter_map(Result::ok)
        .filter(|entry| {
            entry.file_type().is_some_and(|kind| kind.is_file())
                && !entry
                    .path()
                    .strip_prefix(root)
                    .unwrap_or(entry.path())
                    .components()
                    .any(|part| part.as_os_str() == ".git")
        })
        .map(|entry| entry.into_path())
        .collect();
    paths.sort_unstable();
    paths
}
