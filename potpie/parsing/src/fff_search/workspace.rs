use crate::fff_search::{
    build_content_index, build_file_index, ContentIndex, FffSearchError, FileIndex,
    IndexedFileContent,
};
use crate::file_type::{is_known_binary_extension, sample_is_binary};
use potpie_parsing::workspace_files;
use std::fs;
use std::path::Path;

const MAX_CONTENT_BYTES: usize = 1_048_576;

#[derive(Debug, Clone)]
pub struct WorkspaceIndex {
    file_index: FileIndex,
    content_index: ContentIndex,
}

impl WorkspaceIndex {
    pub fn file_count(&self) -> usize {
        self.file_index.entries().len()
    }

    pub fn content_file_count(&self) -> usize {
        self.content_index.files().len()
    }

    pub(crate) fn file_index(&self) -> &FileIndex {
        &self.file_index
    }

    pub(crate) fn content_index(&self) -> &ContentIndex {
        &self.content_index
    }

    pub fn search_files(
        &self,
        query: &str,
        limit: usize,
    ) -> Vec<crate::fff_search::FileSearchResult> {
        crate::fff_search::search_files(self.file_index(), query, limit)
    }

    pub fn search_content(
        &self,
        query: &str,
        limit: usize,
    ) -> Vec<crate::fff_search::ContentSearchResult> {
        crate::fff_search::search_content(self.content_index(), query, limit)
    }
}

pub fn build_workspace_index(root: &Path) -> Result<WorkspaceIndex, FffSearchError> {
    if !root.exists() {
        return Err(FffSearchError::WorkspaceNotFound {
            path: root.display().to_string(),
        });
    }
    if !root.is_dir() {
        return Err(FffSearchError::WorkspaceNotDirectory {
            path: root.display().to_string(),
        });
    }

    let file_paths = collect_workspace_files(root)?;

    let contents = file_paths
        .iter()
        .filter_map(|path| build_indexed_file_content(root, path))
        .collect::<Vec<_>>();

    let content_index = build_content_index(contents);
    let file_index = build_file_index(file_paths);

    Ok(WorkspaceIndex {
        file_index,
        content_index,
    })
}

fn collect_workspace_files(root: &Path) -> Result<Vec<String>, FffSearchError> {
    let paths = workspace_files(root).map_err(|error| FffSearchError::WorkspaceUnreadable {
        error: error.to_string(),
    })?;
    Ok(paths
        .iter()
        .filter_map(|path| path.strip_prefix(root).ok())
        .map(|path| path.to_string_lossy().replace('\\', "/"))
        .collect())
}

fn build_indexed_file_content(root: &Path, relative_path: &str) -> Option<IndexedFileContent> {
    let path = Path::new(relative_path);
    if path
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with('.'))
    {
        return None;
    }

    let absolute = root.join(relative_path);
    let metadata = fs::metadata(&absolute).ok()?;
    if metadata.len() as usize > MAX_CONTENT_BYTES {
        return None;
    }

    if is_known_binary_extension(
        absolute
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or_default(),
    ) {
        return None;
    }

    let bytes = fs::read(&absolute).ok()?;
    let sample = &bytes[..bytes.len().min(8192)];
    if sample_is_binary(sample) {
        return None;
    }

    let content = String::from_utf8_lossy(&bytes).into_owned();
    Some(IndexedFileContent {
        path: relative_path.to_string(),
        content,
    })
}
