use super::file_type::{is_known_binary_extension, sample_is_binary};
use crate::workspace::{workspace_files, WorkspaceWalkError};
use rayon::prelude::*;
use std::fs;
use std::path::{Path, PathBuf};

const BINARY_SAMPLE_SIZE: usize = 8192;

/// Text file accepted by the workspace scan.
#[derive(Debug, Clone)]
pub struct CodeFile {
    /// Filesystem path used to read the file.
    pub path: PathBuf,
    /// Path relative to the scan root.
    pub relative_path: String,
    /// Suffix without the dot, or an empty string.
    pub extension: String,
    /// Contents decoded with replacement for invalid UTF-8.
    pub text: String,
}

fn read_code_file(path: PathBuf, repo_path: &Path) -> Option<CodeFile> {
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or_default()
        .to_string();

    if !extension.is_empty() && is_known_binary_extension(&extension) {
        return None;
    }

    let bytes = fs::read(&path).ok()?;
    let sample = &bytes[..bytes.len().min(BINARY_SAMPLE_SIZE)];
    if sample_is_binary(sample) {
        return None;
    }

    let relative_path = path
        .strip_prefix(repo_path)
        .ok()?
        .to_string_lossy()
        .into_owned();

    Some(CodeFile {
        path,
        relative_path,
        extension,
        text: String::from_utf8_lossy(&bytes).into_owned(),
    })
}

/// Reads workspace text files in parallel and skips binary or unreadable files.
pub fn create_code_indexes(repo_dir: &str) -> Result<Vec<CodeFile>, WorkspaceWalkError> {
    let repo_path = Path::new(repo_dir);
    let paths = workspace_files(repo_path)?;

    let files: Vec<CodeFile> = paths
        .into_par_iter()
        .filter_map(|path| read_code_file(path, repo_path))
        .collect();

    log::info!("Found {} text files to index in {}", files.len(), repo_dir);
    Ok(files)
}

/// Lists the paths that pass the text file scan.
pub fn get_text_files(repo_dir: &str) -> Result<Vec<PathBuf>, WorkspaceWalkError> {
    Ok(create_code_indexes(repo_dir)?
        .into_iter()
        .map(|file| file.path)
        .collect())
}

/// Runs the callback in parallel on each accepted text file.
pub fn process_files_parallel<F, R>(
    repo_dir: &str,
    processor: F,
) -> Result<Vec<R>, WorkspaceWalkError>
where
    F: Fn(CodeFile) -> R + Send + Sync,
    R: Send,
{
    Ok(create_code_indexes(repo_dir)?
        .into_par_iter()
        .with_min_len(16)
        .map(processor)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_binary_extensions() {
        assert!(is_known_binary_extension("png"));
        assert!(is_known_binary_extension("PNG"));
        assert!(is_known_binary_extension("jpg"));
        assert!(is_known_binary_extension("exe"));
        assert!(!is_known_binary_extension("py"));
        assert!(!is_known_binary_extension("rs"));
    }

    #[test]
    fn test_create_code_indexes() {
        let files = create_code_indexes(".").unwrap();
        assert!(!files.is_empty(), "Should find some files");

        for file in &files {
            assert!(file.path.exists(), "File should exist: {:?}", file.path);
        }
    }
}
