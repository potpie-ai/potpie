//! The definitions of a file and of a workspace.

use std::path::Path;

use rayon::prelude::*;

use super::tag_extract::{definition_tags, filename_to_lang};
use crate::documents::{read_local_file, ParseError};
use crate::workspace::{workspace_files, WorkspaceWalkError};

/// Files parsed in parallel before `find_symbols` checks whether it has enough.
const BATCH: usize = 64;
/// The same file size kept in FFF's content index.
const MAX_FILE_BYTES: u64 = 1_048_576;

/// A definition and its lines, counted from 1.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, get_all, skip_from_py_object, module = "parsing.parsing_rs")
)]
pub struct Symbol {
    /// One-based line where the symbol starts.
    pub line: u32,
    /// One-based line where the symbol ends.
    pub end_line: u32,
    /// Syntactic category of the declaration.
    pub kind: String,
    /// Declared identifier.
    pub name: String,
    /// File containing the declaration.
    pub path: String,
    /// Language used to extract the symbol.
    pub language: &'static str,
}

/// The definitions of one file. A file in an unknown language has none.
pub fn outline(path: &Path) -> Result<Vec<Symbol>, ParseError> {
    symbols(path, path.to_string_lossy().into_owned())
}

/// Up to `limit` definitions whose name contains `query`, in workspace order.
pub fn find_symbols(
    root: &Path,
    query: &str,
    limit: usize,
) -> Result<Vec<Symbol>, WorkspaceWalkError> {
    let needle = query.to_lowercase();
    let paths = workspace_files(root)?;
    let mut found = Vec::new();
    // The batches are read in workspace order, so the result is the one a
    // serial walk gives and a query with early matches still stops early.
    for batch in paths.chunks(BATCH) {
        if found.len() >= limit {
            break;
        }
        let matches: Vec<_> = batch
            .par_iter()
            .map(|path| matching(path, root, &needle))
            .collect();
        found.extend(matches.into_iter().flatten());
    }
    found.truncate(limit);
    Ok(found)
}

fn matching(path: &Path, root: &Path, needle: &str) -> Vec<Symbol> {
    let is_small = path
        .metadata()
        .is_ok_and(|metadata| metadata.len() <= MAX_FILE_BYTES);
    let Some(relative) = path.strip_prefix(root).ok().filter(|_| is_small) else {
        return Vec::new();
    };
    let display = relative.to_string_lossy().replace('\\', "/");
    let mut found = symbols(path, display).unwrap_or_default();
    found.retain(|symbol| symbol.name.to_lowercase().contains(needle));
    found
}

fn symbols(path: &Path, display: String) -> Result<Vec<Symbol>, ParseError> {
    let Some(language) = filename_to_lang(&display) else {
        return Ok(Vec::new());
    };
    let bytes = read_local_file(path)?;
    let text = std::str::from_utf8(&bytes).map_err(|_| ParseError::InvalidText)?;
    let mut items: Vec<_> = definition_tags(&display, text)
        .into_iter()
        .map(|tag| Symbol {
            name: tag.name,
            kind: tag.tag_type,
            path: display.clone(),
            language,
            line: tag.line + 1,
            end_line: tag.end_line + 1,
        })
        .collect();
    items.sort_unstable();
    items.dedup();
    Ok(items)
}
