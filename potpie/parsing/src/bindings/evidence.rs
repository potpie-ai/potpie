use std::path::{Path, PathBuf};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::code::tag_extract::{definition_tags, filename_to_lang};
use crate::{documents, workspace};

#[pyclass(frozen, module = "parsing.parsing_rs")]
pub struct Symbol {
    #[pyo3(get)]
    name: String,
    #[pyo3(get)]
    kind: String,
    #[pyo3(get)]
    path: String,
    #[pyo3(get)]
    language: &'static str,
    #[pyo3(get)]
    line: u32,
    #[pyo3(get)]
    end_line: u32,
}

fn symbols(path: &Path, display: String) -> Result<Vec<Symbol>, documents::ParseError> {
    let Some(language) = filename_to_lang(&display) else {
        return Ok(Vec::new());
    };
    let bytes = documents::read_local_file(path)?;
    let text = std::str::from_utf8(&bytes).map_err(|_| documents::ParseError::InvalidText)?;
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
    items.sort_unstable_by(|a, b| {
        (a.line, a.end_line, &a.kind, &a.name).cmp(&(b.line, b.end_line, &b.kind, &b.name))
    });
    items.dedup_by(|a, b| {
        (a.line, a.end_line, &a.kind, &a.name) == (b.line, b.end_line, &b.kind, &b.name)
    });
    Ok(items)
}

#[pyfunction]
pub fn outline(py: Python<'_>, path: PathBuf) -> PyResult<Vec<Symbol>> {
    py.detach(|| symbols(&path, path.to_string_lossy().into_owned()))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pyfunction]
pub fn find_symbols(
    py: Python<'_>,
    root: PathBuf,
    query: &str,
    limit: usize,
) -> PyResult<Vec<Symbol>> {
    py.detach(|| {
        let needle = query.to_lowercase();
        let paths = workspace::workspace_files(&root)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        // Files are parsed a batch at a time across cores, and the batches
        // are read in workspace order, so the result is the one a serial walk
        // gives and a query with early matches still stops early.
        let mut found = Vec::new();
        if limit == 0 {
            return Ok(found);
        }
        for batch in paths.chunks(FIND_SYMBOLS_BATCH) {
            let matches: Vec<Vec<Symbol>> = batch
                .par_iter()
                .map(|path| matching_symbols(path, &root, &needle))
                .collect();
            for symbol in matches.into_iter().flatten() {
                found.push(symbol);
                if found.len() == limit {
                    return Ok(found);
                }
            }
        }
        Ok(found)
    })
}

/// Files parsed in parallel before `find_symbols` checks whether it has enough.
const FIND_SYMBOLS_BATCH: usize = 64;

fn matching_symbols(path: &Path, root: &Path, needle: &str) -> Vec<Symbol> {
    let Ok(relative) = path.strip_prefix(root) else {
        return Vec::new();
    };
    let display = relative.to_string_lossy().replace('\\', "/");
    // The same file size kept in FFF's content index.
    if !path
        .metadata()
        .is_ok_and(|metadata| metadata.len() <= 1_048_576)
    {
        return Vec::new();
    }
    let mut found = symbols(path, display).unwrap_or_default();
    found.retain(|symbol| symbol.name.to_lowercase().contains(needle));
    found
}

#[pyfunction]
pub fn discover_documents(py: Python<'_>, root: PathBuf, limit: usize) -> PyResult<Vec<String>> {
    py.detach(|| {
        let paths = workspace::workspace_files(&root)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(paths
            .into_iter()
            .filter(|path| documents::is_document_path(path))
            .filter_map(|path| {
                Some(
                    path.strip_prefix(&root)
                        .ok()?
                        .to_string_lossy()
                        .replace('\\', "/"),
                )
            })
            .take(limit)
            .collect())
    })
}
