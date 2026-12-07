use std::path::{Path, PathBuf};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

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
        Ok(paths
            .into_iter()
            .filter_map(|path| {
                let display = path
                    .strip_prefix(&root)
                    .ok()?
                    .to_string_lossy()
                    .replace('\\', "/");
                // The same file size kept in FFF's content index.
                if path.metadata().ok()?.len() > 1_048_576 {
                    return None;
                }
                symbols(&path, display).ok()
            })
            .flatten()
            .filter(|symbol| symbol.name.to_lowercase().contains(&needle))
            .take(limit)
            .collect())
    })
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
