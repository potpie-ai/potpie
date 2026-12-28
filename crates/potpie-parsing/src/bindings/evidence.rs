use std::path::PathBuf;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub use crate::code::Symbol;
use crate::{code, workspace};

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

#[pyfunction]
pub fn outline(py: Python<'_>, path: PathBuf) -> PyResult<Vec<Symbol>> {
    py.detach(|| code::outline(&path)).map_err(value_error)
}

#[pyfunction]
pub fn find_symbols(
    py: Python<'_>,
    root: PathBuf,
    query: &str,
    limit: usize,
) -> PyResult<Vec<Symbol>> {
    py.detach(|| code::find_symbols(&root, query, limit))
        .map_err(value_error)
}

#[pyfunction]
pub fn discover_documents(py: Python<'_>, root: PathBuf, limit: usize) -> PyResult<Vec<String>> {
    py.detach(|| workspace::discover_documents(&root, limit))
        .map_err(value_error)
}
