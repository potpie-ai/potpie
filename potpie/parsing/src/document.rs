use std::collections::BTreeMap;
use std::path::PathBuf;

use pyo3::exceptions::PyException;
use pyo3::prelude::*;

pyo3::create_exception!(parsing_rs, ParsingError, PyException);

#[pyclass(frozen, module = "parsing.parsing_rs")]
pub struct ParseReceipt {
    #[pyo3(get)]
    source_kind: String,
    #[pyo3(get)]
    sections: usize,
    #[pyo3(get)]
    chunks: usize,
    #[pyo3(get)]
    skipped_pages: Vec<u32>,
    #[pyo3(get)]
    source_sha256: Option<String>,
    #[pyo3(get)]
    source_ref: Option<String>,
}

#[pyfunction]
pub fn document_formats() -> Vec<&'static str> {
    potpie_parsing::formats()
}

#[pyfunction]
#[pyo3(signature = (source, output, *, allow_degraded=false, reference_resolver=None))]
pub fn parse_to_directory(
    py: Python<'_>,
    source: PathBuf,
    output: PathBuf,
    allow_degraded: bool,
    reference_resolver: Option<&Bound<'_, PyAny>>,
) -> PyResult<ParseReceipt> {
    let options = potpie_parsing::ParseOptions { allow_degraded };
    let prepared = py
        .detach(|| potpie_parsing::prepare_to_directory(&source, &output, options))
        .map_err(|error| parse_error(py, error))?;
    publish(py, prepared, reference_resolver)
}

#[pyfunction]
#[pyo3(signature = (filename, data, output, *, allow_degraded=false, reference_resolver=None))]
pub fn parse_bytes_to_directory(
    py: Python<'_>,
    filename: PathBuf,
    data: &Bound<'_, pyo3::types::PyBytes>,
    output: PathBuf,
    allow_degraded: bool,
    reference_resolver: Option<&Bound<'_, PyAny>>,
) -> PyResult<ParseReceipt> {
    let options = potpie_parsing::ParseOptions { allow_degraded };
    let bytes = data.as_bytes();
    let prepared = py
        .detach(|| potpie_parsing::prepare_bytes_to_directory(&filename, bytes, &output, options))
        .map_err(|error| parse_error(py, error))?;
    publish(py, prepared, reference_resolver)
}

fn publish(
    py: Python<'_>,
    prepared: potpie_parsing::PreparedDocument,
    reference_resolver: Option<&Bound<'_, PyAny>>,
) -> PyResult<ParseReceipt> {
    let source_ref = match reference_resolver {
        Some(resolver) => resolver.call1((prepared.source_sha256(),))?.extract()?,
        None => None,
    };
    receipt(py, py.detach(|| prepared.publish(source_ref)))
}

fn receipt(
    py: Python<'_>,
    result: Result<potpie_parsing::ParseReceipt, potpie_parsing::ParseError>,
) -> PyResult<ParseReceipt> {
    let receipt = match result {
        Ok(receipt) => receipt,
        Err(error) => {
            let exception = ParsingError::new_err(error.to_string());
            exception.value(py).setattr("code", error.code())?;
            exception
                .value(py)
                .setattr("skipped_pages", error.skipped_pages())?;
            return Err(exception);
        }
    };
    Ok(ParseReceipt {
        source_kind: receipt.source_kind,
        sections: receipt.sections,
        chunks: receipt.chunks,
        skipped_pages: receipt.skipped_pages,
        source_sha256: receipt.source_sha256,
        source_ref: receipt.source_ref,
    })
}

#[pyfunction]
pub fn payload_sections(
    py: Python<'_>,
    data: &Bound<'_, pyo3::types::PyBytes>,
    media_type: &str,
    max_chars: usize,
    max_section_chars: usize,
) -> PyResult<Vec<(String, String)>> {
    let bytes = data.as_bytes();
    py.detach(|| potpie_parsing::payload_sections(bytes, media_type, max_chars, max_section_chars))
        .map_err(|error| parse_error(py, error))
}

#[pyfunction]
pub fn parse_payload(
    py: Python<'_>,
    data: &Bound<'_, pyo3::types::PyBytes>,
    media_type: &str,
    source_ref: &str,
) -> PyResult<ParsedDocument> {
    let bytes = data.as_bytes();
    py.detach(|| potpie_parsing::parse_payload(bytes, media_type, source_ref))
        .map(|content| ParsedDocument { content })
        .map_err(|error| parse_error(py, error))
}

fn parse_error(py: Python<'_>, error: potpie_parsing::ParseError) -> PyErr {
    let exception = ParsingError::new_err(error.to_string());
    let _ = exception.value(py).setattr("code", error.code());
    let _ = exception
        .value(py)
        .setattr("skipped_pages", error.skipped_pages());
    exception
}

#[pyclass(frozen, module = "parsing.parsing_rs")]
pub struct ParsedDocument {
    content: potpie_parsing::ParsedDocument,
}

#[pymethods]
impl ParsedDocument {
    #[getter]
    fn source_kind(&self) -> &str {
        &self.content.source_kind
    }

    #[getter]
    fn skipped_pages(&self) -> Vec<u32> {
        self.content.skipped_pages.clone()
    }

    fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.content.to_json())
            .map_err(|error| parse_error(py, error))
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let text = self.to_json(py)?;
        Ok(py.import("json")?.call_method1("loads", (text,))?.unbind())
    }

    fn to_import_files(&self) -> BTreeMap<String, String> {
        self.content.import_files().clone()
    }

    fn write_dir(&self, py: Python<'_>, output: PathBuf) -> PyResult<()> {
        py.detach(|| self.content.write_directory(&output))
            .map_err(|error| parse_error(py, error))
    }
}

#[pyfunction]
#[pyo3(signature = (source, *, allow_degraded=false))]
pub fn parse_path(
    py: Python<'_>,
    source: PathBuf,
    allow_degraded: bool,
) -> PyResult<ParsedDocument> {
    let options = potpie_parsing::ParseOptions { allow_degraded };
    py.detach(|| potpie_parsing::parse_path(&source, options))
        .map(|content| ParsedDocument { content })
        .map_err(|error| parse_error(py, error))
}

#[pyfunction]
#[pyo3(signature = (source, *, allow_degraded=false))]
pub fn parse_path_with_spans(
    py: Python<'_>,
    source: PathBuf,
    allow_degraded: bool,
) -> PyResult<ParsedDocument> {
    let options = potpie_parsing::ParseOptions { allow_degraded };
    py.detach(|| potpie_parsing::parse_path_with_spans(&source, options))
        .map(|content| ParsedDocument { content })
        .map_err(|error| parse_error(py, error))
}

#[pyfunction]
#[pyo3(signature = (filename, data, *, allow_degraded=false))]
pub fn parse_bytes(
    py: Python<'_>,
    filename: PathBuf,
    data: &Bound<'_, pyo3::types::PyBytes>,
    allow_degraded: bool,
) -> PyResult<ParsedDocument> {
    let bytes = data.as_bytes();
    let options = potpie_parsing::ParseOptions { allow_degraded };
    py.detach(|| potpie_parsing::parse_bytes(&filename, bytes, options))
        .map(|content| ParsedDocument { content })
        .map_err(|error| parse_error(py, error))
}

#[pyfunction]
pub fn read_source_bytes(
    py: Python<'_>,
    filename: PathBuf,
) -> PyResult<Bound<'_, pyo3::types::PyBytes>> {
    let bytes = py
        .detach(|| potpie_parsing::read_local_file(&filename))
        .map_err(|error| parse_error(py, error))?;
    Ok(pyo3::types::PyBytes::new(py, &bytes))
}

#[pyfunction]
#[pyo3(signature = (source_kind, data, output, source_ref=None, *, allow_degraded=false))]
pub fn stage_plugin_document(
    py: Python<'_>,
    source_kind: &str,
    data: &Bound<'_, PyAny>,
    output: PathBuf,
    source_ref: Option<String>,
    allow_degraded: bool,
) -> PyResult<ParseReceipt> {
    let options = potpie_parsing::ParseOptions { allow_degraded };
    if let Ok(document) = data.cast::<ParsedDocument>() {
        let content = &document.get().content;
        return receipt(
            py,
            py.detach(|| {
                let (document, report) =
                    content.with_plugin_origin(source_kind, source_ref, options)?;
                document.write_directory(&output)?;
                Ok(report)
            }),
        );
    }
    let bytes = data.cast::<pyo3::types::PyBytes>()?.as_bytes();
    receipt(
        py,
        py.detach(|| {
            potpie_parsing::stage_plugin_document(source_kind, bytes, &output, source_ref, options)
        }),
    )
}

#[pyfunction]
#[pyo3(signature = (source_kind, data, *, allow_degraded=false))]
pub fn parse_plugin_document(
    py: Python<'_>,
    source_kind: &str,
    data: &Bound<'_, PyAny>,
    allow_degraded: bool,
) -> PyResult<ParsedDocument> {
    let options = potpie_parsing::ParseOptions { allow_degraded };
    if let Ok(document) = data.cast::<ParsedDocument>() {
        let content = &document.get().content;
        return py
            .detach(|| content.with_plugin_origin(source_kind, None, options))
            .map(|(content, _)| ParsedDocument { content })
            .map_err(|error| parse_error(py, error));
    }
    let bytes = data.cast::<pyo3::types::PyBytes>()?.as_bytes();
    py.detach(|| potpie_parsing::parse_plugin_document(source_kind, bytes, options))
        .map(|content| ParsedDocument { content })
        .map_err(|error| parse_error(py, error))
}

#[pyfunction]
pub fn read_dir(py: Python<'_>, path: PathBuf) -> PyResult<ParsedDocument> {
    py.detach(|| potpie_parsing::read_dir(&path))
        .map(|content| ParsedDocument { content })
        .map_err(|error| parse_error(py, error))
}
