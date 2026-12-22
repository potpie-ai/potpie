mod documents;
mod evidence;
mod workspace_search;

use pyo3::create_exception;
use pyo3::exceptions::PyException;

create_exception!(parsing_rs, GitRepositoryNotFoundError, PyException);
create_exception!(parsing_rs, GitRefNotFoundError, PyException);
create_exception!(parsing_rs, GitParseError, PyException);

/// Attach the `parsing_rs` PyO3 module as a submodule of a parent extension module
/// (used by `potpie-py` to bundle `potpie-parsing` inside one unified `abi3-py312` wheel).
pub fn register_parsing_submodule(
    parent: &pyo3::Bound<'_, pyo3::types::PyModule>,
    name: &str,
) -> pyo3::PyResult<()> {
    use pyo3::prelude::*;
    let py = parent.py();
    let sub = pyo3::wrap_pymodule!(self::parsing_rs)(py);
    parent.add(name, sub)?;
    Ok(())
}

#[pyo3::prelude::pymodule]
pub mod parsing_rs {
    use pyo3::prelude::*;

    use crate::code::{git, tag_extract};

    #[cfg(feature = "documents")]
    #[pymodule_export]
    use super::documents::parse_path_with_spans;
    #[pymodule_export]
    use super::documents::{
        document_formats, parse_bytes, parse_bytes_to_directory, parse_path, parse_payload,
        parse_plugin_document, parse_to_directory, payload_sections, read_dir, read_source_bytes,
        stage_plugin_document, ParseReceipt, ParsedDocument, ParsingError,
    };
    #[pymodule_export]
    use super::evidence::{discover_documents, find_symbols, outline, Symbol};

    #[pymodule_export]
    use super::workspace_search::{
        build_workspace_index, ContentSearchResultPy, FileSearchResultPy, WorkspaceSearchIndex,
    };
    #[pymodule_export]
    use super::GitParseError;
    #[pymodule_export]
    use super::GitRefNotFoundError;
    #[pymodule_export]
    use super::GitRepositoryNotFoundError;
    #[pymodule_export]
    use git::FileEntry;

    #[pyo3::pyclass]
    #[derive(Clone, Debug, PartialEq)]
    pub struct TagPayload {
        #[pyo3(get, set)]
        pub kind: String,
        #[pyo3(get, set)]
        pub tag_type: String,
        #[pyo3(get, set)]
        pub name: String,
        #[pyo3(get, set)]
        pub line: u32,
        #[pyo3(get, set)]
        pub end_line: u32,
        #[pyo3(get, set)]
        pub byte_start: usize,
        #[pyo3(get, set)]
        pub byte_end: usize,
    }

    #[pyo3::pyclass]
    #[derive(Clone, Debug, PartialEq)]
    pub struct NodePayload {
        #[pyo3(get, set)]
        pub id: String,
        #[pyo3(get, set)]
        pub node_type: String,
        #[pyo3(get, set)]
        pub file: String,
        #[pyo3(get, set)]
        pub line: u32,
        #[pyo3(get, set)]
        pub end_line: u32,
        #[pyo3(get, set)]
        pub name: String,
        #[pyo3(get, set)]
        pub class_name: Option<String>,
        #[pyo3(get, set)]
        pub text: Option<String>,
    }

    #[pyo3::pyclass]
    #[derive(Clone, Debug, PartialEq)]
    pub struct RelationshipPayload {
        #[pyo3(get, set)]
        pub source_id: String,
        #[pyo3(get, set)]
        pub target_id: String,
        #[pyo3(get, set)]
        pub relationship_type: String,
        #[pyo3(get, set)]
        pub ident: Option<String>,
        #[pyo3(get, set)]
        pub ref_line: Option<u32>,
        #[pyo3(get, set)]
        pub end_ref_line: Option<u32>,
    }

    #[pyo3::pyclass]
    #[derive(Clone, Debug, PartialEq)]
    pub struct GraphPayload {
        #[pyo3(get)]
        pub nodes: Vec<NodePayload>,
        #[pyo3(get)]
        pub relationships: Vec<RelationshipPayload>,
    }

    impl From<tag_extract::TagPayload> for TagPayload {
        fn from(other: tag_extract::TagPayload) -> Self {
            TagPayload {
                kind: other.kind,
                tag_type: other.tag_type,
                name: other.name,
                line: other.line,
                end_line: other.end_line,
                byte_start: other.byte_start,
                byte_end: other.byte_end,
            }
        }
    }

    impl From<tag_extract::NodePayload> for NodePayload {
        fn from(other: tag_extract::NodePayload) -> Self {
            NodePayload {
                id: other.id,
                node_type: other.node_type,
                file: other.file,
                line: other.line,
                end_line: other.end_line,
                name: other.name,
                class_name: other.class_name,
                text: other.text,
            }
        }
    }

    impl From<tag_extract::RelationshipPayload> for RelationshipPayload {
        fn from(other: tag_extract::RelationshipPayload) -> Self {
            RelationshipPayload {
                source_id: other.source_id,
                target_id: other.target_id,
                relationship_type: other.relationship_type,
                ident: other.ident,
                ref_line: other.ref_line,
                end_ref_line: other.end_ref_line,
            }
        }
    }

    impl From<tag_extract::GraphPayload> for GraphPayload {
        fn from(other: tag_extract::GraphPayload) -> Self {
            GraphPayload {
                nodes: other.nodes.into_iter().map(NodePayload::from).collect(),
                relationships: other
                    .relationships
                    .into_iter()
                    .map(RelationshipPayload::from)
                    .collect(),
            }
        }
    }

    #[pyfunction]
    fn bare_clone(
        repo_url: &str,
        dest_path: &str,
        git_ref: &str,
        auth_token: Option<&str>,
    ) -> PyResult<()> {
        git::bare_clone(repo_url, dest_path, git_ref, auth_token).map_err(|e| match e {
            git::GitError::RepositoryNotFound => GitRepositoryNotFoundError::new_err(
                "repository not found, inaccessible, or authentication failed",
            ),
            git::GitError::RefNotFound => GitRefNotFoundError::new_err("git ref not found"),
            git::GitError::MalformedTreeEntry { line: _, reason } => {
                GitParseError::new_err(format!("malformed git tree entry: {reason}"))
            }
        })
    }

    #[pyfunction]
    fn list_files(bare_repo_path: &str, git_ref: &str) -> PyResult<Vec<git::FileEntry>> {
        git::list_files(bare_repo_path, git_ref).map_err(|e| match e {
            git::GitError::RepositoryNotFound => GitRepositoryNotFoundError::new_err(
                "repository not found, inaccessible, or authentication failed",
            ),
            git::GitError::RefNotFound => GitRefNotFoundError::new_err("git ref not found"),
            git::GitError::MalformedTreeEntry { line: _, reason } => {
                GitParseError::new_err(format!("malformed git tree entry: {reason}"))
            }
        })
    }

    #[pyfunction]
    fn extract_graph(repo_dir: &str) -> PyResult<GraphPayload> {
        tag_extract::extract_graph(repo_dir)
            .map(GraphPayload::from)
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
    }
}
