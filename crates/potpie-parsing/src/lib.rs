//! File discovery, extraction and search over content a caller supplies.
//!
//! **Owns:** file discovery and the Fast File Finder, code and document
//! extraction, chunking, incremental indexes and ranked search. A caller can
//! pass a checkout root, one file or bytes.
//!
//! **May depend on:** no other Potpie crate.
//!
//! **Must never touch:** credentials, the choice of pot, uploads, durable pot
//! storage or the graph. The CLI and Pie's sandbox call it directly, so it must
//! build without the engine or a store.
//!
//! **Known gap:** `bare_clone` still clones repositories for the Python module.
//! The plan moves cloning to the host.
//!
//! # Search supplied text without walking a checkout
//!
//! ```
//! use parsing_rs::{build_content_index, search_content, IndexedFileContent};
//!
//! let index = build_content_index(vec![IndexedFileContent {
//!     path: "config.toml".into(),
//!     content: "[client]\nretry_limit = 3".into(),
//! }]);
//! let hits = search_content(&index, "RETRY_LIMIT", 1);
//! assert_eq!(hits[0].line, 2);
//! assert_eq!(hits[0].path, "config.toml");
//! ```

/// Optional Python extension built with the `python` feature.
#[cfg(feature = "python")]
pub mod bindings;
mod code;
pub mod documents;
/// Workspace file discovery and traversal errors.
pub mod workspace;

#[cfg(feature = "python")]
pub use bindings::{GitParseError, GitRefNotFoundError, GitRepositoryNotFoundError};
pub use code::{
    bare_clone, build_content_index, build_file_index, build_workspace_index, create_code_indexes,
    extract_graph, extract_tags, get_text_files, list_files, process_files_parallel,
    search_content, search_files, CodeFile, ContentIndex, ContentSearchResult, FffSearchError,
    FileEntry, FileIndex, FileSearchResult, GitError, IndexedFileContent, WorkspaceIndex,
};
pub use code::{find_symbols, outline, Symbol};
