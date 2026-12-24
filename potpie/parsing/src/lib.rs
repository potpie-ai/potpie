#[cfg(feature = "python")]
pub mod bindings;
mod code;
pub mod documents;
pub mod workspace;

#[cfg(feature = "python")]
pub use bindings::{
    register_parsing_submodule, GitParseError, GitRefNotFoundError, GitRepositoryNotFoundError,
};
pub use code::{
    bare_clone, build_content_index, build_file_index, build_workspace_index, create_code_indexes,
    extract_graph, extract_tags, get_text_files, list_files, process_files_parallel,
    search_content, search_files, CodeFile, ContentIndex, ContentSearchResult, FffSearchError,
    FileEntry, FileIndex, FileSearchResult, GitError, IndexedFileContent, WorkspaceIndex,
};
pub use code::{find_symbols, outline, Symbol};
