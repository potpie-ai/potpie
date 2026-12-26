mod code_index;
pub(crate) mod fff_search;
mod file_type;
pub(crate) mod git;
pub(crate) mod tag_extract;

pub use code_index::{create_code_indexes, get_text_files, process_files_parallel, CodeFile};
pub use fff_search::{
    build_content_index, build_file_index, build_workspace_index, search_content, search_files,
    ContentIndex, ContentSearchResult, FffSearchError, FileIndex, FileSearchResult,
    IndexedFileContent, WorkspaceIndex,
};
pub use git::{bare_clone, list_files, FileEntry, GitError};
pub use tag_extract::{extract_graph, extract_tags};
