use std::fmt;

/// Caller-supplied text for line search.
#[derive(Debug, Clone)]
pub struct IndexedFileContent {
    /// Path to report for matches.
    pub path: String,
    /// Text to split into lines.
    pub content: String,
}

/// One ranked path match.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileSearchResult {
    /// Matching path with forward slashes.
    pub path: String,
    /// Match quality, with higher values first.
    pub score: u32,
}

/// A matching line and its location.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContentSearchResult {
    /// File containing the match.
    pub path: String,
    /// One-based line number.
    pub line: u32,
    /// Excerpt of the matching line.
    pub snippet: String,
    /// Match quality, with higher values first.
    pub score: u32,
}

/// Why the workspace could not be indexed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FffSearchError {
    /// The scan root does not exist.
    WorkspaceNotFound {
        /// Missing root.
        path: String,
    },
    /// The root is a file or other non-directory.
    WorkspaceNotDirectory {
        /// Invalid root.
        path: String,
    },
    /// Traversal failed.
    WorkspaceUnreadable {
        /// Diagnostic from the filesystem walk.
        error: String,
    },
    /// An entry lies outside the selected root.
    PathOutsideWorkspace {
        /// Offending path.
        path: String,
    },
}

impl fmt::Display for FffSearchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WorkspaceNotFound { path } => write!(formatter, "workspace not found: {path}"),
            Self::WorkspaceNotDirectory { path } => {
                write!(formatter, "workspace is not a directory: {path}")
            }
            Self::WorkspaceUnreadable { error } => {
                write!(formatter, "cannot traverse workspace: {error}")
            }
            Self::PathOutsideWorkspace { path } => {
                write!(formatter, "path outside workspace: {path}")
            }
        }
    }
}

impl std::error::Error for FffSearchError {}

/// Searchable paths without file contents.
#[derive(Debug, Clone)]
pub struct FileIndex {
    pub(crate) entries: Vec<String>,
}

impl FileIndex {
    /// Borrows the normalized entries.
    pub fn entries(&self) -> &[String] {
        &self.entries
    }
}

/// In-memory text for line search.
#[derive(Debug, Clone)]
pub struct ContentIndex {
    pub(crate) files: Vec<IndexedFileContent>,
}

impl ContentIndex {
    /// Borrows the text and paths supplied at construction.
    pub fn files(&self) -> &[IndexedFileContent] {
        &self.files
    }
}
