//! Documents: their chunk IDs, the check of an import, and its revision.
//!
//! The rules are `DOC-1` to `DOC-6` in `spec/rust-port/core-invariants.md`. The
//! file names here are those of an import and of a snapshot. A store keeps the
//! texts in its own way.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use thiserror::Error;

use crate::identity::is_valid_slug_body;

/// URI prefix for stored passages.
pub const RESOURCE_PREFIX: &str = "potpie://res/";
/// Character limit for one passage.
pub const MAX_CHUNK_CHARS: usize = 8_000;
/// Character limit for a section summary.
pub const MAX_SUMMARY_CHARS: usize = 2_000;
/// Character limit for a passage label.
pub const MAX_LABEL_CHARS: usize = 200;
/// Byte limit for a document import.
pub const MAX_IMPORT_BYTES: usize = 64 * 1024 * 1024;
const MAX_SNAPSHOT_FILES: usize = 100_000;
const MAX_PAGE: i64 = 2_000;
/// An agent picks a chunk by its label, so a section should have only a few.
const ADVISED_CHUNKS: usize = 5;
const META: &str = "meta.json";
const VERSIONS: &str = ".versions";

/// A request about a document that is refused, with its stable code.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct DocumentError {
    /// Stable import or lookup error code.
    pub code: &'static str,
    /// Explanation for the caller.
    pub message: String,
    /// Structured context for the error.
    pub detail: Option<Value>,
    /// Suggested recovery step.
    pub next_action: Option<String>,
}

impl DocumentError {
    /// Creates an error without additional context.
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            detail: None,
            next_action: None,
        }
    }

    /// Attaches structured diagnostic data.
    pub fn detail(mut self, detail: Value) -> Self {
        self.detail = Some(detail);
        self
    }

    /// Adds a recovery step.
    pub fn next_action(mut self, action: impl Into<String>) -> Self {
        self.next_action = Some(action.into());
        self
    }
}

fn malformed(message: impl Into<String>) -> DocumentError {
    DocumentError::new("resource_manifest_invalid", message)
}

fn bad_snapshot(message: impl Into<String>) -> DocumentError {
    DocumentError::new("validation_error", message)
}

/// Rejects a slug that cannot name the given resource kind.
pub fn check_slug(slug: &str, kind: &str) -> Result<(), DocumentError> {
    if is_valid_slug_body(slug) {
        return Ok(());
    }
    let message = format!("{kind} slug is not a valid slug: {slug:?}");
    Err(DocumentError::new("resource_slug_invalid", message)
        .next_action("Use lowercase letters, digits, and single hyphens, e.g. q3-review."))
}

/// The address of one chunk. Without a revision it means the only one there is.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ResourceId {
    /// Document slug.
    pub doc: String,
    /// Section slug within the document.
    pub section: String,
    /// Chunk number within the section.
    pub seq: u32,
    /// Pinned revision, if specified.
    pub revision: Option<u32>,
}

impl fmt::Display for ResourceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            doc, section, seq, ..
        } = self;
        write!(f, "{RESOURCE_PREFIX}{doc}/{section}/{seq:04}")?;
        match self.revision {
            Some(revision) => write!(f, "@rev{revision}"),
            None => Ok(()),
        }
    }
}

impl ResourceId {
    /// DOC-1: accepts only the text that `Display` writes.
    pub fn parse(text: &str) -> Result<Self, DocumentError> {
        let invalid = |reason: &str| {
            let message = format!("{reason}: {text:?}");
            DocumentError::new("resource_id_invalid", message)
        };
        let path = text.strip_prefix(RESOURCE_PREFIX).ok_or_else(|| {
            invalid("resource id must start with 'potpie://res/'")
                .next_action("Use a chunk id from resource list or a search result's source refs.")
        })?;
        let segments: Vec<_> = path.split('/').collect();
        let [doc, section, chunk] = segments[..] else {
            return Err(invalid(
                "resource id needs exactly doc/section/seq segments",
            ));
        };
        let (seq, revision) = match chunk.split_once("@rev") {
            Some((seq, revision)) => (seq, Some(revision)),
            None => (chunk, None),
        };
        let revision = match revision.map(|text| canonical_number(text, 1)) {
            Some(None | Some(0)) => {
                return Err(invalid("resource revision must be a positive integer"))
            }
            other => other.flatten(),
        };
        check_slug(doc, "document")?;
        check_slug(section, "section")?;
        let seq = canonical_number(seq, 4)
            .ok_or_else(|| invalid("chunk sequence must be zero-padded to 4 digits"))?;
        Ok(Self {
            doc: doc.to_owned(),
            section: section.to_owned(),
            seq,
            revision,
        })
    }
}

/// A number written with at least `width` digits and no more zeros than that.
fn canonical_number(text: &str, width: usize) -> Option<u32> {
    if !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let number = text.parse().ok()?;
    (format!("{number:0width$}") == text).then_some(number)
}

/// Location of a passage in its source.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkRef {
    /// Sequence number within this section.
    pub seq: u32,
    /// Source label for display.
    pub label: String,
    /// Page in the original document, if known.
    #[serde(default)]
    pub page: Option<i64>,
    /// Position in the source, if known.
    #[serde(default)]
    pub offset: Option<i64>,
}

/// Manifest entry for a group of related passages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Section {
    /// Section identifier within the document.
    pub slug: String,
    /// Heading to display.
    #[serde(default)]
    pub title: String,
    /// Short description for retrieval.
    #[serde(default)]
    pub summary: String,
    /// Position in document order.
    pub ordinal: i64,
    /// Digest for detecting unchanged text.
    #[serde(default)]
    pub content_hash: String,
    /// Whether a summary still needs to be supplied.
    #[serde(default)]
    pub summary_pending: bool,
    /// Passages in reading order.
    #[serde(default)]
    pub chunks: Vec<ChunkRef>,
}

/// One revision of a document, without its texts. This is also its `meta.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    /// Document identifier.
    pub doc: String,
    /// Version of this import.
    pub revision: u32,
    /// Original location or external ID.
    pub source_ref: Option<String>,
    /// Format of the imported source.
    pub source_kind: Option<String>,
    /// Sections in document order.
    pub sections: Vec<Section>,
    /// Source references awaiting review.
    #[serde(default)]
    pub pending_review_refs: Vec<String>,
    /// Section identifiers awaiting review.
    #[serde(default)]
    pub pending_review_sections: Vec<String>,
    /// Why the import needs review.
    #[serde(default)]
    pub pending_review_reason: Option<String>,
    /// Pages of the source that nobody could read.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped_pages: Vec<i64>,
}

impl Manifest {
    /// Looks up a section by slug.
    pub fn section(&self, slug: &str) -> Option<&Section> {
        self.sections.iter().find(|section| section.slug == slug)
    }

    /// Forgets which sections wait for a review, once their claims are marked.
    pub fn clear_review(&mut self) {
        self.pending_review_refs.clear();
        self.pending_review_sections.clear();
        self.pending_review_reason = None;
    }

    /// Looks up a passage by section and sequence number.
    pub fn chunk(&self, section: &str, seq: u32) -> Option<&ChunkRef> {
        let mut chunks = self.section(section)?.chunks.iter();
        chunks.find(|chunk| chunk.seq == seq)
    }

    /// Builds a passage URI pinned to this revision.
    pub fn id(&self, section: &Section, chunk: &ChunkRef) -> ResourceId {
        ResourceId {
            doc: self.doc.clone(),
            section: section.slug.clone(),
            seq: chunk.seq,
            revision: Some(self.revision),
        }
    }
}

/// The text of each chunk, by section and sequence.
pub type Texts = BTreeMap<(String, u32), String>;

/// One revision of a document with its texts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Revision {
    /// Structure and provenance for the stored text.
    pub manifest: Manifest,
    /// Passage bodies keyed by location.
    pub texts: Texts,
}

/// A checked import, before it has a revision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Source {
    /// Origin of the parsed input.
    pub source_ref: Option<String>,
    /// Parser format identifier.
    pub source_kind: Option<String>,
    /// Parsed section metadata.
    pub sections: Vec<Section>,
    /// Passage bodies for import.
    pub texts: Texts,
    /// Pages the parser could not read.
    pub skipped_pages: Vec<i64>,
    /// Nonfatal parser diagnostics.
    pub warnings: Vec<String>,
}

/// The parts of one JSON object, with the place that an error names.
struct Fields<'a> {
    values: &'a Map<String, Value>,
    place: String,
}

impl Fields<'_> {
    fn text(&self, name: &str, max_chars: usize) -> Result<String, DocumentError> {
        let place = &self.place;
        let text = match self.values.get(name) {
            None | Some(Value::Null) => return Ok(String::new()),
            Some(Value::String(text)) => text,
            Some(_) => return Err(malformed(format!("{place}: {name} must be a string"))),
        };
        let chars = text.chars().count();
        if chars > max_chars {
            let message = format!("{place}: {name} is {chars} chars, over the {max_chars} cap");
            return Err(
                DocumentError::new("resource_text_too_large", message).next_action(
                    "This text becomes a graph node property; the payload belongs in the \
                     section's chunks. Summarize instead of pasting.",
                ),
            );
        }
        Ok(text.clone())
    }

    fn number(&self, name: &str) -> Result<Option<i64>, DocumentError> {
        match self.values.get(name) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_i64()
                .map(Some)
                .ok_or_else(|| malformed(format!("{}: {name} must be an integer", self.place))),
        }
    }
}

impl Source {
    /// DOC-2: checks the files of an import. Nothing is stored before this.
    pub fn read(
        files: &BTreeMap<String, String>,
        allow_degraded: bool,
    ) -> Result<Self, DocumentError> {
        let invalid = |message| DocumentError::new("resource_import_invalid", message);
        if let Some(name) = files.keys().find(|name| !is_safe_path(name)) {
            return Err(invalid(format!("invalid file name in import: {name:?}")));
        }
        if files.values().map(String::len).sum::<usize>() > MAX_IMPORT_BYTES {
            let message = format!("import exceeds {MAX_IMPORT_BYTES} bytes");
            return Err(invalid(message));
        }
        let meta = files.get(META).ok_or_else(|| {
            malformed("import directory has no meta.json").next_action(
                "The extraction script must emit meta.json beside the section directories.",
            )
        })?;
        let meta: Value = serde_json::from_str(meta)
            .map_err(|error| malformed(format!("meta.json is not valid JSON: {error}")))?;
        let Value::Object(meta) = meta else {
            return Err(malformed("meta.json must contain a JSON object"));
        };
        let skipped_pages = skipped_pages(meta.get("skipped_pages"))?;
        if !skipped_pages.is_empty() && !allow_degraded {
            let message = format!("Pages {skipped_pages:?} need OCR.");
            return Err(DocumentError::new("resource_document_degraded", message)
                .detail(json!({ "skipped_pages": skipped_pages }))
                .next_action(
                    "Use --allow-degraded or set allow_degraded=true to import only the \
                     readable pages.",
                ));
        }
        let rows = meta.get("sections").and_then(Value::as_array);
        let rows = rows.filter(|rows| !rows.is_empty()).ok_or_else(|| {
            malformed("meta.json must list at least one section").next_action(
                "Emit one section per real division of the source, or a single 'body' \
                 section when it has none.",
            )
        })?;
        let mut source = Self {
            source_ref: optional_text(&meta, "source_ref")?,
            source_kind: optional_text(&meta, "source_kind")?,
            sections: Vec::with_capacity(rows.len()),
            texts: Texts::new(),
            skipped_pages,
            warnings: Vec::new(),
        };
        let mut seen = BTreeSet::new();
        for (index, row) in rows.iter().enumerate() {
            let section = source.section(files, index, row)?;
            if !seen.insert(section.slug.clone()) {
                let message = format!("duplicate section slug: {:?}", section.slug);
                return Err(malformed(message));
            }
            source.sections.push(section);
        }
        let by_place = |a: &Section, b: &Section| (a.ordinal, &a.slug).cmp(&(b.ordinal, &b.slug));
        source.sections.sort_by(by_place);
        Ok(source)
    }

    fn section(
        &mut self,
        files: &BTreeMap<String, String>,
        index: usize,
        row: &Value,
    ) -> Result<Section, DocumentError> {
        let values = row
            .as_object()
            .ok_or_else(|| malformed(format!("section {index} is not an object")))?;
        let slug = values.get("slug").and_then(Value::as_str).unwrap_or("");
        check_slug(slug, "section")?;
        let fields = Fields {
            values,
            place: slug.to_owned(),
        };
        let summary = fields.text("summary", MAX_SUMMARY_CHARS)?;
        let mut section = Section {
            slug: slug.to_owned(),
            title: fields.text("title", MAX_LABEL_CHARS)?,
            summary_pending: summary.trim().is_empty(),
            summary,
            ordinal: fields.number("ordinal")?.unwrap_or(index as i64),
            content_hash: fields.text("content_hash", MAX_LABEL_CHARS)?,
            chunks: Vec::new(),
        };
        let no_chunks = Vec::new();
        let rows = match values.get("chunks") {
            None => &no_chunks,
            Some(Value::Array(rows)) => rows,
            Some(_) => {
                let message = format!("section {slug:?}: chunks must be a list");
                return Err(malformed(message));
            }
        };
        for (position, row) in rows.iter().enumerate() {
            let chunk = read_chunk(slug, position, row)?;
            let key = (slug.to_owned(), chunk.seq);
            if self.texts.contains_key(&key) {
                let message = format!("section {slug:?}: duplicate chunk seq {}", chunk.seq);
                return Err(malformed(message));
            }
            self.texts.insert(key, chunk_text(files, slug, chunk.seq)?);
            section.chunks.push(chunk);
        }
        section.chunks.sort_by_key(|chunk| chunk.seq);
        match section.chunks.len() {
            0 => self
                .warnings
                .push(format!("section {slug:?} has no chunks")),
            count if count > ADVISED_CHUNKS => self.warnings.push(format!(
                "section {slug:?} has {count} chunks; sections should be 1-{ADVISED_CHUNKS} so \
                 the agent can pick one by label"
            )),
            _ => {}
        }
        Ok(section)
    }
}

fn read_chunk(slug: &str, position: usize, row: &Value) -> Result<ChunkRef, DocumentError> {
    let values = row.as_object().ok_or_else(|| {
        malformed(format!(
            "section {slug:?}: chunk {position} is not an object"
        ))
    })?;
    let mut fields = Fields {
        values,
        place: format!("{slug} chunk {position}"),
    };
    let seq = fields
        .number("seq")?
        .and_then(|seq| u32::try_from(seq).ok());
    let seq = seq.ok_or_else(|| {
        let message = format!("section {slug:?}: chunk {position} needs a seq from 0 on");
        malformed(message)
    })?;
    fields.place = format!("{slug} chunk {seq}");
    let label = fields.text("label", MAX_LABEL_CHARS)?;
    if label.trim().is_empty() {
        let message = format!("section {slug:?}: chunk {seq} has no label");
        return Err(malformed(message)
            .next_action("Derive each chunk's label from its leading heading or line."));
    }
    Ok(ChunkRef {
        seq,
        label,
        page: fields.number("page")?,
        offset: fields.number("offset")?,
    })
}

fn chunk_text(
    files: &BTreeMap<String, String>,
    slug: &str,
    seq: u32,
) -> Result<String, DocumentError> {
    let name = format!("{slug}/{seq:04}.txt");
    let text = files.get(&name).ok_or_else(|| {
        let message = format!("section {slug:?} names chunk {seq} but {name} is missing");
        DocumentError::new("resource_section_missing_chunk", message)
    })?;
    let chars = text.chars().count();
    if chars > MAX_CHUNK_CHARS {
        let message = format!(
            "section {slug:?} chunk {seq} is {chars} chars, over the {MAX_CHUNK_CHARS} cap"
        );
        return Err(DocumentError::new("resource_chunk_too_large", message)
            .next_action("Split the chunk on a paragraph boundary and re-run the import."));
    }
    Ok(text.clone())
}

fn optional_text(meta: &Map<String, Value>, name: &str) -> Result<Option<String>, DocumentError> {
    match meta.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone()).filter(|text| !text.is_empty())),
        Some(_) => Err(malformed(format!("meta.json: {name} must be a string"))),
    }
}

fn skipped_pages(value: Option<&Value>) -> Result<Vec<i64>, DocumentError> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let pages = value.as_array().and_then(|pages| {
        let page = |page: &Value| page.as_i64().filter(|page| (1..=MAX_PAGE).contains(page));
        let distinct: Option<BTreeSet<_>> = pages.iter().map(page).collect();
        distinct.filter(|distinct| distinct.len() == pages.len())
    });
    let pages = pages.ok_or_else(|| {
        malformed("skipped_pages must be a list of distinct page numbers from 1 to 2000.")
    })?;
    Ok(pages.into_iter().collect())
}

/// Whether a name stays below the folder of an import.
fn is_safe_path(name: &str) -> bool {
    let plain = |part: &str| !matches!(part, "" | "." | "..");
    name.trim() == name && !name.contains(['\\', '\0']) && name.split('/').all(plain)
}

/// What an import made of a document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Imported {
    /// Resulting document and its passage text.
    pub revision: Revision,
    /// Whether this is a new revision, and not the stored one again.
    pub is_new: bool,
    /// Sections introduced by the import.
    pub added: Vec<String>,
    /// Sections retained across revisions.
    pub kept: Vec<String>,
    /// Sections absent from the new revision.
    pub removed: Vec<String>,
    /// Diagnostics to show after import.
    pub warnings: Vec<String>,
}

/// DOC-8: whether the late half of a call that landed at graph revision `landed`
/// acts on a document. `changed` is the graph revision at which the document last
/// changed, and `purged` the one of the last reset.
pub fn came_before(changed: u64, purged: u64, landed: u64) -> bool {
    changed.max(purged) < landed
}

/// DOC-3 and DOC-4: the revision that follows `prior`. `highest` is the highest
/// revision that this slug ever had, also before it was deleted.
pub fn import(doc: &str, source: Source, prior: Option<&Revision>, highest: u32) -> Imported {
    let mut sections = source.sections;
    let (mut added, mut kept) = (Vec::new(), Vec::new());
    for section in &mut sections {
        let Some((prior, before)) =
            prior.and_then(|one| Some((one, one.manifest.section(&section.slug)?)))
        else {
            added.push(section.slug.clone());
            continue;
        };
        if !has_same_content(section, &source.texts, before, &prior.texts) {
            continue;
        }
        kept.push(section.slug.clone());
        // An agent wrote the summary. An extraction that has none keeps it.
        if section.summary_pending && !before.summary.trim().is_empty() {
            section.summary.clone_from(&before.summary);
            section.summary_pending = false;
        }
    }
    added.sort_unstable();
    kept.sort_unstable();
    let old = prior.map_or(&[][..], |prior| &prior.manifest.sections);
    let is_there = |slug: &str| sections.iter().any(|section| section.slug == slug);
    let gone = old.iter().filter(|section| !is_there(&section.slug));
    let mut removed: Vec<_> = gone.map(|section| section.slug.clone()).collect();
    removed.sort_unstable();

    let mut manifest = Manifest {
        doc: doc.to_owned(),
        revision: prior.map_or(0, |prior| prior.manifest.revision),
        source_ref: source.source_ref,
        source_kind: source.source_kind,
        sections,
        pending_review_refs: Vec::new(),
        pending_review_sections: Vec::new(),
        pending_review_reason: None,
        skipped_pages: source.skipped_pages,
    };
    if let Some(prior) = prior {
        let prior = &prior.manifest;
        manifest
            .pending_review_refs
            .clone_from(&prior.pending_review_refs);
        manifest
            .pending_review_sections
            .clone_from(&prior.pending_review_sections);
        manifest
            .pending_review_reason
            .clone_from(&prior.pending_review_reason);
    }
    let is_new =
        prior.is_none_or(|prior| prior.manifest != manifest || prior.texts != source.texts);
    if is_new {
        manifest.revision = highest.max(manifest.revision) + 1;
        if let Some(prior) = prior {
            ask_for_review(&mut manifest, &prior.manifest, &kept);
        }
    }
    Imported {
        revision: Revision {
            manifest,
            texts: source.texts,
        },
        is_new,
        added,
        kept,
        removed,
        warnings: source.warnings,
    }
}

fn has_same_content(new: &Section, texts: &Texts, old: &Section, old_texts: &Texts) -> bool {
    let text = |texts: &Texts, seq| texts.get(&(new.slug.clone(), seq)).cloned();
    new.content_hash == old.content_hash
        && new.chunks == old.chunks
        && new
            .chunks
            .iter()
            .all(|chunk| text(texts, chunk.seq) == text(old_texts, chunk.seq))
}

/// DOC-5: claims that cite a changed or removed section need a second look.
fn ask_for_review(manifest: &mut Manifest, prior: &Manifest, kept: &[String]) {
    let changed = prior
        .sections
        .iter()
        .filter(|section| !kept.contains(&section.slug));
    let mut asked = false;
    for section in changed {
        asked = true;
        add(&mut manifest.pending_review_sections, section.slug.clone());
        for chunk in &section.chunks {
            let exact = prior.id(section, chunk);
            let open = ResourceId {
                revision: None,
                ..exact.clone()
            };
            add(&mut manifest.pending_review_refs, open.to_string());
            add(&mut manifest.pending_review_refs, exact.to_string());
        }
    }
    if asked {
        let (doc, revision) = (&manifest.doc, manifest.revision);
        let reason = format!("document '{doc}' changed in revision {revision}");
        manifest.pending_review_reason = Some(reason);
    }
}

fn add(list: &mut Vec<String>, value: String) {
    if !list.contains(&value) {
        list.push(value);
    }
}

/// The files of a document in a snapshot. `revisions` is oldest first, and its
/// last one is the current one.
pub fn snapshot_files(revisions: &[Revision]) -> BTreeMap<String, String> {
    let mut files = BTreeMap::new();
    let newest = revisions.len().saturating_sub(1);
    for (index, Revision { manifest, texts }) in revisions.iter().enumerate() {
        let folder = match index == newest {
            true => manifest.doc.clone(),
            false => format!("{}/{VERSIONS}/{}", manifest.doc, manifest.revision),
        };
        // A `Value` sorts its keys.
        let meta = format!("{:#}", json!(manifest));
        files.insert(format!("{folder}/{META}"), meta);
        for ((section, seq), text) in texts {
            files.insert(format!("{folder}/{section}/{seq:04}.txt"), text.clone());
        }
    }
    files
}

/// DOC-6: checks every file of a snapshot, and gives the revisions of each
/// document, oldest first.
pub fn read_snapshot_files(
    files: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, Vec<Revision>>, DocumentError> {
    if files.len() > MAX_SNAPSHOT_FILES {
        let message = "snapshot resource files must contain at most 100000 files";
        return Err(bad_snapshot(message));
    }
    if files.values().map(String::len).sum::<usize>() > MAX_IMPORT_BYTES {
        let message = format!("resource snapshot exceeds {MAX_IMPORT_BYTES} bytes");
        return Err(bad_snapshot(message));
    }
    let mut documents: BTreeMap<String, Vec<Revision>> = BTreeMap::new();
    let mut named = 0;
    for (name, text) in files {
        let invalid = || bad_snapshot(format!("invalid resource snapshot path: {name:?}"));
        let Some(folder) = name.strip_suffix("/meta.json") else {
            continue;
        };
        let parts: Vec<_> = folder.split('/').collect();
        let (doc, archived) = match parts[..] {
            [doc] => (doc, None),
            [doc, VERSIONS, number] => {
                let number = canonical_number(number, 1).filter(|number| *number > 0);
                (doc, Some(number.ok_or_else(invalid)?))
            }
            _ => return Err(invalid()),
        };
        check_slug(doc, "document")?;
        let revision = read_revision(files, folder, text)?;
        let manifest = &revision.manifest;
        if manifest.doc != doc || archived.is_some_and(|number| number != manifest.revision) {
            let message = format!("resource document identity disagrees with {name}");
            return Err(bad_snapshot(message));
        }
        named += 1 + revision.texts.len();
        let revisions = documents.entry(doc.to_owned()).or_default();
        // The current manifest sorts after the archived ones, because
        // `.versions` comes before `meta.json`.
        revisions.push(revision);
    }
    if named != files.len() {
        let message = "resource snapshot contains files absent from its manifests";
        return Err(bad_snapshot(message));
    }
    for (doc, revisions) in &mut documents {
        let newest = files.contains_key(&format!("{doc}/{META}"));
        let current = revisions.pop().filter(|_| newest).ok_or_else(|| {
            bad_snapshot(format!("snapshot document {doc:?} has no current manifest"))
        })?;
        // A restored revision can be archived and current at once.
        revisions.retain(|one| one.manifest.revision != current.manifest.revision);
        revisions.sort_by_key(|one| one.manifest.revision);
        if revisions
            .last()
            .is_some_and(|one| one.manifest.revision > current.manifest.revision)
        {
            let message = format!("snapshot document {doc:?} has a revision after its current one");
            return Err(bad_snapshot(message));
        }
        revisions.push(current);
    }
    Ok(documents)
}

fn read_revision(
    files: &BTreeMap<String, String>,
    folder: &str,
    meta: &str,
) -> Result<Revision, DocumentError> {
    let wrong = |error: String| bad_snapshot(format!("{folder}/meta.json: {error}"));
    let manifest: Manifest =
        serde_json::from_str(meta).map_err(|error| wrong(error.to_string()))?;
    if manifest.revision == 0 {
        return Err(wrong("the revision must be at least 1".to_owned()));
    }
    // The texts and the sections have to pass the same check as an import.
    let own = files
        .range(format!("{folder}/")..)
        .take_while(|(name, _)| name.starts_with(folder))
        .filter_map(|(name, text)| Some((name.strip_prefix(folder)?.strip_prefix('/')?, text)))
        .filter(|(name, _)| !name.starts_with(VERSIONS))
        .map(|(name, text)| (name.to_owned(), text.clone()))
        .collect();
    let source = Source::read(&own, true)?;
    Ok(Revision {
        manifest,
        texts: source.texts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files(sections: Value, texts: &[(&str, &str)]) -> BTreeMap<String, String> {
        let meta = json!({ "source_ref": "https://x/q3", "sections": sections });
        let texts = texts.iter().map(|(name, text)| (*name, (*text).to_owned()));
        let all = texts.chain([(META, meta.to_string())]);
        all.map(|(name, text)| (name.to_owned(), text)).collect()
    }

    fn two_sections(intro: &str) -> Source {
        let sections = json!([
            { "slug": "intro", "summary": "What it is", "chunks": [{"seq": 0, "label": "Intro"}] },
            { "slug": "costs", "chunks": [{"seq": 0, "label": "Costs"}] },
        ]);
        let texts = [("intro/0000.txt", intro), ("costs/0000.txt", "10 \r\n EUR")];
        Source::read(&files(sections, &texts), false).unwrap()
    }

    #[test]
    fn an_id_has_one_spelling() {
        for text in [
            "potpie://res/q3/body/0000",
            "potpie://res/q3/body/0012@rev3",
            "potpie://res/q3/body/12345",
        ] {
            assert_eq!(ResourceId::parse(text).unwrap().to_string(), text);
        }
        for text in [
            "q3/body/0000",
            "potpie://res/q3/0000",
            "potpie://res/q3/body/0/1",
            "potpie://res/q3/body/12",
            "potpie://res/q3/body/01234",
            "potpie://res/q3/body/+001",
            "potpie://res/q3/body/0000@rev0",
            "potpie://res/q3/body/0000@rev01",
            "potpie://res/q3/body/0000@rev",
            "potpie://res/../body/0000",
            "potpie://res/Q3/body/0000",
        ] {
            assert!(ResourceId::parse(text).is_err(), "{text}");
        }
    }

    #[test]
    fn an_import_that_cannot_be_read_is_refused_with_its_code() {
        let chunk = json!({"seq": 0, "label": "a"});
        let long = "é".repeat(MAX_CHUNK_CHARS);
        let one = |section: Value| {
            Source::read(&files(json!([section]), &[("b/0000.txt", &long)]), false)
        };
        assert!(one(json!({"slug": "b", "chunks": [chunk]})).is_ok());
        let code = |answer: Result<Source, DocumentError>| answer.unwrap_err().code;
        let too_long = [("b/0000.txt", &*format!("{long}x"))];
        let sections = json!([{"slug": "b", "chunks": [chunk]}]);
        assert_eq!(
            code(Source::read(&files(sections, &too_long), false)),
            "resource_chunk_too_large"
        );
        assert_eq!(code(one(json!({"slug": "B"}))), "resource_slug_invalid");
        assert_eq!(
            code(one(json!({"slug": "b", "ordinal": true}))),
            "resource_manifest_invalid"
        );
        assert_eq!(
            code(one(json!({"slug": "b", "chunks": [{"seq": 0}]}))),
            "resource_manifest_invalid"
        );
        assert_eq!(
            code(one(json!({"slug": "b", "chunks": [chunk, chunk]}))),
            "resource_manifest_invalid"
        );
        let missing = json!({"slug": "b", "chunks": [{"seq": 1, "label": "a"}]});
        assert_eq!(code(one(missing)), "resource_section_missing_chunk");
        let summary = json!({"slug": "b", "summary": "s".repeat(2001)});
        assert_eq!(code(one(summary)), "resource_text_too_large");

        let mut unsafe_name = files(json!([{"slug": "b"}]), &[]);
        unsafe_name.insert("../x".into(), String::new());
        assert_eq!(
            code(Source::read(&unsafe_name, false)),
            "resource_import_invalid"
        );
        let degraded = json!({"skipped_pages": [3, 1], "sections": [{"slug": "b"}]}).to_string();
        let degraded = BTreeMap::from([(META.to_owned(), degraded)]);
        assert_eq!(
            code(Source::read(&degraded, false)),
            "resource_document_degraded"
        );
        assert_eq!(Source::read(&degraded, true).unwrap().skipped_pages, [1, 3]);
    }

    #[test]
    fn a_revision_moves_only_with_the_content_and_never_goes_back() {
        let first = import("q3", two_sections("hello"), None, 0);
        assert_eq!((first.is_new, first.revision.manifest.revision), (true, 1));
        assert_eq!(first.added, ["costs", "intro"]);
        let first = first.revision;

        // The same source without the summary that an agent wrote.
        let mut again = two_sections("hello");
        again.sections[0].summary = String::new();
        again.sections[0].summary_pending = true;
        let same = import("q3", again, Some(&first), 1);
        assert!(!same.is_new);
        assert_eq!(same.revision, first);
        assert_eq!(same.kept, ["costs", "intro"]);

        let mut changed = two_sections("hello!");
        changed.sections.retain(|section| section.slug == "intro");
        changed.texts.remove(&("costs".to_owned(), 0));
        let second = import("q3", changed, Some(&first), 1);
        let manifest = &second.revision.manifest;
        assert_eq!(manifest.revision, 2);
        assert_eq!(
            (second.kept.len(), &second.removed[..]),
            (0, &["costs".to_owned()][..])
        );
        assert_eq!(manifest.pending_review_sections, ["intro", "costs"]);
        assert_eq!(
            manifest.pending_review_refs[..2],
            [
                "potpie://res/q3/intro/0000",
                "potpie://res/q3/intro/0000@rev1"
            ]
        );

        // A document that was deleted starts after its highest revision.
        let back = import("q3", two_sections("hello"), None, 7);
        assert_eq!(back.revision.manifest.revision, 8);
    }

    #[test]
    fn a_snapshot_gives_back_every_revision() {
        let first = import("q3", two_sections("hello"), None, 0).revision;
        let second = import("q3", two_sections("hé\r\n"), Some(&first), 1).revision;
        let revisions = [first, second];
        let files = snapshot_files(&revisions);
        assert!(files.contains_key("q3/.versions/1/intro/0000.txt"));
        assert_eq!(read_snapshot_files(&files).unwrap()["q3"], revisions);

        let refused = |change: &dyn Fn(&mut BTreeMap<String, String>)| {
            let mut files = files.clone();
            change(&mut files);
            read_snapshot_files(&files).is_err()
        };
        assert!(refused(&|files| drop(files.remove("q3/meta.json"))));
        assert!(refused(&|files| drop(files.remove("q3/intro/0000.txt"))));
        assert!(refused(&|files| drop(
            files.insert("q3/intro/0001.txt".into(), String::new())
        )));
        assert!(refused(&|files| {
            let meta = files["q3/.versions/1/meta.json"].clone();
            files.insert("q3/.versions/3/meta.json".into(), meta);
        }));
    }
}
