//! Restore previews and commit pages, for every store.
//!
//! A store gives a [`JournalView`] of the pot inside its own transaction. The
//! rules are `JRN-4` to `JRN-8` in `spec/rust-port/core-invariants.md`, and
//! `JournalRestore.tla` models them.

use potpie_core::claims::{ClaimRow, UtcMicros};
use potpie_core::journal::{
    strongest_access, Admission, CommitHeader, JournalError, JournalState, RestoreMode,
    RestorePlan, RestorePreview, INVALID_JOURNAL, PREVIEW_TTL_MICROS, RESOURCE_INCOMPLETE,
    ROLLBACK_DISABLED,
};

use crate::delta::{Change, Delta, GraphView};
use crate::{PotId, ProvenanceContext, StoreError};

/// The most commits that one page reads while it looks for ones that match.
const MAX_SCANNED: usize = 10_000;

/// The journal and the live records of one pot, inside one transaction.
pub trait JournalView: GraphView {
    /// Reads the current journal state in this transaction.
    fn journal(&mut self) -> Result<JournalState, Self::Error>;
    /// Looks up a commit header by sequence number.
    fn header(&mut self, sequence: u64) -> Result<Option<CommitHeader>, Self::Error>;
    /// Reads the recorded changes for one commit.
    fn delta(&mut self, sequence: u64) -> Result<Option<Delta>, Self::Error>;
    /// Finds an existing restore preview by ID.
    fn preview(&mut self, preview_id: &str) -> Result<Option<RestorePreview>, Self::Error>;
    /// Persists the preview for later validation or replay.
    fn put_preview(&mut self, preview: &RestorePreview) -> Result<(), Self::Error>;
    /// Writes `delta` as the next commit.
    fn commit(
        &mut self,
        delta: &Delta,
        provenance: &ProvenanceContext,
        fingerprint: &str,
    ) -> Result<CommitHeader, Self::Error>;

    /// The commit with this ID. The ID ends in the sequence of the commit.
    fn find_commit(&mut self, commit_id: &str) -> Result<Option<CommitHeader>, Self::Error> {
        let Some(sequence) = commit_sequence(commit_id) else {
            return Ok(None);
        };
        let header = self.header(sequence)?;
        Ok(header.filter(|header| header.commit_id == commit_id))
    }
}

/// Parses the numeric suffix after the last hyphen.
pub fn commit_sequence(commit_id: &str) -> Option<u64> {
    commit_id.rsplit('-').next()?.parse().ok()
}

/// A request for a restore preview.
#[derive(Debug, Clone)]
pub struct RestoreRequest<'a> {
    /// Identifier to assign to this preview.
    pub preview_id: String,
    /// Commit to undo or return to.
    pub target_commit_id: &'a str,
    /// Head the caller expects to be current.
    pub expected_head: &'a str,
    /// Whether to undo one change or later history.
    pub mode: RestoreMode,
    /// Principal who may apply this preview.
    pub actor: &'a str,
    /// Host to which the preview is bound.
    pub host: &'a str,
    /// Reference time for expiry.
    pub now: UtcMicros,
}

/// A restore that was applied.
#[derive(Debug, Clone, PartialEq)]
pub struct AppliedRestore {
    /// Commit that represents the restore.
    pub commit: CommitHeader,
    /// Whether a previous application already produced this commit.
    pub replayed: bool,
    /// The claims that it changed. A replay changes none.
    pub claims: Vec<Change<ClaimRow>>,
}

fn refused(code: &'static str, message: impl Into<String>) -> StoreError {
    StoreError::Journal(JournalError::new(code, message))
}

/// Works out a restore and stores its preview. The graph stays as it is.
pub fn create_preview<V: JournalView>(
    view: &mut V,
    request: &RestoreRequest<'_>,
) -> Result<(RestorePreview, RestorePlan), V::Error> {
    let journal = view.journal()?;
    if !journal.rollback_enabled {
        return Err(refused(ROLLBACK_DISABLED.0, ROLLBACK_DISABLED.1).into());
    }
    if journal.resource_guard.is_some() {
        return Err(refused(RESOURCE_INCOMPLETE.0, RESOURCE_INCOMPLETE.1).into());
    }
    if journal.head.as_deref() != Some(request.expected_head) {
        return Err(refused("preview_stale", "stale HEAD").into());
    }
    let (plan, _) = plan(view, &journal, request.target_commit_id, request.mode)?;
    let preview = RestorePreview {
        preview_id: request.preview_id.clone(),
        actor: request.actor.to_owned(),
        host: request.host.to_owned(),
        pot_id: journal.pot_id,
        journal_generation: journal.generation,
        resource_generation: journal.resource_generation,
        expected_head: request.expected_head.to_owned(),
        inverse_hash: plan.inverse_hash.clone(),
        target_commit_ids: plan.selected_commit_ids.clone(),
        required_access: plan.required_access,
        expires_at: UtcMicros(request.now.0 + PREVIEW_TTL_MICROS),
        target_commit_id: request.target_commit_id.to_owned(),
        mode: request.mode,
        commit_id: None,
    };
    view.put_preview(&preview)?;
    Ok((preview, plan))
}

/// Writes the restore that a preview showed, or answers with its commit if it
/// was written before.
pub fn apply_preview<V: JournalView>(
    view: &mut V,
    preview_id: &str,
    actor: &str,
    host: &str,
    now: UtcMicros,
) -> Result<AppliedRestore, V::Error> {
    let Some(mut preview) = view.preview(preview_id)? else {
        let message = "Preview is unavailable for this pot.";
        return Err(refused("preview_not_found", message).into());
    };
    let journal = view.journal()?;
    match preview.check(actor, host, &journal, now).admit() {
        Admission::Refuse(code, message) => return Err(refused(code, message).into()),
        Admission::Replay => {
            let commit_id = preview.commit_id.as_deref().unwrap_or_default();
            let commit = view.find_commit(commit_id)?.ok_or_else(|| {
                StoreError::Internal(format!("the commit of preview {preview_id} is missing"))
            })?;
            return Ok(AppliedRestore {
                commit,
                replayed: true,
                claims: Vec::new(),
            });
        }
        Admission::Write => {}
    }
    let (plan, delta) = plan(view, &journal, &preview.target_commit_id, preview.mode)?;
    if plan.inverse_hash != preview.inverse_hash
        || plan.required_access != preview.required_access
        || plan.selected_commit_ids != preview.target_commit_ids
    {
        let message = "Preview no longer matches the validated inverse.";
        return Err(refused("preview_modified", message).into());
    }
    let mode = match preview.mode {
        RestoreMode::Revert => "revert",
        RestoreMode::Rollback => "rollback",
    };
    let provenance = ProvenanceContext {
        actor_user_id: Some(actor.to_owned()),
        message: Some(format!("{mode} {}", preview.target_commit_id)),
        origin: Some(mode.to_owned()),
        required_access: Some(plan.required_access),
        committed_at: Some(now),
        ..ProvenanceContext::default()
    };
    let commit = view.commit(&delta, &provenance, &plan.inverse_hash)?;
    preview.commit_id = Some(commit.commit_id.clone());
    view.put_preview(&preview)?;
    Ok(AppliedRestore {
        commit,
        replayed: false,
        claims: delta.claims,
    })
}

/// What a restore writes. A revert undoes the target; a rollback undoes every
/// commit after it.
fn plan<V: JournalView>(
    view: &mut V,
    journal: &JournalState,
    target_commit_id: &str,
    mode: RestoreMode,
) -> Result<(RestorePlan, Delta), V::Error> {
    let target = view.find_commit(target_commit_id)?;
    let target = target
        .filter(|target| target.sequence >= journal.coverage_start)
        .ok_or_else(|| refused("outside_coverage", "target is outside journal coverage"))?;
    let selected = match mode {
        RestoreMode::Revert => target.sequence..=target.sequence,
        RestoreMode::Rollback => target.sequence + 1..=journal.sequence,
    };
    let gap = || refused("coverage_gap", "non-contiguous journal coverage");
    let mut commits = Vec::new();
    let mut access = Vec::new();
    // Every header is checked before the first change is read. A commit that
    // cannot be undone may have changed the whole pot.
    for sequence in selected.clone() {
        let commit = view.header(sequence)?.ok_or_else(gap)?;
        if !commit.can_undo() {
            let message = format!("non-revertible barrier: {}", commit.commit_id);
            return Err(refused("rollback_barrier", message).into());
        }
        access.push(commit.required_access);
        commits.push(commit.commit_id);
    }
    let mut undone = Vec::with_capacity(commits.len());
    for sequence in selected {
        undone.push(view.delta(sequence)?.ok_or_else(gap)?);
    }
    let delta = Delta::undoing(view, &undone)?;
    if delta.is_empty() {
        return Err(refused(INVALID_JOURNAL, "there is nothing to undo").into());
    }
    let patches = delta.patches(&PotId(journal.pot_id.clone()));
    let plan = RestorePlan::new(patches, commits, strongest_access(&access), journal.limits);
    Ok((plan.map_err(StoreError::Journal)?, delta))
}

/// Whether the pot still has what the commit at `sequence` wrote, after the
/// commits that follow it, oldest first. Sequence 0 is the pot before its first
/// commit.
pub fn still_holds(sequence: u64, later: &[CommitHeader]) -> bool {
    // Whether it holds after each commit, from its own on.
    let mut holds = vec![true];
    for commit in later {
        let after = |other: u64| {
            let place = other.checked_sub(sequence).map(|place| place as usize);
            place.is_some_and(|place| holds.get(place) == Some(&true))
        };
        let now = after(commit.sequence - 1);
        // `apply_preview` names the target last.
        let target = commit_sequence(&commit.message);
        let next = match (commit.origin.as_str(), target) {
            ("reset", _) => false,
            ("rollback", Some(target)) => after(target),
            // Only a revert of a commit that decided it changes it.
            ("revert", Some(target)) if after(target) != after(target - 1) => after(target - 1),
            _ => now,
        };
        holds.push(next);
    }
    holds.last() == Some(&true)
}

/// Which commits a page lists.
#[derive(Debug, Clone, Default)]
pub struct CommitFilter<'a> {
    /// Only commits before this sequence.
    pub before: Option<u64>,
    /// Restrict to changes by this principal.
    pub actor: Option<&'a str>,
    /// Restrict to changes with this origin.
    pub origin: Option<&'a str>,
    /// Select commits that name this entity or claim key. An incomplete diff
    /// may omit touched keys, so it passes this filter even without a match.
    pub logical_key: Option<&'a str>,
    /// Maximum headers to return.
    pub limit: usize,
}

impl CommitFilter<'_> {
    fn takes(&self, commit: &CommitHeader) -> bool {
        // The header of a very large commit does not name every record.
        let touches = |key: &str| {
            let found = commit
                .touched_keys
                .binary_search_by(|one| one.as_str().cmp(key));
            found.is_ok() || !commit.diff_complete
        };
        self.actor.is_none_or(|actor| commit.actor == actor)
            && self.origin.is_none_or(|origin| commit.origin == origin)
            && self.logical_key.is_none_or(touches)
    }
}

/// Commits, newest first.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CommitPage {
    /// Headers in descending sequence order. When filtering by logical key,
    /// headers with `diff_complete == false` can include unrelated commits.
    pub commits: Vec<CommitHeader>,
    /// Where the next page starts, if there may be one (JRN-8).
    pub next_before: Option<u64>,
}

impl CommitPage {
    /// Reads `newest_first` until the page is full and a further match is seen.
    pub fn read(
        newest_first: impl IntoIterator<Item = Result<CommitHeader, StoreError>>,
        filter: &CommitFilter<'_>,
    ) -> Result<Self, StoreError> {
        let mut page = Self::default();
        let mut passed = None;
        for (scanned, commit) in newest_first.into_iter().enumerate() {
            let commit = commit?;
            let takes = filter.takes(&commit);
            if scanned == MAX_SCANNED || takes && page.commits.len() == filter.limit {
                page.next_before = passed;
                break;
            }
            passed = Some(commit.sequence);
            if takes {
                page.commits.push(commit);
            }
        }
        Ok(page)
    }
}
