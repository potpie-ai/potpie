//! The pots of this machine, behind the operations that a managed host
//! serves as `host.*`. So the CLI asks every host in the same way.
//!
//! `pots.json` is shared with the Python release (SEL-1 to SEL-8).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use potpie_core::protocol::results::{
    PotAggregateStatus, PotInfo, PotListResult, RepoDefaultClearResult, RepoDefaultResult,
    SourceInfo, SourceListResult, SourceRemoveResult, WhoamiResult,
};
use potpie_core::protocol::{
    BoundaryError, ErrorCategory, JsonMap, Operation, OperationResult, Payload, Selector,
};
use potpie_core::repository::RepositoryIdentity;
use potpie_engine::{Engine, ScopedPot};
use potpie_store::PotId;
use uuid::Uuid;

use crate::runtime::config::{
    find_pot_in_state, refuse_id, summary, LocalPotCatalog, LocalStateError, PotRecord, PotSummary,
    PotsFile, SourceRecord,
};
use crate::runtime::selection::{self, is_older_key, repository_key};

/// The refusal for something that this host does not do.
pub fn not_implemented(what: &str, detail: &str) -> BoundaryError {
    BoundaryError::new(
        ErrorCategory::Dependency,
        "not_implemented",
        format!("Capability not implemented: {what} — {detail}"),
    )
    .detail("detail", detail)
}

impl From<LocalStateError> for BoundaryError {
    fn from(error: LocalStateError) -> Self {
        let message = error.to_string();
        match error {
            LocalStateError::Io { path, .. } | LocalStateError::CorruptJson { path, .. } => {
                Self::domain("local_state_unreadable", message)
                    .next_action(format!("repair {} or move it aside", path.display()))
            }
            LocalStateError::Unsafe { .. } => Self::domain("local_state_unreadable", message)
                .next_action("repair it, then run 'potpie daemon restart'"),
            LocalStateError::PotNotFound(_) => {
                Self::selection("pot_not_found", message).next_action("run 'potpie pot list'")
            }
            LocalStateError::PotArchived(_) => Self::selection("pot_archived", message)
                .next_action("see it with 'potpie pot list --archived'"),
            LocalStateError::Home(error) => {
                let refused = Self::domain(error.code, error.message);
                match error.next_action {
                    Some(next) => refused.next_action(next),
                    None => refused,
                }
            }
            LocalStateError::PotNameIsId(_) => name_conflict(message),
            LocalStateError::NoActivePot => Self::selection("no_active_pot", message),
            LocalStateError::Discovery(_) => Self::new(
                ErrorCategory::EngineLifecycle,
                "daemon_not_running",
                message,
            )
            .next_action("run 'potpie daemon start'"),
            LocalStateError::InvalidSetting { .. } => Self::domain("validation_error", message),
        }
    }
}

/// How a repository is linked to the pots of this machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepositoryLinks {
    /// The key of its default, such as `github.com/acme/api` or a folder.
    pub repository: Option<String>,
    /// Default pot for the repository, if configured.
    pub default_pot_id: Option<String>,
    /// Pots linked to this repository.
    pub candidates: Vec<PotSummary>,
    /// Selection independent of the repository default.
    pub active_pot_id: Option<String>,
}

impl LocalPotCatalog {
    /// Answers one `host.*` operation from the files of the home.
    pub fn answer(
        &self,
        selector: &Selector,
        payload: Payload,
    ) -> Result<OperationResult, BoundaryError> {
        Ok(match payload {
            Payload::HostPotList(request) => {
                let state = self.load()?;
                let mut listed = PotListResult {
                    active_pot_id: state.active.clone(),
                    pots: state
                        .pots
                        .keys()
                        .map(|id| info(summary(&state, id), None))
                        .collect(),
                    repo_default_pot_id: None,
                    status: BTreeMap::new(),
                };
                listed
                    .pots
                    .retain(|pot| request.include_archived || !pot.archived);
                if let Some(repository) = &request.repo {
                    let identity = RepositoryIdentity::parse(repository);
                    listed.repo_default_pot_id =
                        selection::live_default(&state, repository, identity.as_ref())
                            .map(|pot| pot.pot_id.clone());
                }
                OperationResult::HostPotList(listed)
            }
            Payload::HostPotCreate(request) => {
                let (pot, created) = self.create(&request.name, request.r#use)?;
                OperationResult::HostPotCreate(info(pot, Some(created)))
            }
            Payload::HostPotUse(_) => {
                let pot_id = self.selected(selector)?.1.pot_id;
                OperationResult::HostPotUse(info(self.use_pot(&pot_id)?, None))
            }
            Payload::HostPotStatus(_) => {
                let (state, pot) = self.selected(selector)?;
                OperationResult::HostPotStatus(PotAggregateStatus {
                    active_pot: Some(info(summary(&state, &pot.pot_id), None)),
                    pot_count: state.pots.values().filter(|pot| !pot.archived).count() as i64,
                    sources: sources(&state, &pot.pot_id),
                    backend_ready: false,
                    detail: None,
                    metadata: JsonMap::new(),
                })
            }
            Payload::HostRepoDefaultSet(request) => {
                let pot = self.selected(selector)?.1;
                let key = repository_key(&request.repo).ok_or_else(no_repository)?;
                self.update(|state| {
                    let defaults = &mut state.repo_defaults;
                    defaults.retain(|stored, _| !is_older_key(stored, &key));
                    defaults.insert(key.clone(), pot.pot_id.clone());
                    Ok(())
                })?;
                OperationResult::HostRepoDefaultSet(RepoDefaultResult {
                    repo: key,
                    pot_id: Some(pot.pot_id),
                })
            }
            Payload::HostRepoDefaultClear(request) => {
                let key = repository_key(&request.repo).ok_or_else(no_repository)?;
                let cleared = self.update(|state| {
                    let defaults = &mut state.repo_defaults;
                    let before = defaults.len();
                    defaults.retain(|stored, _| *stored != key && !is_older_key(stored, &key));
                    Ok(defaults.len() < before)
                })?;
                OperationResult::HostRepoDefaultClear(RepoDefaultClearResult { repo: key, cleared })
            }
            Payload::HostSourceList(_) => {
                let (state, pot) = self.selected(selector)?;
                OperationResult::HostSourceList(SourceListResult {
                    sources: sources(&state, &pot.pot_id),
                })
            }
            Payload::HostSourceAdd(request) => {
                let pot = self.selected(selector)?.1;
                let name = request.name.filter(|name| !name.trim().is_empty());
                let source = SourceRecord {
                    source_id: format!("src_{}", &Uuid::new_v4().simple().to_string()[..8]),
                    kind: request.kind,
                    name: name.unwrap_or_else(|| request.location.clone()),
                    location: Some(request.location),
                    other: JsonMap::new(),
                };
                let added = source_info(&source);
                self.update(|state| {
                    // An archive may have come first.
                    if state.pots.get(&pot.pot_id).is_none_or(|pot| pot.archived) {
                        return Err(LocalStateError::PotArchived(pot.pot_id.clone()));
                    }
                    state.sources.entry(pot.pot_id).or_default().push(source);
                    Ok(())
                })?;
                OperationResult::HostSourceAdd(added)
            }
            Payload::HostSourceRemove(request) => {
                let pot = self.selected(selector)?.1;
                let removed = self.update(|state| {
                    let sources = state.sources.entry(pot.pot_id.clone()).or_default();
                    let before = sources.len();
                    sources.retain(|source| source.source_id != request.source_id);
                    Ok(sources.len() < before)
                })?;
                if !removed {
                    return Err(source_not_found(&request.source_id, &pot.pot_id));
                }
                OperationResult::HostSourceRemove(SourceRemoveResult {
                    removed: request.source_id,
                })
            }
            Payload::HostWhoami(_) => OperationResult::HostWhoami(WhoamiResult {
                subject: "local".to_owned(),
                mode: "none".to_owned(),
                detail: Some("local OSS; no auth required".to_owned()),
            }),
            Payload::HostGrantList(_) | Payload::HostGrantSet(_) | Payload::HostGrantRevoke(_) => {
                return Err(not_implemented(
                    payload.operation().as_str(),
                    "the local daemon is single-user, so a pot there has no one to share with",
                )
                .next_action("point this CLI at a service with 'potpie host set <url>'"));
            }
            other => {
                let name = other.operation().as_str();
                return Err(not_implemented(name, "the pot catalog does not serve it"));
            }
        })
    }

    /// The pot of the repository in `folder` on this machine.
    pub fn checkout(
        &self,
        remote: Option<&str>,
        folder: &Path,
    ) -> Result<PotRecord, BoundaryError> {
        let state = self.load()?;
        selection::checkout(&state, remote, folder).cloned()
    }

    /// The links of a checkout, or of the repository that `remote` names when
    /// there is no folder.
    pub fn links(
        &self,
        remote: Option<&str>,
        folder: Option<&Path>,
    ) -> Result<RepositoryLinks, BoundaryError> {
        let state = self.load()?;
        let identity = remote.and_then(RepositoryIdentity::parse);
        let folder_name = folder.map(|folder| folder.to_string_lossy());
        let value = match (&identity, remote, &folder_name) {
            (Some(_), Some(remote), _) => remote,
            (_, _, Some(folder)) => folder,
            _ => return Err(no_repository()),
        };
        let candidates = selection::pots_with(&state, |reference| match folder {
            Some(folder) => selection::is_checkout(reference, identity.as_ref(), folder),
            None => identity.as_ref().is_some_and(|one| one.matches(reference)),
        });
        let default = selection::live_default(&state, value, identity.as_ref());
        Ok(RepositoryLinks {
            repository: repository_key(value),
            default_pot_id: default.map(|pot| pot.pot_id.clone()),
            candidates: candidates
                .iter()
                .map(|pot| summary(&state, &pot.pot_id))
                .collect(),
            active_pot_id: state.active.clone(),
        })
    }

    /// Changes a pot's display name without changing its ID.
    pub fn rename(&self, pot_ref: &str, new_name: &str) -> Result<PotSummary, BoundaryError> {
        let new_name = new_name.trim();
        if new_name.is_empty() {
            return Err(BoundaryError::domain(
                "validation_error",
                "A pot name cannot be empty or only whitespace; it is the ref 'potpie pot use' \
                 and '--pot' resolve against.",
            )
            .next_action("pass a name, e.g. 'my-project'"));
        }
        let pot_id = self.resolve_live_pot(Some(pot_ref))?.pot_id;
        let renamed = self.update(|state| {
            if new_name != pot_id {
                refuse_id(state, new_name)?;
            }
            let taken = state
                .pots
                .values()
                .find(|pot| pot.name == new_name && !pot.archived && pot.pot_id != pot_id);
            if let Some(other) = taken {
                return Ok(Err(name_conflict(format!(
                    "Another pot already uses the name '{new_name}' ({}).",
                    other.pot_id
                ))));
            }
            let pot = state.pots.get_mut(&pot_id);
            let pot = pot.ok_or_else(|| LocalStateError::PotNotFound(pot_id.clone()))?;
            pot.name = new_name.to_owned();
            Ok(Ok(summary(state, &pot_id)))
        })?;
        renamed
    }

    /// Opens a pot for one caller. An operation that waited while the pot was
    /// archived is refused in its turn (SEL-7).
    pub fn open(&self, engine: &Engine, pot_id: PotId, actor: &str) -> ScopedPot {
        let (pots, pot) = (self.clone(), Selector::Explicit(pot_id.0.clone()));
        let admission = move |operation| {
            let state = pots.load().map_err(|_| selection::catalog_unavailable())?;
            selection::select(&state, &pot, operation).map(drop)
        };
        engine.pot(pot_id, actor).admitted_by(Arc::new(admission))
    }

    /// The live pot that a selector names, with the catalog it was read from.
    fn selected(&self, selector: &Selector) -> Result<(PotsFile, PotRecord), BoundaryError> {
        let state = self.load()?;
        let pot = selection::select(&state, selector, Operation::HostPotStatus)?.clone();
        Ok((state, pot))
    }

    /// The pot of `pot archive`, which may be archived already. A name that
    /// several archived pots have names none of them.
    pub fn archive_target(&self, pot_ref: &str) -> Result<PotSummary, BoundaryError> {
        let state = self.load()?;
        let pot = find_pot_in_state(&state, pot_ref)?;
        let named: Vec<&str> = state
            .pots
            .values()
            .filter(|one| one.archived && one.name == pot_ref)
            .map(|one| one.pot_id.as_str())
            .collect();
        if pot.archived && pot.pot_id != pot_ref && named.len() > 1 {
            return Err(BoundaryError::selection(
                "ambiguous_pot",
                format!(
                    "'{pot_ref}' names more than one archived pot: {}.",
                    named.join(", ")
                ),
            )
            .next_action("pass the pot id: 'potpie pot archive <id> --confirm'"));
        }
        Ok(summary(&state, &pot.pot_id))
    }
}

fn info(pot: PotSummary, created: Option<bool>) -> PotInfo {
    PotInfo {
        pot_id: pot.pot_id,
        name: pot.name,
        active: pot.active,
        archived: pot.archived,
        created_at: None,
        created,
    }
}

fn source_info(source: &SourceRecord) -> SourceInfo {
    SourceInfo {
        source_id: source.source_id.clone(),
        kind: source.kind.clone(),
        name: source.name.clone(),
        location: source.location.clone(),
        last_sync_at: None,
        sync_mode: None,
        status: "ok".to_owned(),
    }
}

fn sources(state: &PotsFile, pot_id: &str) -> Vec<SourceInfo> {
    let sources = state.sources.get(pot_id).into_iter().flatten();
    sources.map(source_info).collect()
}

/// Builds the error for a registration absent from the selected pot.
pub fn source_not_found(source_id: &str, pot_id: &str) -> BoundaryError {
    BoundaryError::domain(
        "source_not_found",
        format!("No source '{source_id}' in pot '{pot_id}'."),
    )
    .next_action(format!(
        "list the pot's sources with 'potpie source list --pot {pot_id}'"
    ))
}

fn no_repository() -> BoundaryError {
    BoundaryError::domain(
        "validation_error",
        "--repo must resolve to a git remote or path",
    )
}

fn name_conflict(message: String) -> BoundaryError {
    BoundaryError::domain("pot_name_conflict", message)
        .next_action("pick a different name, or rename the other pot first")
}

#[cfg(test)]
mod tests {
    use super::*;
    use potpie_core::protocol::requests::{
        PotCreateRequest, RepoDefaultClearRequest, RepoDefaultSetRequest, SourceAddRequest,
        SourceRemoveRequest,
    };

    struct Home {
        folder: tempfile::TempDir,
        pots: LocalPotCatalog,
    }

    impl Home {
        fn new(names: &[&str]) -> Self {
            let folder = tempfile::tempdir().unwrap();
            let pots = LocalPotCatalog::new(folder.path());
            for name in names {
                pots.create(name, false).unwrap();
            }
            Self { folder, pots }
        }

        fn ask(&self, pot: &str, payload: Payload) -> Result<OperationResult, BoundaryError> {
            self.pots
                .answer(&Selector::Explicit(pot.to_owned()), payload)
        }

        fn add(&self, pot: &str, location: &str) -> String {
            let request = SourceAddRequest {
                kind: "repo".to_owned(),
                location: location.to_owned(),
                name: None,
            };
            match self.ask(pot, Payload::HostSourceAdd(request)).unwrap() {
                OperationResult::HostSourceAdd(source) => source.source_id,
                other => panic!("{other:?}"),
            }
        }

        fn checkout(&self, remote: Option<&str>, folder: &Path) -> String {
            match self.pots.checkout(remote, folder) {
                Ok(pot) => pot.name,
                Err(error) => error.code,
            }
        }
    }

    #[test]
    fn a_checkout_routes_by_its_remote_or_its_folder() {
        let home = Home::new(&["active", "folder", "remote"]);
        let root = home.folder.path().canonicalize().unwrap();
        let work = root.join("work/api");
        std::fs::create_dir_all(work.join("src")).unwrap();
        std::fs::create_dir_all(root.join("work/api-v2")).unwrap();
        home.add("folder", work.to_str().unwrap());
        home.add("remote", "git@github.com:Acme/API.git");

        assert_eq!(home.checkout(None, &work.join("src")), "folder");
        assert_eq!(home.checkout(None, &root.join("work")), "folder");
        // It only starts with the same letters.
        assert_eq!(home.checkout(None, &root.join("work/api-v2")), "active");
        let remote = Some("https://github.com/acme/api");
        assert_eq!(home.checkout(remote, &root.join("work/api-v2")), "remote");
        // One source names the folder and another pot has the remote.
        assert_eq!(home.checkout(remote, &work), "ambiguous_pot");
    }

    #[test]
    fn a_default_wins_until_its_pot_is_archived() {
        let home = Home::new(&["active", "other"]);
        let folder = home.folder.path().canonicalize().unwrap();
        // An older release kept the user of the URL in the key.
        home.pots
            .update(|state| {
                let other = state.pots.keys().nth(1).cloned().unwrap();
                let key = "git@github.com/acme/api".to_owned();
                state.repo_defaults.insert(key, other);
                Ok(())
            })
            .unwrap();
        let remote = "ssh://git@github.com/acme/api.git";
        assert_eq!(home.checkout(Some(remote), &folder), "other");

        let repo = || remote.to_owned();
        let set = Payload::HostRepoDefaultSet(RepoDefaultSetRequest { repo: repo() });
        home.ask("active", set).unwrap();
        let state = home.pots.load().unwrap();
        let keys: Vec<_> = state.repo_defaults.keys().collect();
        assert_eq!(keys, ["github.com/acme/api"]);

        home.pots.archive("active").unwrap();
        home.pots.use_pot("other").unwrap();
        assert_eq!(home.checkout(Some(remote), &folder), "other");
        let clear = || Payload::HostRepoDefaultClear(RepoDefaultClearRequest { repo: repo() });
        for expected in [true, false] {
            match home.ask("other", clear()).unwrap() {
                OperationResult::HostRepoDefaultClear(done) => assert_eq!(done.cleared, expected),
                other => panic!("{other:?}"),
            }
        }
    }

    #[test]
    fn names_and_sources_stay_unambiguous() {
        let home = Home::new(&["one", "two"]);
        let code = |result: Result<PotSummary, BoundaryError>| result.unwrap_err().code;
        assert_eq!(code(home.pots.rename("one", "two")), "pot_name_conflict");
        assert_eq!(code(home.pots.rename("one", "  ")), "validation_error");
        let two = home.pots.archive_target("two").unwrap().pot_id;
        assert_eq!(code(home.pots.rename("one", &two)), "pot_name_conflict");
        assert_eq!(home.pots.rename("one", "one").unwrap().name, "one");
        let shadow = PotCreateRequest {
            name: two,
            ..Default::default()
        };
        let refused = home.ask("one", Payload::HostPotCreate(shadow));
        assert_eq!(refused.unwrap_err().code, "pot_name_conflict");

        // A home of an older release can have such a name. The ID wins (SEL-1).
        let two = home.pots.archive("two").unwrap().pot_id;
        home.pots
            .update(|state| {
                state.pots[0].name.clone_from(&two);
                Ok(())
            })
            .unwrap();
        assert_eq!(home.pots.archive_target(&two).unwrap().pot_id, two);
        home.pots
            .update(|state| {
                state.pots[0].name = "one".to_owned();
                state.pots[1].archived = false;
                Ok(())
            })
            .unwrap();

        let source_id = home.add("one", "github.com/acme/api");
        let remove = || {
            let source_id = source_id.clone();
            Payload::HostSourceRemove(SourceRemoveRequest { source_id })
        };
        assert_eq!(
            home.ask("two", remove()).unwrap_err().code,
            "source_not_found"
        );
        assert!(home.ask("one", remove()).is_ok());
    }
}
