//! Which pot a request selects (SEL-1 to SEL-8 in
//! `spec/rust-port/protocol.md`), matching `potpie/runtime/selection.py`.

use std::path::{Component, Path, PathBuf};

use potpie_core::protocol::{BoundaryError, ErrorCategory, Operation, RetryPosture, Selector};
use potpie_core::repository::{route_repository, RepositoryIdentity, RepositoryRoute};

use crate::runtime::config::{find_pot_in_state, PotRecord, PotsFile};

const ARCHIVED_NEXT_ACTION: &str = "see it with 'potpie pot list --archived', or start a new pot \
     with 'potpie pot create <name> --use'";

/// The pot that `operation` runs in.
pub(crate) fn select<'a>(
    state: &'a PotsFile,
    selector: &Selector,
    operation: Operation,
) -> Result<&'a PotRecord, BoundaryError> {
    let active = state
        .active
        .as_ref()
        .and_then(|active| state.pots.get(active));
    let pot = match selector {
        Selector::Explicit(value) => explicit(state, value)?,
        Selector::Active => active.ok_or_else(no_active_pot)?,
        Selector::Repository(value) => repository(state, value, active)?,
    };
    if pot.archived && operation != Operation::ResetContext {
        return Err(archived(ErrorCategory::Authorization, pot));
    }
    Ok(pot)
}

pub(crate) fn catalog_unavailable() -> BoundaryError {
    BoundaryError::selection(
        "context_selection_unavailable",
        "Potpie could not read the pot catalog.",
    )
    .next_action("check daemon readiness with 'potpie doctor'")
    .retry(RetryPosture::Safe)
}

pub(crate) fn explicit<'a>(
    state: &'a PotsFile,
    value: &str,
) -> Result<&'a PotRecord, BoundaryError> {
    let pot = find_pot_in_state(state, value).map_err(|_| {
        BoundaryError::selection("pot_not_found", format!("No pot matching '{value}'."))
            .next_action("run 'potpie pot list'")
    })?;
    // An ID is never used again, but a live pot may take the name.
    if pot.archived && pot.pot_id != value {
        return Err(archived(ErrorCategory::Selection, pot));
    }
    Ok(pot)
}

fn repository<'a>(
    state: &'a PotsFile,
    value: &str,
    active: Option<&'a PotRecord>,
) -> Result<&'a PotRecord, BoundaryError> {
    let identity = RepositoryIdentity::parse(value);
    // A URL that names no repository cannot say which pot it means.
    if identity.is_none() && value.contains("://") {
        return Err(catalog_unavailable());
    }
    let is_source = is_source(value, identity.as_ref());
    route(state, value, identity.as_ref(), active, is_source)
}

/// Whether a stored source is the repository that `value` names.
fn is_source<'a>(
    value: &str,
    identity: Option<&'a RepositoryIdentity>,
) -> impl Fn(&str) -> bool + 'a {
    // Bare text matches a source only in its canonical form. Lowering a local
    // path could merge two directories.
    let sought = identity.filter(|one| value.contains("://") || one.key() == value);
    move |reference| sought.is_some_and(|sought| sought.matches(reference))
}

/// Refuses a repository that no live pot has (SEL-8).
pub(crate) fn require_registered(state: &PotsFile, value: &str) -> Result<(), BoundaryError> {
    let identity = RepositoryIdentity::parse(value);
    let is_source = is_source(value, identity.as_ref());
    if live_default(state, value, identity.as_ref()).is_some()
        || !pots_with(state, is_source).is_empty()
    {
        return Ok(());
    }
    Err(BoundaryError::selection(
        "repository_not_registered",
        "No live pot has this repository as a source.",
    )
    .next_action(
        "check its spelling, register it with 'potpie source add repo <repository>', or name \
         the pot",
    ))
}

/// The pot of the repository in `folder` on this machine (SEL-3). Its sources
/// can name the remote, or a folder on the way to or below this one.
pub(crate) fn checkout<'a>(
    state: &'a PotsFile,
    remote: Option<&str>,
    folder: &Path,
) -> Result<&'a PotRecord, BoundaryError> {
    let active = state
        .active
        .as_ref()
        .and_then(|active| state.pots.get(active));
    let folder_name = folder.to_string_lossy();
    let identity = remote.and_then(RepositoryIdentity::parse);
    let value = match &identity {
        Some(_) => remote.unwrap_or_default(),
        None => &*folder_name,
    };
    route(state, value, identity.as_ref(), active, |reference| {
        is_checkout(reference, identity.as_ref(), folder)
    })
}

/// Whether a stored source means the repository that is checked out here.
pub(crate) fn is_checkout(
    reference: &str,
    remote: Option<&RepositoryIdentity>,
    folder: &Path,
) -> bool {
    if remote.is_some_and(|remote| remote.matches(reference)) {
        return true;
    }
    is_local(reference)
        .then(|| local_key(reference))
        .flatten()
        .is_some_and(|source| {
            let source = Path::new(&source);
            folder.starts_with(source) || source.starts_with(folder)
        })
}

pub(crate) fn is_local(reference: &str) -> bool {
    reference.starts_with(['.', '~']) || Path::new(reference).is_absolute()
}

/// The live pots with a repository source that `is_source` accepts.
pub(crate) fn pots_with(state: &PotsFile, is_source: impl Fn(&str) -> bool) -> Vec<&PotRecord> {
    let has_source = |pot: &&PotRecord| {
        let sources = state.sources.get(&pot.pot_id).into_iter().flatten();
        sources
            .filter(|source| source.kind == "repo")
            .flat_map(|source| [Some(&source.name), source.location.as_ref()])
            .flatten()
            .any(|reference| is_source(reference))
    };
    let live = state.pots.values().filter(|pot| !pot.archived);
    live.filter(has_source).collect()
}

fn route<'a>(
    state: &'a PotsFile,
    value: &str,
    identity: Option<&RepositoryIdentity>,
    active: Option<&'a PotRecord>,
    is_source: impl Fn(&str) -> bool,
) -> Result<&'a PotRecord, BoundaryError> {
    let default = live_default(state, value, identity);
    let matches = match default {
        Some(_) => Vec::new(),
        None => pots_with(state, is_source),
    };
    match route_repository(default, &matches, active) {
        RepositoryRoute::Pot(pot) => Ok(pot),
        RepositoryRoute::Nowhere => Err(no_active_pot()),
        RepositoryRoute::Ambiguous => {
            let names: Vec<_> = matches
                .iter()
                .map(|pot| format!("{} ({})", pot.name, pot.pot_id))
                .collect();
            Err(BoundaryError::selection(
                "ambiguous_pot",
                format!(
                    "Current repo is registered in multiple pots: {}.",
                    names.join(", ")
                ),
            )
            .next_action(
                "pick one with '--pot <id-or-name>' or set it active with \
                 'potpie pot use <id-or-name>'",
            ))
        }
    }
}

/// The default pot of a repository, unless it is gone or archived.
pub(crate) fn live_default<'a>(
    state: &'a PotsFile,
    value: &str,
    identity: Option<&RepositoryIdentity>,
) -> Option<&'a PotRecord> {
    default_pot(state, value, identity)
        .and_then(|pot_id| state.pots.get(pot_id))
        .filter(|pot| !pot.archived)
}

/// The key under which a home stores the default of a remote or a folder.
pub(crate) fn repository_key(value: &str) -> Option<String> {
    let value = value.trim();
    if is_local(value) {
        return local_key(value);
    }
    RepositoryIdentity::parse(value).map(|one| one.key().to_owned())
}

/// Whether `stored` is `key` with the user of a URL in front, as in
/// `git@github.com/acme/api`. Old releases stored such keys.
pub(crate) fn is_older_key(stored: &str, key: &str) -> bool {
    let split = |(host, path): (&str, &str)| {
        let host = host.rsplit_once('@')?.1;
        Some(key.strip_prefix(host)?.strip_prefix('/')? == path)
    };
    stored.split_once('/').and_then(split).unwrap_or(false)
}

/// The stored default of a remote or of a local checkout.
fn default_pot<'a>(
    state: &'a PotsFile,
    value: &str,
    identity: Option<&RepositoryIdentity>,
) -> Option<&'a String> {
    let value = value.trim();
    let local = is_local(value).then(|| local_key(value)).flatten();
    let key = match &local {
        Some(path) => path.as_str(),
        None => identity?.key(),
    };
    let defaults = &state.repo_defaults;
    defaults.get(key).or_else(|| {
        let mut older = defaults.iter();
        older.find_map(|(stored, pot_id)| is_older_key(stored, key).then_some(pot_id))
    })
}

/// The absolute path of a checkout, with its links resolved as far as it exists.
fn local_key(value: &str) -> Option<String> {
    let path = match value.strip_prefix('~') {
        Some(rest) if rest.is_empty() || rest.starts_with('/') => {
            std::env::home_dir()?.join(rest.trim_start_matches('/'))
        }
        _ => std::path::absolute(value).ok()?,
    };
    let mut resolved = PathBuf::new();
    for part in path.components() {
        match part {
            Component::ParentDir => {
                resolved.pop();
            }
            part => resolved.push(part),
        }
        if let Ok(target) = resolved.canonicalize() {
            resolved = target;
        }
    }
    resolved.into_os_string().into_string().ok()
}

fn archived(category: ErrorCategory, pot: &PotRecord) -> BoundaryError {
    BoundaryError::new(
        category,
        "pot_archived",
        format!(
            "Pot '{}' ({}) is archived, so it cannot be used as a target. \
             Archiving cleared its graph state and stored documents.",
            pot.name, pot.pot_id
        ),
    )
    .next_action(ARCHIVED_NEXT_ACTION)
}

fn no_active_pot() -> BoundaryError {
    BoundaryError::selection(
        "no_active_pot",
        "No active pot, and the current repo is not registered as a source in any pot.",
    )
    .next_action(
        "run 'potpie setup', or create a pot with 'potpie pot create <name> --use' \
         and register this repo with 'potpie source add repo .'",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn catalog(active: &str, defaults: serde_json::Value) -> PotsFile {
        let repo =
            |location| serde_json::json!([{"source_id": "s", "kind": "repo", "name": location}]);
        serde_json::from_value(serde_json::json!({
            "pots": {
                "pot_1": {"pot_id": "pot_1", "name": "one"},
                "pot_2": {"pot_id": "pot_2", "name": "two"},
                "pot_3": {"pot_id": "pot_3", "name": "three"},
                "pot_4": {"pot_id": "pot_4", "name": "old", "archived": true},
            },
            "active": active,
            "sources": {
                "pot_1": repo("git@github.com:acme/api.git"),
                "pot_2": repo("https://github.com/acme/api"),
                "pot_3": repo("github.com/acme/web"),
                "pot_4": repo("github.com/acme/old"),
            },
            "repo_defaults": defaults,
        }))
        .unwrap()
    }

    fn outcome(state: &PotsFile, selector: Selector, operation: Operation) -> String {
        match select(state, &selector, operation) {
            Ok(pot) => pot.pot_id.clone(),
            Err(error) => format!("{} {}", error.category.as_str(), error.code),
        }
    }

    #[test]
    fn a_repository_routes_to_the_pot_that_has_it() {
        let route = |active, defaults, repo: &str| {
            let state = catalog(active, defaults);
            outcome(
                &state,
                Selector::Repository(repo.to_owned()),
                Operation::Search,
            )
        };
        let none = || serde_json::json!({});
        assert_eq!(route("pot_1", none(), "github.com/acme/web"), "pot_3");
        assert_eq!(route("pot_2", none(), "github.com/acme/api"), "pot_2");
        assert_eq!(
            route("pot_3", none(), "github.com/acme/api"),
            "selection ambiguous_pot"
        );
        assert_eq!(route("pot_1", none(), "github.com/acme/unknown"), "pot_1");
        // An archived pot is not a route, as a source or as a default.
        assert_eq!(route("pot_1", none(), "github.com/acme/old"), "pot_1");
        let default = |pot| serde_json::json!({"git@github.com/acme/api": pot});
        assert_eq!(
            route("pot_1", default("pot_3"), "github.com/acme/api"),
            "pot_3"
        );
        assert_eq!(
            route("pot_1", default("pot_4"), "github.com/acme/api"),
            "pot_1"
        );
        assert_eq!(
            route("pot_1", none(), "https://github.com"),
            "selection context_selection_unavailable"
        );
        assert_eq!(
            route("missing", none(), "github.com/acme/unknown"),
            "selection no_active_pot"
        );
    }

    #[test]
    fn an_archived_pot_serves_only_a_reset_by_id() {
        let state = catalog("pot_1", serde_json::json!({}));
        let explicit = |value: &str, operation| {
            outcome(&state, Selector::Explicit(value.to_owned()), operation)
        };
        assert_eq!(explicit("pot_4", Operation::ResetContext), "pot_4");
        assert_eq!(
            explicit("pot_4", Operation::Search),
            "authorization pot_archived"
        );
        assert_eq!(
            explicit("old", Operation::ResetContext),
            "selection pot_archived"
        );
    }
}
