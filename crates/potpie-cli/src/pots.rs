//! `potpie pot`, `source`, `use` and `whoami`, for the pots of any host.

use clap::Subcommand;
use potpie_cli::runtime::directory::{source_not_found, RepositoryLinks};
use potpie_cli::runtime::telemetry::events;
use potpie_core::protocol::requests::{
    GrantListRequest, GrantRevokeRequest, GrantSetRequest, PotCreateRequest, PotListRequest,
    PotStatusRequest, PotUseRequest, RepoDefaultClearRequest, RepoDefaultSetRequest,
    ResetContextRequest, SourceAddRequest, SourceListRequest, SourceRemoveRequest, WhoamiRequest,
};
use potpie_core::protocol::results::{PotInfo, PotListResult, SourceInfo};
use potpie_core::protocol::{OperationResult, Payload, Selector};
use potpie_core::repository::is_local_path;
use serde_json::{json, Value};

use crate::client::{wrong_answer, ClientError};
use crate::confirm;
use crate::hosts::{split_ref, Managed, Origin};
use crate::session::{current_remote, public_remote, to_json, working_folder, Session};

#[derive(Debug, Subcommand)]
pub enum PotCmd {
    /// List the pots of every configured host.
    List {
        #[arg(long)]
        local: bool,
        #[arg(long)]
        managed: bool,
        /// Name a managed host that is missing or down too.
        #[arg(long)]
        all: bool,
        /// Include archived pots, which cannot be used.
        #[arg(long)]
        archived: bool,
    },
    Create {
        name: String,
        /// Register a repository too, as `source add repo` does.
        #[arg(long)]
        repo: Option<String>,
        /// Make it the active pot.
        #[arg(long)]
        r#use: bool,
        /// Do not make it the default pot of the repository.
        #[arg(long)]
        no_default: bool,
    },
    /// Make a pot the active one.
    Use {
        pot_ref: String,
        #[arg(long)]
        also_default_for_current_repo: bool,
    },
    /// Show the active pot and the pot of the current repository.
    Info,
    /// Show the pots that have a repository as a source.
    Linked {
        #[arg(long, default_value = "current")]
        repo: String,
        /// Leave the graph counts out, which is faster.
        #[arg(long)]
        summary: bool,
    },
    /// The default pot of a repository.
    Default {
        #[command(subcommand)]
        action: DefaultCmd,
    },
    Rename {
        pot_ref: String,
        new_name: String,
    },
    /// Remove all claims and documents of a pot, and retire it.
    Archive {
        pot_ref: String,
        #[arg(long)]
        confirm: bool,
    },
    /// Remove all claims and documents of a pot.
    Reset {
        /// The pot. Reset never falls back to the active one.
        pot_ref: String,
        #[arg(long)]
        confirm: bool,
    },
    /// Give someone access to a pot of a managed host.
    Grant {
        pot_ref: String,
        actor_id: String,
        /// `reader`, `writer` or `admin`.
        #[arg(long, default_value = "writer")]
        role: String,
    },
    /// List who has access to a pot of a managed host.
    Grants {
        pot_ref: String,
    },
    /// Take away someone's access to a pot of a managed host.
    Revoke {
        pot_ref: String,
        actor_id: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum DefaultCmd {
    Show {
        #[arg(long, default_value = "current")]
        repo: String,
        #[arg(long)]
        with_candidates: bool,
    },
    Set {
        pot_ref: String,
        #[arg(long, default_value = "current")]
        repo: String,
    },
    Clear {
        #[arg(long, default_value = "current")]
        repo: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum SourceCmd {
    /// Register a source. Nothing is read or scanned.
    Add {
        /// `repo`, `linear`, `jira`, `confluence`, `notion` or `url`.
        kind: String,
        /// A path, a remote or a URL. `.` is the current repository.
        location: String,
        #[arg(long)]
        name: Option<String>,
        /// Make the pot the default of the repository. This is the default.
        #[arg(long, conflicts_with = "no_default")]
        default: bool,
        #[arg(long)]
        no_default: bool,
    },
    List,
    /// Show the sources of the pot, or one of them.
    Status {
        source_id: Option<String>,
    },
    Remove {
        source_id: String,
    },
}

/// The kinds that a source can have, with the other names that people type.
const SOURCE_KINDS: [(&str, &[&str]); 6] = [
    (
        "repo",
        &["repository", "github", "gitlab", "gitbucket", "git"],
    ),
    ("linear", &[]),
    ("jira", &[]),
    ("confluence", &["wiki"]),
    ("notion", &[]),
    ("url", &["web", "link"]),
];
const DOCUMENT_KINDS: [&str; 13] = [
    "document",
    "doc",
    "pdf",
    "spreadsheet",
    "sheet",
    "csv",
    "xls",
    "xlsx",
    "markdown",
    "md",
    "html",
    "text",
    "txt",
];

fn source_kind(typed: &str) -> Result<&'static str, ClientError> {
    let token = typed.trim().to_lowercase();
    let known = SOURCE_KINDS
        .iter()
        .find(|(name, others)| *name == token || others.contains(&token.as_str()));
    if let Some((name, _)) = known {
        return Ok(name);
    }
    if DOCUMENT_KINDS.contains(&token.as_str()) {
        return Err(ClientError::validation(
            "source_kind_is_a_document",
            format!(
                "'{typed}' names a document payload, which is stored in the resource store, not \
                 the source registry."
            ),
        )
        .next("run 'potpie resource import <file> --doc <slug>'"));
    }
    let names = SOURCE_KINDS.map(|(name, _)| name);
    Err(ClientError::validation(
        "unknown_source_kind",
        format!("'{typed}' is not a source kind Potpie registers."),
    )
    .with_detail(json!({ "kinds": names }))
    .next(format!("re-run with one of: {}", names.join(", "))))
}

/// Takes the expected answer out of a result.
macro_rules! expect {
    ($answer:expr, $name:ident) => {
        match $answer {
            OperationResult::$name(result) => result,
            _ => return Err(wrong_answer()),
        }
    };
}

/// The session of a command that names a pot, which can name its host too.
fn at(session: Session, pot_ref: &str) -> Result<(Session, Selector), ClientError> {
    let session = Session::new(
        session.home,
        Some(session.origin),
        Some(pot_ref),
        session.json,
    )?;
    let pot = session.pot.clone().unwrap_or_default();
    Ok((session, Selector::Explicit(pot)))
}

pub async fn whoami(session: &Session) -> Result<Value, ClientError> {
    let request = Payload::HostWhoami(WhoamiRequest {});
    to_json(session.ask(Selector::Active, request).await?)
}

pub async fn run_pot(session: Session, action: PotCmd) -> Result<Value, ClientError> {
    match action {
        PotCmd::List {
            local,
            managed,
            all,
            archived,
        } => list(session, local || all, managed || all, archived).await,
        PotCmd::Create {
            name,
            repo,
            r#use,
            no_default,
        } => {
            // A repository that cannot be registered leaves no new pot behind.
            let repository = match &repo {
                Some(repo) => Some(repository(&session, repo).await?),
                None => None,
            };
            let request = Payload::HostPotCreate(PotCreateRequest {
                name,
                repo: None,
                r#use,
            });
            let pot = expect!(session.ask(Selector::Active, request).await?, HostPotCreate);
            let mut answer = json!({
                "id": pot.pot_id,
                "name": pot.name,
                "active": pot.active,
                "created": pot.created,
            });
            if let Some(location) = repository {
                let source = register(&session, &pot.pot_id, location, None, !no_default).await?;
                answer["repo_default_set"] = source["repo_default_set"].clone();
                answer["repo_key"] = source["repo_key"].clone();
                answer["source"] = source;
            }
            Ok(answer)
        }
        PotCmd::Use {
            pot_ref,
            also_default_for_current_repo,
        } => use_pot(session, &pot_ref, also_default_for_current_repo).await,
        PotCmd::Info => {
            let listed = listing(&session, None).await?;
            let active = listed
                .pots
                .iter()
                .find(|pot| Some(&pot.pot_id) == listed.active_pot_id.as_ref());
            Ok(json!({
                "active_pot": active.map(|pot| json!({ "id": pot.pot_id, "name": pot.name })),
                "current_repo": routing(&links(&session, "current").await?),
            }))
        }
        PotCmd::Linked { repo, summary } => {
            let links = links(&session, &repo).await?;
            Ok(json!({
                "repo": links.repository,
                "default_pot_id": links.default_pot_id,
                "candidates": candidates(&session, &links, !summary).await?,
                "counts_included": !summary,
            }))
        }
        PotCmd::Default { action } => run_default(session, action).await,
        PotCmd::Rename { pot_ref, new_name } => {
            let (session, _) = at(session, &pot_ref)?;
            local_only(&session, "pot rename")?;
            let pot = session.pot.as_deref().unwrap_or_default();
            let pot = session.pots().rename(pot, &new_name)?;
            Ok(json!({ "id": pot.pot_id, "name": pot.name }))
        }
        PotCmd::Archive { pot_ref, confirm } => archive(session, &pot_ref, confirm).await,
        PotCmd::Reset {
            pot_ref,
            confirm: given,
        } => {
            let (session, selector) = at(session, &pot_ref)?;
            confirm(
                &session,
                given,
                "--confirm",
                "pot reset removes all claims and documents",
            )?;
            let done = reset(&session, selector).await?;
            Ok(json!({
                "id": done["context_id"],
                "reset": done["reset"],
                "resources_purged": done["resources_purged"],
            }))
        }
        PotCmd::Grant {
            pot_ref,
            actor_id,
            role,
        } => {
            let (session, selector) = at(session, &pot_ref)?;
            let request = Payload::HostGrantSet(GrantSetRequest { actor_id, role });
            to_json(session.ask(selector, request).await?)
        }
        PotCmd::Grants { pot_ref } => {
            let (session, selector) = at(session, &pot_ref)?;
            let request = Payload::HostGrantList(GrantListRequest {});
            let grants = expect!(session.ask(selector, request).await?, HostGrantList).grants;
            Ok(json!({ "pot": pot_ref, "grants": grants }))
        }
        PotCmd::Revoke { pot_ref, actor_id } => {
            let (session, selector) = at(session, &pot_ref)?;
            let request = Payload::HostGrantRevoke(GrantRevokeRequest {
                actor_id: actor_id.clone(),
            });
            let done = expect!(session.ask(selector, request).await?, HostGrantRevoke);
            Ok(json!({ "pot": pot_ref, "actor_id": actor_id, "revoked": done.revoked }))
        }
    }
}

fn local_only(session: &Session, command: &str) -> Result<(), ClientError> {
    if session.origin == Origin::Local {
        return Ok(());
    }
    Err(ClientError::unavailable(
        "not_implemented",
        format!("Capability not implemented: a managed host has no '{command}'"),
        Some("use the web page of that host, or name a pot of this machine".to_owned()),
    ))
}

pub async fn listing(
    session: &Session,
    repo: Option<String>,
) -> Result<PotListResult, ClientError> {
    let request = Payload::HostPotList(PotListRequest {
        repo,
        include_archived: true,
        include_status: false,
    });
    Ok(expect!(
        session.ask(Selector::Active, request).await?,
        HostPotList
    ))
}

/// Lists the pots of several hosts. One that does not answer is named, and the
/// command fails only if none answers.
async fn list(
    session: Session,
    local: bool,
    managed: bool,
    archived: bool,
) -> Result<Value, ClientError> {
    let origins = match (local, managed) {
        (true, true) => vec![Origin::Local, Origin::Managed],
        (true, false) => vec![Origin::Local],
        (false, true) => {
            session.hosts.require_managed()?;
            vec![Origin::Managed]
        }
        (false, false) => match session.hosts.managed()? {
            Managed::Ready(_) => vec![Origin::Local, Origin::Managed],
            _ => vec![Origin::Local],
        },
    };
    let mut rows = Vec::new();
    let mut unavailable = serde_json::Map::new();
    for origin in &origins {
        let answer = async {
            let home = session.home.clone();
            let host = Session::new(home, Some(*origin), None, session.json)?;
            listing(&host, None).await
        };
        let listed = match answer.await {
            Ok(listed) => listed,
            Err(error) => {
                unavailable.insert(origin.as_str().to_owned(), error.message.into());
                continue;
            }
        };
        let shown = listed.pots.iter().filter(|pot| archived || !pot.archived);
        rows.extend(shown.map(|pot| {
            let active = pot.active || Some(&pot.pot_id) == listed.active_pot_id.as_ref();
            json!({
                "id": pot.pot_id,
                "name": pot.name,
                "active": active,
                "archived": pot.archived,
                "current": active && *origin == session.origin,
                "origin": origin.as_str(),
            })
        }));
    }
    if unavailable.len() == origins.len() {
        return Err(ClientError::unavailable(
            "unavailable",
            "No host answered the listing.",
            Some("check the hosts with 'potpie doctor' and 'potpie host list'".to_owned()),
        )
        .with_detail(json!({ "unavailable": unavailable })));
    }
    let mut answer = json!({ "pots": rows, "active_origin": session.origin.as_str() });
    if !unavailable.is_empty() {
        answer["unavailable"] = unavailable.into();
    }
    Ok(answer)
}

/// Makes a pot active on its host, and then that host the one that commands
/// use. So a refused step never leaves the CLI on a host that nobody chose.
pub async fn use_pot(
    session: Session,
    pot_ref: &str,
    also_default: bool,
) -> Result<Value, ClientError> {
    let (session, selector) = at(session, pot_ref)?;
    let repository = match also_default {
        true => Some(repository(&session, "current").await?),
        false => None,
    };
    let request = Payload::HostPotUse(PotUseRequest {});
    let pot = expect!(session.ask(selector, request).await?, HostPotUse);
    if let Some(repo) = &repository {
        set_default(&session, &pot.pot_id, repo.clone()).await?;
    }
    if session.hosts.saved_origin()? != session.origin {
        session.hosts.save_origin(session.origin)?;
    }
    let links = links(&session, "current").await?;
    let warnings: Vec<String> = links
        .default_pot_id
        .iter()
        .filter(|default| **default != pot.pot_id)
        .map(|default| {
            format!(
                "repo {} default remains {default}; repo-scoped commands here use that pot. Run \
                 `potpie pot default set --repo current {}` or retry with \
                 `--also-default-for-current-repo` to switch both.",
                links.repository.as_deref().unwrap_or_default(),
                pot.pot_id
            )
        })
        .collect();
    Ok(json!({
        "id": pot.pot_id,
        "name": pot.name,
        "origin": session.origin.as_str(),
        "repo_default_set": repository.is_some(),
        "current_repo": routing(&links),
        "warnings": warnings,
    }))
}

/// Retires a pot first and clears it then, so no write can come in between
/// (SEL-7). If it stops halfway, the same command or the next start of the
/// daemon goes on.
async fn archive(session: Session, pot_ref: &str, given: bool) -> Result<Value, ClientError> {
    let (session, _) = at(session, pot_ref)?;
    local_only(&session, "pot archive")?;
    let pots = session.pots();
    let target = pots.archive_target(session.pot.as_deref().unwrap_or_default())?;
    confirm(
        &session,
        given,
        "--confirm",
        "archiving a pot removes all its claims and documents",
    )?;
    let selector = Selector::Explicit(target.pot_id.clone());
    if !target.archived {
        // A daemon that does not answer leaves the pot as it was.
        let request = Payload::DataPlaneStatus(Default::default());
        session.run_in(selector.clone(), request, false).await?;
        pots.archive(&target.pot_id)?;
    }
    let done = reset(&session, selector).await?;
    pots.cleared(&target.pot_id)?;
    Ok(json!({
        "id": target.pot_id,
        "name": target.name,
        "archived": true,
        "already_archived": target.archived,
        "graph_reset": done["reset"],
        "resources_purged": done["resources_purged"],
    }))
}

/// Clears a pot, or fails if its graph or its documents remain.
async fn reset(session: &Session, selector: Selector) -> Result<Value, ClientError> {
    let request = Payload::ResetContext(ResetContextRequest::default());
    let done = to_json(session.run_in(selector, request, true).await?)?;
    let cleared = ["completed", "not_configured"]
        .iter()
        .any(|status| done["resources_status"] == *status);
    if done["reset"] == true && cleared {
        return Ok(done);
    }
    let message = done["detail"].as_str();
    let message = message.unwrap_or("Context reset did not complete graph and resource teardown.");
    Err(ClientError::validation("context_reset_incomplete", message)
        .next("resolve the failure and retry the reset or archive command")
        .with_detail(json!({
            "graph_reset": done["reset"],
            "mutation_id": done["mutation_id"],
            "resources_status": done["resources_status"],
        })))
}

/// Reads `--repo`. A managed host never learns a path of this machine.
pub async fn repository(session: &Session, typed: &str) -> Result<String, ClientError> {
    let typed = typed.trim();
    let location = match typed.to_lowercase().as_str() {
        "" | "." | "current" => match current_remote().await {
            Some(remote) => remote,
            None => working_folder()?.display().to_string(),
        },
        // A path of another system, such as `C:\work` on Linux, stays as it is.
        _ if is_local_path(typed) && !std::path::Path::new(typed).is_absolute() => typed.to_owned(),
        _ if typed.starts_with(['.', '~']) || is_local_path(typed) => {
            let path = match (typed.strip_prefix('~'), std::env::home_dir()) {
                (Some(rest), Some(home)) => home.join(rest.trim_start_matches('/')),
                _ => typed.into(),
            };
            let path = std::path::absolute(&path).unwrap_or(path);
            path.canonicalize().unwrap_or(path).display().to_string()
        }
        _ if typed.contains(['@', ':']) => public_remote(typed).ok_or_else(|| {
            ClientError::validation(
                "repo_unresolved",
                "Could not resolve the repository identity.",
            )
            .next("pass a repo location such as '<owner>/<repo>'")
        })?,
        _ => typed.to_owned(),
    };
    if session.origin == Origin::Managed && is_local_path(&location) {
        return Err(ClientError::validation(
            "validation_error",
            "This is a local path; a managed host registers repositories by their git remote.",
        )
        .next(
            "run it inside a clone with an 'origin' remote, or pass the remote, e.g. 'potpie \
             source add repo github.com/<owner>/<repo>'",
        ));
    }
    Ok(location)
}

/// A typed repository without the credentials that its address can hold.
pub fn shown_repository(typed: &str) -> String {
    let typed = typed.trim();
    if typed.starts_with(['.', '~']) || !typed.contains(['@', ':']) {
        return typed.to_owned();
    }
    public_remote(typed).unwrap_or_else(|| "<redacted>".to_owned())
}

async fn set_default(session: &Session, pot: &str, repo: String) -> Result<String, ClientError> {
    let request = Payload::HostRepoDefaultSet(RepoDefaultSetRequest { repo });
    let selector = Selector::Explicit(pot.to_owned());
    Ok(expect!(session.ask(selector, request).await?, HostRepoDefaultSet).repo)
}

async fn sources(session: &Session, selector: Selector) -> Result<Vec<SourceInfo>, ClientError> {
    let request = Payload::HostSourceList(SourceListRequest {});
    Ok(expect!(session.ask(selector, request).await?, HostSourceList).sources)
}

/// Whether the pot of a command has a repository as a source.
pub async fn has_repository(session: &Session, location: &str) -> Result<bool, ClientError> {
    let same = potpie_core::repository::RepositoryIdentity::parse(location);
    let sources = sources(session, session.selector().await?).await?;
    Ok(sources.iter().any(|source| {
        let known = source.location.as_deref().unwrap_or(&source.name);
        source.kind == "repo"
            && (known == location || same.as_ref().is_some_and(|same| same.matches(known)))
    }))
}

/// Registers a repository in a pot, or finds the source that has it.
pub async fn register(
    session: &Session,
    pot_id: &str,
    location: String,
    name: Option<String>,
    default: bool,
) -> Result<Value, ClientError> {
    let selector = Selector::Explicit(pot_id.to_owned());
    let same = potpie_core::repository::RepositoryIdentity::parse(&location);
    let is_same = |reference: &str| {
        reference == location || same.as_ref().is_some_and(|same| same.matches(reference))
    };
    let known = sources(session, selector.clone())
        .await?
        .into_iter()
        .find(|source| {
            let mut names = [Some(&source.name), source.location.as_ref()]
                .into_iter()
                .flatten();
            source.kind == "repo" && names.any(|name| is_same(name))
        });
    let source = match known {
        Some(source) => source,
        None => {
            let request = Payload::HostSourceAdd(SourceAddRequest {
                kind: "repo".to_owned(),
                location: location.clone(),
                name,
            });
            expect!(session.ask(selector, request).await?, HostSourceAdd)
        }
    };
    let key = match default {
        true => Some(set_default(session, pot_id, location.clone()).await?),
        false => same.map(|same| same.key().to_owned()),
    };
    Ok(json!({
        "source_id": source.source_id,
        "kind": source.kind,
        "name": source.name,
        "location": location,
        "pot_id": pot_id,
        "repo_default_set": default,
        "repo_key": key,
        "registration_only": true,
    }))
}

/// The pots of a repository. A managed host answers with its default and its
/// sources, and this machine from its catalog.
async fn links(session: &Session, typed: &str) -> Result<RepositoryLinks, ClientError> {
    let current = matches!(typed.trim(), "" | "." | "current");
    let remote = match current {
        true => current_remote().await,
        false => Some(repository(session, typed).await?),
    };
    if session.origin == Origin::Local {
        let folder = match (current, &remote) {
            (true, _) => Some(working_folder()?),
            (false, Some(path)) => {
                Some(path.into()).filter(|path: &std::path::PathBuf| path.is_absolute())
            }
            _ => None,
        };
        return Ok(session.pots().links(remote.as_deref(), folder.as_deref())?);
    }
    let listed = listing(session, remote.clone()).await?;
    let same = remote
        .as_deref()
        .and_then(potpie_core::repository::RepositoryIdentity::parse);
    let mut candidates = Vec::new();
    if let Some(same) = &same {
        for pot in listed.pots.iter().filter(|pot| !pot.archived) {
            let sources = sources(session, Selector::Explicit(pot.pot_id.clone())).await?;
            let has = |source: &SourceInfo| {
                let location = source.location.as_deref().unwrap_or(&source.name);
                source.kind == "repo" && same.matches(location)
            };
            if sources.iter().any(has) {
                candidates.push(summary(pot));
            }
        }
    }
    Ok(RepositoryLinks {
        repository: same.map(|same| same.key().to_owned()),
        default_pot_id: listed.repo_default_pot_id,
        candidates,
        active_pot_id: listed.active_pot_id,
    })
}

fn summary(pot: &PotInfo) -> potpie_cli::runtime::config::PotSummary {
    potpie_cli::runtime::config::PotSummary {
        pot_id: pot.pot_id.clone(),
        name: pot.name.clone(),
        archived: pot.archived,
        active: pot.active,
    }
}

/// Which pot the commands in a repository use, and why (SEL-3).
fn routing(links: &RepositoryLinks) -> Value {
    let candidate = |pot_id: &str| links.candidates.iter().find(|pot| pot.pot_id == pot_id);
    let active = links.active_pot_id.as_deref();
    let (effective, reason) = match (&links.default_pot_id, links.candidates.as_slice()) {
        (Some(default), _) => (Some(default.as_str()), "repo_default"),
        (None, [only]) => (Some(only.pot_id.as_str()), "single_linked_repo_pot"),
        (None, []) if active.is_some() => (active, "active_pot"),
        (None, []) => (None, "no_active_pot"),
        (None, _) => match active.filter(|active| candidate(active).is_some()) {
            Some(active) => (Some(active), "active_linked_repo_pot"),
            None => (None, "multiple_linked_repo_pots"),
        },
    };
    let status = match (effective, reason) {
        (Some(_), _) => "resolved",
        (None, "multiple_linked_repo_pots") => "ambiguous",
        _ => "unresolved",
    };
    json!({
        "repo": links.repository,
        "active_pot_id": active,
        "default_pot_id": links.default_pot_id,
        "effective_pot": effective.map(|id| json!({
            "id": id,
            "name": candidate(id).map_or(id, |pot| pot.name.as_str()),
            "active": Some(id) == active,
        })),
        "reason": reason,
        "status": status,
        "candidates": links.candidates.iter().map(|pot| json!({
            "id": pot.pot_id,
            "name": pot.name,
            "active": Some(pot.pot_id.as_str()) == active,
        })).collect::<Vec<_>>(),
    })
}

async fn candidates(
    session: &Session,
    links: &RepositoryLinks,
    counts: bool,
) -> Result<Vec<Value>, ClientError> {
    let mut rows = Vec::with_capacity(links.candidates.len());
    for pot in &links.candidates {
        let selector = Selector::Explicit(pot.pot_id.clone());
        let mut row = json!({
            "pot_id": pot.pot_id,
            "name": pot.name,
            "active": links.active_pot_id.as_ref() == Some(&pot.pot_id),
            "default": links.default_pot_id.as_ref() == Some(&pot.pot_id),
            "source_count": sources(session, selector.clone()).await?.len(),
        });
        if counts {
            row["counts"] = counts_of(session, selector).await;
        }
        rows.push(row);
    }
    Ok(rows)
}

/// What a pot has. It is empty when the engine does not answer: a command that
/// has changed a pot must not fail because of a count.
async fn counts_of(session: &Session, selector: Selector) -> Value {
    let request = Payload::DataPlaneStatus(Default::default());
    let status = session.run_in(selector, request, false).await;
    let mut status = status.and_then(to_json).unwrap_or_default();
    match status["counts"].take() {
        Value::Null => json!({}),
        counts => counts,
    }
}

async fn run_default(session: Session, action: DefaultCmd) -> Result<Value, ClientError> {
    match action {
        DefaultCmd::Show {
            repo,
            with_candidates,
        } => {
            let links = links(&session, &repo).await?;
            let mut answer = json!({
                "repo": links.repository,
                "default_pot_id": links.default_pot_id,
            });
            match with_candidates {
                true => answer["candidates"] = candidates(&session, &links, true).await?.into(),
                false => {
                    answer["hint"] = "run `potpie pot linked` to see all candidates".into();
                }
            }
            if let Some(default) = &links.default_pot_id {
                answer["default_pot"] = pot_scope(&session, default).await?;
            }
            Ok(answer)
        }
        DefaultCmd::Set { pot_ref, repo } => {
            let (session, selector) = at(session, &pot_ref)?;
            let request = Payload::HostPotStatus(PotStatusRequest {});
            let status = expect!(session.ask(selector, request).await?, HostPotStatus);
            let pot = status.active_pot.ok_or_else(wrong_answer)?;
            let repo = repository(&session, &repo).await?;
            let key = set_default(&session, &pot.pot_id, repo).await?;
            Ok(json!({ "repo": key, "default_pot": pot_scope(&session, &pot.pot_id).await? }))
        }
        DefaultCmd::Clear { repo } => {
            let repo = repository(&session, &repo).await?;
            let request = Payload::HostRepoDefaultClear(RepoDefaultClearRequest { repo });
            to_json(session.ask(Selector::Active, request).await?)
        }
    }
}

async fn pot_scope(session: &Session, pot_id: &str) -> Result<Value, ClientError> {
    let listed = listing(session, None).await?;
    let pot = listed.pots.iter().find(|pot| pot.pot_id == pot_id);
    let selector = Selector::Explicit(pot_id.to_owned());
    Ok(json!({
        "id": pot_id,
        "name": pot.map_or(pot_id, |pot| pot.name.as_str()),
        "active": listed.active_pot_id.as_deref() == Some(pot_id),
        "source_count": sources(session, selector.clone()).await?.len(),
        "counts": counts_of(session, selector).await,
    }))
}

/// The ID of the pot that a selector names.
pub async fn pot_id(session: &Session, selector: Selector) -> Result<String, ClientError> {
    let request = Payload::HostPotStatus(PotStatusRequest {});
    let status = expect!(session.ask(selector, request).await?, HostPotStatus);
    Ok(status.active_pot.ok_or_else(wrong_answer)?.pot_id)
}

pub async fn run_source(session: &Session, action: SourceCmd) -> Result<Value, ClientError> {
    match action {
        SourceCmd::Add {
            kind: typed,
            location,
            name,
            default,
            no_default,
        } => {
            let kind = source_kind(&typed)?;
            if kind != "repo" && default {
                return Err(ClientError::validation(
                    "repo_default_not_applicable",
                    format!(
                        "--default only applies to repo sources; '{kind}' does not carry a repo \
                         identity."
                    ),
                )
                .next("drop --default, or bind the pot with 'potpie pot default set'"));
            }
            // This command creates the link from a repository to its pot. An
            // existing link must not choose the pot for it.
            let target = match &session.pot {
                Some(pot) => Selector::Explicit(pot.clone()),
                None => Selector::Active,
            };
            let pot_id = pot_id(session, target).await?;
            let started = std::time::Instant::now();
            events::source_add_started(kind);
            let added = async {
                Ok::<_, ClientError>(match kind {
                    "repo" => {
                        let location = repository(session, &location).await?;
                        register(session, &pot_id, location, name, !no_default).await?
                    }
                    _ => {
                        let request = Payload::HostSourceAdd(SourceAddRequest {
                            kind: kind.to_owned(),
                            location: location.clone(),
                            name,
                        });
                        let selector = Selector::Explicit(pot_id.clone());
                        let source = expect!(session.ask(selector, request).await?, HostSourceAdd);
                        json!({
                            "source_id": source.source_id,
                            "kind": source.kind,
                            "name": source.name,
                            "location": location,
                            "pot_id": pot_id,
                            "repo_default_set": false,
                            "registration_only": true,
                        })
                    }
                })
            }
            .await;
            let error = added.as_ref().err().map(|error| error.code.as_str());
            events::source_add_finished(kind, started, error);
            let mut answer = added?;
            let typed = typed.trim().to_lowercase();
            if typed != kind {
                answer["requested_kind"] = typed.into();
            }
            Ok(answer)
        }
        SourceCmd::List => {
            let pot_id = pot_id(session, session.selector().await?).await?;
            let sources = sources(session, Selector::Explicit(pot_id.clone())).await?;
            let rows: Vec<_> = sources
                .iter()
                .map(|source| {
                    json!({
                        "id": source.source_id,
                        "kind": source.kind,
                        "name": source.name,
                        "location": source.location,
                    })
                })
                .collect();
            Ok(json!({
                "pot_id": pot_id,
                "pot": pot_scope(session, &pot_id).await?,
                "source_count": rows.len(),
                "sources": rows,
            }))
        }
        SourceCmd::Status { source_id } => {
            let pot_id = pot_id(session, session.selector().await?).await?;
            let sources = sources(session, Selector::Explicit(pot_id.clone())).await?;
            let mut rows = Vec::with_capacity(sources.len());
            for source in &sources {
                let wanted = source_id.as_ref().is_none_or(|id| *id == source.source_id);
                if wanted {
                    rows.push(source_row(session, &pot_id, source).await?);
                }
            }
            let Some(source_id) = source_id else {
                let pot = pot_scope(session, &pot_id).await?;
                return Ok(json!({
                    "pot_id": pot_id,
                    "source_count": rows.len(),
                    "claim_count": pot["counts"]["claims"],
                    "pot": pot,
                    "sources": rows,
                }));
            };
            let row = rows.pop();
            row.ok_or_else(|| source_not_found(&source_id, &pot_id).into())
        }
        SourceCmd::Remove { source_id } => {
            let request = Payload::HostSourceRemove(SourceRemoveRequest { source_id });
            to_json(session.ask(session.selector().await?, request).await?)
        }
    }
}

async fn source_row(
    session: &Session,
    pot_id: &str,
    source: &SourceInfo,
) -> Result<Value, ClientError> {
    let default = match (source.kind.as_str(), &source.location) {
        ("repo", Some(location)) => {
            let listed = listing(session, Some(location.clone())).await?;
            listed.repo_default_pot_id.as_deref() == Some(pot_id)
        }
        _ => false,
    };
    Ok(json!({
        "id": source.source_id,
        "kind": source.kind,
        "name": source.name,
        "location": source.location,
        "status": source.status,
        "repo_default": default,
        "registration_only": true,
        "ingestion_status": "not_started",
    }))
}

/// Reads `use <ref> --local` and `--managed`, which name the host as a prefix
/// does.
pub fn named_host(
    pot_ref: &str,
    local: bool,
    managed: bool,
) -> Result<Option<Origin>, ClientError> {
    let flag = match (local, managed) {
        (true, _) => Origin::Local,
        (_, true) => Origin::Managed,
        _ => return Ok(None),
    };
    match split_ref(pot_ref).0 {
        Some(prefix) if prefix != flag => Err(ClientError::validation(
            "validation_error",
            format!(
                "--{} contradicts the ref '{pot_ref}', which targets the {} host.",
                flag.as_str(),
                prefix.as_str()
            ),
        )),
        _ => Ok(Some(flag)),
    }
}
