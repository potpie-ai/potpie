//! `potpie gitlab`: a personal access token for each instance.

use clap::Subcommand;
use reqwest::Url;
use serde_json::{json, Map, Value};

use super::{ask, ask_secret, choose, denied, field, is_on, not_connected, pick, record};
use super::{show_page, signed_out, signed_out_row, text, unread, Accounts, Context, Reply};
use crate::client::ClientError;
use crate::documents::limit;
use crate::hosts::is_loopback;

const DEFAULT: &str = "https://gitlab.com";
const NO_SCOPE: &str = "the GitLab token does not have the scope read_api";

#[derive(Debug, Subcommand)]
pub enum GitlabCmd {
    /// Connect an instance with a personal access token.
    Login {
        /// Sign in again, although the instance is connected.
        #[arg(long)]
        force: bool,
        /// The address of the instance, such as <https://gitlab.corp.com>.
        #[arg(long, short)]
        instance: Option<String>,
        /// The token, or `-` to read it from stdin.
        #[arg(long, short)]
        token: Option<String>,
    },
    /// Remove the stored account of one instance, or of all.
    Logout {
        #[arg(long, short)]
        instance: Option<String>,
    },
    /// List the connected instances.
    Ls,
    /// List the projects that you are a member of.
    Repos {
        #[arg(long, short)]
        instance: Option<String>,
        #[arg(long, short = 'n', default_value_t = 50, value_parser = limit(100))]
        limit: u64,
    },
    /// Choose a project, and list its open merge requests and issues.
    Select {
        #[arg(long, short)]
        instance: Option<String>,
        /// The path of the project, such as group/repo.
        #[arg(long, short)]
        project: Option<String>,
        #[arg(long, short = 'n', default_value_t = 10, value_parser = limit(50))]
        limit: u64,
    },
}

/// An instance and its token.
struct Instance {
    host: String,
    url: String,
    token: String,
    project: Option<String>,
}

pub async fn run(context: &Context, action: GitlabCmd) -> Result<Value, ClientError> {
    match action {
        GitlabCmd::Login {
            force,
            instance,
            token,
        } => login(context, force, instance, token).await,
        GitlabCmd::Logout { instance } => logout(context, instance),
        GitlabCmd::Ls => {
            let accounts = context.store.load()?;
            let active = active(&accounts);
            let rows = instances(&accounts).into_iter().map(|(host, mut row)| {
                row["active"] = (active.as_ref() == Some(&host)).into();
                row["instance_host"] = host.into();
                row
            });
            let rows: Vec<_> = rows.collect();
            Ok(json!({ "ok": true, "provider": "gitlab", "instances": rows }))
        }
        GitlabCmd::Repos { instance, limit } => {
            let failed = |reason| unread("gitlab_project_listing_failed", reason);
            let instance = connected(
                context,
                instance.as_deref(),
                "gitlab_project_listing_failed",
            )?;
            let rows = projects(context, &instance, limit).await.map_err(failed)?;
            Ok(json!({
                "ok": true,
                "provider": "gitlab",
                "count": rows.len(),
                "projects": rows,
            }))
        }
        GitlabCmd::Select {
            instance,
            project,
            limit,
        } => select(context, instance, project, limit).await,
    }
}

/// The root of an instance, from any address in it. People paste the address
/// of a project, and an instance can live below a path.
fn root(typed: &str) -> Option<Url> {
    let typed = typed.trim().trim_end_matches('/');
    let typed = match typed {
        "" => DEFAULT.to_owned(),
        _ if typed.contains("://") => typed.to_owned(),
        _ => format!("https://{typed}"),
    };
    let mut url = Url::parse(&typed).ok()?;
    url.host_str()?;
    if !matches!(url.scheme(), "http" | "https") {
        return None;
    }
    let _ = (url.set_username(""), url.set_password(None));
    url.set_query(None);
    url.set_fragment(None);
    if url.scheme() == "http" && !is_loopback(&url) && !is_on("POTPIE_GITLAB_ALLOW_HTTP") {
        url.set_scheme("https").ok()?;
    }
    let is_public = matches!(url.host_str(), Some("gitlab.com" | "www.gitlab.com"));
    let parts: Vec<_> = url
        .path()
        .split('/')
        .filter(|part| !part.is_empty())
        .collect();
    let mount = match parts[..] {
        _ if is_public => None,
        ["-" | "groups" | "projects", ..] => None,
        [only] => Some(only),
        [first, ..]
            if matches!(
                first.to_lowercase().as_str(),
                "gitlab" | "git" | "gl" | "scm"
            ) =>
        {
            Some(first)
        }
        _ => None,
    };
    let mount = mount.map(str::to_owned).unwrap_or_default();
    url.set_path(&mount);
    Some(url)
}

fn host_of(url: &Url) -> String {
    let host = url.host_str().unwrap_or_default().to_lowercase();
    url.port()
        .map_or(host.clone(), |port| format!("{host}:{port}"))
}

/// The name under which an instance is stored.
fn host(typed: &str) -> String {
    root(typed).map_or_else(|| typed.trim().to_lowercase(), |url| host_of(&url))
}

fn secret(host: &str) -> String {
    format!("gitlab_pat_{host}")
}

fn instances(accounts: &Accounts) -> Map<String, Value> {
    super::as_map(
        accounts
            .provider("gitlab")
            .remove("instances")
            .unwrap_or_default(),
    )
}

fn active(accounts: &Accounts) -> Option<String> {
    let chosen = field(&accounts.provider("gitlab"), "active_instance_host");
    chosen.or_else(|| {
        let all = instances(accounts);
        let only = all.keys().next().filter(|_| all.len() == 1);
        only.cloned()
    })
}

/// A connected instance: the named one, or the active one.
fn find(accounts: &Accounts, named: Option<&str>) -> Option<Instance> {
    let host = named.map(host).or_else(|| active(accounts))?;
    let row = instances(accounts).remove(&host)?;
    Some(Instance {
        token: accounts.secret(&secret(&host))?,
        url: text(&row, "instance_url").unwrap_or_else(|| DEFAULT.to_owned()),
        project: text(&row["workspaces"], "default_project"),
        host,
    })
}

fn connected(context: &Context, named: Option<&str>, code: &str) -> Result<Instance, ClientError> {
    let found = find(&context.store.load()?, named);
    found.ok_or_else(|| unread(code, not_connected("gitlab")).next("run 'potpie gitlab login'"))
}

pub fn status(accounts: &Accounts) -> Value {
    let Some(instance) = find(accounts, None) else {
        return signed_out_row("gitlab", "personal_access_token");
    };
    let mut all = instances(accounts);
    let count = all.len();
    let row = all.remove(&instance.host).unwrap_or_default();
    let account = &row["account"];
    json!({
        "provider": "gitlab",
        "authenticated": true,
        "auth_type": "personal_access_token",
        "login": text(account, "username").or_else(|| text(account, "name")),
        "email": account["email"],
        "instance_url": instance.url,
        "instance_host": instance.host,
        "stored_at": row["stored_at"],
        "token_storage": "file",
        "provider_host": instance.host,
        "instance_count": count,
    })
}

pub async fn verify(context: &Context) -> Result<String, ClientError> {
    let code = "gitlab_authentication_failed";
    let instance = connected(context, None, code)?;
    let user = check(context, &instance.url, &instance.token).await;
    let user = user.map_err(|reason| denied(code, reason))?;
    let name = text(&user, "username").unwrap_or_default();
    Ok(format!("ok ({name} @ {})", instance.host))
}

async fn get(
    context: &Context,
    url: &str,
    token: &str,
    path: &str,
    query: &[(&str, &str)],
) -> Result<Reply, String> {
    let request = context
        .http
        .get(format!("{}/api/v4/{path}", url.trim_end_matches('/')))
        .query(query)
        .header("PRIVATE-TOKEN", token);
    let reply = context.send(request).await;
    let reply = reply.map_err(|reason| format!("cannot reach {url}: {reason}"))?;
    match reply.status {
        200 => Ok(reply),
        401 => Err("GitLab does not accept the token".to_owned()),
        403 => Err(NO_SCOPE.to_owned()),
        status => Err(format!("{url} answered HTTP {status}")),
    }
}

/// The account of a token that can read. `read_user` alone opens the first
/// address and not the second.
async fn check(context: &Context, url: &str, token: &str) -> Result<Value, String> {
    let user = get(context, url, token, "user", &[]).await?.body;
    if !user.is_object() {
        return Err(format!("{url} is not GitLab"));
    }
    let one = [("membership", "true"), ("per_page", "1")];
    get(context, url, token, "projects", &one).await?;
    Ok(user)
}

async fn login(
    context: &Context,
    force: bool,
    instance: Option<String>,
    token: Option<String>,
) -> Result<Value, ClientError> {
    let accounts = context.store.load()?;
    if let Some(known) = find(&accounts, instance.as_deref()).filter(|_| !force) {
        return Ok(json!({
            "ok": true,
            "already_connected": true,
            "provider": "gitlab",
            "instance_url": known.url,
        }));
    }
    let typed = match (&token, context.can_ask()) {
        (Some(_), _) => instance.unwrap_or_default(),
        (None, true) => {
            let remote = crate::session::current_remote().await.unwrap_or_default();
            let near = remote
                .split('/')
                .next()
                .filter(|host| host.contains("gitlab"));
            let default = instance.as_deref().or(near).unwrap_or("gitlab.com");
            ask("GitLab instance", Some(default))?
        }
        (None, false) => {
            return Err(ClientError::validation(
                "gitlab_authentication_requires_a_terminal",
                "Run it in a terminal, or pass --instance and --token.",
            ))
        }
    };
    let failed = |reason: String| denied("gitlab_authentication_failed", reason);
    let url = root(&typed).ok_or_else(|| failed(format!("'{typed}' is not an address")))?;
    let host = host_of(&url);
    let url = url.as_str().trim_end_matches('/').to_owned();
    let token = match token {
        Some(token) => super::given(&token)?,
        None => {
            show_page(&format!("{url}/-/user_settings/personal_access_tokens"));
            super::say("It needs the scope read_api.");
            ask_secret("Personal access token")?
        }
    };
    let user = check(context, &url, &token).await.map_err(failed)?;
    let account = pick(&user, &["id", "username", "name", "email", "web_url"]);
    let name = account["username"].clone();
    context.store.change(|accounts| {
        let mut entry = accounts.provider("gitlab");
        let mut all = instances(accounts);
        let prior = super::as_map(all.remove(&host).unwrap_or_default());
        let kind = "personal_access_token";
        let mut row = record("gitlab", &host, kind, kind, &prior);
        row.insert("instance_url".to_owned(), url.clone().into());
        row.insert("instance_host".to_owned(), host.clone().into());
        row.insert("account".to_owned(), account);
        all.insert(host.clone(), row.into());
        entry.insert("instances".to_owned(), all.into());
        entry.insert("active_instance_host".to_owned(), host.clone().into());
        accounts.set_secret(&secret(&host), &token);
        accounts.set_provider("gitlab", entry);
        Ok(())
    })?;
    Ok(json!({
        "ok": true,
        "provider": "gitlab",
        "instance_url": url,
        "instance_host": host,
        "username": name,
        "path": context.path(),
        "token_storage": "file",
    }))
}

fn logout(context: &Context, instance: Option<String>) -> Result<Value, ClientError> {
    let named = instance.as_deref().map(host);
    context.store.change(|accounts| {
        let mut all = instances(accounts);
        let had = match &named {
            Some(host) => all.contains_key(host),
            None => !all.is_empty(),
        };
        let gone: Vec<_> = match &named {
            Some(host) => vec![host.clone()],
            None => all.keys().cloned().collect(),
        };
        for host in &gone {
            accounts.forget_secret(&secret(host));
            all.remove(host);
        }
        let mut entry = accounts.provider("gitlab");
        match all.keys().next().cloned() {
            None => accounts.forget_provider("gitlab"),
            Some(next) => {
                let active = field(&entry, "active_instance_host");
                if active.is_none_or(|active| !all.contains_key(&active)) {
                    entry.insert("active_instance_host".to_owned(), next.into());
                }
                entry.insert("instances".to_owned(), all.into());
                accounts.set_provider("gitlab", entry);
            }
        }
        let mut answer = signed_out("gitlab", had);
        if let Some(instance) = &instance {
            answer["instance"] = instance.clone().into();
        }
        Ok(answer)
    })
}

async fn rows(
    context: &Context,
    instance: &Instance,
    path: &str,
    query: &[(&str, &str)],
) -> Result<Vec<Value>, String> {
    let reply = get(context, &instance.url, &instance.token, path, query).await?;
    let rows = reply.body.as_array().cloned();
    rows.ok_or_else(|| format!("{} is not GitLab", instance.url))
}

async fn projects(
    context: &Context,
    instance: &Instance,
    limit: u64,
) -> Result<Vec<Value>, String> {
    let limit = limit.to_string();
    let query = [
        ("membership", "true"),
        ("order_by", "last_activity_at"),
        ("sort", "desc"),
        ("per_page", limit.as_str()),
    ];
    let rows = rows(context, instance, "projects", &query).await?;
    let names = [
        "id",
        "path_with_namespace",
        "name",
        "visibility",
        "web_url",
        "default_branch",
    ];
    Ok(rows.iter().map(|row| pick(row, &names)).collect())
}

async fn select(
    context: &Context,
    named: Option<String>,
    project: Option<String>,
    limit: u64,
) -> Result<Value, ClientError> {
    let code = "gitlab_fetch_failed";
    let failed = |reason: String| unread(code, reason);
    let instance = connected(context, named.as_deref(), code)?;
    let asks = context.can_ask() && project.is_none();
    let project = match project.or(instance.project.clone().filter(|_| !asks)) {
        Some(path) => json!({ "path_with_namespace": path, "name": path }),
        None if asks => {
            let all = projects(context, &instance, 100).await.map_err(failed)?;
            if all.is_empty() {
                return Err(failed("this account has no GitLab projects".to_owned()));
            }
            choose("Project", &all, "path_with_namespace")?
        }
        None => {
            return Err(
                failed("only a person at a terminal can choose a project".to_owned())
                    .next("run 'potpie gitlab select --project group/repo'"),
            )
        }
    };
    let path = text(&project, "path_with_namespace").unwrap_or_default();
    let encoded: String = url::form_urlencoded::byte_serialize(path.as_bytes()).collect();
    let limit = limit.to_string();
    let query = [
        ("state", "opened"),
        ("order_by", "updated_at"),
        ("sort", "desc"),
        ("per_page", limit.as_str()),
    ];
    let list = |kind: &str| format!("projects/{encoded}/{kind}");
    let (merges, issues) = (list("merge_requests"), list("issues"));
    let (merges, issues) = tokio::try_join!(
        rows(context, &instance, &merges, &query),
        rows(context, &instance, &issues, &query),
    )
    .map_err(failed)?;
    context.store.change(|accounts| {
        let mut entry = accounts.provider("gitlab");
        if let Some(row) = entry
            .get_mut("instances")
            .and_then(|all| all.get_mut(&instance.host))
        {
            let mut chosen = super::as_map(row["workspaces"].take());
            chosen.insert("default_project".to_owned(), path.clone().into());
            row["workspaces"] = chosen.into();
            accounts.set_provider("gitlab", entry);
        }
        Ok(())
    })?;
    let merges = merges.iter().map(|row| {
        let names = [
            "iid",
            "title",
            "state",
            "target_branch",
            "source_branch",
            "web_url",
            "updated_at",
        ];
        let mut kept = pick(row, &names);
        kept["author"] = row["author"]["username"].clone();
        kept
    });
    let issues = issues.iter().map(|row| {
        let names = ["iid", "title", "state", "labels", "web_url", "updated_at"];
        let mut kept = pick(row, &names);
        kept["assignee"] = row["assignee"]["username"].clone();
        kept
    });
    Ok(json!({
        "ok": true,
        "provider": "gitlab",
        "product": "gitlab",
        "workspace_key": path,
        "workspace_name": project["name"],
        "merge_requests": merges.collect::<Vec<_>>(),
        "issues": issues.collect::<Vec<_>>(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn any_address_of_an_instance_leads_to_its_root() {
        let url = |typed: &str| root(typed).map(|url| url.to_string()).unwrap_or_default();
        assert_eq!(url(""), "https://gitlab.com/");
        assert_eq!(url("https://gitlab.com/acme/api"), "https://gitlab.com/");
        assert_eq!(
            url("http://git.acme.dev/gitlab/a/b"),
            "https://git.acme.dev/gitlab"
        );
        assert_eq!(
            url("https://u:p@git.acme.dev:8443/a/b?t=1"),
            "https://git.acme.dev:8443/"
        );
        assert_eq!(
            url("https://git.acme.dev/-/profile"),
            "https://git.acme.dev/"
        );
        assert_eq!(url("http://127.0.0.1:80/"), "http://127.0.0.1/");
        assert_eq!(url("ftp://git.acme.dev"), "");
        assert_eq!(host("GitLab.com/"), "gitlab.com");
    }
}
