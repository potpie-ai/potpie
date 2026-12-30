//! `potpie linear`: OAuth with PKCE. One sign-in opens one workspace, and
//! several can be connected.

use clap::Subcommand;
use hyper::StatusCode;
use reqwest::Url;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::callback::{listen, wait, Reply, Visit};
use super::{as_map, choose, denied, epoch, field, has_ended, not_connected, now, pick, say};
use super::{setting, signed_out_row, text, unread, Accounts, Context, SIGN_IN_LIMIT};
use crate::client::ClientError;
use crate::documents::limit;

const AUTHORIZE: &str = "https://linear.app/oauth/authorize";
const REDIRECT: &str = "http://localhost:28757/callback";
/// Linear knows this address too, for when the first port is taken.
const SECOND_PORT: u16 = 28763;
/// A token that ends this soon is replaced before it is used.
const MARGIN: f64 = 300.0;
const VIEWER: &str = "query { viewer { id name email organization { id name urlKey } } }";
const TEAMS: &str =
    "query { viewer { organization { id teams(first: 250) { nodes { id key name } } } } }";
const ISSUES: &str = "query TeamIssues($teamId: ID!, $first: Int!) { issues(filter: { team: \
     { id: { eq: $teamId } } } first: $first orderBy: updatedAt includeArchived: false) { nodes \
     { id identifier title url updatedAt createdAt priority state { name } team { key name } \
     assignee { name } } } }";

#[derive(Debug, Subcommand)]
pub enum LinearCmd {
    /// Sign in to a workspace in the browser.
    Login {
        /// Sign in again, although a workspace is connected.
        #[arg(long)]
        force: bool,
        /// Connect one more workspace.
        #[arg(long)]
        add: bool,
    },
    /// Remove the stored accounts of all workspaces.
    Logout,
    /// List the connected workspaces.
    Ls {
        #[arg(long, short = 'n', default_value_t = 50, value_parser = limit(50))]
        limit: u64,
    },
    /// Choose a workspace and a team, and list its latest issues.
    Select {
        /// The key or name of the workspace.
        #[arg(long, short)]
        org: Option<String>,
        /// The key of the team.
        #[arg(long, short, visible_alias = "team")]
        key: Option<String>,
        #[arg(long, short = 'n', default_value_t = 10, value_parser = limit(50))]
        limit: u64,
    },
}

pub async fn run(context: &Context, action: LinearCmd) -> Result<Value, ClientError> {
    match action {
        LinearCmd::Login { force, add } => login(context, force, add).await,
        LinearCmd::Logout => logout(context),
        LinearCmd::Ls { limit } => {
            let mut rows = workspaces(&context.store.load()?);
            rows.truncate(limit as usize);
            let rows = rows.iter().map(|row| {
                let mut row = pick(row, &["id", "key", "name", "active"]);
                row["type"] = "workspace".into();
                row
            });
            let rows: Vec<_> = rows.collect();
            Ok(json!({ "ok": true, "provider": "linear", "workspaces": rows }))
        }
        LinearCmd::Select { org, key, limit } => {
            let org = org
                .map(|org| org.trim().to_owned())
                .filter(|org| !org.is_empty());
            select(context, org, key, limit).await
        }
    }
}

fn access(org: &str) -> String {
    format!("linear_access_token_{org}")
}

fn refresh(org: &str) -> String {
    format!("linear_refresh_token_{org}")
}

/// The connected workspaces by name, without tokens.
fn workspaces(accounts: &Accounts) -> Vec<Value> {
    let entry = accounts.provider("linear");
    let active = active(accounts);
    let all = entry.get("organizations").and_then(Value::as_object);
    let mut rows: Vec<_> = all.into_iter().flatten().collect();
    rows.retain(|(_, one)| one.is_object());
    let mut rows: Vec<Value> = rows
        .into_iter()
        .map(|(id, one)| {
            let mut row = one.clone();
            let key = text(one, "url_key").or_else(|| text(one, "name"));
            row["key"] = key.unwrap_or_else(|| id.clone()).into();
            row["active"] = (active.as_deref() == Some(id)).into();
            row["id"] = id.clone().into();
            row
        })
        .collect();
    rows.sort_by_key(|row| text(row, "name").or_else(|| text(row, "key")));
    rows
}

fn active(accounts: &Accounts) -> Option<String> {
    let entry = accounts.provider("linear");
    let only = || {
        let all = entry.get("organizations")?.as_object()?;
        all.keys().next().filter(|_| all.len() == 1).cloned()
    };
    field(&entry, "active_organization_id").or_else(only)
}

pub fn status(accounts: &Accounts) -> Value {
    let rows = workspaces(accounts);
    let current = active(accounts).filter(|org| accounts.secret(&access(org)).is_some());
    let row = current.and_then(|org| rows.iter().find(|row| row["id"] == *org));
    let Some(row) = row else {
        return signed_out_row("linear", "oauth");
    };
    let account = &row["account"];
    json!({
        "provider": "linear",
        "authenticated": true,
        "auth_type": "oauth",
        "login": text(account, "name").or_else(|| text(account, "email")),
        "email": account["email"],
        "site_name": row["name"],
        "expires_at": row["expires_at"],
        "scope": row["scopes"],
        "stored_at": row["stored_at"],
        "token_storage": "file",
        "workspace_count": rows.len(),
    })
}

fn logout(context: &Context) -> Result<Value, ClientError> {
    context.store.change(|accounts| {
        let had = status(accounts)["authenticated"] == true;
        let rows = workspaces(accounts);
        for org in rows.iter().filter_map(|row| row["id"].as_str()) {
            accounts.forget_secret(&access(org));
            accounts.forget_secret(&refresh(org));
        }
        accounts.forget_provider("linear");
        Ok(super::signed_out("linear", had))
    })
}

fn client_id() -> Result<String, ClientError> {
    // The public ID of Potpie's OAuth app, also for builds outside the release.
    let built_in = option_env!("LINEAR_CLIENT_ID")
        .filter(|id| !id.trim().is_empty())
        .unwrap_or("de23ba9b818dc7a352a837c734aca1d2");
    let id = setting("LINEAR_CLIENT_ID", Some(built_in));
    id.ok_or_else(|| {
        ClientError::validation(
            "linear_login_unavailable",
            "this build has no Linear client ID",
        )
        .next("set LINEAR_CLIENT_ID to the ID of a Linear OAuth app")
    })
}

async fn login(context: &Context, force: bool, add: bool) -> Result<Value, ClientError> {
    let accounts = context.store.load()?;
    if let Some(org) = active(&accounts).filter(|_| !force && !add) {
        // This replaces a token that has ended, if Linear lets it.
        if token(context, &org).await.is_ok() {
            let accounts = context.store.load()?;
            return Ok(json!({
                "ok": true,
                "already_connected": true,
                "provider": "linear",
                "workspaces": workspaces(&accounts),
                "hint": "Run with --add to connect another Linear workspace.",
            }));
        }
    }
    let client = client_id()?;
    let failed = |reason: String| denied("linear_oauth_failed", reason);
    let set = setting("POTPIE_CLI_OAUTH_REDIRECT_URI", None);
    let port = setting("POTPIE_CLI_OAUTH_CALLBACK_PORT", None);
    let is_default = set.is_none() && port.is_none();
    let mut redirect = Url::parse(set.as_deref().unwrap_or(REDIRECT))
        .ok()
        .filter(|url| url.scheme() == "http" && crate::hosts::is_loopback(url))
        .ok_or_else(|| {
            ClientError::validation(
                "linear_oauth_redirect_is_invalid",
                "POTPIE_CLI_OAUTH_REDIRECT_URI must be an http:// address of this machine",
            )
        })?;
    let first = port.and_then(|port| port.parse().ok()).or(redirect.port());
    let ports = first.into_iter().chain(is_default.then_some(SECOND_PORT));
    let host = redirect.host_str().unwrap_or("localhost").to_owned();
    let listened = listen(host.trim_matches(['[', ']']), ports).await;
    let (listener, port) =
        listened.map_err(|reason| denied("oauth_callback_failed_to_start", reason))?;
    let _ = redirect.set_port(Some(port));

    let secret = || uuid::Uuid::new_v4().simple().to_string();
    let (state, verifier) = (secret(), secret() + &secret());
    let scope = setting("LINEAR_OAUTH_SCOPE", None).unwrap_or_else(|| "read".to_owned());
    let page = Url::parse_with_params(
        AUTHORIZE,
        [
            ("client_id", client.as_str()),
            ("response_type", "code"),
            ("redirect_uri", redirect.as_str()),
            ("scope", &scope),
            ("state", &state),
            ("prompt", "consent"),
            ("code_challenge", &challenge(&verifier)),
            ("code_challenge_method", "S256"),
        ],
    );
    let page = page.map_err(|error| failed(error.to_string()))?;
    say(format!("Choose the Linear workspace at {page}"));
    crate::admin::open_browser(page.as_str());
    let path = redirect.path().to_owned();
    let answer = move |visit: Visit| receive(&visit, &path, &state);
    let returned = wait(listener, None, SIGN_IN_LIMIT, answer).await;
    let code = returned
        .ok_or_else(|| {
            denied(
                "oauth_callback_timed_out",
                "nobody signed in within 5 minutes",
            )
            .next("run 'potpie linear login' again")
        })?
        .map_err(failed)?;
    connect(context, &client, &code, &verifier, redirect.as_str())
        .await
        .map_err(|reason| denied("linear_token_exchange_failed", reason))?;
    let status = status(&context.store.load()?);
    Ok(json!({
        "ok": true,
        "provider": "linear",
        "path": context.path(),
        "login": status["login"],
        "email": status["email"],
        "organization": status["site_name"],
        "token_storage": "file",
        "auth_type": "oauth",
        "expires_at": status["expires_at"],
        "scope": status["scope"],
    }))
}

fn challenge(verifier: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(Sha256::digest(verifier))
}

/// Takes the code from the redirect that carries the state. Any other visit
/// leaves the sign-in open.
fn receive(visit: &Visit, path: &str, state: &str) -> (Reply, Option<Result<String, String>>) {
    let page = |status, title: &str| {
        let body =
            format!("<html><body><h1>{title}</h1><p>You can close this tab.</p></body></html>");
        Reply::new(status, "text/html; charset=utf-8", body)
    };
    let query: std::collections::HashMap<_, _> =
        url::form_urlencoded::parse(visit.query.as_bytes()).collect();
    let is_ours = query.get("state").is_some_and(|sent| sent == state);
    if visit.path != path || !is_ours {
        return (page(StatusCode::NOT_FOUND, "Not found"), None);
    }
    match (query.get("error"), query.get("code")) {
        (None, Some(code)) if !code.is_empty() => {
            let code = code.clone().into_owned();
            (page(StatusCode::OK, "Signed in"), Some(Ok(code)))
        }
        (error, _) => {
            let said = query.get("error_description").or(error);
            let said = said.map_or("Linear sent no code", |said| said.as_ref());
            let failed = page(StatusCode::OK, "The sign-in failed");
            (failed, Some(Err(crate::answer::printable(said))))
        }
    }
}

/// Asks for tokens, with a code or an older token.
async fn grant(context: &Context, form: &[(&str, &str)]) -> Result<Value, String> {
    let api = &context.services.linear_api;
    let request = context.http.post(format!("{api}/oauth/token")).form(form);
    let reply = context.send(request).await?;
    match reply.is_ok() && text(&reply.body, "access_token").is_some() {
        true => Ok(reply.body),
        false => Err(reply.said(&["error_description", "error"])),
    }
}

pub(super) async fn connect(
    context: &Context,
    client: &str,
    code: &str,
    verifier: &str,
    redirect: &str,
) -> Result<(), String> {
    let tokens = grant(
        context,
        &[
            ("grant_type", "authorization_code"),
            ("client_id", client),
            ("code", code),
            ("redirect_uri", redirect),
            ("code_verifier", verifier),
        ],
    )
    .await?;
    let access = text(&tokens, "access_token").unwrap_or_default();
    let viewer = query(context, &access, VIEWER, json!({})).await?;
    let viewer = &viewer["viewer"];
    let org =
        text(&viewer["organization"], "id").ok_or("Linear did not say which workspace this is")?;
    save(context, &org, &tokens, Some(viewer)).map_err(|error| error.message)
}

/// Stores the tokens of a workspace. With `viewer`, it becomes the active one.
fn save(
    context: &Context,
    org: &str,
    tokens: &Value,
    viewer: Option<&Value>,
) -> Result<(), ClientError> {
    let lasts = tokens["expires_in"].as_f64().unwrap_or(3600.0);
    context.store.change(|accounts| {
        let mut entry = accounts.provider("linear");
        let mut all = as_map(entry.remove("organizations").unwrap_or_default());
        let mut row = as_map(all.remove(org).unwrap_or_default());
        if viewer.is_none() && row.is_empty() {
            // Someone signed out while Linear made the token.
            return Err(denied("linear_fetch_failed", not_connected("linear")));
        }
        if let Some(token) = text(tokens, "access_token") {
            accounts.set_secret(&access(org), &token);
        }
        if let Some(token) = text(tokens, "refresh_token") {
            accounts.set_secret(&refresh(org), &token);
        }
        if let Some(viewer) = viewer {
            row.insert("id".to_owned(), org.into());
            row.insert("name".to_owned(), viewer["organization"]["name"].clone());
            row.insert(
                "url_key".to_owned(),
                viewer["organization"]["urlKey"].clone(),
            );
            row.insert("account".to_owned(), pick(viewer, &["id", "name", "email"]));
            entry.insert("active_organization_id".to_owned(), org.into());
        }
        if let Some(scopes) = text(tokens, "scope") {
            let scopes = scopes.split([',', ' ']).filter(|scope| !scope.is_empty());
            row.insert("scopes".to_owned(), scopes.collect());
        }
        row.insert("expires_at".to_owned(), (epoch() + lasts).into());
        row.insert("stored_at".to_owned(), epoch().into());
        all.insert(org.to_owned(), row.into());
        entry.insert("organizations".to_owned(), all.into());
        let now = now();
        entry
            .entry("created_at")
            .or_insert_with(|| now.clone().into());
        let fixed = json!({
            "provider": "linear",
            "provider_host": "linear.app",
            "auth_type": "oauth",
            "token_storage": "file",
            "token_type": text(tokens, "token_type").unwrap_or_else(|| "Bearer".to_owned()),
            "updated_at": now,
            "metadata": { "auth_flow": "pkce" },
        });
        entry.extend(as_map(fixed));
        accounts.set_provider("linear", entry);
        Ok(())
    })
}

/// A token of a workspace that is still good, replaced if it ends soon.
async fn token(context: &Context, org: &str) -> Result<String, String> {
    let accounts = context.store.load().map_err(|error| error.message)?;
    let token = accounts
        .secret(&access(org))
        .ok_or_else(|| not_connected("linear"))?;
    let rows = workspaces(&accounts);
    let row = rows.iter().find(|row| row["id"] == *org);
    if !has_ended(row.map(|row| &row["expires_at"]), MARGIN) {
        return Ok(token);
    }
    let old = accounts.secret(&refresh(org));
    let old = old.ok_or("the Linear session ended, and there is no token to renew it")?;
    let client = client_id().map_err(|error| error.message)?;
    let form = [
        ("grant_type", "refresh_token"),
        ("refresh_token", old.as_str()),
        ("client_id", &client),
    ];
    let tokens = grant(context, &form).await?;
    save(context, org, &tokens, None).map_err(|error| error.message)?;
    text(&tokens, "access_token").ok_or_else(|| not_connected("linear"))
}

async fn query(
    context: &Context,
    token: &str,
    query: &str,
    variables: Value,
) -> Result<Value, String> {
    let api = &context.services.linear_api;
    let request = context.http.post(format!("{api}/graphql"));
    let request = request.bearer_auth(token);
    let request = request.json(&json!({ "query": query, "variables": variables }));
    let reply = context.send(request).await?;
    if let Some(said) = text(&reply.body["errors"][0], "message") {
        return Err(said);
    }
    match reply.is_ok() && reply.body["data"].is_object() {
        true => Ok(reply.body["data"].clone()),
        false => Err(format!("Linear answered HTTP {}", reply.status)),
    }
}

pub async fn verify(context: &Context) -> Result<String, ClientError> {
    let failed = |reason: String| denied("linear_fetch_failed", reason);
    let org = active(&context.store.load()?).ok_or_else(|| failed(not_connected("linear")))?;
    let token = token(context, &org).await.map_err(failed)?;
    let answer = query(context, &token, VIEWER, json!({}))
        .await
        .map_err(failed)?;
    let viewer = &answer["viewer"];
    let name = text(viewer, "name").or_else(|| text(viewer, "email"));
    let org = text(&viewer["organization"], "name").unwrap_or_default();
    Ok(format!("ok ({} @ {org})", name.unwrap_or_default()))
}

fn same(row: &Value, wanted: &str) -> bool {
    let plain = |text: &str| text.trim().to_lowercase().replace('_', "-");
    let names = ["key", "name", "id"];
    let mut names = names.iter().filter_map(|name| row[*name].as_str());
    names.any(|name| plain(name) == plain(wanted))
}

async fn select(
    context: &Context,
    org: Option<String>,
    team: Option<String>,
    limit: u64,
) -> Result<Value, ClientError> {
    let failed = |reason: String| unread("linear_fetch_failed", reason);
    let asks = context.can_ask();
    if !asks && org.is_none() && team.is_none() {
        return Err(
            failed("only a person at a terminal can choose a workspace".to_owned())
                .next("run 'potpie linear select --org <workspace> --key <team>'"),
        );
    }
    let accounts = context.store.load()?;
    let rows = workspaces(&accounts);
    if rows.is_empty() {
        return Err(failed(not_connected("linear")).next("run 'potpie linear login'"));
    }
    let saved = accounts
        .provider("linear")
        .get("workspaces")
        .cloned()
        .unwrap_or_default();
    let workspace = match &org {
        Some(org) => {
            let found = rows.iter().find(|row| same(row, org)).cloned();
            found.ok_or_else(|| {
                failed(format!("the Linear workspace '{org}' is not connected"))
                    .next("run 'potpie linear login --add'")
            })?
        }
        None if asks && team.is_none() && rows.len() > 1 => {
            choose("Linear workspace", &rows, "key")?
        }
        None => {
            let current = rows.iter().find(|row| row["active"] == true);
            current.unwrap_or(&rows[0]).clone()
        }
    };
    let org = text(&workspace, "id").unwrap_or_default();
    let token = token(context, &org)
        .await
        .map_err(|reason| failed(reason).next("run 'potpie linear login --force'"))?;
    let teams = query(context, &token, TEAMS, json!({}))
        .await
        .map_err(failed)?;
    let own = &teams["viewer"]["organization"];
    if own["id"] != workspace["id"] {
        return Err(
            failed("the Linear token is of another workspace".to_owned())
                .next("run 'potpie linear login --add'"),
        );
    }
    let teams = own["teams"]["nodes"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    // A team that was chosen in another workspace says nothing here.
    let saved_team = text(&saved, "linear_team");
    let saved_team = saved_team.filter(|_| saved["linear_organization_id"] == *org && !asks);
    let team = match team.or(saved_team) {
        Some(team) => {
            let found = teams.iter().find(|row| same(row, &team)).cloned();
            found.ok_or_else(|| failed(format!("Linear has no team '{team}' in this workspace")))?
        }
        None if teams.is_empty() => {
            return Err(failed("this Linear workspace has no teams".to_owned()))
        }
        None if asks => choose("Linear team", &teams, "key")?,
        None => teams[0].clone(),
    };
    let variables = json!({ "teamId": team["id"], "first": limit });
    let issues = query(context, &token, ISSUES, variables)
        .await
        .map_err(failed)?;
    let issues = issues["issues"]["nodes"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let key = text(&team, "key").unwrap_or_default().to_uppercase();
    context.store.change(|accounts| {
        let mut entry = accounts.provider("linear");
        entry.insert("active_organization_id".to_owned(), org.clone().into());
        let chosen = json!({
            "linear_organization_id": org,
            "linear_organization_key": workspace["key"],
            "linear_team": key,
            "linear_team_id": team["id"],
        });
        entry.insert("workspaces".to_owned(), chosen);
        accounts.set_provider("linear", entry);
        Ok(())
    })?;
    Ok(json!({
        "ok": true,
        "provider": "linear",
        "product": "linear",
        "workspace_key": workspace["key"],
        "workspace_name": workspace["name"],
        "team_key": key,
        "team_name": team["name"],
        "items": issues.iter().map(issue).collect::<Vec<_>>(),
    }))
}

fn issue(row: &Value) -> Value {
    let team = match (text(&row["team"], "key"), text(&row["team"], "name")) {
        (Some(key), Some(name)) => Some(format!("{key} ({name})")),
        (key, name) => key.or(name),
    };
    json!({
        "id": row["id"],
        "identifier": row["identifier"],
        "title": row["title"],
        "summary": row["title"],
        "status": row["state"]["name"],
        "team": team,
        "assignee": row["assignee"]["name"],
        "priority": row["priority"],
        "created": row["createdAt"],
        "updated": row["updatedAt"],
        "url": row["url"],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_redirect_with_the_state_ends_a_sign_in() {
        let visit = |query: &str| Visit {
            method: hyper::Method::GET,
            path: "/callback".to_owned(),
            query: query.to_owned(),
            state: None,
            body: Default::default(),
        };
        let code = |query| receive(&visit(query), "/callback", "s1").1;
        assert_eq!(code("code=c%2F1&state=s1"), Some(Ok("c/1".to_owned())));
        assert_eq!(code("code=c&state=s2"), None);
        assert_eq!(code("code=c"), None);
        assert_eq!(code("error=access_denied"), None);
        let refused = code("error=access_denied&state=s1");
        assert_eq!(refused, Some(Err("access_denied".to_owned())));
        assert!(matches!(code("state=s1"), Some(Err(_))));
    }

    #[test]
    fn the_challenge_is_the_one_of_rfc_7636() {
        assert_eq!(
            challenge("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"),
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        );
    }
}
