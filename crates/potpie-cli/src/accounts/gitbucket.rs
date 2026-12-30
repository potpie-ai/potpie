//! `potpie gitbucket`: a personal access token for one server.

use clap::Subcommand;
use reqwest::Url;
use serde_json::{json, Value};

use super::{ask, ask_secret, denied, is_on, is_safe, not_connected, pick, record};
use super::{setting, show_page, signed_out, signed_out_row, text, unread, Accounts, Context};
use crate::client::ClientError;
use crate::documents::limit;

const TOKEN: &str = "gitbucket_token";

#[derive(Debug, Subcommand)]
pub enum GitbucketCmd {
    /// Connect a server with a personal access token.
    Login {
        /// Sign in again, although a server is connected.
        #[arg(long)]
        force: bool,
        /// The address of the server, such as <https://git.company.com/gitbucket>.
        #[arg(long)]
        host: Option<String>,
        /// The token, or `-` to read it from stdin. GITBUCKET_TOKEN and
        /// POTPIE_GITBUCKET_TOKEN can hold it too.
        #[arg(long)]
        token: Option<String>,
    },
    /// Remove the stored account.
    Logout,
    /// List the repositories that you can read.
    Repos {
        #[arg(long, short = 'n', default_value_t = 30, value_parser = limit(100))]
        limit: u64,
    },
}

pub async fn run(context: &Context, action: GitbucketCmd) -> Result<Value, ClientError> {
    match action {
        GitbucketCmd::Login { force, host, token } => login(context, force, host, token).await,
        GitbucketCmd::Logout => context.store.change(|accounts| {
            let had = connection(accounts).is_some();
            accounts.forget_secret(TOKEN);
            accounts.forget_provider("gitbucket");
            Ok(signed_out("gitbucket", had))
        }),
        GitbucketCmd::Repos { limit } => repositories(context, limit).await,
    }
}

fn connection(accounts: &Accounts) -> Option<(String, String)> {
    let host = super::field(&accounts.provider("gitbucket"), "host_url")?;
    Some((host, accounts.secret(TOKEN)?))
}

pub fn status(accounts: &Accounts) -> Value {
    let Some((host, _)) = connection(accounts) else {
        return signed_out_row("gitbucket", "personal_access_token");
    };
    let entry = Value::Object(accounts.provider("gitbucket"));
    json!({
        "provider": "gitbucket",
        "authenticated": true,
        "auth_type": "personal_access_token",
        "login": entry["account"]["login"],
        "email": entry["account"]["email"],
        "host_url": host,
        "stored_at": entry["stored_at"],
        "token_storage": "file",
    })
}

/// The address of a server, without what can follow it.
fn server(typed: &str) -> Result<String, String> {
    let typed = typed.trim();
    let full = match typed.contains("://") {
        true => typed.to_owned(),
        false => format!("https://{typed}"),
    };
    let url = Url::parse(&full)
        .ok()
        .filter(|url| matches!(url.scheme(), "http" | "https") && url.host_str().is_some());
    let mut url = url.ok_or("use a full address, such as https://git.company.com/gitbucket")?;
    let _ = (url.set_username(""), url.set_password(None));
    url.set_query(None);
    url.set_fragment(None);
    let allows = [
        "POTPIE_GITBUCKET_ALLOW_INSECURE_HTTP",
        "GITBUCKET_ALLOW_INSECURE_HTTP",
    ];
    if !is_safe(url.as_str()) && !allows.into_iter().any(is_on) {
        return Err(
            "GitBucket over plain HTTP is only allowed for localhost. Use https:// or \
             set POTPIE_GITBUCKET_ALLOW_INSECURE_HTTP=1 for development."
                .to_owned(),
        );
    }
    Ok(url.as_str().trim_end_matches('/').to_owned())
}

async fn get(context: &Context, host: &str, token: &str, path: &str) -> Result<Value, String> {
    // The environment can have changed since the sign-in.
    let host = server(host)?;
    let request = context.http.get(format!("{host}/api/v3/{path}"));
    let request = request.header("authorization", format!("token {token}"));
    let reply = context.send(request).await;
    let reply = reply.map_err(|reason| format!("cannot reach {host}: {reason}"))?;
    match reply.status {
        200 | 201 if !reply.body.is_null() => Ok(reply.body),
        401 => Err("GitBucket does not accept the token".to_owned()),
        404 => Err(format!(
            "{host} has no GitBucket API; an address below a path needs the whole path"
        )),
        status => Err(format!("{host} answered HTTP {status}")),
    }
}

async fn account(context: &Context, host: &str, token: &str) -> Result<Value, String> {
    let user = get(context, host, token, "user").await?;
    match text(&user, "login") {
        Some(_) => Ok(pick(&user, &["login", "email"])),
        None => Err(format!("{host} is not GitBucket")),
    }
}

pub async fn verify(context: &Context) -> Result<String, ClientError> {
    let failed = |reason: String| denied("gitbucket_authentication_failed", reason);
    let known = connection(&context.store.load()?);
    let (host, token) = known.ok_or_else(|| failed(not_connected("gitbucket")))?;
    let account = account(context, &host, &token).await.map_err(failed)?;
    let login = text(&account, "login").unwrap_or_default();
    Ok(format!("ok ({login} @ {host})"))
}

async fn login(
    context: &Context,
    force: bool,
    host: Option<String>,
    token: Option<String>,
) -> Result<Value, ClientError> {
    let accounts = context.store.load()?;
    if let Some((host, _)) = connection(&accounts).filter(|_| !force) {
        return Ok(json!({
            "ok": true,
            "already_connected": true,
            "provider": "gitbucket",
            "host_url": host,
            "login": status(&accounts)["login"],
        }));
    }
    let failed = |reason: String| denied("gitbucket_authentication_failed", reason);
    let token = token.or_else(|| {
        let names = ["GITBUCKET_TOKEN", "POTPIE_GITBUCKET_TOKEN"];
        names.into_iter().find_map(|name| setting(name, None))
    });
    let asks = context.can_ask();
    let (typed, token) = match (host, token) {
        // A pipe can hold the token.
        (Some(host), None) if !asks => (host, Some("-".to_owned())),
        (Some(host), token) => (host, token),
        (None, token) if asks => (ask("GitBucket address", None)?, token),
        (None, _) => {
            return Err(ClientError::validation(
                "gitbucket_authentication_requires_credentials",
                "Pass --host, and the token in GITBUCKET_TOKEN or on stdin, or run it in a \
                 terminal.",
            ))
        }
    };
    let host = server(&typed).map_err(failed)?;
    let token = match token {
        Some(token) => super::given(&token)?,
        None => {
            let user = ask("GitBucket user name", None)?;
            let user: String = url::form_urlencoded::byte_serialize(user.as_bytes()).collect();
            show_page(&format!("{host}/{user}/_application"));
            ask_secret("Personal access token")?
        }
    };
    let account = account(context, &host, &token).await.map_err(failed)?;
    let answer = json!({
        "ok": true,
        "provider": "gitbucket",
        "host_url": host,
        "login": account["login"],
        "email": account["email"],
        "path": context.path(),
        "token_storage": "file",
    });
    context.store.change(|accounts| {
        let kind = "personal_access_token";
        let prior = accounts.provider("gitbucket");
        let mut entry = record("gitbucket", &host, kind, kind, &prior);
        entry.insert("host_url".to_owned(), host.clone().into());
        entry.insert("account".to_owned(), account);
        accounts.set_secret(TOKEN, &token);
        accounts.set_provider("gitbucket", entry);
        Ok(())
    })?;
    Ok(answer)
}

async fn repositories(context: &Context, limit: u64) -> Result<Value, ClientError> {
    let failed = |reason: String| unread("gitbucket_repository_listing_failed", reason);
    let known = connection(&context.store.load()?);
    let (host, token) = known
        .ok_or_else(|| failed(not_connected("gitbucket")).next("run 'potpie gitbucket login'"))?;
    let path = format!("user/repos?per_page={limit}");
    let rows = get(context, &host, &token, &path).await.map_err(failed)?;
    let rows = rows
        .as_array()
        .ok_or_else(|| failed(format!("{host} is not GitBucket")))?;
    let rows = rows.iter().map(|row| {
        let names = [
            "full_name",
            "name",
            "description",
            "default_branch",
            "html_url",
            "clone_url",
        ];
        let mut kept = pick(row, &names);
        kept["owner"] = row["owner"]["login"].clone();
        kept["private"] = (row["private"] == true).into();
        kept
    });
    let rows: Vec<_> = rows.collect();
    Ok(json!({ "ok": true, "provider": "gitbucket", "count": rows.len(), "repos": rows }))
}
