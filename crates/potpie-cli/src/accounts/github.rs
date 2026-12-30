//! `potpie github`: a sign-in with a code that the user types on GitHub.

use std::io::IsTerminal;
use std::time::{Duration, Instant};

use clap::Subcommand;
use potpie_cli::runtime::telemetry::events;
use serde_json::{json, Value};

use super::{as_map, denied, now, pick, say, setting, signed_out, text, unread};
use super::{Accounts, Context, Reply};
use crate::client::ClientError;

const SCOPES: &str = "repo read:org read:user user:email";
const TOKEN: &str = "github_token";
/// How long the code is on the screen before the browser covers it.
const TIME_TO_COPY: Duration = Duration::from_secs(10);

#[derive(Debug, Subcommand)]
pub enum GithubCmd {
    /// Sign in with a code that you type on github.com.
    Login,
    /// Remove the stored account.
    Logout,
    /// List your repositories.
    Repos,
}

pub async fn run(context: &Context, action: GithubCmd) -> Result<Value, ClientError> {
    match action {
        GithubCmd::Login => login(context).await,
        GithubCmd::Logout => context.store.change(|accounts| {
            let had = status(accounts)["authenticated"] == true;
            accounts.forget_secret(TOKEN);
            accounts.forget_provider("github");
            Ok(signed_out("github", had))
        }),
        GithubCmd::Repos => repositories(context).await,
    }
}

pub fn status(accounts: &Accounts) -> Value {
    let entry = accounts.provider("github");
    if entry.is_empty() || accounts.secret(TOKEN).is_none() {
        return super::signed_out_row("github", "oauth");
    }
    let account = entry.get("account").cloned().unwrap_or_default();
    json!({
        "provider": "github",
        "authenticated": true,
        "auth_type": "oauth",
        "login": account["login"],
        "email": account["email"],
        "scope": entry.get("scopes"),
        "stored_at": entry.get("updated_at").or(entry.get("created_at")),
        "token_storage": entry.get("token_storage"),
        "provider_host": entry.get("provider_host"),
    })
}

fn token(context: &Context) -> Result<String, ClientError> {
    let accounts = context.store.load()?;
    let known = !accounts.provider("github").is_empty();
    accounts.secret(TOKEN).filter(|_| known).ok_or_else(|| {
        denied("github_credentials_not_found", "GitHub is not connected")
            .next("run 'potpie github login'")
    })
}

pub async fn verify(context: &Context) -> Result<String, ClientError> {
    let account = account(context, &token(context)?).await;
    let account = account.map_err(|reason| denied("github_login_failed", reason))?;
    Ok(format!(
        "ok ({})",
        text(&account, "login").unwrap_or_default()
    ))
}

async fn login(context: &Context) -> Result<Value, ClientError> {
    let failed = |reason: String| denied("github_login_failed", reason);
    // The public ID of Potpie's OAuth app, also for builds outside the release.
    let built_in = option_env!("POTPIE_GITHUB_CLIENT_ID")
        .filter(|id| !id.trim().is_empty())
        .unwrap_or("Ov23liXci90M8lnH3FMg");
    let client = setting("POTPIE_GITHUB_CLIENT_ID", Some(built_in));
    let client = client.ok_or_else(|| {
        failed("this build has no GitHub client ID".to_owned())
            .next("set POTPIE_GITHUB_CLIENT_ID to the ID of a GitHub OAuth app")
    })?;
    sign_in(context, &client, Duration::from_secs(1))
        .await
        .map_err(failed)?;
    let accounts = context.store.load()?;
    Ok(json!({
        "ok": true,
        "provider": "github",
        "account": accounts.provider("github").get("account"),
        "path": context.path(),
    }))
}

/// Runs the device flow, and reports its stages as the Python release did.
/// `second` is shorter in a test.
pub(super) async fn sign_in(
    context: &Context,
    client: &str,
    second: Duration,
) -> Result<(), String> {
    let started = Instant::now();
    events::github("cli_onboarding_github_auth_started", json!({}));
    let mut stage = "started";
    let signed_in = run_device_flow(context, client, second, &mut stage).await;
    let duration = events::elapsed_ms(started);
    match &signed_in {
        Ok(()) => events::github(
            "cli_onboarding_github_auth_completed",
            json!({ "duration_ms": duration }),
        ),
        Err(_) => events::github(
            "cli_onboarding_github_auth_failed",
            json!({
                "duration_ms": duration,
                "failure_stage": stage,
                "failure_kind": "github_login_failed",
            }),
        ),
    }
    signed_in
}

async fn run_device_flow(
    context: &Context,
    client: &str,
    second: Duration,
    stage: &mut &'static str,
) -> Result<(), String> {
    let site = &context.services.github;
    let request = context.http.post(format!("{site}/login/device/code"));
    let request = request.form(&[("client_id", client), ("scope", SCOPES)]);
    *stage = "device_code";
    let asked = Instant::now();
    let code = context.send(request).await?;
    let (Some(device), Some(typed)) = (
        text(&code.body, "device_code").filter(|_| code.is_ok()),
        text(&code.body, "user_code"),
    ) else {
        return Err(said(&code));
    };
    let duration = events::elapsed_ms(asked);
    events::github(
        "cli_onboarding_github_device_code_requested",
        json!({ "duration_ms": duration }),
    );
    // GitHub names its own page. Another one could ask for more than a code.
    let page = format!("{site}/login/device");
    say(format!("Type this code at {page}: {typed}"));
    if std::io::stdin().is_terminal() && !context.json {
        say("Press Enter to open the page now, or wait 10 seconds.");
        let shown = Instant::now();
        wait_for_enter(TIME_TO_COPY).await;
        let opened = crate::admin::open_browser(&page);
        events::github(
            "cli_onboarding_github_browser_open_attempted",
            json!({ "duration_ms": events::elapsed_ms(shown), "browser_opened": opened }),
        );
    }
    *stage = "token_poll";
    events::github("cli_onboarding_github_token_poll_started", json!({}));
    let polled = Instant::now();
    let lasts = code.body["expires_in"].as_u64().unwrap_or(900);
    let ends = Instant::now() + second * u32::try_from(lasts).unwrap_or(900);
    let mut pause = second * code.body["interval"].as_u64().unwrap_or(5).clamp(1, 60) as u32;
    let granted = loop {
        tokio::time::sleep(pause).await;
        if Instant::now() >= ends {
            return Err("the code expired before you typed it".to_owned());
        }
        let request = context
            .http
            .post(format!("{site}/login/oauth/access_token"));
        let request = request.form(&[
            ("client_id", client),
            ("device_code", &device),
            ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
        ]);
        let reply = context.send(request).await?;
        if let Some(token) = text(&reply.body, "access_token").filter(|_| reply.is_ok()) {
            break (token, reply.body);
        }
        match reply.body["error"].as_str() {
            Some("authorization_pending") => {}
            Some("slow_down") => pause += second * 5,
            Some("expired_token") => return Err("the code expired before you typed it".to_owned()),
            Some("access_denied") => return Err("the authorization was denied".to_owned()),
            _ => return Err(said(&reply)),
        }
    };
    let (token, grant) = granted;
    let duration = events::elapsed_ms(polled);
    events::github(
        "cli_onboarding_github_token_poll_completed",
        json!({ "duration_ms": duration }),
    );
    *stage = "account_verified";
    let verified = Instant::now();
    let account = account(context, &token).await?;
    let duration = events::elapsed_ms(verified);
    events::github(
        "cli_onboarding_github_account_verified",
        json!({ "duration_ms": duration }),
    );
    *stage = "credentials_stored";
    let stored = Instant::now();
    let scopes = text(&grant, "scope").unwrap_or_else(|| SCOPES.to_owned());
    let scopes: Vec<_> = scopes
        .split([',', ' '])
        .filter(|one| !one.is_empty())
        .collect();
    let now = now();
    let entry = as_map(json!({
        "provider": "github",
        "provider_host": "github.com",
        "token_type": text(&grant, "token_type").unwrap_or_else(|| "bearer".to_owned()),
        "scopes": scopes,
        "account": account,
        "created_at": now,
        "updated_at": now,
        "expires_at": null,
        "metadata": { "auth_flow": "device", "verification_uri": page },
        "token_storage": "file",
    }));
    let saved = context.store.change(|accounts| {
        accounts.set_secret(TOKEN, &token);
        accounts.set_provider("github", entry);
        Ok(())
    });
    saved.map_err(|error| error.message)?;
    let duration = events::elapsed_ms(stored);
    events::github(
        "cli_onboarding_github_credentials_stored",
        json!({ "duration_ms": duration }),
    );
    Ok(())
}

fn said(reply: &Reply) -> String {
    reply.said(&["error_description", "error", "message"])
}

/// Waits for a line on a thread that nobody joins, because a read of the
/// terminal cannot be stopped. Nothing else in this command reads it.
async fn wait_for_enter(limit: Duration) {
    let (sender, receiver) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || {
        let _ = std::io::stdin().read_line(&mut String::new());
        let _ = sender.send(());
    });
    let _ = tokio::time::timeout(limit, receiver).await;
}

async fn account(context: &Context, token: &str) -> Result<Value, String> {
    let api = &context.services.github_api;
    let get = |path: &str| context.http.get(format!("{api}/{path}")).bearer_auth(token);
    let user = context.send(get("user")).await?;
    if !user.is_ok() {
        return Err(said(&user));
    }
    let mut account = pick(&user.body, &["login", "id", "name", "email"]);
    if text(&account, "login").is_none() || !account["id"].is_i64() {
        return Err("GitHub sent an account without a login or an ID".to_owned());
    }
    if account["email"].is_null() {
        let emails = context.send(get("user/emails")).await?;
        if !emails.is_ok() {
            return Err(said(&emails));
        }
        let emails = emails.body.as_array().cloned().unwrap_or_default();
        let mut emails = emails.into_iter();
        let main = emails.find(|one| one["primary"] == true && one["verified"] == true);
        account["email"] = main.map(|one| one["email"].clone()).unwrap_or_default();
    }
    Ok(account)
}

async fn repositories(context: &Context) -> Result<Value, ClientError> {
    let token = token(context)?;
    let failed = |reason: String| unread("github_repository_listing_failed", reason);
    let api = &context.services.github_api;
    let mut repositories = Vec::new();
    for page in 1.. {
        let request = context.http.get(format!("{api}/user/repos"));
        let request = request.bearer_auth(&token).query(&[
            ("affiliation", "owner"),
            ("per_page", "100"),
            ("page", &page.to_string()),
            ("sort", "updated"),
            ("direction", "desc"),
        ]);
        let reply = context.send(request).await.map_err(failed)?;
        let Some(rows) = reply.body.as_array().filter(|_| reply.is_ok()) else {
            return Err(failed(said(&reply)));
        };
        repositories.extend(rows.iter().map(|row| {
            let mut kept = pick(
                row,
                &[
                    "id",
                    "name",
                    "full_name",
                    "private",
                    "html_url",
                    "default_branch",
                    "updated_at",
                ],
            );
            kept["private"] = (row["private"] == true).into();
            kept
        }));
        if !reply.has_next || rows.is_empty() {
            break;
        }
    }
    Ok(json!({
        "ok": true,
        "provider": "github",
        "count": repositories.len(),
        "repos": repositories,
    }))
}
