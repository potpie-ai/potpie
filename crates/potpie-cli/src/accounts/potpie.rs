//! `potpie login` and `logout`: the account at Potpie itself.
//!
//! A sign-in in the browser approves this terminal with a device code
//! (RFC 8628). The session it returns also reaches the hosted graph, so the
//! sign-in links that graph as the managed host, and its pots appear next to
//! the local ones. It never changes which host commands use.

use std::time::{Duration, Instant};

use clap::Args;
use reqwest::Url;
use serde_json::{json, Value};

use super::store::Accounts;
use super::{as_map, denied, epoch, field, is_safe, now, say, setting, text, Context};
use crate::client::{ClientError, Remote};
use crate::hosts::{count_pots, ManagedHost};

const API_KEY: &str = "potpie_api_key";
const SESSION: &str = "potpie_cli_session";
/// Secrets of the browser sign-in of earlier releases. A new sign-in removes them.
const LEGACY: [&str; 3] = [
    "potpie_firebase_id_token",
    "potpie_firebase_refresh_token",
    "potpie_firebase_api_key",
];
/// Where a key or a session was issued. Only that server can revoke it.
const API_BASE_URL: &str = "api_base_url";
/// The hosted graph of a Potpie site, as a managed host. The client appends
/// `/v1/operations`.
const GRAPH_PATH: &str = "/api/cli/v1/context-graph";

#[derive(Debug, Args)]
pub struct LoginArgs {
    /// Store an API key (sk-…) and open no browser.
    #[arg(long, short = 'k')]
    pub api_key: Option<String>,
    /// The address of Potpie: its API with --api-key, its site otherwise.
    #[arg(long, short)]
    pub url: Option<String>,
    /// Print the address and the code to approve from another device, and
    /// open no browser.
    #[arg(long, conflicts_with = "api_key")]
    pub no_browser: bool,
}

pub async fn login(context: &Context, arguments: LoginArgs) -> Result<Value, ClientError> {
    let url = arguments.url.as_deref();
    match arguments.api_key {
        Some(key) => store_key(context, &key, url),
        None => device_login(context, url, arguments.no_browser).await,
    }
}

/// The API of the environment, or the one that this build was made for. There is
/// no other default, because a key must not go to a server that nobody chose.
fn default_api() -> Option<String> {
    setting("POTPIE_API_URL", option_env!("POTPIE_API_URL"))
}

/// The site where a person approves this terminal, chosen the same way.
fn default_site() -> Option<String> {
    setting("POTPIE_UI_URL", option_env!("POTPIE_UI_URL"))
}

fn store_key(context: &Context, key: &str, url: Option<&str>) -> Result<Value, ClientError> {
    let failed = |reason: &str| denied("potpie_login_failed", reason);
    let key = key.trim();
    if !key.starts_with("sk-") {
        return Err(failed("Potpie API key must start with sk-."));
    }
    let typed = url.map(str::trim).filter(|url| !url.is_empty());
    let Some(url) = typed.map(str::to_owned).or_else(default_api) else {
        return Err(
            failed("this build does not know which server the key is for")
                .next("add '--url' with the address of the Potpie API"),
        );
    };
    let url = url.trim_end_matches('/');
    if !is_safe(url) {
        return Err(failed(
            "the key can go only to an https:// address or to this machine",
        ));
    }
    context.hosts.unlink_login()?;
    context.store.change(|accounts| {
        forget(accounts);
        accounts.set_secret(API_KEY, key);
        accounts.set_provider("potpie", entry("api_key"));
        accounts
            .metadata
            .insert(API_BASE_URL.to_owned(), url.into());
        Ok(())
    })?;
    Ok(json!({
        "ok": true,
        "auth_type": "api_key",
        "token_storage": "file",
        "path": context.path(),
    }))
}

/// Removes what every kind of sign-in left, so that none outlives the next one.
fn forget(accounts: &mut Accounts) {
    for name in [API_KEY, SESSION].into_iter().chain(LEGACY) {
        accounts.forget_secret(name);
    }
    accounts.metadata.remove(API_BASE_URL);
    accounts.forget_provider("potpie");
}

fn entry(auth_type: &str) -> potpie_core::protocol::JsonMap {
    as_map(json!({ "auth_type": auth_type, "token_storage": "file", "created_at": now() }))
}

async fn device_login(
    context: &Context,
    url: Option<&str>,
    no_browser: bool,
) -> Result<Value, ClientError> {
    let failed = |reason: String| denied("potpie_login_failed", reason);
    let typed = url.map(str::trim).filter(|url| !url.is_empty());
    let site = typed.map(str::to_owned).or_else(default_site);
    let site = site.ok_or_else(|| {
        failed("this build does not know the address of Potpie".into())
            .next("add '--url' with the address of Potpie, or use 'potpie login --api-key'")
    })?;
    let site = site.trim_end_matches('/').to_owned();
    if Url::parse(&site).is_err() || !is_safe(&site) {
        return Err(failed(
            "the address of Potpie must be https:// or this machine".into(),
        ));
    }
    let start = context
        .http
        .post(format!("{site}/api/cli/v1/device/authorize"))
        .json(&json!({
            "client_name": "potpie-cli",
            "terminal_name": terminal_name(),
            "terminal_platform": format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
            "client_version": env!("CARGO_PKG_VERSION"),
        }));
    let reply = context.send(start).await.map_err(failed)?;
    let grant = &reply.body;
    let fields = ["device_code", "user_code", "verification_uri"].map(|name| text(grant, name));
    let ([Some(device_code), Some(user_code), Some(page)], true) = (fields, reply.is_ok()) else {
        return Err(failed(format!(
            "Potpie did not start the sign-in: {}",
            reply.said(&["error"])
        )));
    };
    let complete = text(grant, "verification_uri_complete").unwrap_or_else(|| page.clone());
    if !is_safe(&page) || !is_safe(&complete) {
        return Err(failed(
            "Potpie named a sign-in page that is not https://".into(),
        ));
    }
    say(format!("Open {page} and enter the code {user_code}"));
    if !no_browser {
        crate::admin::open_browser(&complete);
    }
    let lifetime = Duration::from_secs(grant["expires_in"].as_u64().unwrap_or(600));
    // RFC 8628 says five seconds when the server names no interval.
    let interval = Duration::from_secs(grant["interval"].as_u64().unwrap_or(5).max(1));
    let session = redeem(context, &site, &device_code, interval, lifetime).await?;
    let token =
        text(&session, "access_token").ok_or_else(|| failed("Potpie issued no session".into()))?;
    let account = &session["session"]["account"];
    let workspace = &session["session"]["workspace"];
    let expires_at = session["expires_in"]
        .as_f64()
        .map(|seconds| epoch() + seconds);
    context.store.change(|accounts| {
        forget(accounts);
        accounts.set_secret(SESSION, &token);
        let mut fields = entry("cli_session");
        fields.insert("email".to_owned(), account["email"].clone());
        fields.insert("workspace".to_owned(), workspace["name"].clone());
        fields.insert("expires_at".to_owned(), expires_at.into());
        accounts.set_provider("potpie", fields);
        accounts
            .metadata
            .insert(API_BASE_URL.to_owned(), site.clone().into());
        Ok(())
    })?;
    Ok(json!({
        "ok": true,
        "auth_type": "cli_session",
        "token_storage": "file",
        "email": account["email"],
        "workspace": workspace["name"],
        "expires_at": expires_at,
        "hosted": link(context, &site, &token).await?,
    }))
}

/// Waits for the person to approve or deny this terminal, and returns the
/// session that Potpie issues.
async fn redeem(
    context: &Context,
    site: &str,
    device_code: &str,
    mut interval: Duration,
    lifetime: Duration,
) -> Result<Value, ClientError> {
    let failed = |reason: String| denied("potpie_login_failed", reason);
    let again = "run 'potpie login' again";
    let ends = Instant::now() + lifetime;
    loop {
        tokio::time::sleep(interval).await;
        if Instant::now() >= ends {
            return Err(failed("nobody approved the code in time".into()).next(again));
        }
        let poll = context
            .http
            .post(format!("{site}/api/cli/v1/device/token"))
            .json(&json!({ "device_code": device_code }));
        let reply = context.send(poll).await.map_err(failed)?;
        if reply.is_ok() {
            return Ok(reply.body);
        }
        match text(&reply.body, "error").as_deref() {
            Some("authorization_pending") => {}
            Some("slow_down") => interval += Duration::from_secs(5),
            Some("access_denied") => {
                return Err(failed("the sign-in was denied or withdrawn".into()).next(again))
            }
            Some("expired_token") => {
                return Err(failed("nobody approved the code in time".into()).next(again))
            }
            _ => {
                return Err(failed(format!(
                    "Potpie refused the sign-in: {}",
                    reply.said(&["error"])
                )))
            }
        }
    }
}

/// Links the hosted graph of `site` as the managed host, once it has answered
/// with the session. A host set by hand stays, and so does the host that
/// commands use.
async fn link(context: &Context, site: &str, token: &str) -> Result<Value, ClientError> {
    let base = format!("{site}{GRAPH_PATH}");
    let not_linked = |reason: String, next: &str| json!({ "linked": false, "endpoint": base, "reason": reason, "next_action": next });
    if context.hosts.has_manual_host()? {
        return Ok(not_linked(
            "a managed host set with 'potpie host set' is kept".into(),
            "run 'potpie host clear' and then 'potpie login' to use your hosted pots instead",
        ));
    }
    let host = ManagedHost::new(&base, token, None)
        .map_err(|reason| denied("potpie_login_failed", reason))?;
    let host = ManagedHost {
        signed_in: true,
        ..host
    };
    let remote = Remote::new(host.clone())?;
    let pots = async {
        remote.check().await?;
        count_pots(remote).await
    };
    let pots = match pots.await {
        Ok(pots) => pots,
        Err(error) => return Ok(not_linked(error.message, "run 'potpie login' again later")),
    };
    if !context.hosts.link_login(&host)? {
        return Ok(not_linked(
            "a managed host was set by hand meanwhile, and it is kept".into(),
            "run 'potpie host clear' and then 'potpie login'",
        ));
    }
    let mut linked = json!({ "linked": true, "endpoint": base, "pots": pots });
    if let Some(shadow) = context.hosts.shadow() {
        linked["shadowed_by_env"] = shadow.into();
    }
    Ok(linked)
}

/// The name that the approval page shows for this terminal, at most 64
/// printable characters.
fn terminal_name() -> String {
    let name = std::env::var("HOSTNAME")
        .ok()
        .or_else(|| std::fs::read_to_string("/etc/hostname").ok())
        .or_else(|| std::env::var("COMPUTERNAME").ok())
        .unwrap_or_default();
    let name: String = name
        .trim()
        .chars()
        .filter(|c| !c.is_control())
        .take(64)
        .collect();
    match name.is_empty() {
        true => "terminal".to_owned(),
        false => name,
    }
}

/// Removes the account. A key or a session is revoked first, so that a failure
/// leaves it here for another attempt.
pub async fn logout(context: &Context) -> Result<Value, ClientError> {
    let accounts = context.store.load()?;
    let auth_type = field(&accounts.provider("potpie"), "auth_type");
    let failed = |reason| denied("potpie_logout_failed", reason);
    let unknown = || {
        failed("the server of the account is not known".to_owned())
            .next("set POTPIE_API_URL to the address of the Potpie API")
    };
    match (
        auth_type.as_deref(),
        accounts.secret(API_KEY),
        accounts.secret(SESSION),
    ) {
        (Some("api_key"), Some(key), _) => {
            // Older releases did not always store the address.
            let api = field(&accounts.metadata, API_BASE_URL).or_else(default_api);
            revoke(context, &api.ok_or_else(unknown)?, &key)
                .await
                .map_err(failed)?;
        }
        (Some("cli_session"), _, Some(session)) => {
            let site = field(&accounts.metadata, API_BASE_URL).ok_or_else(unknown)?;
            end_session(context, &site, &session)
                .await
                .map_err(failed)?;
        }
        _ => {}
    }
    context.hosts.unlink_login()?;
    context.store.change(|accounts| {
        forget(accounts);
        Ok(())
    })?;
    Ok(json!({ "ok": true }))
}

async fn revoke(context: &Context, api: &str, key: &str) -> Result<(), String> {
    if !is_safe(api) {
        return Err(format!("the key cannot go to {api}, which is not https://"));
    }
    let url = format!("{}/api/v1/api-keys", api.trim_end_matches('/'));
    let request = context.http.delete(url).header("X-API-Key", key);
    let reply = context.send(request).await;
    let reply = reply.map_err(|reason| format!("the server did not revoke the key: {reason}"))?;
    match reply.is_ok() || reply.status == 404 {
        true => Ok(()),
        false => Err(format!(
            "the server did not revoke the key: {}",
            reply.said(&["detail", "message"])
        )),
    }
}

/// Ends the session at the site that issued it. One that already ended there
/// is gone.
async fn end_session(context: &Context, site: &str, session: &str) -> Result<(), String> {
    if !is_safe(site) {
        return Err(format!(
            "the session cannot go to {site}, which is not https://"
        ));
    }
    let url = format!("{site}/api/cli/v1/logout");
    let reply = context
        .send(context.http.post(url).bearer_auth(session))
        .await;
    let reply = reply.map_err(|reason| format!("Potpie did not end the session: {reason}"))?;
    match reply.is_ok() || reply.status == 401 {
        true => Ok(()),
        false => Err(format!(
            "Potpie did not end the session: {}",
            reply.said(&["error"])
        )),
    }
}
