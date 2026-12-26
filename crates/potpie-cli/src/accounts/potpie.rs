//! `potpie login` and `logout`: the account at Potpie itself.

use std::time::Duration;

use clap::Args;
use hyper::{Method, StatusCode};
use reqwest::Url;
use serde_json::{json, Value};

use super::callback::{listen, wait, Reply, Visit};
use super::store::Accounts;
use super::{as_map, denied, field, is_safe, now, say, setting, text, Context, SIGN_IN_LIMIT};
use crate::client::ClientError;

const API_KEY: &str = "potpie_api_key";
const ID_TOKEN: &str = "potpie_firebase_id_token";
const REFRESH_TOKEN: &str = "potpie_firebase_refresh_token";
const FIREBASE_KEY: &str = "potpie_firebase_api_key";
/// Where a key was issued. Only that server can revoke it.
const API_BASE_URL: &str = "api_base_url";

#[derive(Debug, Args)]
pub struct LoginArgs {
    /// Store an API key (sk-…) and open no browser.
    #[arg(long, short = 'k')]
    pub api_key: Option<String>,
    /// The address of the Potpie API, only with --api-key.
    #[arg(long, short, requires = "api_key")]
    pub url: Option<String>,
}

pub async fn login(context: &Context, arguments: LoginArgs) -> Result<Value, ClientError> {
    match arguments.api_key {
        Some(key) => store_key(context, &key, arguments.url.as_deref()),
        None => browser_login(context).await,
    }
}

/// The API of the environment, or the one that this build was made for. There is
/// no other default, because a key must not go to a server that nobody chose.
fn default_api() -> Option<String> {
    setting("POTPIE_API_URL", option_env!("POTPIE_API_URL"))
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
    for name in [API_KEY, ID_TOKEN, REFRESH_TOKEN, FIREBASE_KEY] {
        accounts.forget_secret(name);
    }
    accounts.metadata.remove(API_BASE_URL);
    accounts.forget_provider("potpie");
}

fn entry(auth_type: &str) -> potpie_core::protocol::JsonMap {
    as_map(json!({ "auth_type": auth_type, "token_storage": "file", "created_at": now() }))
}

/// What the page of Potpie sends back after a sign-in.
pub(super) struct Grant {
    pub(super) token: String,
    pub(super) key: String,
}

async fn browser_login(context: &Context) -> Result<Value, ClientError> {
    let failed = |reason: String| denied("potpie_login_failed", reason);
    let site = setting("POTPIE_UI_URL", option_env!("POTPIE_UI_URL"));
    let site = site.ok_or_else(|| {
        failed("this build does not know the address of the Potpie site".into())
            .next("set POTPIE_UI_URL to that address, or use 'potpie login --api-key'")
    })?;
    let mut page = Url::parse(site.trim_end_matches('/'))
        .ok()
        .filter(|_| is_safe(&site))
        .ok_or_else(|| {
            failed("POTPIE_UI_URL must be an https:// address or this machine".into())
        })?;
    let number = |name, default| {
        let set = setting(name, None).map(|set| set.parse());
        set.unwrap_or(Ok(default))
            .map_err(|_| failed(format!("{name} must be a port")))
    };
    let first: u16 = number("POTPIE_CLI_CALLBACK_PORT_MIN", 9000)?;
    let last: u16 = number("POTPIE_CLI_CALLBACK_PORT_MAX", 9999)?;
    let limit = match setting("POTPIE_AUTH_TIMEOUT_SECONDS", None) {
        None => SIGN_IN_LIMIT,
        Some(set) => set
            .parse()
            .ok()
            .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
            .filter(|limit| !limit.is_zero())
            .ok_or_else(|| {
                failed("POTPIE_AUTH_TIMEOUT_SECONDS must be a positive number".into())
            })?,
    };
    let host = setting("POTPIE_CLI_CALLBACK_HOST", None);
    let host = host.unwrap_or_else(|| "localhost".to_owned());
    let (listener, port) = listen(&host, first..=last).await.map_err(failed)?;
    let state = uuid::Uuid::new_v4().simple().to_string();
    let path = format!("/{}", uuid::Uuid::new_v4().simple());
    let origin = page.origin().ascii_serialization();
    page.set_path(&format!("{}/sign-in", page.path().trim_end_matches('/')));
    page.query_pairs_mut()
        .append_pair("cli_callback", &format!("http://{host}:{port}{path}"))
        .append_pair("state", &state);
    say(format!("Sign in at {page}"));
    crate::admin::open_browser(page.as_str());
    let answer = move |visit: Visit| receive(&visit, &path, &state);
    let grant = wait(listener, Some(origin), limit, answer).await;
    let grant = grant.ok_or_else(|| {
        failed(format!(
            "nobody signed in within {} seconds",
            limit.as_secs()
        ))
        .next("run 'potpie login' again")
    })?;
    exchange(context, &grant).await.map_err(failed)?;
    Ok(json!({ "ok": true, "auth_type": "potpie", "token_storage": "file" }))
}

/// Takes the token from the page that knows the path and the state.
fn receive(visit: &Visit, path: &str, state: &str) -> (Reply, Option<Grant>) {
    let refuse = |status, reason: &str| {
        let body = json!({ "error": reason }).to_string();
        (Reply::new(status, "application/json", body), None)
    };
    if visit.path != path {
        return refuse(StatusCode::NOT_FOUND, "not found");
    }
    if visit.method == Method::OPTIONS {
        return (Reply::new(StatusCode::NO_CONTENT, "text/plain", ""), None);
    }
    if visit.method != Method::POST {
        return refuse(StatusCode::METHOD_NOT_ALLOWED, "use POST");
    }
    let body: Value = serde_json::from_slice(&visit.body).unwrap_or_default();
    let sent = visit.state.clone().or_else(|| text(&body, "state"));
    if sent.as_deref() != Some(state) {
        return refuse(StatusCode::BAD_REQUEST, "CLI callback state mismatch.");
    }
    let token = text(&body, "custom_token").filter(|token| token.split('.').count() == 3);
    match (token, text(&body, "firebase_api_key")) {
        (Some(token), Some(key)) => {
            let done = json!({ "ok": true }).to_string();
            let reply = Reply::new(StatusCode::OK, "application/json", done);
            (reply, Some(Grant { token, key }))
        }
        (None, _) => refuse(StatusCode::BAD_REQUEST, "the custom token is not valid"),
        _ => refuse(StatusCode::BAD_REQUEST, "the Firebase API key is missing"),
    }
}

pub(super) async fn exchange(context: &Context, grant: &Grant) -> Result<(), String> {
    let identity = &context.services.google_identity;
    let request = context
        .http
        .post(format!("{identity}/v1/accounts:signInWithCustomToken"))
        .query(&[("key", &grant.key)])
        .json(&json!({ "token": grant.token, "returnSecureToken": true }));
    let reply = context.send(request).await?;
    let tokens = text(&reply.body, "idToken").zip(text(&reply.body, "refreshToken"));
    let Some((id, refresh)) = tokens.filter(|_| reply.is_ok()) else {
        let said = text(&reply.body["error"], "message");
        let said = said.unwrap_or_else(|| format!("HTTP {}", reply.status));
        return Err(format!("the token exchange failed: {said}"));
    };
    let saved = context.store.change(|accounts| {
        forget(accounts);
        accounts.set_secret(REFRESH_TOKEN, &refresh);
        accounts.set_secret(FIREBASE_KEY, &grant.key);
        accounts.set_secret(ID_TOKEN, &id);
        accounts.set_provider("potpie", entry("potpie"));
        Ok(())
    });
    saved.map_err(|error| error.message)
}

/// Removes the account. An API key is revoked first, so that a failure leaves
/// the key here for another attempt.
pub async fn logout(context: &Context) -> Result<Value, ClientError> {
    let accounts = context.store.load()?;
    let is_key = field(&accounts.provider("potpie"), "auth_type").as_deref() == Some("api_key");
    if let Some(key) = accounts.secret(API_KEY).filter(|_| is_key) {
        // Older releases did not always store the address.
        let api = field(&accounts.metadata, API_BASE_URL).or_else(default_api);
        let api = api.ok_or_else(|| {
            denied("potpie_logout_failed", "the server of the key is not known")
                .next("set POTPIE_API_URL to the address of the Potpie API")
        })?;
        revoke(context, &api, &key)
            .await
            .map_err(|reason| denied("potpie_logout_failed", reason))?;
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_page_with_the_state_can_hand_over_a_token() {
        let body = |state: &str| {
            json!({ "state": state, "custom_token": "a.b.c", "firebase_api_key": "k" }).to_string()
        };
        let visit = |method, path: &str, header: Option<&str>, body: String| Visit {
            method,
            path: path.to_owned(),
            query: String::new(),
            state: header.map(str::to_owned),
            body: body.into(),
        };
        let accepts = |visit: Visit| {
            let (reply, grant) = receive(&visit, "/secret", "s1");
            (reply.status.as_u16(), grant.is_some())
        };
        assert_eq!(
            accepts(visit(Method::POST, "/secret", None, body("s1"))),
            (200, true)
        );
        assert_eq!(
            accepts(visit(Method::POST, "/secret", None, body("s2"))),
            (400, false)
        );
        // The header decides, whatever the body says.
        assert_eq!(
            accepts(visit(Method::POST, "/secret", Some("s2"), body("s1"))),
            (400, false)
        );
        assert_eq!(
            accepts(visit(Method::POST, "/other", None, body("s1"))),
            (404, false)
        );
        assert_eq!(
            accepts(visit(Method::GET, "/secret", None, body("s1"))),
            (405, false)
        );
        assert_eq!(
            accepts(visit(Method::OPTIONS, "/secret", None, String::new())),
            (204, false)
        );
        let short = json!({ "state": "s1", "custom_token": "a.b", "firebase_api_key": "k" });
        assert_eq!(
            accepts(visit(Method::POST, "/secret", None, short.to_string())),
            (400, false)
        );
    }
}
