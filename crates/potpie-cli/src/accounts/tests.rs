//! The sign-ins against a service on this machine.

use std::convert::Infallible;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use http_body_util::{BodyExt, Full};
use hyper::body::{Bytes, Incoming};
use hyper::{Request, Response};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};

use super::atlassian::AtlassianCmd;
use super::gitlab::GitlabCmd;
use super::linear::LinearCmd;
use super::*;

/// One request, as the service saw it.
#[derive(Clone, Debug)]
struct Seen {
    target: String,
    auth: String,
    body: String,
}

struct Fake {
    url: String,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl Fake {
    /// Answers with a status and a body for `METHOD /path?query`.
    async fn start(
        answer: impl Fn(&Seen) -> (u16, Value) + Send + Sync + 'static,
    ) -> (Self, Context, tempfile::TempDir) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (answer, log) = (Arc::new(answer), seen.clone());
        tokio::spawn(async move {
            loop {
                let (stream, _) = listener.accept().await.unwrap();
                let (answer, log) = (answer.clone(), log.clone());
                let service = hyper::service::service_fn(move |request: Request<Incoming>| {
                    let (answer, log) = (answer.clone(), log.clone());
                    async move {
                        let header = |name: &str| {
                            let value = request.headers().get(name);
                            value.map(|value| value.to_str().unwrap().to_owned())
                        };
                        let auth = header("authorization").or(header("private-token"));
                        let target = format!("{} {}", request.method(), request.uri());
                        let body = request.into_body().collect().await.unwrap().to_bytes();
                        let seen = Seen {
                            target,
                            auth: auth.unwrap_or_default(),
                            body: String::from_utf8(body.to_vec()).unwrap(),
                        };
                        let (status, body) = answer(&seen);
                        log.lock().unwrap().push(seen);
                        let response = Response::builder().status(status);
                        let body = Full::new(Bytes::from(body.to_string()));
                        Ok::<_, Infallible>(response.body(body).unwrap())
                    }
                });
                let server = hyper::server::conn::http1::Builder::new();
                tokio::spawn(server.serve_connection(TokioIo::new(stream), service));
            }
        });
        let services = Services {
            github: url.clone(),
            github_api: url.clone(),
            linear_api: url.clone(),
            atlassian_api: url.clone(),
        };
        let folder = tempfile::tempdir().unwrap();
        let store = Store::at(folder.path().join("potpie"));
        let hosts = Registry::new(folder.path());
        let context = Context::with(store, services, hosts, true).unwrap();
        (Self { url, seen }, context, folder)
    }

    fn seen(&self, target: &str) -> Vec<Seen> {
        let seen = self.seen.lock().unwrap();
        let found = seen.iter().filter(|one| one.target.contains(target));
        found.cloned().collect()
    }
}

#[tokio::test]
async fn github_waits_for_the_person_and_stores_a_token_that_it_checked() {
    let polls = Mutex::new(0);
    let (fake, context, _folder) = Fake::start(move |seen| match seen.target.as_str() {
        "POST /login/device/code" => (
            200,
            json!({ "device_code": "d1", "user_code": "AB-12", "expires_in": 9000, "interval": 1 }),
        ),
        "POST /login/oauth/access_token" => {
            let mut polls = polls.lock().unwrap();
            *polls += 1;
            match *polls {
                1 => (200, json!({ "error": "authorization_pending" })),
                2 => (200, json!({ "error": "slow_down" })),
                _ => (
                    200,
                    json!({ "access_token": "t1", "scope": "repo,read:org" }),
                ),
            }
        }
        "GET /user" => (
            200,
            json!({ "login": "ada", "id": 7, "name": "Ada", "email": null }),
        ),
        "GET /user/emails" => (
            200,
            json!([
                { "email": "old@x.dev", "primary": false, "verified": true },
                { "email": "ada@x.dev", "primary": true, "verified": true },
            ]),
        ),
        _ => (404, json!({})),
    })
    .await;
    github::sign_in(&context, "client", Duration::from_millis(1))
        .await
        .unwrap();
    assert_eq!(fake.seen("access_token").len(), 3);
    assert_eq!(fake.seen("GET /user")[0].auth, "Bearer t1");
    let accounts = context.store.load().unwrap();
    let row = github::status(&accounts);
    assert_eq!(
        (&row["login"], &row["email"]),
        (&json!("ada"), &json!("ada@x.dev"))
    );
    assert_eq!(row["scope"], json!(["repo", "read:org"]));
    // The file that says who is signed in never has the token.
    let metadata = std::fs::read_to_string(context.store.path()).unwrap();
    assert!(!metadata.contains("t1"));
    assert_eq!(github::verify(&context).await.unwrap(), "ok (ada)");
}

#[tokio::test]
async fn a_token_that_the_service_refuses_is_not_stored() {
    let (fake, context, _folder) = Fake::start(|seen| match seen.target.as_str() {
        "GET /api/v4/user" => (200, json!({ "id": 1, "username": "ada" })),
        _ => (403, json!({ "error": "insufficient_scope" })),
    })
    .await;
    let login = GitlabCmd::Login {
        force: false,
        instance: Some(format!("{}/", fake.url)),
        token: Some("glpat-1".to_owned()),
    };
    let error = gitlab::run(&context, login).await.unwrap_err();
    assert_eq!(
        (error.exit_code, &*error.code),
        (4, "gitlab_authentication_failed")
    );
    assert!(error.message.contains("read_api"), "{}", error.message);
    assert!(!context.store.path().exists());
}

#[tokio::test]
async fn gitlab_keeps_an_account_for_each_instance() {
    let (fake, context, _folder) = Fake::start(|seen| {
        let path = seen.target.split('?').next().unwrap();
        match path {
            "GET /api/v4/user" => (200, json!({ "id": 1, "username": "ada" })),
            "GET /api/v4/projects" => (200, json!([{ "id": 3, "path_with_namespace": "a/b" }])),
            "GET /api/v4/projects/a%2Fb/issues" => (200, json!([{ "iid": 5, "title": "Broken" }])),
            "GET /api/v4/projects/a%2Fb/merge_requests" => (200, json!([])),
            _ => (404, json!({})),
        }
    })
    .await;
    let old = json!({
        "active_instance_host": "gitlab.com",
        "instances": { "gitlab.com": { "instance_url": "https://gitlab.com" } },
    });
    let keep_old = |accounts: &mut Accounts| {
        accounts.set_secret("gitlab_pat_gitlab.com", "old");
        accounts.set_provider("gitlab", as_map(old.clone()));
        Ok(())
    };
    context.store.change(keep_old).unwrap();
    let login = GitlabCmd::Login {
        force: false,
        instance: Some(fake.url.clone()),
        token: Some("glpat-1".to_owned()),
    };
    let answer = gitlab::run(&context, login).await.unwrap();
    let host = fake.url.trim_start_matches("http://").to_owned();
    assert_eq!(answer["instance_host"], *host);
    let select = |project: Option<&str>| GitlabCmd::Select {
        instance: None,
        project: project.map(str::to_owned),
        limit: 10,
    };
    let chosen = gitlab::run(&context, select(Some("a/b"))).await.unwrap();
    assert_eq!(chosen["issues"][0]["title"], "Broken");
    // The token of one instance goes to no other.
    assert!(fake
        .seen("/api/v4/")
        .iter()
        .all(|one| one.auth == "glpat-1"));

    let logout = GitlabCmd::Logout {
        instance: Some(fake.url.clone()),
    };
    gitlab::run(&context, logout).await.unwrap();
    let accounts = context.store.load().unwrap();
    assert_eq!(gitlab::status(&accounts)["instance_host"], "gitlab.com");
    assert_eq!(accounts.secret(&format!("gitlab_pat_{host}")), None);
}

#[tokio::test]
async fn linear_replaces_a_token_before_it_ends() {
    let (fake, context, _folder) = Fake::start(|seen| match seen.target.as_str() {
        "POST /oauth/token" if seen.body.contains("authorization_code") => (
            200,
            // It ends within the margin, so the next use replaces it.
            json!({ "access_token": "a1", "refresh_token": "r1", "expires_in": 60, "scope": "read" }),
        ),
        "POST /oauth/token" => (
            200,
            json!({ "access_token": "a2", "refresh_token": "r2", "expires_in": 86400 }),
        ),
        _ if seen.body.contains("LinearTeams") || seen.body.contains("teams(") => (
            200,
            json!({ "data": { "viewer": { "organization": {
                "id": "o1", "teams": { "nodes": [{ "id": "t1", "key": "ENG", "name": "Eng" }] },
            } } } }),
        ),
        _ if seen.body.contains("TeamIssues") => (
            200,
            json!({ "data": { "issues": { "nodes": [{
                "id": "i1", "identifier": "ENG-1", "title": "Fix", "state": { "name": "Todo" },
                "team": { "key": "ENG", "name": "Eng" }, "assignee": null,
            }] } } }),
        ),
        _ => (
            200,
            json!({ "data": { "viewer": {
                "id": "u1", "name": "Ada", "email": "ada@x.dev",
                "organization": { "id": "o1", "name": "Acme", "urlKey": "acme" },
            } } }),
        ),
    })
    .await;
    std::env::set_var("LINEAR_CLIENT_ID", "client");
    linear::connect(
        &context,
        "client",
        "c1",
        "v1",
        "http://localhost:1/callback",
    )
    .await
    .unwrap();
    let select = LinearCmd::Select {
        org: Some("acme".to_owned()),
        key: Some("eng".to_owned()),
        limit: 5,
    };
    let answer = linear::run(&context, select).await.unwrap();
    assert_eq!(answer["items"][0]["team"], "ENG (Eng)");
    assert_eq!(answer["items"][0]["assignee"], Value::Null);
    let renewed = fake.seen("/oauth/token");
    assert!(renewed[1].body.contains("refresh_token=r1"), "{renewed:?}");
    assert_eq!(fake.seen("/graphql").last().unwrap().auth, "Bearer a2");
    let accounts = context.store.load().unwrap();
    assert_eq!(
        accounts.secret("linear_refresh_token_o1").as_deref(),
        Some("r2")
    );
    let row = linear::status(&accounts);
    assert_eq!(
        (&row["login"], &row["site_name"]),
        (&json!("Ada"), &json!("Acme"))
    );

    linear::run(&context, LinearCmd::Logout).await.unwrap();
    assert!(!context.store.path().exists());
}

#[tokio::test]
async fn atlassian_reads_through_the_gateway_when_the_site_refuses() {
    let (fake, context, _folder) = Fake::start(|seen| {
        let path = seen.target.split('?').next().unwrap();
        let is_bearer = seen.auth == "Bearer tok";
        match path {
            "GET /_edge/tenant_info" => (200, json!({ "cloudId": "c-1" })),
            // A token with scopes opens only the gateway, and only as a bearer.
            "GET /ex/jira/c-1/rest/api/3/project/search" if is_bearer => {
                (200, json!({ "values": [{ "key": "ENG", "name": "Eng" }] }))
            }
            "GET /ex/jira/c-1/rest/api/3/search/jql" if is_bearer => (
                200,
                json!({ "issues": [{ "key": "ENG-1", "fields": {
                    "summary": "Fix", "updated": "2026-01-02T03:04:05.000+0000",
                } }] }),
            ),
            _ => (401, json!({ "message": "no" })),
        }
    })
    .await;
    let product = Product::Jira;
    atlassian::connect(&context, product, "ada@x.dev", "tok", &fake.url)
        .await
        .unwrap();
    assert_eq!(
        context.store.load().unwrap().provider("jira")["token_style"],
        "bearer"
    );
    let select = |key: &str| AtlassianCmd::Select {
        key: Some(key.to_owned()),
        limit: 5,
    };
    let answer = atlassian::run(&context, product, select("eng"))
        .await
        .unwrap();
    assert_eq!(answer["workspace_name"], "Eng");
    assert_eq!(answer["items"][0]["updated"], "2026-01-02 03:04:05");
    // A key cannot change the query that it is part of.
    let error = atlassian::run(&context, product, select("A\" OR 1=1"))
        .await
        .unwrap_err();
    assert_eq!(error.exit_code, 1);
    // The other product has an account of its own.
    let accounts = context.store.load().unwrap();
    assert_eq!(
        atlassian::status(&accounts, Product::Confluence)["authenticated"],
        false
    );
}

#[tokio::test]
async fn a_key_stays_until_the_server_has_revoked_it() {
    let up = Arc::new(Mutex::new(false));
    let is_up = up.clone();
    let (fake, context, _folder) = Fake::start(move |_| match *is_up.lock().unwrap() {
        true => (200, json!({})),
        false => (500, json!({ "detail": "down" })),
    })
    .await;
    let login = LoginArgs {
        api_key: Some("sk-1".to_owned()),
        url: Some(fake.url.clone()),
        no_browser: false,
    };
    potpie::login(&context, login).await.unwrap();
    let error = potpie::logout(&context).await.unwrap_err();
    assert_eq!(error.exit_code, 4);
    let key = || context.store.load().unwrap().secret("potpie_api_key");
    assert_eq!(key().as_deref(), Some("sk-1"));
    *up.lock().unwrap() = true;
    potpie::logout(&context).await.unwrap();
    assert_eq!(key(), None);
}

/// ACC-5: a key is revoked where it was issued, and no old secret stays.
#[tokio::test]
async fn a_new_sign_in_replaces_all_of_the_last_one() {
    let answer = |_: &Seen| (200, json!({ "idToken": "id", "refreshToken": "fresh" }));
    let (first, context, _folder) = Fake::start(answer).await;
    let (second, _, _other) = Fake::start(answer).await;
    let sign_in = |key: &str, url: Option<&str>| {
        let (api_key, url) = (Some(key.to_owned()), url.map(str::to_owned));
        potpie::login(
            &context,
            LoginArgs {
                api_key,
                url,
                no_browser: false,
            },
        )
    };
    let secret = |name: &str| context.store.load().unwrap().secret(name);
    sign_in("sk-1", Some(&first.url)).await.unwrap();
    // Nothing says where this key is from. The last address is a guess.
    let refused = sign_in("sk-2", None).await.unwrap_err();
    assert_eq!(refused.code, "potpie_login_failed");
    assert_eq!(secret("potpie_api_key").as_deref(), Some("sk-1"));
    sign_in("sk-2", Some(&second.url)).await.unwrap();
    potpie::logout(&context).await.unwrap();
    assert!(first.seen.lock().unwrap().is_empty());
    assert_eq!(second.seen.lock().unwrap().len(), 1);
}

/// A terminal approved in the browser keeps the session, replaces the key of
/// the last sign-in, and ends the session where it was issued. A site whose
/// graph is off still signs in, and links no host.
#[tokio::test]
async fn a_device_sign_in_keeps_the_session_until_logout_ends_it() {
    let polls = Arc::new(Mutex::new(0));
    let count = polls.clone();
    let (fake, context, _folder) = Fake::start(move |seen| match seen.target.as_str() {
        "POST /api/v1/api-keys" | "DELETE /api/v1/api-keys" => (200, json!({})),
        "POST /api/cli/v1/device/authorize" => (
            200,
            json!({ "device_code": "dc-1", "user_code": "WDJB-MJHT", "interval": 1,
                    "verification_uri": "https://pie.example/device", "expires_in": 60 }),
        ),
        "POST /api/cli/v1/device/token" => {
            let mut polls = count.lock().unwrap();
            *polls += 1;
            match *polls {
                1 => (400, json!({ "error": "authorization_pending" })),
                _ => (
                    200,
                    json!({ "access_token": "pie_cli_1", "token_type": "Bearer", "expires_in": 3600,
                            "session": { "account": { "email": "priya@acme.test" },
                                         "workspace": { "name": "Acme" } } }),
                ),
            }
        }
        "POST /api/cli/v1/context-graph/v1/operations" => (
            503,
            json!({ "error": { "code": "context_graph.not_configured",
                               "message": "The context graph is not enabled on this deployment." } }),
        ),
        "POST /api/cli/v1/logout" => (200, json!({ "session_revoked": true })),
        _ => (404, json!({})),
    })
    .await;
    let url = Some(fake.url.clone());
    let key = LoginArgs {
        api_key: Some("sk-1".to_owned()),
        url: url.clone(),
        no_browser: false,
    };
    potpie::login(&context, key).await.unwrap();
    let device = LoginArgs {
        api_key: None,
        url,
        no_browser: true,
    };
    let answer = potpie::login(&context, device).await.unwrap();
    assert_eq!(answer["auth_type"], "cli_session");
    assert_eq!(answer["email"], "priya@acme.test");
    assert_eq!(answer["hosted"]["linked"], false);
    let reason = answer["hosted"]["reason"].as_str().unwrap();
    assert!(reason.contains("not enabled"), "{reason}");
    let secret = |name: &str| context.store.load().unwrap().secret(name);
    assert_eq!(secret("potpie_api_key"), None);
    assert_eq!(secret("potpie_cli_session").as_deref(), Some("pie_cli_1"));
    assert_eq!(*polls.lock().unwrap(), 2);

    potpie::logout(&context).await.unwrap();
    let seen = fake.seen.lock().unwrap().clone();
    let ended = seen
        .iter()
        .find(|seen| seen.target == "POST /api/cli/v1/logout");
    assert_eq!(
        ended.map(|seen| seen.auth.as_str()),
        Some("Bearer pie_cli_1")
    );
    // The key was replaced, not revoked: only its own server could.
    assert!(!seen.iter().any(|seen| seen.target.contains("api-keys")));
    assert!(context.store.load().unwrap() == Accounts::default());
}

#[tokio::test]
async fn a_callback_ends_with_the_first_visit_that_is_accepted() {
    use super::callback::{listen, wait, Reply};
    let (listener, port) = listen("127.0.0.1", [0]).await.unwrap();
    let limit = Duration::from_secs(10);
    let waiting = tokio::spawn(wait(listener, limit, |visit| {
        let accepted = (visit.path == "/yes").then(|| visit.query.clone());
        (
            Reply::new(hyper::StatusCode::OK, "text/plain", "seen"),
            accepted,
        )
    }));
    // A browser opens a connection ahead of time and may never use it.
    let _idle = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .unwrap();
    let get = |path: &str| reqwest::get(format!("http://127.0.0.1:{port}{path}"));
    assert_eq!(get("/no?a=1").await.unwrap().text().await.unwrap(), "seen");
    assert_eq!(get("/yes?a=2").await.unwrap().text().await.unwrap(), "seen");
    assert_eq!(waiting.await.unwrap().as_deref(), Some("a=2"));
}
