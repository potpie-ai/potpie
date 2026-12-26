//! The accounts of the user: Potpie itself, and the services that `potpie`
//! reads on request. ACC-1 to ACC-5 in `spec/rust-port/interfaces.md` are the
//! rules.

mod atlassian;
mod callback;
mod gitbucket;
mod github;
mod gitlab;
mod linear;
mod potpie;
pub mod store;

use std::io::{IsTerminal, Write};
use std::path::Path;
use std::time::Duration;

use clap::Subcommand;
use potpie_core::protocol::{JsonMap, Timestamp};
use reqwest::{RequestBuilder, Url};
use serde_json::{json, Map, Value};

use crate::client::ClientError;
use crate::hosts::{is_loopback, Registry};

use atlassian::{AtlassianCmd, Product};
use gitbucket::GitbucketCmd;
use github::GithubCmd;
use gitlab::GitlabCmd;
use linear::LinearCmd;
use potpie::LoginArgs;
pub use store::{Accounts, Store};

const TIMEOUT: Duration = Duration::from_secs(30);
/// How long a sign-in in a browser may take.
const SIGN_IN_LIMIT: Duration = Duration::from_secs(300);

#[derive(Debug, Subcommand)]
pub enum AuthCmd {
    /// Show which services you are signed in to.
    Status {
        /// Ask each service whether it still accepts the account.
        #[arg(long)]
        verify: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum AccountCmd {
    /// Sign in to Potpie, in the browser or with an API key.
    Login(LoginArgs),
    /// Sign out of Potpie.
    Logout,
    /// The services that you are signed in to.
    Auth {
        #[command(subcommand)]
        action: AuthCmd,
    },
    /// Your account and repositories at GitHub.
    Github {
        #[command(subcommand)]
        action: GithubCmd,
    },
    /// Your accounts and projects at GitLab.
    Gitlab {
        #[command(subcommand)]
        action: GitlabCmd,
    },
    /// Your workspaces and issues at Linear.
    Linear {
        #[command(subcommand)]
        action: LinearCmd,
    },
    /// Your site and issues at Jira.
    Jira {
        #[command(subcommand)]
        action: AtlassianCmd,
    },
    /// Your site and pages at Confluence.
    Confluence {
        #[command(subcommand)]
        action: AtlassianCmd,
    },
    /// Your account and repositories at a GitBucket server.
    Gitbucket {
        #[command(subcommand)]
        action: GitbucketCmd,
    },
}

/// The addresses of the services. A test puts its own here.
#[derive(Clone)]
pub struct Services {
    github: String,
    github_api: String,
    linear_api: String,
    atlassian_api: String,
}

impl Default for Services {
    fn default() -> Self {
        Self {
            github: "https://github.com".to_owned(),
            github_api: "https://api.github.com".to_owned(),
            linear_api: "https://api.linear.app".to_owned(),
            atlassian_api: "https://api.atlassian.com".to_owned(),
        }
    }
}

/// Where a command finds the accounts and the services.
pub struct Context {
    pub store: Store,
    /// The hosts of the Potpie home, where a sign-in links its managed host.
    hosts: Registry,
    services: Services,
    http: reqwest::Client,
    /// Whether a program reads the answer.
    json: bool,
}

/// The answer of a service, whatever its status is.
struct Reply {
    status: u16,
    /// Null if the body is not JSON.
    body: Value,
    has_next: bool,
}

impl Reply {
    fn is_ok(&self) -> bool {
        (200..300).contains(&self.status)
    }

    /// What the service says about an error, under the first of `names`.
    fn said(&self, names: &[&str]) -> String {
        let said = names.iter().find_map(|name| text(&self.body, name));
        said.unwrap_or_else(|| format!("HTTP {}", self.status))
    }
}

impl Context {
    pub fn new(home: &Path, json: bool) -> Result<Self, ClientError> {
        let hosts = Registry::new(home);
        Self::with(Store::open(), Services::default(), hosts, json)
    }

    fn with(
        store: Store,
        services: Services,
        hosts: Registry,
        json: bool,
    ) -> Result<Self, ClientError> {
        // A redirect could take a token to an address that nobody checked.
        let http = reqwest::Client::builder()
            .timeout(TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(concat!("potpie/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|e| ClientError::unavailable("transport_error", e.to_string(), None))?;
        Ok(Self {
            store,
            hosts,
            services,
            http,
            json,
        })
    }

    /// Sends a request. The error never repeats the address, because one
    /// service wants its key there.
    async fn send(&self, request: RequestBuilder) -> Result<Reply, String> {
        let explain = |error: reqwest::Error| {
            let error = error.without_url();
            let mut reason = error.to_string();
            let mut cause = std::error::Error::source(&error);
            while let Some(one) = cause {
                reason = format!("{reason}: {one}");
                cause = one.source();
            }
            reason
        };
        let request = request.header("accept", "application/json");
        let response = request.send().await.map_err(explain)?;
        let status = response.status().as_u16();
        let links = response.headers().get_all("link").iter();
        let mut links = links.filter_map(|link| link.to_str().ok());
        let has_next = links.any(|link| link.contains("rel=\"next\""));
        let body = response.bytes().await.map_err(explain)?;
        Ok(Reply {
            status,
            body: serde_json::from_slice(&body).unwrap_or_default(),
            has_next,
        })
    }

    /// Whether a person can answer a question.
    fn can_ask(&self) -> bool {
        std::io::stdin().is_terminal()
    }

    fn path(&self) -> String {
        self.store.path().display().to_string()
    }
}

/// A sign-in failed, or there is none (exit 4).
fn denied(code: &str, message: impl Into<String>) -> ClientError {
    ClientError {
        next_action: None,
        ..ClientError::auth(code, message)
    }
}

/// A read failed (exit 2).
fn unread(code: &str, message: impl Into<String>) -> ClientError {
    ClientError::unavailable(code, message, None)
}

fn not_connected(service: &str) -> String {
    format!("{} is not connected", label(service))
}

fn label(service: &str) -> &'static str {
    match service {
        "github" => "GitHub",
        "gitlab" => "GitLab",
        "gitbucket" => "GitBucket",
        "linear" => "Linear",
        "jira" => "Jira",
        _ => "Confluence",
    }
}

/// A text field that is not empty.
fn text(value: &Value, name: &str) -> Option<String> {
    let text = value[name].as_str()?.trim();
    (!text.is_empty()).then(|| text.to_owned())
}

fn field(entry: &JsonMap, name: &str) -> Option<String> {
    let text = entry.get(name)?.as_str()?.trim();
    (!text.is_empty()).then(|| text.to_owned())
}

/// These fields of an object, with null for each that it does not have.
fn pick(value: &Value, names: &[&str]) -> Value {
    let fields = names
        .iter()
        .map(|name| ((*name).to_owned(), value[*name].clone()));
    Value::Object(fields.collect::<Map<_, _>>())
}

fn now() -> String {
    Timestamp::now().to_string().replace(' ', "T")
}

fn epoch() -> f64 {
    Timestamp::now().utc_micros() as f64 / 1e6
}

/// Whether a token has ended, or will within `margin` seconds.
fn has_ended(expires_at: Option<&Value>, margin: f64) -> bool {
    let ends = expires_at.and_then(Value::as_f64);
    ends.is_some_and(|ends| epoch() >= ends - margin)
}

/// The fields that every record of an account has.
fn record(service: &str, host: &str, auth_type: &str, flow: &str, prior: &JsonMap) -> JsonMap {
    let now = now();
    let created = field(prior, "created_at").unwrap_or_else(|| now.clone());
    let fields = json!({
        "provider": service,
        "provider_host": host,
        "auth_type": auth_type,
        "token_storage": "file",
        "stored_at": epoch(),
        "created_at": created,
        "updated_at": now,
        "metadata": { "auth_flow": flow },
    });
    let mut fields = as_map(fields);
    if let Some(choices) = prior.get("workspaces").filter(|one| one.is_object()) {
        fields.insert("workspaces".to_owned(), choices.clone());
    }
    fields
}

fn as_map(value: Value) -> JsonMap {
    match value {
        Value::Object(fields) => fields,
        _ => JsonMap::new(),
    }
}

/// An address to which a token may go: HTTPS, or this machine (ACC-2).
fn is_safe(url: &str) -> bool {
    Url::parse(url).is_ok_and(|url| url.scheme() == "https" || is_loopback(&url))
}

fn is_on(variable: &str) -> bool {
    let set = std::env::var(variable).unwrap_or_default();
    matches!(
        set.trim().to_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// A setting of the environment, or the one that this build was made with.
fn setting(variable: &str, built_in: Option<&str>) -> Option<String> {
    let set = std::env::var(variable).ok();
    let set = set.or_else(|| built_in.map(str::to_owned))?;
    let set = set.trim();
    (!set.is_empty()).then(|| set.to_owned())
}

/// Tells a person something. Stdout is for the answer.
fn say(line: impl std::fmt::Display) {
    eprintln!("{line}");
}

fn cancelled() -> ClientError {
    ClientError::validation("cancelled", "Nothing was entered.")
}

fn ask(question: &str, default: Option<&str>) -> Result<String, ClientError> {
    match default {
        Some(default) => eprint!("{question} [{default}]: "),
        None => eprint!("{question}: "),
    }
    let _ = std::io::stderr().flush();
    let mut line = String::new();
    let read = std::io::stdin().read_line(&mut line);
    let line = line.trim();
    match (read, line.is_empty(), default) {
        (Ok(1..), true, Some(default)) => Ok(default.to_owned()),
        (Ok(1..), false, _) => Ok(line.to_owned()),
        _ => Err(cancelled()),
    }
}

/// A token from a flag. `-` reads it from stdin, which keeps it out of the list
/// of processes.
fn given(token: &str) -> Result<String, ClientError> {
    let mut token = token.trim().to_owned();
    if token == "-" {
        token.clear();
        let read = std::io::Read::read_to_string(&mut std::io::stdin(), &mut token);
        read.map_err(|_| cancelled())?;
    }
    match token.trim() {
        "" => Err(ClientError::validation(
            "validation_error",
            "the token is empty",
        )),
        token => Ok(token.to_owned()),
    }
}

/// Asks for a token without showing it.
fn ask_secret(question: &str) -> Result<String, ClientError> {
    let typed = rpassword::prompt_password(format!("{question}: ")).map_err(|_| cancelled())?;
    match typed.trim() {
        "" => Err(cancelled()),
        typed => Ok(typed.to_owned()),
    }
}

/// Opens a page on which the user makes a token.
fn show_page(url: &str) {
    say(format!("Create a token at {url}"));
    crate::admin::open_browser(url);
}

/// Lets a person choose a row by its number.
fn choose(what: &str, rows: &[Value], name: &str) -> Result<Value, ClientError> {
    for (at, row) in rows.iter().enumerate() {
        let shown = |name: &str| crate::answer::printable(&text(row, name).unwrap_or_default());
        say(format!("  {}. {}  {}", at + 1, shown(name), shown("name")));
    }
    loop {
        let typed = ask(&format!("{what} number"), Some("1"))?;
        let at = typed.parse::<usize>().ok().and_then(|at| at.checked_sub(1));
        if let Some(row) = at.and_then(|at| rows.get(at)) {
            return Ok(row.clone());
        }
        say("Enter a number from the list.");
    }
}

/// What a sign-out reports. It succeeds without an account too.
fn signed_out(service: &str, had_account: bool) -> Value {
    let mut answer = json!({ "ok": true, "provider": service });
    if !had_account {
        answer["cleared_stale"] = true.into();
    }
    answer
}

pub async fn run(action: AccountCmd, home: &Path, json: bool) -> Result<Value, ClientError> {
    let context = &Context::new(home, json)?;
    match action {
        AccountCmd::Login(arguments) => potpie::login(context, arguments).await,
        AccountCmd::Logout => potpie::logout(context).await,
        AccountCmd::Auth {
            action: AuthCmd::Status { verify },
        } => status(context, verify).await,
        AccountCmd::Github { action } => github::run(context, action).await,
        AccountCmd::Gitlab { action } => gitlab::run(context, action).await,
        AccountCmd::Linear { action } => linear::run(context, action).await,
        AccountCmd::Jira { action } => atlassian::run(context, Product::Jira, action).await,
        AccountCmd::Confluence { action } => {
            atlassian::run(context, Product::Confluence, action).await
        }
        AccountCmd::Gitbucket { action } => gitbucket::run(context, action).await,
    }
}

async fn status(context: &Context, verify: bool) -> Result<Value, ClientError> {
    let accounts = context.store.load()?;
    let row = |mut row: Value| async move {
        if verify && row["authenticated"] == true {
            let checked = match row["provider"].as_str().unwrap_or_default() {
                "github" => github::verify(context).await,
                "linear" => linear::verify(context).await,
                "jira" => atlassian::verify(context, Product::Jira).await,
                "confluence" => atlassian::verify(context, Product::Confluence).await,
                "gitlab" => gitlab::verify(context).await,
                _ => gitbucket::verify(context).await,
            };
            row["verified"] = checked.is_ok().into();
            row["verify_message"] = checked.unwrap_or_else(|error| error.message).into();
        }
        row
    };
    let (github, linear, jira, confluence, gitlab, gitbucket) = tokio::join!(
        row(github::status(&accounts)),
        row(linear::status(&accounts)),
        row(atlassian::status(&accounts, Product::Jira)),
        row(atlassian::status(&accounts, Product::Confluence)),
        row(gitlab::status(&accounts)),
        row(gitbucket::status(&accounts)),
    );
    Ok(json!({ "integrations": [github, linear, jira, confluence, gitlab, gitbucket] }))
}

pub fn has_github(accounts: &Accounts) -> bool {
    github::status(accounts)["authenticated"] == true
}

/// The row of a service without an account.
fn signed_out_row(service: &str, auth_type: &str) -> Value {
    json!({ "provider": service, "authenticated": false, "auth_type": auth_type })
}

#[cfg(test)]
mod tests;
