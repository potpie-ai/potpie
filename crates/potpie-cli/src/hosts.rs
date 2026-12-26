//! Which hosts this CLI knows, and which one a command talks to
//! (HOST-1 to HOST-6 in `spec/rust-port/interfaces.md`).
//!
//! `cli_hosts.json` in the home is shared with the Python release. It can hold
//! the only copy of a key, so nothing here writes over a file it cannot read.

use std::path::{Path, PathBuf};

use potpie_cli::runtime::config::atomic_write_file;
use potpie_core::protocol::JsonMap;
use reqwest::Url;
use serde_json::{json, Value};

use crate::client::{Client, ClientError, Remote};

const REGISTRY_FILE: &str = "cli_hosts.json";
pub const URL_ENV: &str = "POTPIE_MANAGED_URL";
const TOKEN_ENV: &str = "POTPIE_MANAGED_TOKEN";
const INSECURE_ENV: &str = "POTPIE_ALLOW_INSECURE_HOST";
/// `managed_source` of a host that `potpie login` linked. A host without it
/// was set by hand, and a sign-in never replaces it.
const LOGIN_SOURCE: &str = "login";
const MANAGED_FIELDS: [&str; 4] = [
    "managed_url",
    "managed_token",
    "managed_allow_insecure_host",
    "managed_source",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Origin {
    Local,
    Managed,
}

impl Origin {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Managed => "managed",
        }
    }

    fn parse(text: &str) -> Option<Self> {
        [Self::Local, Self::Managed]
            .into_iter()
            .find(|origin| origin.as_str() == text)
    }
}

/// Splits `managed:api` into its host and pot. A pot name may contain a colon,
/// so only the name of a host counts as a prefix.
pub fn split_ref(pot: &str) -> (Option<Origin>, &str) {
    match pot.split_once(':') {
        Some((prefix, rest)) if !rest.is_empty() => match Origin::parse(prefix) {
            Some(origin) => (Some(origin), rest),
            None => (None, pot),
        },
        _ => (None, pot),
    }
}

/// An address and a key that may be used together.
#[derive(Clone, PartialEq, Eq)]
pub struct ManagedHost {
    pub base_url: String,
    pub token: String,
    /// The `host[:port]` for which the user accepted plain HTTP.
    pub allow_insecure_host: Option<String>,
    /// Whether `potpie login` linked it, so that a refused key means signing in
    /// again.
    pub signed_in: bool,
}

/// The key must not reach a log or a test failure.
impl std::fmt::Debug for ManagedHost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ManagedHost")
            .field("base_url", &self.base_url)
            .field("allow_insecure_host", &self.allow_insecure_host)
            .field("signed_in", &self.signed_in)
            .finish_non_exhaustive()
    }
}

impl ManagedHost {
    /// Accepts an address and a key only if the key can be sent there safely.
    pub fn new(url: &str, token: &str, opt_in: Option<&str>) -> Result<Self, String> {
        let base_url = check_url(url, opt_in)?;
        let token = token.trim().to_owned();
        let parsed = Url::parse(&base_url).map_err(|e| e.to_string())?;
        if token.is_empty() && !is_loopback(&parsed) {
            return Err(format!(
                "the managed host {base_url} has no token, and an empty token is accepted only \
                 for a loopback host"
            ));
        }
        Ok(Self {
            allow_insecure_host: insecure_key(&parsed),
            base_url,
            token,
            signed_in: false,
        })
    }

    pub fn operations_url(&self) -> String {
        format!("{}/v1/operations", self.base_url)
    }

    /// The name of the host in messages.
    pub fn label(&self) -> String {
        let address = self.base_url.split_once("://");
        format!("Managed ({})", address.map_or("", |(_, rest)| rest))
    }

    /// Says on stderr that the key travels unencrypted. Stdout is for JSON.
    pub fn warn_if_insecure(&self) {
        if self.allow_insecure_host.is_some() {
            eprintln!(
                "warning: {} is reached over plain http (insecure opt-in); its API key is sent \
                 unencrypted",
                self.base_url
            );
        }
    }
}

pub fn is_loopback(url: &Url) -> bool {
    match url.host() {
        Some(url::Host::Domain(name)) => name == "localhost",
        Some(url::Host::Ipv4(address)) => address.is_loopback(),
        Some(url::Host::Ipv6(address)) => address.is_loopback(),
        None => false,
    }
}

fn host_port(url: &Url) -> String {
    let host = url.host_str().unwrap_or_default();
    match url.port() {
        Some(port) => format!("{host}:{port}"),
        None => host.to_owned(),
    }
}

/// What an opt-in must name before a key goes to `url`. `None` needs none.
fn insecure_key(url: &Url) -> Option<String> {
    (url.scheme() == "http" && !is_loopback(url)).then(|| host_port(url))
}

/// The `host[:port]` of an address that needs an opt-in for plain HTTP.
pub fn needed_opt_in(url: &str) -> Option<String> {
    insecure_key(&Url::parse(url.trim()).ok()?)
}

fn parse_opt_in(text: &str) -> Result<String, String> {
    let text = text.trim();
    if text.is_empty() || text.contains(['/', '@', '?', '#']) {
        return Err(
            "the insecure-host opt-in must be <host>[:<port>], without a scheme, a path or \
             credentials"
                .to_owned(),
        );
    }
    Url::parse(&format!("http://{text}"))
        .map(|url| host_port(&url))
        .map_err(|e| format!("the insecure-host opt-in {text:?} is not a host: {e}"))
}

fn check_url(text: &str, opt_in: Option<&str>) -> Result<String, String> {
    let text = text.trim();
    if text.is_empty() {
        return Err("Managed host URL is empty.".to_owned());
    }
    // People type a key into an address as a user name or a parameter. So a
    // message never repeats an address that holds one of these.
    if text.contains('@') {
        return Err(
            "Managed host URL must not include a user name or password; remove the part before \
             '@'. Potpie signs in with the host's token ('potpie host set <url> --token -')."
                .to_owned(),
        );
    }
    if text.contains(['?', '#']) {
        return Err(
            "Managed host URL must not include a query string or fragment; remove everything \
             from '?' or '#' on."
                .to_owned(),
        );
    }
    if !text.starts_with("http://") && !text.starts_with("https://") {
        return Err(format!(
            "Managed host URL {text:?} needs an http:// or https:// scheme."
        ));
    }
    let url =
        Url::parse(text).map_err(|e| format!("Managed host URL {text:?} is not a URL: {e}."))?;
    if let Some(key) = insecure_key(&url) {
        let Some(opt_in) = opt_in.filter(|opt_in| !opt_in.trim().is_empty()) else {
            return Err(format!(
                "Managed host URL {text:?} uses plain http:// for a non-loopback host; use \
                 https://, or opt in this one host with 'potpie host set {text} \
                 --allow-insecure' ({INSECURE_ENV}={key} for {URL_ENV})."
            ));
        };
        let allowed = parse_opt_in(opt_in)?;
        if allowed != key {
            return Err(format!(
                "Managed host URL {text:?} uses plain http://, and the insecure opt-in names \
                 {allowed:?}, not {key:?}."
            ));
        }
    }
    Ok(text.trim_end_matches('/').to_owned())
}

/// What is known about the managed host. A host that cannot be used is not
/// the same as none: a command for it must fail and say why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Managed {
    Missing,
    Unusable(String),
    Ready(ManagedHost),
}

#[derive(Debug, Default)]
struct Environment {
    url: Option<String>,
    token: Option<String>,
    opt_in: Option<String>,
}

pub struct Registry {
    path: PathBuf,
    environment: Environment,
}

impl Registry {
    pub fn new(home: &Path) -> Self {
        let read = |name: &str| std::env::var(name).ok();
        Self {
            path: home.join(REGISTRY_FILE),
            environment: Environment {
                url: read(URL_ENV).filter(|url| !url.trim().is_empty()),
                token: read(TOKEN_ENV),
                opt_in: read(INSECURE_ENV),
            },
        }
    }

    /// The address in the environment, which wins over the stored one.
    pub fn environment_url(&self) -> Option<&str> {
        self.environment.url.as_deref().map(str::trim)
    }

    /// What wins over a stored address. An address that cannot be used can hold
    /// a key, so only its variable is named.
    pub fn shadow(&self) -> Option<&str> {
        let url = self.environment_url()?;
        let opt_in = self.environment.opt_in.as_deref();
        Some(check_url(url, opt_in).map_or(URL_ENV, |_| url))
    }

    fn read(&self) -> Result<JsonMap, ClientError> {
        let unreadable = |reason: String| ClientError {
            next_action: Some(format!(
                "repair {} by hand, or run 'potpie host clear' to forget the managed host and \
                 add it again with 'potpie host set <url> --token -' (key on stdin)",
                self.path.display()
            )),
            ..ClientError::unavailable(
                "unavailable",
                format!(
                    "Host registry {} is unreadable: {reason}",
                    self.path.display()
                ),
                None,
            )
        };
        match std::fs::read(&self.path) {
            Ok(bytes) => serde_json::from_slice(&bytes).map_err(|e| unreadable(e.to_string())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(JsonMap::new()),
            Err(e) => Err(unreadable(e.to_string())),
        }
    }

    fn write(&self, state: &JsonMap) -> Result<(), ClientError> {
        let bytes = serde_json::to_vec_pretty(state)
            .map_err(|e| ClientError::validation("encode_error", e.to_string()))?;
        atomic_write_file(&self.path, &bytes, true).map_err(|e| {
            ClientError::unavailable(
                "unavailable",
                format!(
                    "Host registry {} could not be written: {e}",
                    self.path.display()
                ),
                Some("check permissions and free space, then run 'potpie host list'".to_owned()),
            )
        })
    }

    fn change(&self, change: impl FnOnce(&mut JsonMap)) -> Result<(), ClientError> {
        let mut state = self.read()?;
        change(&mut state);
        self.write(&state)
    }

    pub fn managed(&self) -> Result<Managed, ClientError> {
        let Some(url) = self.environment_url() else {
            let state = self.read()?;
            let url = text(&state, "managed_url");
            if url.is_empty() {
                return Ok(Managed::Missing);
            }
            let opt_in = text(&state, "managed_allow_insecure_host");
            let host = ManagedHost::new(url, text(&state, "managed_token"), Some(opt_in));
            let signed_in = text(&state, "managed_source") == LOGIN_SOURCE;
            let host = host.map(|host| ManagedHost { signed_in, ..host });
            return Ok(named(host, &self.path.display().to_string()));
        };
        let opt_in = self.environment.opt_in.as_deref();
        // An unusable address is the first thing to repair, so it is named
        // before a missing key.
        if let Err(problem) = check_url(url, opt_in) {
            return Ok(named(Err(problem), URL_ENV));
        }
        let host = match &self.environment.token {
            Some(token) => ManagedHost::new(url, token, opt_in),
            // A stored key belongs to the address it was stored for.
            None => {
                let state = self.read()?;
                let same = |url: &str| url.trim().trim_end_matches('/').to_owned();
                let stored = text(&state, "managed_token");
                if !stored.is_empty() && same(text(&state, "managed_url")) != same(url) {
                    Err(format!(
                        "it is set with no {TOKEN_ENV}, and the stored token belongs to another \
                         address; set {TOKEN_ENV} to the key that host expects"
                    ))
                } else {
                    ManagedHost::new(url, stored, opt_in)
                }
            }
        };
        Ok(named(host, URL_ENV))
    }

    /// The managed host, for a command that must talk to it.
    pub fn require_managed(&self) -> Result<ManagedHost, ClientError> {
        let (message, next_action) = match self.managed()? {
            Managed::Ready(host) => return Ok(host),
            Managed::Missing => (
                "No managed host is configured.".to_owned(),
                "run 'potpie host set <url>'",
            ),
            Managed::Unusable(problem) => (
                format!(
                    "The managed host is unusable: {}.",
                    problem.trim_end_matches('.')
                ),
                "run 'potpie host list' to see the managed host as it is currently resolved",
            ),
        };
        Err(ClientError {
            next_action: Some(next_action.to_owned()),
            ..ClientError::validation("validation_error", message)
        })
    }

    pub fn saved_origin(&self) -> Result<Origin, ClientError> {
        let state = self.read()?;
        Ok(Origin::parse(text(&state, "active_origin")).unwrap_or(Origin::Local))
    }

    /// The host of a command that names none. Only a managed host that was
    /// forgotten falls back to the local one. An unusable one does not, because
    /// a write would reach a graph that nobody chose.
    pub fn default_origin(&self) -> Result<Origin, ClientError> {
        let saved = self.saved_origin()?;
        if saved == Origin::Managed && self.managed()? == Managed::Missing {
            return Ok(Origin::Local);
        }
        Ok(saved)
    }

    pub fn save_origin(&self, origin: Origin) -> Result<(), ClientError> {
        self.change(|state| {
            state.insert("active_origin".to_owned(), origin.as_str().into());
        })
    }

    pub fn has_stored_token(&self) -> Result<bool, ClientError> {
        Ok(!text(&self.read()?, "managed_token").is_empty())
    }

    /// The address, the key and the opt-in change together. A host stored
    /// here is one set by hand.
    pub fn save_managed(&self, host: &ManagedHost) -> Result<(), ClientError> {
        self.change(|state| write_managed(state, host))
    }

    /// Whether a managed host was set by hand. A sign-in leaves it alone.
    pub fn has_manual_host(&self) -> Result<bool, ClientError> {
        Ok(is_manual(&self.read()?))
    }

    /// Stores the host that a sign-in linked, unless a host set by hand is
    /// there. Says whether it stored it.
    pub fn link_login(&self, host: &ManagedHost) -> Result<bool, ClientError> {
        let mut linked = false;
        self.change(|state| {
            if !is_manual(state) {
                write_managed(state, host);
                state.insert("managed_source".to_owned(), LOGIN_SOURCE.into());
                linked = true;
            }
        })?;
        Ok(linked)
    }

    /// Forgets the managed host if a sign-in linked it. One set by hand stays.
    pub fn unlink_login(&self) -> Result<(), ClientError> {
        if text(&self.read()?, "managed_source") != LOGIN_SOURCE {
            return Ok(());
        }
        self.change(|state| {
            for name in MANAGED_FIELDS {
                state.remove(name);
            }
        })
    }

    /// Forgets the managed host. It keeps the bytes of a file that it cannot
    /// read, and returns where.
    pub fn clear_managed(&self) -> Result<Option<PathBuf>, ClientError> {
        let Ok(mut state) = self.read() else {
            let kept = self.path.with_file_name(format!("{REGISTRY_FILE}.corrupt"));
            std::fs::rename(&self.path, &kept).map_err(|e| {
                ClientError::unavailable(
                    "unavailable",
                    format!(
                        "Host registry {} is unreadable and could not be moved to {}: {e}. It \
                         has been left exactly as it was.",
                        self.path.display(),
                        kept.display()
                    ),
                    Some(format!("move {} aside by hand", self.path.display())),
                )
            })?;
            self.write(&JsonMap::new())?;
            return Ok(Some(kept));
        };
        for name in MANAGED_FIELDS {
            state.remove(name);
        }
        self.write(&state)?;
        Ok(None)
    }
}

fn is_manual(state: &JsonMap) -> bool {
    !text(state, "managed_url").is_empty() && text(state, "managed_source") != LOGIN_SOURCE
}

fn write_managed(state: &mut JsonMap, host: &ManagedHost) {
    for name in MANAGED_FIELDS {
        state.remove(name);
    }
    state.insert("managed_url".to_owned(), host.base_url.clone().into());
    state.insert("managed_token".to_owned(), host.token.clone().into());
    if let Some(opt_in) = &host.allow_insecure_host {
        state.insert(
            "managed_allow_insecure_host".to_owned(),
            opt_in.clone().into(),
        );
    }
}

fn named(host: Result<ManagedHost, String>, source: &str) -> Managed {
    match host {
        Ok(host) => Managed::Ready(host),
        Err(problem) => Managed::Unusable(format!("{source}: {problem}")),
    }
}

fn text<'a>(state: &'a JsonMap, name: &str) -> &'a str {
    state
        .get(name)
        .and_then(|value| value.as_str())
        .unwrap_or_default()
        .trim()
}

#[derive(Debug, clap::Subcommand)]
pub enum HostCmd {
    /// Show each host, and which one commands use.
    List,
    /// Store the address and the key of a managed host.
    Set {
        /// Its base URL, such as `https://your-host.example`.
        url: String,
        /// `-` reads the key from stdin, and an empty value clears it. A key
        /// in the command line is refused, because other users can see it.
        #[arg(long)]
        token: Option<String>,
        /// Ask the host before it is stored. This is the default.
        #[arg(long, overrides_with = "no_check")]
        check: bool,
        #[arg(long)]
        no_check: bool,
        /// Accept plain http for this one host.
        #[arg(long)]
        allow_insecure: bool,
    },
    /// Forget the managed host.
    Clear,
    /// Choose the host that commands use.
    Use { origin: String },
}

pub async fn run_host(hosts: &Registry, action: HostCmd) -> Result<Value, ClientError> {
    match action {
        HostCmd::List => {
            let managed = hosts.managed()?;
            let (saved, active) = (hosts.saved_origin()?, hosts.default_origin()?);
            let (host, problem) = match &managed {
                Managed::Ready(host) => (Some(host), None),
                Managed::Unusable(problem) => (None, Some(problem)),
                Managed::Missing => (None, None),
            };
            Ok(json!({
                "hosts": [
                    {
                        "origin": "local",
                        "configured": true,
                        "endpoint": hosts.path.parent().map(|home| home.display().to_string()),
                        "problem": null,
                        "active": active == Origin::Local,
                        "allow_insecure_host": null,
                    },
                    {
                        "origin": "managed",
                        "configured": host.is_some(),
                        "endpoint": host.map(|host| &host.base_url),
                        "problem": problem,
                        "active": active == Origin::Managed,
                        "allow_insecure_host": host.map(|host| &host.allow_insecure_host),
                    },
                ],
                "active_origin": active.as_str(),
                "selected_origin": saved.as_str(),
                "persisted_origin": saved.as_str(),
                "degraded": saved != active,
                "problem": problem,
            }))
        }
        HostCmd::Set {
            url,
            token,
            check: _,
            no_check,
            allow_insecure,
        } => {
            let opt_in = needed_opt_in(&url).filter(|_| allow_insecure);
            let invalid = |problem: String| {
                ClientError::validation("validation_error", problem).next(
                    "pass a full https base URL, e.g. 'potpie host set https://your-host.example'",
                )
            };
            check_url(&url, opt_in.as_deref()).map_err(invalid)?;
            let token = typed_token(hosts, token.as_deref())?;
            let host = ManagedHost::new(&url, &token, opt_in.as_deref()).map_err(|problem| {
                invalid(problem).next("pass --token - and write the key on stdin")
            })?;
            let mut answer = json!({
                "origin": "managed",
                "endpoint": host.base_url,
                "checked": !no_check,
                "allow_insecure_host": host.allow_insecure_host,
                "shadowed_by_env": hosts.shadow(),
            });
            // Nothing is stored before the check, so a typo cannot cost a
            // working address and the only copy of its key.
            if !no_check {
                let remote = Remote::new(host.clone())?;
                let pots = async {
                    remote.check().await?;
                    count_pots(remote).await
                };
                answer["pots"] = pots.await?.into();
            }
            hosts.save_managed(&host)?;
            Ok(answer)
        }
        HostCmd::Clear => {
            let kept = hosts.clear_managed()?;
            Ok(json!({
                "origin": "managed",
                "endpoint": null,
                "salvaged_registry": kept.map(|path| path.display().to_string()),
            }))
        }
        HostCmd::Use { origin } => {
            let origin = Origin::parse(&origin.trim().to_lowercase()).ok_or_else(|| {
                ClientError::validation(
                    "validation_error",
                    format!("unknown host origin: {origin:?} (expected one of local, managed)"),
                )
                .next("run 'potpie host list'")
            })?;
            if origin == Origin::Managed {
                hosts.require_managed()?;
            }
            hosts.save_origin(origin)?;
            Ok(json!({ "active_origin": origin.as_str() }))
        }
    }
}

pub async fn count_pots(remote: Remote) -> Result<usize, ClientError> {
    use potpie_core::protocol::{requests::PotListRequest, OperationResult, Payload, Selector};
    let request = Payload::HostPotList(PotListRequest {
        repo: None,
        include_archived: false,
        include_status: false,
    });
    let client = Client::Remote(remote);
    match client.run(Selector::Active, request, false).await? {
        OperationResult::HostPotList(listed) => Ok(listed.pots.len()),
        _ => Err(crate::client::wrong_answer()),
    }
}

/// The key that `host set` stores. Leaving `--token` out must not erase a
/// stored key, and an empty stdin must not either.
fn typed_token(hosts: &Registry, typed: Option<&str>) -> Result<String, ClientError> {
    let refuse = |message: &str, next: &str| {
        Err(ClientError::validation("validation_error", message).next(next))
    };
    match typed.map(str::trim) {
        Some("") => Ok(String::new()),
        Some("-") => {
            let mut line = String::new();
            std::io::stdin()
                .read_line(&mut line)
                .map_err(|e| ClientError::validation("io_error", e.to_string()))?;
            match line.trim() {
                "" => refuse(
                    "--token - read no key from stdin.",
                    "write the key on stdin, or pass --token '' to clear a stored key",
                ),
                key => Ok(key.to_owned()),
            }
        }
        Some(_) => refuse(
            "A literal --token value is refused: a key on the command line is visible in the \
             process list and shell history.",
            "pass --token - to read it from stdin, or set POTPIE_MANAGED_TOKEN",
        ),
        None if hosts.has_stored_token()? => refuse(
            "A managed-host token is already stored, and 'host set' replaces the url and the \
             token together.",
            "pass --token - (key on stdin) to replace it, or --token '' to clear it",
        ),
        None => Ok(String::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registry(home: &Path, environment: Environment) -> Registry {
        Registry {
            path: home.join(REGISTRY_FILE),
            environment,
        }
    }

    #[test]
    fn a_key_goes_only_where_it_travels_safely() {
        let ok = |url, token, opt_in| ManagedHost::new(url, token, opt_in).is_ok();
        assert!(ok("https://graph.example/base/", "k", None));
        assert!(ok("http://127.0.0.9:8080", "", None) && ok("http://[::1]:9", "", None));
        assert!(!ok("https://graph.example", " ", None));
        assert!(!ok("http://graph.example:81", "k", None));
        assert!(!ok("http://graph.example:81", "k", Some("graph.example")));
        assert!(ok("http://graph.example:81", "k", Some("GRAPH.example:81")));
        // A name that only looks like loopback, or a trick with user info.
        assert!(!ok("http://localhost.example", "k", None));
        assert!(!ok("http://127.0.0.1@graph.example", "k", None));
        assert!(!ok("ftp://graph.example", "k", None));
        for url in [
            "https://me:hunter2@graph.example",
            "https://graph.example?key=hunter2",
        ] {
            let problem = ManagedHost::new(url, "k", None).unwrap_err();
            assert!(!problem.contains("hunter2"), "{problem}");
        }
    }

    #[test]
    fn a_stored_key_is_not_sent_to_another_address() {
        let home = tempfile::tempdir().unwrap();
        let stored = ManagedHost::new("https://a.example", "key-a", None).unwrap();
        registry(home.path(), Environment::default())
            .save_managed(&stored)
            .unwrap();
        let with = |url: &str, token: Option<&str>| {
            let environment = Environment {
                url: Some(url.to_owned()),
                token: token.map(str::to_owned),
                opt_in: None,
            };
            registry(home.path(), environment).managed().unwrap()
        };
        assert_eq!(with("https://a.example/", None), Managed::Ready(stored));
        assert!(matches!(
            with("https://b.example", None),
            Managed::Unusable(_)
        ));
        assert!(matches!(
            with("https://b.example", Some("key-b")),
            Managed::Ready(host) if host.token == "key-b"
        ));
    }

    #[test]
    fn only_a_forgotten_managed_host_falls_back_to_the_local_one() {
        let home = tempfile::tempdir().unwrap();
        let hosts = registry(home.path(), Environment::default());
        let host = ManagedHost::new("https://a.example", "k", None).unwrap();
        hosts.save_managed(&host).unwrap();
        hosts.save_origin(Origin::Managed).unwrap();
        assert_eq!(hosts.default_origin().unwrap(), Origin::Managed);

        let broken = Environment {
            url: Some("http://a.example".to_owned()),
            ..Environment::default()
        };
        let broken = registry(home.path(), broken);
        assert_eq!(broken.default_origin().unwrap(), Origin::Managed);
        assert!(broken.require_managed().is_err());

        hosts.clear_managed().unwrap();
        assert_eq!(hosts.default_origin().unwrap(), Origin::Local);
    }

    #[test]
    fn an_unreadable_registry_is_never_written_over() {
        let home = tempfile::tempdir().unwrap();
        let hosts = registry(home.path(), Environment::default());
        let damaged = br#"{"managed_token": "only-copy""#;
        std::fs::write(&hosts.path, damaged).unwrap();
        assert!(hosts.save_origin(Origin::Local).is_err());
        assert_eq!(std::fs::read(&hosts.path).unwrap(), damaged);
        let kept = hosts.clear_managed().unwrap().unwrap();
        assert_eq!(std::fs::read(kept).unwrap(), damaged);
        assert_eq!(hosts.managed().unwrap(), Managed::Missing);
    }

    #[test]
    fn a_sign_in_never_replaces_a_host_set_by_hand() {
        let home = tempfile::tempdir().unwrap();
        let hosts = registry(home.path(), Environment::default());
        let pie = ManagedHost::new("https://pie.example/api/cli/v1/context-graph", "s", None);
        let pie = pie.unwrap();
        assert!(hosts.link_login(&pie).unwrap());
        assert!(matches!(hosts.managed().unwrap(), Managed::Ready(host) if host.signed_in));
        // Linking chooses no host for commands.
        assert_eq!(hosts.saved_origin().unwrap(), Origin::Local);
        hosts.unlink_login().unwrap();
        assert_eq!(hosts.managed().unwrap(), Managed::Missing);

        let manual = ManagedHost::new("https://graph.example", "k", None).unwrap();
        hosts.save_managed(&manual).unwrap();
        assert!(!hosts.link_login(&pie).unwrap());
        hosts.unlink_login().unwrap();
        assert_eq!(hosts.managed().unwrap(), Managed::Ready(manual.clone()));

        // 'host set' over a linked host makes it a host set by hand.
        hosts.clear_managed().unwrap();
        hosts.link_login(&pie).unwrap();
        hosts.save_managed(&manual).unwrap();
        hosts.unlink_login().unwrap();
        assert_eq!(hosts.managed().unwrap(), Managed::Ready(manual));
    }

    #[test]
    fn only_the_name_of_a_host_is_a_prefix() {
        assert_eq!(split_ref("managed:api"), (Some(Origin::Managed), "api"));
        assert_eq!(split_ref("team:api"), (None, "team:api"));
        assert_eq!(split_ref("local:"), (None, "local:"));
    }
}
