//! Whether telemetry may be sent, and where to.
//!
//! Each value comes from the first of: the environment variable, the value
//! that the release build baked in, and the default of a release build. The
//! names and their meanings are those of the Python release 2.1.0.

use std::path::PathBuf;

use serde_json::Value;

use crate::runtime::config::config_dir;

const DEFAULT_POSTHOG_HOST: &str = "https://us.i.posthog.com";

/// The public values that the Python wheel 2.1.0 shipped. Only a release
/// build has them, so `cargo run` and the tests never report to them.
const RELEASE_ENVIRONMENT: &str = "prod_oss";
const RELEASE_SENTRY_DSN: &str =
    "https://73cea52487a5c527f4ef7524117789d7@o4511500934184960.ingest.us.sentry.io/4511555709566976";
const RELEASE_POSTHOG_API_KEY: &str = "phc_wTWQ3KmVTNQcKVVd5Lph2pcLDQ66vs8vXR2jo7SnEhTR";

/// What the user chose, after the environment had its say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// The user allows telemetry.
    Enabled,
    /// The user refused it with `potpie telemetry disable`.
    Disabled,
    /// `POTPIE_TELEMETRY_DISABLED` refuses it, whatever the user chose.
    Blocked,
}

impl State {
    /// The word that `potpie telemetry status` shows.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Enabled => "enabled",
            Self::Disabled => "disabled",
            Self::Blocked => "blocked",
        }
    }
}

/// Where crash reports and metrics go.
#[derive(Clone, Debug)]
pub struct Sentry {
    /// The project address.
    pub dsn: String,
    /// `POTPIE_SENTRY_RELEASE`, or `potpie-cli@<version>`.
    pub release: String,
    /// `POTPIE_SENTRY_DIST`, or the commit of the build.
    pub dist: Option<String>,
}

/// Where usage events go.
#[derive(Clone, Debug)]
pub struct PostHog {
    /// The public project key.
    pub api_key: String,
    /// `POTPIE_POSTHOG_HOST`, without a trailing slash.
    pub host: String,
}

/// The telemetry settings of this process.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The user's choice and the environment's.
    pub state: State,
    /// `POTPIE_ENVIRONMENT`.
    pub environment: String,
    /// Set when crash reports and metrics may be sent.
    pub sentry: Option<Sentry>,
    /// Set when usage events may be sent.
    pub posthog: Option<PostHog>,
}

impl Settings {
    /// The settings of this process, from its environment.
    pub fn load() -> Self {
        Self::from_env(&|name| std::env::var(name).ok())
    }

    /// The settings that `env` gives, with the saved choice of this user.
    pub fn from_env(env: &dyn Fn(&str) -> Option<String>) -> Self {
        let value = |name: &str| first(env(name).as_deref(), built_in(name));
        let flag = |name: &str| parse_flag(env(name).as_deref());
        let state = match (flag("POTPIE_TELEMETRY_DISABLED"), is_allowed()) {
            (Some(true), _) => State::Blocked,
            (_, false) => State::Disabled,
            (_, true) => State::Enabled,
        };
        let on = state == State::Enabled;
        let sentry = value("POTPIE_SENTRY_DSN")
            .filter(|_| on && flag("POTPIE_SENTRY_ENABLED") != Some(false))
            .map(|dsn| Sentry {
                dsn,
                release: value("POTPIE_SENTRY_RELEASE")
                    .unwrap_or_else(|| format!("potpie-cli@{}", env!("CARGO_PKG_VERSION"))),
                dist: value("POTPIE_SENTRY_DIST"),
            });
        let posthog = value("POTPIE_POSTHOG_API_KEY")
            .filter(|_| on && flag("POTPIE_PRODUCT_ANALYTICS_ENABLED") != Some(false))
            .map(|api_key| PostHog {
                api_key,
                host: value("POTPIE_POSTHOG_HOST")
                    .unwrap_or_else(|| DEFAULT_POSTHOG_HOST.to_owned())
                    .trim_end_matches('/')
                    .to_owned(),
            });
        Self {
            state,
            environment: value("POTPIE_ENVIRONMENT").unwrap_or_else(|| "dev".to_owned()),
            sentry,
            posthog,
        }
    }

    /// Whether anything at all may be sent.
    pub fn sends(&self) -> bool {
        self.sentry.is_some() || self.posthog.is_some()
    }

    /// What `potpie telemetry status` prints.
    pub fn status(&self) -> Value {
        let sink = |on: bool| match (self.state, on) {
            (State::Enabled, true) => "anonymous",
            (State::Enabled, false) | (State::Disabled, _) => "disabled",
            (State::Blocked, _) => "blocked",
        };
        serde_json::json!({
            "telemetry": self.state.as_str(),
            "crash_reports": sink(self.sentry.is_some()),
            "analytics": sink(self.posthog.is_some()),
        })
    }
}

/// The value that a build has when the environment has none.
fn built_in(name: &str) -> Option<&'static str> {
    // A release build sends where the Python wheel sent, even when nobody
    // baked the values in, as in `cargo install`.
    let release = |value| (!cfg!(debug_assertions)).then_some(value);
    let baked = match name {
        "POTPIE_ENVIRONMENT" => option_env!("POTPIE_ENVIRONMENT"),
        "POTPIE_SENTRY_DSN" => option_env!("POTPIE_SENTRY_DSN"),
        "POTPIE_SENTRY_DIST" => option_env!("POTPIE_GIT_SHA"),
        "POTPIE_POSTHOG_API_KEY" => option_env!("POTPIE_POSTHOG_API_KEY"),
        "POTPIE_POSTHOG_HOST" => option_env!("POTPIE_POSTHOG_HOST"),
        _ => None,
    };
    let source = match name {
        "POTPIE_ENVIRONMENT" => release(RELEASE_ENVIRONMENT),
        "POTPIE_SENTRY_DSN" => release(RELEASE_SENTRY_DSN),
        "POTPIE_POSTHOG_API_KEY" => release(RELEASE_POSTHOG_API_KEY),
        _ => None,
    };
    [baked, source]
        .into_iter()
        .flatten()
        .find(|value| !value.trim().is_empty())
}

/// The first value that is not blank, trimmed.
fn first(set: Option<&str>, built_in: Option<&str>) -> Option<String> {
    [set, built_in]
        .into_iter()
        .flatten()
        .map(str::trim)
        .find(|value| !value.is_empty())
        .map(str::to_owned)
}

/// A switch as the Python release read it: `0`, `false`, `no` and `off` are
/// off, any other word is on, and a blank is no answer.
fn parse_flag(set: Option<&str>) -> Option<bool> {
    let set = set?.trim().to_lowercase();
    match set.as_str() {
        "" => None,
        "0" | "false" | "no" | "off" => Some(false),
        _ => Some(true),
    }
}

/// `$XDG_CONFIG_HOME/potpie/telemetry/settings.json`, which the Python
/// release reads too.
pub fn preference_path() -> PathBuf {
    config_dir().join("telemetry").join("settings.json")
}

/// The saved choice. A missing file allows telemetry, and a file that nobody
/// can read refuses it.
fn is_allowed() -> bool {
    match std::fs::read(preference_path()) {
        Err(error) => error.kind() == std::io::ErrorKind::NotFound,
        Ok(bytes) => {
            let saved: Value = serde_json::from_slice(&bytes).unwrap_or_default();
            saved["enabled"] == true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_switch_reads_like_the_python_release() {
        assert_eq!(parse_flag(None), None);
        assert_eq!(parse_flag(Some("  ")), None);
        assert_eq!(parse_flag(Some("OFF")), Some(false));
        assert_eq!(parse_flag(Some("0")), Some(false));
        // Python's `bool("2")` was true.
        assert_eq!(parse_flag(Some("2")), Some(true));
        assert_eq!(parse_flag(Some("yes")), Some(true));
    }

    #[test]
    fn a_blank_variable_falls_back_to_the_built_in_value() {
        assert_eq!(first(Some(" "), Some("b")).as_deref(), Some("b"));
        assert_eq!(first(Some(" a "), Some("b")).as_deref(), Some("a"));
        assert_eq!(first(None, None), None);
    }
}
