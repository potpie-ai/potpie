//! Anonymous telemetry of `potpie` and `potpie-daemon`, as the Python release
//! 2.1.0 sent it: crash reports and metrics to Sentry, usage events to PostHog.
//!
//! It is on unless the user turned it off with `potpie telemetry disable`,
//! with `POTPIE_TELEMETRY_DISABLED`, or one sink with `POTPIE_SENTRY_ENABLED`
//! or `POTPIE_PRODUCT_ANALYTICS_ENABLED`. When it is off, this module writes
//! and sends nothing.
//!
//! Nothing here waits for the network or fails a command. A command appends
//! its events and metrics to a queue file, and a detached `potpie` sends them
//! after the command has answered. Only a crash report waits, up to a second.

mod crash;
pub mod events;
mod settings;
mod spool;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};

use crate::runtime::config::{atomic_write_file, config_dir};

pub use settings::{preference_path, PostHog, Sentry, Settings, State};
pub use spool::{discard, SENDER_ARGUMENT};

/// The properties that an event cannot replace.
const CANONICAL: [&str; 8] = [
    "anonymous_install_id",
    "invocation_id",
    "daemon_session_id",
    "environment",
    "output_mode",
    "cli_version",
    "platform",
    "arch",
];
/// The usage events that the sender posts in one request.
const BATCH: usize = 50;
/// The rounds of one sender, while commands keep appending.
const ROUNDS: usize = 5;

static SESSION: OnceLock<Session> = OnceLock::new();
/// Set when the user turned telemetry off during this process.
static STOPPED: AtomicBool = AtomicBool::new(false);
/// Set while the daemon sends the queue.
static SENDING: AtomicBool = AtomicBool::new(false);

struct Session {
    context: Context,
    settings: Settings,
    is_daemon: bool,
}

/// Who sends: one invocation of the CLI, or the daemon.
pub(crate) struct Context {
    install_id: String,
    invocation_id: String,
    session_id: String,
    environment: String,
    command: Option<String>,
    output_mode: &'static str,
    service: &'static str,
    unexpected_code: &'static str,
}

impl Context {
    /// The tags of a crash report and the attributes of a metric.
    fn fields(&self) -> Vec<(&'static str, String)> {
        let mut fields = vec![
            ("cli_version", env!("CARGO_PKG_VERSION").to_owned()),
            ("os", os().to_owned()),
            ("arch", arch().to_owned()),
            ("output_mode", self.output_mode.to_owned()),
        ];
        if let Some(command) = &self.command {
            fields.push(("command", command.clone()));
        }
        fields
    }

    /// The properties that every usage event has.
    fn properties(&self) -> Map<String, Value> {
        let mut properties = Map::new();
        let mut put = |key: &str, value: &str| {
            properties.insert(key.to_owned(), value.into());
        };
        put("anonymous_install_id", &self.install_id);
        put("invocation_id", &self.invocation_id);
        put("daemon_session_id", &self.session_id);
        put("environment", &self.environment);
        put("output_mode", self.output_mode);
        put("cli_version", env!("CARGO_PKG_VERSION"));
        put("platform", os());
        put("arch", arch());
        if let Some(command) = &self.command {
            put("command", command);
        }
        properties
    }
}

/// The system name that Python's `platform.system().lower()` gave.
fn os() -> &'static str {
    match std::env::consts::OS {
        "macos" => "darwin",
        other => other,
    }
}

/// The machine name that Python's `platform.machine()` gave.
fn arch() -> &'static str {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => "arm64",
        ("windows", "x86_64") => "AMD64",
        ("windows", "aarch64") => "ARM64",
        (_, arch) => arch,
    }
}

fn now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Micros, false)
}

fn id(prefix: &str) -> String {
    format!("{prefix}_{}", uuid::Uuid::new_v4().simple())
}

/// The anonymous ID of this installation, in the file that the Python release
/// shares. Each run records when it last saw it. When two commands start on a
/// new machine at once, both keep the ID that was saved first. `None` when
/// there is no ID and another process is making one, so this run sends
/// nothing rather than invent a second ID.
fn install_id() -> Option<String> {
    let path = config_dir().join("telemetry").join("identity.json");
    let now = now();
    let encode = |identity: Value| {
        let mut bytes = serde_json::to_vec_pretty(&identity).unwrap_or_default();
        bytes.push(b'\n');
        bytes
    };
    let fresh = |install_id: &str| {
        encode(json!({
            "anonymous_install_id": install_id,
            "created_at": now,
            "last_seen_at": now,
            "schema_version": 1,
        }))
    };
    let saved = || -> Option<String> {
        let saved: Value = serde_json::from_slice(&std::fs::read(&path).ok()?).ok()?;
        let text = |key: &str| {
            let text = saved[key].as_str().map(str::trim).unwrap_or_default();
            (!text.is_empty()).then(|| text.to_owned())
        };
        let install_id = text("anonymous_install_id")?;
        let mut identity = saved.clone();
        identity["created_at"] = text("created_at").unwrap_or_else(|| now.clone()).into();
        identity["last_seen_at"] = now.clone().into();
        let _ = atomic_write_file(&path, &encode(identity), true);
        Some(install_id)
    };
    if let Some(install_id) = saved() {
        return Some(install_id);
    }
    // Commands that start together create the ID one at a time, so the later
    // ones find the first one's ID.
    let lock = spool::lock_file("identity.lock");
    let locked = lock
        .as_ref()
        .is_some_and(|file| spool::acquire(|| file.try_lock()));
    if !locked {
        return None;
    }
    if let Some(install_id) = saved() {
        return Some(install_id);
    }
    // A file that holds no ID is replaced, as the Python release did. An ID
    // that later runs could not read back would count one machine as many.
    let install_id = id("install");
    atomic_write_file(&path, &fresh(&install_id), true).ok()?;
    Some(install_id)
}

fn start(command: Option<String>, output_mode: &'static str, is_daemon: bool) {
    let settings = Settings::load();
    if !settings.sends() {
        return;
    }
    let Some(install_id) = install_id() else {
        return;
    };
    let (service, unexpected_code) = match is_daemon {
        true => ("potpie-daemon", "unexpected_daemon_error"),
        false => ("potpie-cli", "unexpected_cli_error"),
    };
    let context = Context {
        install_id,
        invocation_id: id("invoke"),
        session_id: id("daemon"),
        environment: settings.environment.clone(),
        command,
        output_mode,
        service,
        unexpected_code,
    };
    if let Some(sentry) = &settings.sentry {
        crash::start(sentry, &settings.environment, Some(&context));
    }
    let _ = SESSION.set(Session {
        context,
        settings,
        is_daemon,
    });
}

/// Starts the telemetry of one command, such as `pot.create`. Its panics are
/// reported from here on.
pub fn start_cli(command: &str, json: bool) {
    let top = command.split('.').next().filter(|top| !top.is_empty());
    let output_mode = if json { "json" } else { "human" };
    start(top.map(str::to_owned), output_mode, false);
}

/// Starts the telemetry of the daemon. Its panics are reported from here on.
pub fn start_daemon() {
    start(Some("ui".to_owned()), "ui", true);
}

/// Stops all telemetry of this process, and drops what waits to be sent.
pub fn stop() {
    STOPPED.store(true, Ordering::Relaxed);
    discard();
}

fn session() -> Option<&'static Session> {
    let session = SESSION.get().filter(|_| !STOPPED.load(Ordering::Relaxed))?;
    // A running command or daemon can outlive `potpie telemetry disable`, so
    // it asks each time.
    let allowed = Settings::load().state == State::Enabled;
    allowed.then_some(session)
}

/// Records one usage event, with the properties that every event has.
pub fn capture(name: &str, properties: Map<String, Value>) {
    let Some(session) = session().filter(|session| session.settings.posthog.is_some()) else {
        return;
    };
    let common = session.context.properties();
    let mut merged = common.clone();
    merged.extend(properties);
    for key in CANONICAL {
        if let Some(value) = common.get(key) {
            merged.insert(key.to_owned(), value.clone());
        }
    }
    let event = json!({
        "event": name,
        "distinct_id": session.context.install_id,
        "properties": merged,
        "timestamp": now(),
    });
    let record = json!({ "kind": "analytics", "event": event });
    if let Value::Object(record) = record {
        spool::append(record);
    }
    if session.is_daemon {
        send_soon();
    }
}

/// Counts one occurrence of a metric.
pub fn count(name: &str, attributes: Map<String, Value>) {
    metric("count", name, 1.0, None, attributes);
}

/// Records one value of a distribution in milliseconds.
pub fn distribution_ms(name: &str, milliseconds: f64, attributes: Map<String, Value>) {
    metric(
        "distribution",
        name,
        milliseconds,
        Some("millisecond"),
        attributes,
    );
}

fn metric(kind: &str, name: &str, value: f64, unit: Option<&str>, attributes: Map<String, Value>) {
    let Some(session) = session().filter(|session| session.settings.sentry.is_some()) else {
        return;
    };
    if session.is_daemon {
        crash::send_metric(kind, name, value, unit, &attributes);
        return;
    }
    let record = json!({
        "kind": "metric",
        "type": kind,
        "name": name,
        "value": value,
        "unit": unit,
        "attributes": attributes,
    });
    if let Value::Object(record) = record {
        spool::append(record);
    }
}

/// The attributes of the metrics of a command.
fn command_attributes() -> Map<String, Value> {
    let Some(session) = session() else {
        return Map::new();
    };
    let fields = session.context.fields().into_iter();
    fields
        .map(|(key, value)| (key.to_owned(), value.into()))
        .collect()
}

/// Reports a failure of the daemon that no code expects.
pub fn report_unexpected(code: &str) {
    if session().is_some_and(|session| session.settings.sentry.is_some()) {
        crash::report(code);
    }
}

/// Records the end of a command, and starts a sender for what it queued.
/// `error` is the code of the error that the command answered with.
pub fn finish_cli(started: Instant, error: Option<&str>) {
    if session().is_none() {
        return;
    }
    let (result, code) = error.map_or(("ok", "none"), |code| (code, code));
    let mut attributes = command_attributes();
    attributes.insert("result".to_owned(), result.into());
    attributes.insert("error_code".to_owned(), code.into());
    let elapsed = started.elapsed().as_secs_f64() * 1000.0;
    count("ce.cli.invocations_total", attributes.clone());
    distribution_ms("ce.cli.duration_ms", elapsed, attributes);
    spool::start_sender();
}

/// The daemon sends the queue on a task of its own, one at a time.
fn send_soon() {
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
        return;
    };
    if SENDING.swap(true, Ordering::AcqRel) {
        return;
    }
    runtime.spawn(async {
        send().await;
        SENDING.store(false, Ordering::Release);
    });
}

/// Sends the queue, as the detached `potpie __send-telemetry` does. It asks
/// for consent again, so what waited when the user turned telemetry off is
/// dropped.
pub async fn send() {
    let Some(_held) = spool::lock() else {
        return;
    };
    for _ in 0..ROUNDS {
        let records = spool::take();
        if records.is_empty() {
            break;
        }
        let settings = Settings::load();
        let is = |record: &Map<String, Value>, kind: &str| record["kind"] == kind;
        let (analytics, metrics): (Vec<_>, Vec<_>) = records
            .into_iter()
            .filter(|record| is(record, "analytics") || is(record, "metric"))
            .partition(|record| is(record, "analytics"));
        if let Some(posthog) = &settings.posthog {
            let events = analytics
                .into_iter()
                .filter_map(|mut record| record.remove("event"));
            post_events(posthog, events.collect()).await;
        }
        // The user can refuse while the events were on their way.
        let sentry = Settings::load().sentry.filter(|_| !metrics.is_empty());
        if let Some(sentry) = sentry {
            let environment = settings.environment.clone();
            let sent = tokio::task::spawn_blocking(move || {
                crash::start(&sentry, &environment, None);
                for record in &metrics {
                    let text = |key: &str| record.get(key).and_then(Value::as_str);
                    let (Some(kind), Some(name)) = (text("type"), text("name")) else {
                        continue;
                    };
                    let value = record.get("value").and_then(Value::as_f64).unwrap_or(1.0);
                    let attributes = record.get("attributes").and_then(Value::as_object);
                    let attributes = attributes.cloned().unwrap_or_default();
                    crash::send_metric(kind, name, value, text("unit"), &attributes);
                }
                crash::flush(crash::METRICS_WAIT);
            });
            let _ = sent.await;
        }
    }
}

async fn post_events(posthog: &PostHog, events: Vec<Value>) {
    if events.is_empty() {
        return;
    }
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(1))
        .timeout(Duration::from_secs(3))
        .build();
    let Ok(client) = client else {
        return;
    };
    let address = format!("{}/batch/", posthog.host);
    for batch in events.chunks(BATCH) {
        // The user can refuse while an earlier batch is on its way.
        if Settings::load().posthog.is_none() {
            return;
        }
        let body = json!({ "api_key": posthog.api_key, "batch": batch });
        // A lost batch is not sent again.
        let _ = client.post(&address).json(&body).send().await;
    }
}
