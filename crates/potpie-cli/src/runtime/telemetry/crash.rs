//! Crash reports and metrics through Sentry, with the scrubbing of the Python
//! release: no personal data, request data, local variables, source lines,
//! exception messages or absolute paths.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use sentry::protocol::{Breadcrumb, Event, Exception, Frame, Level, Stacktrace, Unit};
use sentry::transports::UreqHttpTransportOptions;
use serde_json::{Map, Value};
use ureq::tls::{TlsConfig, TlsProvider};

use super::settings::Sentry;
use super::Context;

/// How long a crash report may hold up the exit of a program.
const CRASH_WAIT: Duration = Duration::from_secs(1);
/// How long the sender waits for Sentry to take the metrics.
pub const METRICS_WAIT: Duration = Duration::from_secs(5);

/// The metric attributes that may leave the machine.
const METRIC_ATTRIBUTES: [&str; 24] = [
    "arch",
    "backend",
    "backend_profile",
    "backend_ready",
    "cli_version",
    "command",
    "dry_run",
    "error_code",
    "hard",
    "host_mode",
    "match_mode",
    "operation",
    "os",
    "output_mode",
    "report",
    "result",
    "risk",
    "scan",
    "state",
    "step",
    "status",
    "subgraph",
    "subcommand",
    "view",
];

/// Starts the client of this process. With `context`, panics are reported
/// and tagged with it; without, the client only sends metrics.
pub fn start(sentry: &Sentry, environment: &str, context: Option<&Context>) {
    if sentry::Hub::current().client().is_some() {
        return;
    }
    let Ok(dsn) = sentry.dsn.parse() else {
        return;
    };
    let mut options = sentry::ClientOptions::default();
    options.dsn = Some(dsn);
    options.environment = Some(environment.to_owned().into());
    options.release = Some(sentry.release.clone().into());
    options.send_default_pii = false;
    // Only crash reports are wanted, and the panic integration adds them.
    options.default_integrations = false;
    options.shutdown_timeout = CRASH_WAIT;
    let dist = sentry.dist.clone();
    options.before_send = Some(Arc::new(move |mut event: Event<'static>| {
        // A long-lived process asks again: the user may have refused since.
        super::Settings::load().sentry.as_ref()?;
        event.dist = dist.clone().map(Into::into);
        scrub_event(event)
    }));
    options.before_breadcrumb = Some(Arc::new(scrub_breadcrumb));
    options.transport = Some(Arc::new(Ring));
    if context.is_some() {
        options = options
            .add_integration(sentry::integrations::backtrace::ProcessStacktraceIntegration)
            .add_integration(sentry::integrations::panic::PanicIntegration::default());
    }
    // The client lives as long as the process. Programs end with
    // `process::exit`, so each report waits for itself instead.
    std::mem::forget(sentry::init(options));
    let Some(context) = context else {
        return;
    };
    sentry::configure_scope(|scope| {
        scope.set_tag("service", context.service);
        scope.set_tag("error.code", context.unexpected_code);
        scope.set_tag("error.kind", "unexpected");
        scope.set_tag("is_expected", "false");
        for (key, value) in context.fields() {
            scope.set_tag(key, value);
        }
        let ids = [
            ("anonymous_install_id", &context.install_id),
            ("invocation_id", &context.invocation_id),
            ("daemon_session_id", &context.session_id),
        ];
        let ids = ids.map(|(key, value)| (key.to_owned(), Value::from(value.as_str())));
        scope.set_context(
            "telemetry",
            sentry::protocol::Context::Other(ids.into_iter().collect()),
        );
    });
}

/// Sentry's ureq transport with the TLS provider that reqwest builds already,
/// so the programs carry one TLS library.
struct Ring;

impl sentry::TransportFactory for Ring {
    fn create_transport_with_options(
        &self,
        options: sentry::TransportOptions,
    ) -> Arc<dyn sentry::Transport> {
        // It has no post-quantum key exchange, which reqwest lacks too.
        #[allow(deprecated)]
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let tls = TlsConfig::builder()
            .provider(TlsProvider::Rustls)
            .unversioned_rustls_crypto_provider(provider)
            .build();
        let agent = ureq::Agent::config_builder().tls_config(tls).build();
        let transport = UreqHttpTransportOptions::from(options).with_agent(agent.new_agent());
        Arc::new(transport.build())
    }
}

/// Reports a failure that no code expects, under its error code. Only the
/// daemon reports these, and it outlives the request, so Sentry's own thread
/// sends the report without holding up the answer.
pub fn report(code: &str) {
    let event = Event {
        level: Level::Error,
        exception: vec![Exception {
            ty: code.to_owned(),
            ..Default::default()
        }]
        .into(),
        ..Default::default()
    };
    sentry::with_scope(
        |scope| scope.set_tag("error.code", code),
        || sentry::capture_event(event),
    );
}

/// Waits at most `wait` for the reports and metrics of this process to leave.
pub fn flush(wait: Duration) {
    if let Some(client) = sentry::Hub::current().client() {
        client.flush(Some(wait));
    }
}

/// Sends one metric record of the queue: a `count`, or a `distribution` in
/// `unit`.
pub fn send_metric(
    kind: &str,
    name: &str,
    value: f64,
    unit: Option<&str>,
    attributes: &Map<String, Value>,
) {
    let attributes = safe_attributes(attributes);
    match kind {
        "count" => {
            let mut metric = sentry::metrics::counter(name.to_owned(), value);
            for (key, value) in attributes {
                metric = metric.attribute(key, value);
            }
            metric.capture();
        }
        "distribution" => {
            let mut metric = sentry::metrics::distribution(name.to_owned(), value);
            if unit == Some("millisecond") {
                metric = metric.unit(Unit::Millisecond);
            }
            for (key, value) in attributes {
                metric = metric.attribute(key, value);
            }
            metric.capture();
        }
        _ => {}
    }
}

/// The attributes that may leave: named ones, and never a path.
fn safe_attributes(attributes: &Map<String, Value>) -> Vec<(String, Value)> {
    let is_path = |text: &str| text.contains('/') || text.contains('\\');
    attributes
        .iter()
        .filter(|(key, _)| METRIC_ATTRIBUTES.contains(&key.as_str()))
        .filter(|(_, value)| match value {
            Value::String(text) => !is_path(text),
            Value::Bool(_) | Value::Number(_) => true,
            _ => false,
        })
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

/// Drops what could name the user, the machine or the data.
pub fn scrub_event(mut event: Event<'static>) -> Option<Event<'static>> {
    event.request = None;
    event.server_name = None;
    event.user = None;
    event.message = None;
    event.logentry = None;
    event.extra.clear();
    event.modules.clear();
    event.contexts.remove("os");
    event.contexts.remove("device");
    for exception in &mut event.exception.values {
        exception.value = None;
        scrub_stacktrace(exception.stacktrace.as_mut());
        scrub_stacktrace(exception.raw_stacktrace.as_mut());
    }
    for thread in &mut event.threads.values {
        scrub_stacktrace(thread.stacktrace.as_mut());
        scrub_stacktrace(thread.raw_stacktrace.as_mut());
    }
    scrub_stacktrace(event.stacktrace.as_mut());
    event.breadcrumbs.values.retain_mut(scrub_crumb);
    Some(event)
}

fn scrub_breadcrumb(mut crumb: Breadcrumb) -> Option<Breadcrumb> {
    scrub_crumb(&mut crumb).then_some(crumb)
}

/// Keeps a breadcrumb without its message and data, and drops network and
/// process ones.
fn scrub_crumb(crumb: &mut Breadcrumb) -> bool {
    let dropped = ["http", "subprocess", "urllib3"];
    if crumb
        .category
        .as_deref()
        .is_some_and(|category| dropped.contains(&category))
    {
        return false;
    }
    crumb.message = None;
    crumb.data.clear();
    true
}

fn scrub_stacktrace(stacktrace: Option<&mut Stacktrace>) {
    for frame in stacktrace
        .into_iter()
        .flat_map(|trace| trace.frames.iter_mut())
    {
        scrub_frame(frame);
    }
}

fn scrub_frame(frame: &mut Frame) {
    frame.abs_path = None;
    frame.context_line = None;
    frame.pre_context.clear();
    frame.post_context.clear();
    frame.vars.clear();
    let name = |path: &String| {
        let name = Path::new(path.as_str()).file_name();
        // A Windows path on another system has no separator that `Path` knows.
        let name = name.map(|name| name.to_string_lossy().into_owned());
        let name = name.unwrap_or_else(|| path.clone());
        name.rsplit(['/', '\\'])
            .next()
            .map(str::to_owned)
            .unwrap_or(name)
    };
    frame.filename = frame.filename.as_ref().map(name);
}

#[cfg(test)]
mod tests {
    use sentry::protocol::{Request, User};

    use super::*;

    #[test]
    fn a_report_leaves_without_messages_paths_or_personal_data() {
        let frame = Frame {
            filename: Some("/home/alice/secret-project/src/main.rs".to_owned()),
            abs_path: Some("/home/alice/secret-project/src/main.rs".to_owned()),
            function: Some("potpie::run".to_owned()),
            context_line: Some("let token = \"hunter-two\";".to_owned()),
            pre_context: vec!["before".to_owned()],
            post_context: vec!["after".to_owned()],
            vars: [("token".to_owned(), "hunter-two".into())]
                .into_iter()
                .collect(),
            ..Default::default()
        };
        let mut event = Event {
            server_name: Some("alice-laptop".into()),
            user: Some(User::default()),
            request: Some(Request::default()),
            exception: vec![Exception {
                ty: "panic".to_owned(),
                value: Some("cannot open /home/alice/secret-project".to_owned()),
                stacktrace: Some(Stacktrace {
                    frames: vec![frame],
                    ..Default::default()
                }),
                ..Default::default()
            }]
            .into(),
            ..Default::default()
        };
        event.extra.insert("path".to_owned(), "/home/alice".into());
        event.breadcrumbs.values.push(Breadcrumb {
            category: Some("http".to_owned()),
            ..Default::default()
        });
        event.breadcrumbs.values.push(Breadcrumb {
            category: Some("command".to_owned()),
            message: Some("read /home/alice".to_owned()),
            ..Default::default()
        });

        let event = scrub_event(event).unwrap();
        let sent = serde_json::to_string(&event).unwrap();
        assert!(!sent.contains("alice"), "{sent}");
        assert!(!sent.contains("hunter-two"), "{sent}");
        assert!(
            !sent.contains("before") && !sent.contains("after"),
            "{sent}"
        );
        let frame = &event.exception.values[0]
            .stacktrace
            .as_ref()
            .unwrap()
            .frames[0];
        assert_eq!(frame.filename.as_deref(), Some("main.rs"));
        assert_eq!(frame.function.as_deref(), Some("potpie::run"));
        assert_eq!(event.breadcrumbs.values.len(), 1);
        assert_eq!(event.exception.values[0].ty, "panic");
    }

    #[test]
    fn a_windows_path_keeps_only_its_file_name() {
        let mut frame = Frame {
            filename: Some(r"C:\Users\alice\potpie\src\main.rs".to_owned()),
            ..Default::default()
        };
        scrub_frame(&mut frame);
        assert_eq!(frame.filename.as_deref(), Some("main.rs"));
    }

    #[test]
    fn a_metric_carries_only_named_attributes_and_no_paths() {
        let attributes = serde_json::json!({
            "command": "search",
            "pot_id": "pot_1",
            "view": "/home/alice/notes",
            "hard": true,
            "result": "ok",
        });
        let kept = safe_attributes(attributes.as_object().unwrap());
        let keys: Vec<_> = kept.iter().map(|(key, _)| key.as_str()).collect();
        assert_eq!(keys, ["command", "hard", "result"]);
    }
}
