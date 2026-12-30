//! How the CLI starts, finds and stops the daemon of a home, with the real
//! program. `cargo build --workspace` makes that program.
#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

fn command(folder: &Path, home: &str, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_potpie"));
    for (name, _) in std::env::vars() {
        if name.starts_with("POTPIE_") || name.starts_with("CONTEXT_ENGINE_") {
            command.env_remove(name);
        }
    }
    // The sinks of an optimized build are Potpie's own.
    command.env("POTPIE_SENTRY_ENABLED", "0");
    command.env("POTPIE_PRODUCT_ANALYTICS_ENABLED", "0");
    command.current_dir(folder).args(["--json", "--home", home]);
    command.args(args).stdout(Stdio::piped());
    command
}

fn run(folder: &Path, home: &str, args: &[&str]) -> (i32, Value) {
    let out = command(folder, home, args).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    let answer = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
    (out.status.code().unwrap(), answer)
}

fn signal(name: &str, pid: &Value) {
    let pid = pid.to_string();
    let sent = Command::new("kill").args([name, &pid]).status().unwrap();
    assert!(sent.success());
}

#[test]
fn one_stop_ends_what_many_starts_began() {
    let folder = tempfile::tempdir().unwrap();
    let folder = folder.path();
    let started: Vec<_> = (0..4)
        .map(|_| {
            command(folder, "home", &["daemon", "start"])
                .spawn()
                .unwrap()
        })
        .collect();
    let pids: Vec<Value> = started
        .into_iter()
        .map(|child| {
            let out = child.wait_with_output().unwrap();
            let answer: Value = serde_json::from_slice(&out.stdout).unwrap();
            assert!(out.status.success(), "{answer}");
            answer["pid"].clone()
        })
        .collect();
    assert!(pids.iter().all(|pid| *pid == pids[0]), "{pids:?}");

    // A relative home names the same daemon from another folder.
    std::fs::create_dir(folder.join("inside")).unwrap();
    let (code, status) = run(&folder.join("inside"), "../home", &["daemon", "status"]);
    assert_eq!((code, &status["pid"]), (0, &pids[0]), "{status}");

    assert_eq!(run(folder, "home", &["daemon", "stop"]).0, 0);
    // A daemon that waited for the first one would be here within a moment.
    std::thread::sleep(Duration::from_millis(1500));
    let (code, status) = run(folder, "home", &["daemon", "status"]);
    assert_eq!((code, &status["code"]), (2, &json!("daemon_not_running")));
    // Stopping it again changes nothing, and is no failure.
    let (code, again) = run(folder, "home", &["daemon", "stop"]);
    assert_eq!((code, &again["running"]), (0, &json!(false)), "{again}");
    // Its log says when it was ready and when it stopped.
    let (_, logs) = run(folder, "home", &["daemon", "logs"]);
    let logs = logs["lines"].to_string();
    assert!(
        logs.contains("is ready") && logs.contains("stopped"),
        "{logs}"
    );
}

#[test]
fn a_daemon_that_hangs_or_cannot_be_found_is_named() {
    let folder = tempfile::tempdir().unwrap();
    let folder = folder.path();
    let daemon = |action: &str| run(folder, "home", &["daemon", action]);
    let (code, status) = daemon("start");
    assert_eq!(code, 0, "{status}");
    let pid = &status["pid"];

    signal("-STOP", pid);
    for action in ["status", "start", "restart"] {
        let before = Instant::now();
        let (code, hung) = daemon(action);
        assert_eq!((code, &hung["code"]), (2, &json!("daemon_unresponsive")));
        assert!(hung.to_string().contains(&pid.to_string()), "{hung}");
        assert!(before.elapsed() < Duration::from_secs(15), "{action}");
    }
    signal("-CONT", pid);

    // The daemon still has the stores, so a second one cannot replace it.
    let discovery = folder.join("home/discovery.json");
    let aside = folder.join("aside.json");
    std::fs::rename(&discovery, &aside).unwrap();
    let (code, lost) = daemon("restart");
    assert_eq!((code, &lost["code"]), (2, &json!("home_in_use")), "{lost}");
    std::fs::rename(&aside, &discovery).unwrap();
    assert_eq!(&daemon("status").1["pid"], pid);

    let credential = folder.join("home/daemon.credential");
    let open = |mode| {
        let mode = std::fs::Permissions::from_mode(mode);
        std::fs::set_permissions(&credential, mode).unwrap();
    };
    open(0o644);
    let (_, refused) = daemon("status");
    assert_eq!(refused["code"], "local_state_unreadable", "{refused}");
    open(0o600);
    assert_eq!(daemon("stop").0, 0);
}

#[test]
fn a_daemon_that_cannot_start_says_why_at_once() {
    let folder = tempfile::tempdir().unwrap();
    let folder = folder.path();
    std::fs::create_dir(folder.join("home")).unwrap();
    let settings = json!({ "global": { "embedder": "onnx", "embedding_model": "not-a-model" } });
    std::fs::write(folder.join("home/config.json"), settings.to_string()).unwrap();
    let before = Instant::now();
    let (code, failed) = run(folder, "home", &["daemon", "start"]);
    assert_eq!((code, &failed["code"]), (2, &json!("daemon_start_failed")));
    let message = failed["message"].as_str().unwrap();
    assert!(message.contains("embedder"), "{message}");
    assert!(before.elapsed() < Duration::from_secs(4));

    // Its log says it too, also to someone who asks for the last minutes.
    let (_, logs) = run(folder, "home", &["daemon", "logs", "--since", "15m"]);
    let logs = logs["lines"].to_string();
    assert!(logs.contains("failed to start"), "{logs}");
}
