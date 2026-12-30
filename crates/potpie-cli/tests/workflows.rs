//! The commands that prepare a machine, choose a host and move data, as a
//! person or a script runs them.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

use potpie_cli::daemon::{DaemonConfig, RunningDaemon};
use potpie_cli::runtime::config::LocalPotCatalog;
use potpie_core::protocol::{
    decode_request, encode_failure, encode_success, BoundaryError, Call, ErrorCategory,
    HandshakeResult, LifecycleState, OperationSet, Payload, RequestBody, Served,
};
use serde_json::{json, Value};
use tempfile::{tempdir, TempDir};

/// A user with a home folder, a checkout and an environment of their own.
struct User {
    folder: TempDir,
    environment: Vec<(&'static str, String)>,
}

impl User {
    fn new() -> Self {
        let folder = tempdir().unwrap();
        for name in ["home", "work", "potpie"] {
            std::fs::create_dir(folder.path().join(name)).unwrap();
        }
        let user = Self {
            folder,
            environment: Vec::new(),
        };
        git(&user.path("work"), &["init", "-q"]);
        let origin = "https://me:secret@github.com/Acme/Shop.git";
        git(&user.path("work"), &["remote", "add", "origin", origin]);
        user
    }

    fn path(&self, name: &str) -> std::path::PathBuf {
        self.folder.path().join(name)
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_potpie"));
        for (name, _) in std::env::vars() {
            if name.starts_with("POTPIE_") || name.starts_with("CONTEXT_ENGINE_") {
                command.env_remove(name);
            }
        }
        command
            // The sinks of an optimized build are Potpie's own.
            .env("POTPIE_SENTRY_ENABLED", "0")
            .env("POTPIE_PRODUCT_ANALYTICS_ENABLED", "0")
            .env("HOME", self.path("home"))
            .env("XDG_CONFIG_HOME", self.path("home").join(".config"))
            .envs(self.environment.iter().map(|(name, value)| (name, value)))
            .current_dir(self.path("work"))
            .arg("--home")
            .arg(self.path("potpie"))
            .arg("--json")
            .args(args);
        command
    }

    fn run(&self, args: &[&str]) -> (i32, Value) {
        let out = self.command(args).output().unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        let answer = serde_json::from_str(&text).unwrap_or_else(|error| {
            let stderr = String::from_utf8_lossy(&out.stderr);
            panic!("{args:?}: {error}\nstdout: {text}\nstderr: {stderr}")
        });
        (out.status.code().unwrap(), answer)
    }

    #[track_caller]
    fn ok(&self, args: &[&str]) -> Value {
        let (code, answer) = self.run(args);
        assert_eq!(code, 0, "{args:?}: {answer}");
        answer
    }

    async fn daemon(&self) -> RunningDaemon {
        let config = DaemonConfig::for_home(self.path("potpie"));
        RunningDaemon::start(config).await.unwrap()
    }
}

fn git(folder: &Path, args: &[&str]) {
    let done = Command::new("git")
        .arg("-C")
        .arg(folder)
        .args(args)
        .output();
    assert!(done.unwrap().status.success());
}

fn is_empty(folder: &Path) -> bool {
    std::fs::read_dir(folder).unwrap().next().is_none()
}

/// Reads one HTTP request with its body.
fn read_request(stream: &mut TcpStream) -> (String, Vec<u8>) {
    let mut bytes = Vec::new();
    let mut block = [0; 4096];
    loop {
        if let Some(head) = bytes.windows(4).position(|four| four == b"\r\n\r\n") {
            let headers = String::from_utf8_lossy(&bytes[..head]).to_lowercase();
            let length = headers
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"));
            let length: usize = length.map_or(0, |length| length.trim().parse().unwrap());
            if bytes.len() >= head + 4 + length {
                return (headers, bytes[head + 4..].to_vec());
            }
        }
        let read = stream.read(&mut block).unwrap();
        assert!(read > 0, "the request ended early");
        bytes.extend_from_slice(&block[..read]);
    }
}

fn serve(answer: impl Fn(&str, &[u8]) -> Vec<u8> + Send + 'static) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let (headers, body) = read_request(&mut stream);
            let body = answer(&headers, &body);
            let head = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n",
                body.len()
            );
            stream.write_all(head.as_bytes()).unwrap();
            stream.write_all(&body).unwrap();
        }
    });
    address
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn setup_prepares_a_machine_and_can_run_again() {
    let user = User::new();
    let setup = ["setup", "--in-process", "--embeddings", "local"];

    let plan = user.ok(&[&setup[..], &["--dry-run"]].concat());
    assert_eq!(plan["steps"].as_array().unwrap().len(), 8);
    assert!(is_empty(&user.path("potpie")) && is_empty(&user.path("home")));

    let first = user.ok(&setup);
    assert_eq!(first["ok"], true, "{first}");
    let states = |report: &Value| -> Vec<String> {
        let steps = report["steps"].as_array().unwrap().iter();
        steps
            .map(|step| step["state"].as_str().unwrap().to_owned())
            .collect()
    };
    assert!(!states(&first).contains(&"failed".to_owned()), "{first}");
    assert!(user.path("home").join(".claude").exists());
    let pots = user.ok(&["pot", "list"]);
    assert_eq!(pots["pots"].as_array().unwrap().len(), 1, "{pots}");

    // The user chooses another pot for the repository. Setup keeps that, and
    // registers the repository once.
    user.ok(&["pot", "create", "mine"]);
    user.ok(&["pot", "default", "set", "mine"]);
    user.ok(&setup);
    let shown = user.ok(&["pot", "default", "show"]);
    assert!(shown.to_string().contains("mine"), "{shown}");
    let sources = user.ok(&["source", "list", "--pot", "default"]);
    assert_eq!(sources["source_count"], 1, "{sources}");
    assert!(!sources.to_string().contains("secret"), "{sources}");
    // One of these commands started it.
    user.ok(&["daemon", "stop"]);

    // The home of the Python release stays as it is.
    let other = User::new();
    std::fs::write(other.path("potpie").join("format.json"), "{}").unwrap();
    let (code, refused) = other.run(&setup);
    assert_eq!((code, &refused["ok"]), (3, &false.into()), "{refused}");
    let left = std::fs::read_dir(other.path("potpie")).unwrap().count();
    assert_eq!(left, 1, "setup wrote to a home that it refused");
}

/// UPG-1 and UPG-8, as a person meets them.
#[test]
fn setup_upgrades_a_python_home_and_puts_it_back() {
    let user = User::new();
    let old = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/homes/2.0.0");
    for file in std::fs::read_dir(old).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), user.path("potpie").join(file.file_name())).unwrap();
    }
    // No upgrade can read it, so it keeps the backup.
    let folder = user.path("potpie").join("context_graph");
    std::fs::create_dir(&folder).unwrap();
    std::fs::write(folder.join("own-notes.txt"), "mine").unwrap();
    let (code, refused) = user.run(&["search", "queue"]);
    assert_eq!((code, &refused["code"]), (2, &json!("home_needs_upgrade")));

    let setup = ["setup", "--in-process", "--agent", "default"];
    let step = &user.ok(&setup)["steps"][0];
    assert_eq!(step["state"], "done", "{step}");
    let again = &user.ok(&setup)["steps"][0];
    assert_eq!(again["state"], "skipped");
    for said in [step, again] {
        assert!(said.to_string().contains("own-notes.txt"), "{said}");
    }
    let back = user.ok(&["setup", "--restore-backup"]);
    assert_eq!(back["restored_format"], 1);
    let (_, refused) = user.run(&["search", "queue"]);
    assert_eq!(refused["code"], "home_needs_upgrade");

    // Without that file, the new stores have everything.
    std::fs::remove_file(folder.join("own-notes.txt")).unwrap();
    std::fs::remove_dir_all(user.path("potpie").join("backups")).unwrap();
    assert_eq!(user.ok(&setup)["steps"][0]["state"], "done");
    assert!(!user.path("potpie").join("backups").exists());
    let (code, refused) = user.run(&["setup", "--restore-backup"]);
    assert_eq!((code, &refused["code"]), (2, &json!("no_backup")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn one_choice_stops_telemetry_for_both_releases() {
    let user = User::new();
    assert_eq!(user.ok(&["telemetry", "status"])["telemetry"], "enabled");
    assert_eq!(user.ok(&["telemetry", "disable"])["telemetry"], "disabled");
    let file = user
        .path("home")
        .join(".config/potpie/telemetry/settings.json");
    let saved: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    assert_eq!(saved, json!({ "enabled": false, "schema_version": 1 }));
    user.ok(&["telemetry", "enable"]);
    std::fs::write(&file, "{").unwrap();
    assert_eq!(user.ok(&["telemetry", "status"])["telemetry"], "disabled");
}

/// The dashboards of 2.1.0 read these events and metrics, and a refusal stops
/// all of them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn telemetry_reports_as_2_1_0_did_until_the_user_refuses() {
    let mut user = User::new();
    let seen = Arc::new(Mutex::new(Vec::<(String, Vec<u8>)>::new()));
    let kept = seen.clone();
    let sink = serve(move |headers, body| {
        let path = headers.split_whitespace().nth(1).unwrap_or_default();
        kept.lock().unwrap().push((path.to_owned(), body.to_vec()));
        b"{}".to_vec()
    });
    let dsn = sink.replace("http://", "http://public@") + "/1";
    user.environment
        .push(("POTPIE_POSTHOG_API_KEY", "phc_test".to_owned()));
    user.environment.push(("POTPIE_POSTHOG_HOST", sink));
    user.environment.push(("POTPIE_SENTRY_DSN", dsn));
    user.environment
        .push(("POTPIE_SENTRY_ENABLED", "1".to_owned()));
    user.environment
        .push(("POTPIE_PRODUCT_ANALYTICS_ENABLED", "1".to_owned()));
    let status = user.ok(&["telemetry", "status"]);
    assert_eq!(status["analytics"], "anonymous");
    user.ok(&["skills", "install", "--agent", "claude"]);

    // A detached process sends them after the command has answered.
    let mut events = Vec::new();
    let mut metrics = String::new();
    for _ in 0..100 {
        for (path, body) in seen.lock().unwrap().drain(..) {
            match path.as_str() {
                "/batch/" => {
                    let batch: Value = serde_json::from_slice(&body).unwrap();
                    assert_eq!(batch["api_key"], "phc_test");
                    events.extend(batch["batch"].as_array().unwrap().clone());
                }
                _ => metrics += &String::from_utf8_lossy(&body),
            }
        }
        if events.len() >= 2 && metrics.matches("ce.cli.invocations_total").count() >= 2 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let names: Vec<_> = events.iter().map(|event| event["event"].clone()).collect();
    assert_eq!(
        names,
        [
            "cli_onboarding_agent_skills_install_outcome",
            "cli_usage_command_succeeded"
        ]
    );
    let identity = user
        .path("home")
        .join(".config/potpie/telemetry/identity.json");
    let identity: Value = serde_json::from_slice(&std::fs::read(identity).unwrap()).unwrap();
    let usage = &events[1];
    assert_eq!(usage["distinct_id"], identity["anonymous_install_id"]);
    let properties = &usage["properties"];
    assert_eq!(properties["command"], "skills install");
    assert_eq!(properties["feature"], "skills");
    assert_eq!(properties["result_kind"], "skills_result");
    assert_eq!(properties["output_mode"], "json");
    assert_eq!(
        properties["anonymous_install_id"],
        identity["anonymous_install_id"]
    );
    assert!(metrics.contains("ce.cli.duration_ms"), "{metrics}");

    user.ok(&["telemetry", "disable"]);
    user.ok(&["skills", "install", "--agent", "claude"]);
    user.ok(&["telemetry", "status"]);
    std::thread::sleep(std::time::Duration::from_secs(2));
    let sent: Vec<_> = seen
        .lock()
        .unwrap()
        .iter()
        .map(|(path, _)| path.clone())
        .collect();
    assert_eq!(sent, Vec::<String>::new());
    let queue = user
        .path("home")
        .join(".config/potpie/telemetry/spool.jsonl");
    assert!(!queue.exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_bulk_run_resumes_and_the_timeline_shows_a_followed_merge() {
    let mut user = User::new();
    let daemon = user.daemon().await;
    user.ok(&["pot", "create", "shop", "--use"]);

    let link = |from: usize| {
        json!({
            "op": "link_entities",
            "subject": format!("service:s{from}"),
            "predicate": "DEPENDS_ON",
            "object": "service:base",
            "description": "it calls base",
        })
        .to_string()
    };
    let lines: Vec<_> = (0..5).map(link).collect();
    let file = user.path("bulk.ndjson");
    std::fs::write(&file, lines.join("\n")).unwrap();
    let file = file.to_str().unwrap();
    let claims = |user: &User| user.ok(&["status"])["data_plane"]["counts"]["claims"].clone();
    let bulk = [
        "graph",
        "bulk",
        "apply",
        "--file",
        file,
        "--chunk-size",
        "2",
        "--idempotency-key",
        "import-1",
    ];
    user.ok(&[&bulk[..], &["--dry-run"]].concat());
    assert_eq!(claims(&user), 0);
    // The first run stops after a part of the input, as after a crash.
    user.ok(&[&bulk[..], &["--start-chunk", "3"]].concat());
    assert_eq!(claims(&user), 1);
    user.ok(&bulk);
    user.ok(&[&bulk[..], &["--verify"]].concat());
    assert_eq!(claims(&user), 5);
    let commits = user.ok(&["graph", "commits"]);
    let commits = commits["result"]["headers"].as_array().unwrap().len();
    assert_eq!(commits, 3);

    let body = json!({
        "action": "closed",
        "repository": { "id": 6, "private": false, "full_name": "acme/shop" },
        "pull_request": {
            "id": 101, "number": 1, "merged": true, "title": "Retry late payments",
            "merged_at": "2026-01-01T10:00:00Z",
        },
    });
    let event = json!({
        "schema_version": 1, "feed_id": "feed", "account_id": "account",
        "source_id": "github:6", "provider": "github", "delivery_id": "d1",
        "event_type": "pull_request", "received_at": "2026-01-02T00:00:00Z",
        "raw_payload": body.to_string(), "access": "event", "event_id": "[\"github\",\"d1\"]",
    });
    let ledger = serve(move |headers, _| {
        assert!(headers.contains("authorization: bearer feed-key"));
        let is_first = headers.contains("after=0&") || headers.contains("after=0 ");
        let page = json!({
            "stream_instance": "a".repeat(64),
            "events": if is_first { vec![event.clone()] } else { vec![] },
            "next_cursor": "1",
            "has_more": false,
        });
        page.to_string().into_bytes()
    });
    let follow = ["ledger", "follow", "--source", "github:6", "--once"];
    let (code, refused) = user.run(&follow);
    assert_eq!(code, 1, "a feed needs a named pot: {refused}");
    user.environment = vec![
        ("POTPIE_LEDGER_URL", ledger),
        ("POTPIE_LEDGER_TOKEN", "feed-key".to_owned()),
        ("POTPIE_LEDGER_FEED_ID", "feed".to_owned()),
    ];
    let follow = [&follow[..], &["--pot", "shop"]].concat();
    assert_eq!(user.ok(&follow)["verified"], 1);
    assert_eq!(user.ok(&follow)["verified"], 0);
    let progress = ["ledger", "progress", "--source", "github:6"];
    let progress = user.ok(&[&progress[..], &["--pot", "shop"]].concat());
    assert_eq!(progress["feed_id"], "feed", "{progress}");
    let timeline = user.ok(&["timeline", "recent"]);
    assert!(timeline.to_string().contains("acme/shop"), "{timeline}");

    let (code, refused) = user.run(&["pot", "archive", "shop"]);
    assert_eq!(code, 1, "{refused}");
    let gone = user.ok(&["pot", "archive", "shop", "--confirm"]);
    assert_eq!(gone["graph_reset"], true, "{gone}");
    let (code, refused) = user.run(&["search", "base", "--pot", "shop"]);
    assert_eq!(
        (code, &refused["code"]),
        (1, &"pot_archived".into()),
        "{refused}"
    );
    daemon.shutdown().await;
}

/// A managed host with the pots of `home`, one key, and the grants in memory.
fn managed_host(home: &Path, requests: Arc<Mutex<Vec<String>>>) -> String {
    let pots = LocalPotCatalog::new(home);
    let grants = Mutex::new(Vec::<Value>::new());
    let served = Served::catalog(OperationSet::HOST.union(OperationSet::ENGINE));
    serve(move |headers, body| {
        requests
            .lock()
            .unwrap()
            .push(String::from_utf8_lossy(body).into_owned());
        let request = decode_request(body, &served).unwrap();
        let (version, id) = (request.protocol_version, request.request_id);
        if !headers.contains("authorization: bearer host-key") {
            let error = BoundaryError::new(
                ErrorCategory::Authentication,
                "unauthorized",
                "the key is wrong",
            );
            return encode_failure(version, &id, &error);
        }
        let operation = match request.body {
            RequestBody::Handshake(_) => {
                let answer = HandshakeResult {
                    protocol_min: 3,
                    protocol_max: 3,
                    instance_id: "host".to_owned(),
                    lifecycle_state: LifecycleState::Ready,
                    capabilities: vec!["host.pot_list".to_owned()],
                    operation_catalog_fingerprint: "another release".to_owned(),
                    compatibility_ticket: String::new(),
                };
                return encode_success(version, &id, &answer).unwrap();
            }
            RequestBody::Operation(operation) => operation,
            other => panic!("{other:?}"),
        };
        let Call::Catalog(payload) = operation.call else {
            panic!("an extension");
        };
        let mut grants = grants.lock().unwrap();
        let grant = |actor: &str, role: &Value| json!({ "actor_id": actor, "role": role });
        let answer = match payload {
            Payload::HostGrantSet(asked) => {
                let role = Value::from(asked.role);
                grants.retain(|grant| grant["actor_id"] != asked.actor_id.as_str());
                grants.push(grant(&asked.actor_id, &role));
                grants.last().unwrap().clone()
            }
            Payload::HostGrantList(_) => json!({ "grants": *grants }),
            Payload::HostGrantRevoke(asked) => {
                let before = grants.len();
                grants.retain(|grant| grant["actor_id"] != asked.actor_id.as_str());
                json!({ "actor_id": asked.actor_id, "revoked": grants.len() < before })
            }
            Payload::DataPlaneStatus(_) => json!({ "counts": { "claims": 7 } }),
            // A host has no folder of its caller.
            other => match pots.answer(&operation.selector, other) {
                Ok(answer) => serde_json::to_value(answer).unwrap(),
                Err(error) => return encode_failure(version, &id, &error),
            },
        };
        encode_success(version, &id, &answer).unwrap()
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_managed_host_gets_its_own_key_and_no_local_path() {
    let mut user = User::new();
    let far = tempdir().unwrap();
    let requests = Arc::default();
    let host = managed_host(far.path(), Arc::clone(&requests));

    // A literal key is refused, and a wrong one is not stored.
    let (code, _) = user.run(&["host", "set", &host, "--token", "host-key"]);
    assert_eq!(code, 1);
    user.environment = vec![
        ("POTPIE_MANAGED_URL", host.clone()),
        ("POTPIE_MANAGED_TOKEN", "wrong".to_owned()),
    ];
    let (code, refused) = user.run(&["pot", "list", "--managed"]);
    assert_eq!(code, 2, "{refused}");
    let (code, refused) = user.run(&["--host", "managed", "whoami"]);
    assert_eq!(code, 4, "{refused}");

    user.environment[1].1 = "host-key".to_owned();
    user.ok(&["host", "use", "managed"]);
    let created = user.ok(&["pot", "create", "shared", "--use"]);
    assert_eq!(created["name"], "shared", "{created}");
    assert!(!user.path("potpie").join("pots.json").exists());
    user.ok(&["source", "add", "repo", "."]);
    let sources = user.ok(&["source", "list"]);
    assert_eq!(sources["sources"][0]["location"], "github.com/acme/shop");

    let granted = user.ok(&["pot", "grant", "shared", "ana", "--role", "reader"]);
    assert_eq!(granted["role"], "reader", "{granted}");
    let listed = user.ok(&["pot", "grants", "managed:shared"]);
    assert_eq!(listed["grants"].as_array().unwrap().len(), 1, "{listed}");
    let revoked = user.ok(&["pot", "revoke", "shared", "ana"]);
    assert_eq!(revoked["revoked"], true, "{revoked}");
    let (code, _) = user.run(&["pot", "grants", "local:shared"]);
    assert_ne!(code, 0, "a local pot has nobody to share with");

    let requests = requests.lock().unwrap();
    let work = user.path("work");
    let work = work.to_str().unwrap();
    for request in requests.iter() {
        assert!(!request.contains(work), "{request}");
        assert!(!request.contains("me:secret"), "{request}");
    }

    // A host that cannot be used is not the local one.
    user.environment[0].1 = "http://graph.example".to_owned();
    let (code, refused) = user.run(&["pot", "create", "stray"]);
    assert_eq!(code, 1, "{refused}");
    assert!(!user.path("potpie").join("pots.json").exists());
}

/// SEL-1: setup must not give a new pot the ID of another one as its name.
#[test]
fn setup_never_names_a_pot_after_an_id() {
    let user = User::new();
    let old = user.ok(&["pot", "create", "old"])["id"].clone();
    let live = user.ok(&["pot", "create", "live"])["id"].clone();
    let other = user.ok(&["pot", "create", "other", "--use"]);
    LocalPotCatalog::new(user.path("potpie"))
        .archive("old")
        .unwrap();
    let setup = |pot: &Value| {
        let pot = pot.as_str().unwrap();
        let options = [
            "--in-process",
            "--embeddings",
            "local",
            "--agent",
            "default",
        ];
        user.run(&[&["--pot", pot, "setup"], &options[..]].concat())
    };
    let (code, refused) = setup(&old);
    assert_eq!((code, &refused["code"]), (1, &json!("pot_archived")));
    assert_eq!(user.ok(&["pot", "info"])["active_pot"]["id"], other["id"]);

    let (code, done) = setup(&live);
    assert_eq!(code, 0, "{done}");
    assert_eq!(user.ok(&["pot", "info"])["active_pot"]["id"], live);
    let pots = user.ok(&["pot", "list", "--archived"]);
    assert_eq!(pots["pots"].as_array().unwrap().len(), 3, "{pots}");
    let linked = user.ok(&["pot", "linked", "--summary"]);
    assert_eq!(linked["candidates"][0]["pot_id"], live, "{linked}");
}

/// CLI-4: another process activates a pot while the input is still open.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_bulk_run_stays_in_the_pot_that_it_reports() {
    let user = User::new();
    let daemon = user.daemon().await;
    let first = user.ok(&["pot", "create", "first", "--use"])["id"].clone();
    user.ok(&["pot", "create", "second"]);
    let mut bulk = user
        .command(&["graph", "bulk", "apply"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    // Long enough for the command to wait for its input.
    std::thread::sleep(std::time::Duration::from_millis(500));
    user.ok(&["use", "second"]);
    let entity = json!({ "op": "link_entities", "subject": "service:a", "predicate": "DEPENDS_ON",
        "object": "service:b", "description": "a calls b" });
    let mut input = bulk.stdin.take().unwrap();
    input.write_all(entity.to_string().as_bytes()).unwrap();
    drop(input);
    let done = bulk.wait_with_output().unwrap();
    let answer: Value = serde_json::from_slice(&done.stdout).unwrap();
    assert_eq!(answer["ok"], true, "{answer}");
    assert_eq!(answer["pot_id"], first, "{answer}");
    let claims = |pot| {
        let status = user.ok(&["status", "--pot", pot]);
        status["data_plane"]["counts"]["claims"].clone()
    };
    assert_eq!((claims("first"), claims("second")), (json!(1), json!(0)));
    daemon.shutdown().await;
}

/// SEL-6: a path can look like a remote.
#[test]
fn a_local_path_with_an_at_sign_stays_a_path() {
    let user = User::new();
    let checkout = user.path("dev@team").join("Repo");
    std::fs::create_dir_all(&checkout).unwrap();
    let checkout = checkout.canonicalize().unwrap();
    user.ok(&["pot", "create", "mine"]);
    user.ok(&["pot", "create", "other", "--use"]);
    let path = checkout.to_str().unwrap();
    let added = user.ok(&["source", "add", "repo", path, "--pot", "mine"]);
    assert_eq!(
        (&added["location"], &added["repo_key"]),
        (&json!(path), &json!(path))
    );
    let linked = user.ok(&["pot", "linked", "--repo", path, "--summary"]);
    assert_eq!(linked["candidates"][0]["name"], "mine", "{linked}");
    let pots = LocalPotCatalog::new(user.path("potpie"));
    assert_eq!(pots.checkout(None, &checkout).unwrap().name, "mine");
}

/// CLI-7.
#[test]
fn a_dry_run_restores_nothing() {
    let user = User::new();
    let (code, refused) = user.run(&["setup", "--dry-run", "--restore-backup"]);
    assert_eq!((code, &refused["code"]), (1, &json!("usage_error")));
}

/// PRO-14: a host that refuses the size of a request did not run it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_large_import_works_and_a_refused_size_is_certain() {
    let mut user = User::new();
    let daemon = user.daemon().await;
    // The web framework allows 2 MiB by itself.
    let section = |at: usize| format!("# Part {at}\n\n{}\n\n", "Some plain words. ".repeat(60));
    let text: String = (0..2500).map(section).collect();
    assert!(text.len() > 2 << 20);
    std::fs::write(user.path("work").join("large.md"), text).unwrap();
    let import = ["resource", "import", "large.md", "--doc", "large"];
    user.ok(&import);
    daemon.shutdown().await;

    // A gateway in front of a managed host has its own limit and its own page.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            read_request(&mut stream);
            let answer = "HTTP/1.1 413 Too Large\r\ncontent-length: 4\r\n\
                          connection: close\r\n\r\nbig!";
            stream.write_all(answer.as_bytes()).unwrap();
        }
    });
    user.environment = vec![
        ("POTPIE_MANAGED_URL", address),
        ("POTPIE_MANAGED_TOKEN", "key".to_owned()),
    ];
    let managed = [&["--host", "managed", "--pot", "shop"][..], &import].concat();
    let (code, refused) = user.run(&managed);
    assert_eq!((code, &refused["code"]), (1, &json!("request_too_large")));
    assert!(refused["detail"].is_null(), "{refused}");
}

/// CLI-2: people type keys into addresses, and no answer repeats one.
#[test]
fn no_answer_repeats_the_key_in_an_address() {
    let mut user = User::new();
    let secret = "https://me:hunter2@ledger.example/x?key=hunter2#hunter2";
    user.environment = vec![("POTPIE_MANAGED_URL", secret.to_owned())];
    let host = ["host", "set", "http://127.0.0.1:9", "--no-check"];
    let commands: [&[&str]; 8] = [
        &["config", "set", "ledger.url", secret],
        &["config", "get", "ledger.url"],
        &["config", "explain", "ledger.url"],
        &["config", "list"],
        &["ledger", "status"],
        &["ledger", "use", "self-hosted", secret],
        &["setup", "--dry-run", "--repo", secret],
        &host,
    ];
    for command in commands {
        let answer = user.ok(command).to_string();
        assert!(!answer.contains("hunter2"), "{command:?}: {answer}");
    }
    let shadowed = &user.ok(&host)["shadowed_by_env"];
    assert_eq!(shadowed, "POTPIE_MANAGED_URL");
}

/// CLI-7: setup keeps the settings that work and does not hide a failure.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn setup_never_stores_settings_that_stop_the_daemon() {
    let user = User::new();
    let daemon = user.daemon().await;
    let with = |options: &[&str]| user.run(&[&["setup", "--in-process"], options].concat());
    let (code, done) = with(&["--agent", "default", "--embeddings", "local"]);
    assert_eq!(code, 0, "{done}");
    let next = done["next_steps"].to_string();
    assert!(next.contains("potpie daemon restart"), "{next}");
    let (_, again) = with(&["--agent", "default", "--embeddings", "local"]);
    let next = again["next_steps"].to_string();
    assert!(!next.contains("potpie daemon restart"), "{next}");

    let broken = ["--embeddings", "onnx", "--embedding-model", "not-a-model"];
    let (code, failed) = with(&[&broken[..], &["--agent", "default"]].concat());
    assert_eq!((code, &failed["ok"]), (3, &json!(false)), "{failed}");
    let stored = user.ok(&["config", "list"]);
    assert_eq!(stored["config"]["embedder"], "local", "{stored}");
    assert!(stored["config"]["embedding_model"].is_null(), "{stored}");

    let (code, refused) = with(&["--agent", "nobody"]);
    assert_eq!((code, &refused["code"]), (1, &json!("validation_error")));
    daemon.shutdown().await;
}

/// CLI-4: a dry run takes no key, and no command replaces a file unasked.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_dry_run_and_an_export_leave_other_files_and_keys_alone() {
    let user = User::new();
    let daemon = user.daemon().await;
    let work = user.path("work");
    let write = |name: &str| {
        let operation = json!({
            "op": "upsert_entity",
            "subject": { "key": format!("service:{name}"), "type": "Service", "name": name },
        });
        let input = json!({ "operations": [operation] }).to_string();
        std::fs::write(work.join("input.json"), &input).unwrap();
        input
    };
    let bulk = |more: &[&str]| {
        let apply = ["graph", "bulk", "apply", "--file", "input.json"];
        user.run(&[&apply[..], &["--idempotency-key", "k"], more].concat())
    };
    let input = write("a");
    std::os::unix::fs::symlink("input.json", work.join("alias.json")).unwrap();
    for manifest in ["input.json", "../work/input.json", "alias.json"] {
        let (code, refused) = bulk(&["--dry-run", "--manifest", manifest]);
        assert_eq!(code, 1, "{refused}");
        let left = std::fs::read_to_string(work.join("input.json")).unwrap();
        assert_eq!(left, input);
    }
    let (code, checked) = bulk(&["--dry-run", "--manifest", "report.json"]);
    assert_eq!(code, 0, "{checked}");
    // Other input under the same key. Only a commit takes the key.
    write("b");
    let (code, done) = bulk(&["--manifest", "report.json"]);
    assert_eq!(code, 0, "{done}");
    let report = std::fs::read(work.join("report.json")).unwrap();
    let report: Value = serde_json::from_slice(&report).unwrap();
    assert_eq!(report["chunks_committed"], 1, "{report}");

    std::fs::write(work.join("other.json.partial"), "mine").unwrap();
    user.ok(&["graph", "export", "other.json"]);
    let partial = std::fs::read_to_string(work.join("other.json.partial"));
    assert_eq!(partial.unwrap(), "mine");
    assert_ne!(user.run(&["graph", "export", "other.json"]).0, 0);
    user.ok(&["graph", "export", "other.json", "--overwrite"]);
    daemon.shutdown().await;
}
