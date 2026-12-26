//! A commit whose reply gets lost is sent once and still reports its receipt
//! (PRO-14).
#![cfg(unix)]

use std::io::{Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use potpie_cli::daemon::{DaemonConfig, RunningDaemon};
use serde_json::{json, Value};

/// Reads one HTTP message, which has a content length.
fn read_message(stream: &mut UnixStream) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut block = [0; 4096];
    loop {
        let read = stream.read(&mut block).unwrap_or(0);
        bytes.extend_from_slice(&block[..read]);
        let Some(head) = bytes.windows(4).position(|four| four == b"\r\n\r\n") else {
            assert!(read > 0, "the message ended early");
            continue;
        };
        let headers = String::from_utf8_lossy(&bytes[..head]).to_lowercase();
        let length = headers
            .lines()
            .find_map(|line| line.strip_prefix("content-length:"));
        let length: usize = length.unwrap().trim().parse().unwrap();
        if bytes.len() >= head + 4 + length {
            return bytes;
        }
        assert!(read > 0, "the message ended early");
    }
}

/// The same receipt, as a pot answers after a reset took the commit back.
fn as_undone(reply: &[u8]) -> Vec<u8> {
    let head = reply.windows(4).position(|four| four == b"\r\n\r\n");
    let mut body: Value = serde_json::from_slice(&reply[head.unwrap() + 4..]).unwrap();
    let receipt = &mut body["outcome"]["value"];
    assert_eq!(receipt["status"], "committed", "{receipt}");
    receipt["status"] = "undone".into();
    receipt["ok"] = false.into();
    let body = body.to_string();
    let head = "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nconnection: close";
    format!("{head}\r\ncontent-length: {}\r\n\r\n{body}", body.len()).into_bytes()
}

fn cli(home: &Path, args: &[&str]) -> (i32, Value) {
    let out = Command::new(env!("CARGO_BIN_EXE_potpie"))
        .arg("--home")
        .arg(home)
        .arg("--json")
        .args(args)
        .current_dir(home)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    let answer = serde_json::from_str(&text);
    (
        out.status.code().unwrap(),
        answer.unwrap_or_else(|e| panic!("{e}: {text}")),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lost_commit_reply_ends_in_its_receipt_or_in_unknown() {
    let folder = tempfile::tempdir().unwrap();
    let home = folder.path();
    let _daemon = RunningDaemon::start(DaemonConfig::for_home(home))
        .await
        .unwrap();

    // A proxy between the CLI and the daemon drops the replies it is told to.
    let discovery = home.join("discovery.json");
    let mut found: Value = serde_json::from_slice(&std::fs::read(&discovery).unwrap()).unwrap();
    let real = found["transport"]["address"].as_str().unwrap().to_owned();
    let proxy = home.join("proxy.sock");
    found["transport"]["address"] = proxy.to_str().unwrap().into();
    std::fs::write(&discovery, found.to_string()).unwrap();
    let commits = Arc::new(AtomicUsize::new(0));
    let hide_receipt = Arc::new(AtomicUsize::new(0));
    let undo = Arc::new(AtomicUsize::new(0));
    let listener = UnixListener::bind(&proxy).unwrap();
    let (seen, hidden) = (Arc::clone(&commits), Arc::clone(&hide_receipt));
    let undone = Arc::clone(&undo);
    std::thread::spawn(move || {
        for client in listener.incoming() {
            let mut client = client.unwrap();
            let request = read_message(&mut client);
            let text = String::from_utf8_lossy(&request);
            let is = |name: &str| text.contains(&format!("\"operation\":\"{name}\""));
            let mut daemon = UnixStream::connect(&real).unwrap();
            daemon.write_all(&request).unwrap();
            let reply = read_message(&mut daemon);
            if is("commit") {
                seen.fetch_add(1, Ordering::SeqCst);
                continue;
            }
            if is("commit_status") && hidden.load(Ordering::SeqCst) == 1 {
                continue;
            }
            if is("commit_status") && undone.load(Ordering::SeqCst) == 1 {
                client.write_all(&as_undone(&reply)).unwrap();
                continue;
            }
            client.write_all(&reply).unwrap();
        }
    });

    let propose = |object: &str| {
        let file = home.join("mutation.json");
        let mutation = json!({
            "op": "link_entities",
            "subject": "service:web",
            "predicate": "DEPENDS_ON",
            "object": object,
            "description": "web calls it",
        });
        std::fs::write(&file, mutation.to_string()).unwrap();
        let (code, plan) = cli(
            home,
            &["graph", "propose", "--file", file.to_str().unwrap()],
        );
        assert_eq!(code, 0, "{plan}");
        plan["result"]["plan_id"].as_str().unwrap().to_owned()
    };

    let plan = propose("service:api");
    let (code, done) = cli(home, &["graph", "commit", &plan, "--verify"]);
    assert_eq!(code, 0, "{done}");
    assert_eq!(done["result"]["status"], "committed");
    assert_eq!(done["result"]["verification"]["ok"], true, "{done}");
    assert_eq!(commits.load(Ordering::SeqCst), 1);

    // Someone reset the pot before the CLI read the receipt. That is an answer.
    undo.store(1, Ordering::SeqCst);
    let plan = propose("service:queue");
    let (code, undone) = cli(home, &["graph", "commit", &plan]);
    assert_eq!(code, 1, "{undone}");
    assert_eq!(undone["error"]["code"], "undone", "{undone}");
    assert_eq!(commits.load(Ordering::SeqCst), 2);
    undo.store(0, Ordering::SeqCst);

    // Without a receipt the CLI says that it does not know, and stops.
    hide_receipt.store(1, Ordering::SeqCst);
    let plan = propose("service:db");
    let (code, lost) = cli(home, &["graph", "commit", &plan]);
    assert_eq!(code, 2, "{lost}");
    assert_eq!(lost["error"]["detail"]["outcome_unknown"], true, "{lost}");
    let next = lost["recommended_next_action"].as_str().unwrap();
    assert!(
        next.contains(&format!("graph history --plan {plan}")),
        "{next}"
    );
    assert_eq!(commits.load(Ordering::SeqCst), 3);
}
