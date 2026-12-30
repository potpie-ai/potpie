//! End-to-end integration test exercising the real `potpie` native CLI binary
//! against a live `potpie-daemon` over Unix domain socket (`POST /v1/operations`)
//! and loopback UI HTTP (`/ui/api/handoff`).

use std::path::Path;
use std::process::Command;

use potpie_cli::daemon::{DaemonConfig, RunningDaemon};
use tempfile::tempdir;

fn potpie_bin() -> &'static str {
    env!("CARGO_BIN_EXE_potpie")
}

fn run_cli(home: &Path, args: &[&str]) -> (i32, serde_json::Value) {
    let out = Command::new(potpie_bin())
        .arg("--home")
        .arg(home)
        .arg("--json")
        .args(args)
        .output()
        .expect("spawn potpie binary");
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let parsed: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
        panic!("invalid JSON stdout (exit {code}): {e}\nstdout: {stdout}\nstderr: {stderr}")
    });
    match args.first() {
        Some(&"graph") => (code, open_envelope(parsed)),
        _ => (code, parsed),
    }
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ui_prints_a_fresh_handoff_url_when_the_browser_launch_fails() {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    let dir = tempdir().unwrap();
    let home = dir.path();
    let daemon = RunningDaemon::start(DaemonConfig::for_home(home))
        .await
        .unwrap();
    let launcher = home.join("xdg-open");
    let attempted_url = home.join("attempted-url");
    let run = |args: &[&str]| {
        let out = Command::new(potpie_bin())
            .arg("--home")
            .arg(home)
            .args(args)
            .env("PATH", home)
            .env("POTPIE_TEST_BROWSER_URL", &attempted_url)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{:?}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    };
    let warning = "Failed to open browser. Open the printed URL manually.";

    // The launcher is missing.
    let missing: serde_json::Value = serde_json::from_str(&run(&["--json", "ui"])).unwrap();
    assert_eq!(missing["warning"], warning);
    assert!(missing["url"].as_str().unwrap().contains("&k="));

    fs::write(
        &launcher,
        "#!/bin/sh\nprintf '%s' \"$1\" > \"$POTPIE_TEST_BROWSER_URL\"\nexit 1\n",
    )
    .unwrap();
    fs::set_permissions(&launcher, fs::Permissions::from_mode(0o700)).unwrap();

    let no_open: serde_json::Value =
        serde_json::from_str(&run(&["--json", "ui", "--no-open"])).unwrap();
    assert!(no_open["warning"].is_null());
    assert!(!attempted_url.exists());

    let failed: serde_json::Value = serde_json::from_str(&run(&["--json", "ui"])).unwrap();
    assert_eq!(failed["warning"], warning);
    let fresh_url = failed["url"].as_str().unwrap();
    assert!(fresh_url.contains("&k="));
    assert_ne!(fresh_url, fs::read_to_string(&attempted_url).unwrap());

    let printed = run(&["ui"]);
    assert!(printed.contains(warning), "{printed}");
    assert!(printed.contains("&k="), "{printed}");
    assert!(!printed.contains(&fs::read_to_string(&attempted_url).unwrap()));
    daemon.shutdown().await;
}

/// Checks the envelope of a `graph` command (CLI-3), and takes out its result
/// or the detail of its error.
fn open_envelope(mut envelope: serde_json::Value) -> serde_json::Value {
    let command = envelope["command"].as_str().unwrap();
    assert!(command.starts_with("graph."), "{envelope}");
    assert_eq!(envelope["graph_contract_version"], "v2");
    assert!(envelope["warnings"].is_array() && envelope["unsupported"].is_array());
    if envelope["ok"] == true {
        assert!(envelope["pot_id"].is_string(), "{envelope}");
        assert!(envelope.get("error").is_none(), "{envelope}");
        return envelope["result"].take();
    }
    assert!(envelope["result"].is_null(), "{envelope}");
    assert!(!envelope["error"]["message"].as_str().unwrap().is_empty());
    envelope["error"]["detail"].take()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cli_e2e_over_real_daemon_uds_and_ui_handoff() {
    let dir = tempdir().unwrap();
    let home = dir.path();

    // Before daemon starts, `daemon status` exits with code 2 (unavailable) and JSON error envelope.
    let (code, err) = run_cli(home, &["daemon", "status"]);
    assert_eq!(code, 2, "expected EXIT_UNAVAILABLE: {err}");
    assert!(err.get("code").is_some());
    assert!(err.get("message").is_some());
    assert!(err.get("recommended_next_action").is_some());

    // Start real daemon on UDS + ephemeral loopback UI port.
    let daemon = RunningDaemon::start(DaemonConfig::for_home(home))
        .await
        .unwrap();

    // 1. `pot list` and `pot create`
    let (code, val) = run_cli(home, &["pot", "create", "payments", "--use"]);
    assert_eq!(code, 0, "{val}");
    assert_eq!(val["created"], true);
    assert_eq!(val["name"], "payments");
    assert_eq!(val["active"], true);

    // 2. `config set` / `config get`
    let (code, val) = run_cli(home, &["config", "set", "embedder", "local"]);
    assert_eq!(code, 0, "{val}");
    assert_eq!(val["value"], "local");
    assert_eq!(val["persisted"], true);

    // 3. `record` saves once, and refuses what the record type does not allow
    let record = |args: &[&str]| run_cli(home, &[&["record"], args].concat());
    let decision = [
        "--type",
        "decision",
        "--summary",
        "payments-api persists transactions in stripe-ledger",
        "--detail",
        "rationale=One writer, so x=y holds",
        "--detail",
        "affects_refs=datastore:stripe-ledger",
        "--detail",
        "affects_refs=service:checkout-web",
        "--scope",
        "service:payments-api, environment:prod",
    ];
    let (code, val) = record(&decision);
    assert_eq!(code, 0, "{val}");
    assert_eq!(val["status"], "recorded");
    assert_eq!(val["mutations_applied"], 3);
    let (code, again) = record(&decision);
    assert_eq!(code, 0, "{again}");
    assert_eq!(again["status"], "duplicate");
    assert_eq!(again["record_id"], val["record_id"]);
    let (code, refused) = record(&["--type", "decision", "--summary", "no reason given"]);
    assert_eq!(code, 1, "{refused}");
    assert_eq!(
        refused["message"],
        "decision: 'rationale' must be a non-empty string"
    );
    let (code, refused) = record(&["--type", "fix", "--summary", "s", "--detail", "steps"]);
    assert_eq!(code, 1, "{refused}");

    // 4. `search` finds the recorded claims
    let (code, val) = run_cli(home, &["search", "payments stripe ledger"]);
    assert_eq!(code, 0, "{val}");
    let items = val["items"].as_array().unwrap();
    assert_eq!(items.len(), 3, "{val}");
    assert!(items.iter().all(|item| item["include"] == "decisions"));
    let narrow = ["search", "payments stripe ledger", "--limit", "2"];
    let (code, val) = run_cli(
        home,
        &[&narrow[..], &["--include", "decisions,wishes"]].concat(),
    );
    assert_eq!(code, 0, "{val}");
    assert_eq!(val["items"].as_array().unwrap().len(), 2);
    assert_eq!(val["metadata"]["omitted_by_total_budget"]["decisions"], 0);
    assert_eq!(val["metadata"]["more_results_available"], true);
    assert_eq!(val["unsupported_includes"][0]["name"], "wishes");

    // 5. `graph propose` + `graph commit` + `graph commits`
    let mutation = home.join("mutation.json");
    let propose = |operation: serde_json::Value, more: &[&str]| {
        std::fs::write(&mutation, operation.to_string()).unwrap();
        let file = mutation.to_str().unwrap();
        run_cli(
            home,
            &[&["graph", "propose", "--file", file], more].concat(),
        )
    };
    let calls = serde_json::json!({
        "op": "link_entities",
        "subject": "service:checkout-web",
        "predicate": "DEPENDS_ON",
        "object": "service:payments-api",
        "description": "checkout-web submits orders to payments-api",
    });
    let (code, prop) = propose(calls.clone(), &["--ttl", "30m"]);
    assert_eq!(code, 0, "{prop}");
    let plan_id = prop["plan_id"].as_str().unwrap().to_string();

    let (code, comm) = run_cli(home, &["graph", "commit", &plan_id]);
    assert_eq!(code, 0, "{comm}");
    assert_eq!(comm["status"], "committed");
    assert_eq!(comm["new_subgraph_versions"]["_global"], 2);
    let (code, commits) = run_cli(home, &["graph", "commits"]);
    assert_eq!(code, 0, "{commits}");
    let commits = commits["headers"].as_array().unwrap();
    assert_eq!(commits.len(), 2);
    let commit_id = commits[0]["commit_id"].as_str().unwrap().to_string();
    let first = commits[1]["commit_id"].as_str().unwrap().to_string();

    // A correction waits until someone approves it.
    let mut correction = calls;
    correction["op"] = "retract_claim".into();
    correction["reason"] = "the call moved".into();
    let (code, risky) = propose(correction, &[]);
    assert_eq!(code, 0, "{risky}");
    assert_eq!(risky["status"], "review_required");
    let risky = risky["plan_id"].as_str().unwrap();
    let (code, refused) = run_cli(home, &["graph", "commit", risky]);
    assert_eq!(code, 1, "{refused}");
    let (code, unknown) = run_cli(home, &["graph", "commit", "mutation-plan:none"]);
    assert_eq!(code, 1, "{unknown}");
    assert_eq!(unknown["status"], "not_found");

    let walk = ["graph", "neighborhood", "--entity", "service:checkout-web"];
    let (code, around) = run_cli(
        home,
        &[&walk[..], &["--direction", "out", "--depth", "1"]].concat(),
    );
    assert_eq!(code, 0, "{around}");
    assert_eq!(around["identity_status"], "exact");
    assert_eq!(around["relations"].as_array().unwrap().len(), 1);
    assert_eq!(around["relations"][0]["to_key"], "service:payments-api");

    let find = ["graph", "search-entities"];
    let by_key = ["Service:Checkout-Web", "--type", "service"];
    let (code, found) = run_cli(home, &[&find[..], &by_key].concat());
    assert_eq!(code, 0, "{found}");
    assert_eq!(found["match_status"], "exact_match");
    assert_eq!(found["entities"][0]["key"], "service:checkout-web");
    // Longer than any key that the store can hold.
    let long = "checkout ".repeat(100);
    let (code, found) = run_cli(home, &[&find[..], &[&long]].concat());
    assert_eq!(code, 0, "{found}");
    assert_eq!(found["match_status"], "possible_matches");

    let view = ["graph", "read", "--view", "decisions.active_decisions"];
    let scoped = ["--scope", "service:checkout-web", "--limit", "1"];
    let (code, read) = run_cli(home, &[&view[..], &scoped].concat());
    assert_eq!(code, 0, "{read}");
    assert_eq!(read["items"].as_array().unwrap().len(), 1);
    // The view needs a scope or a query, so this read never ran.
    let (code, read) = run_cli(home, &view);
    assert_eq!(code, 1, "{read}");
    assert_eq!(read["status"], "missing_required_scope");

    let changes = ["graph", "history", "--entity", "service:payments-api"];
    let (code, history) = run_cli(home, &changes);
    assert_eq!(code, 0, "{history}");
    let kinds = history["entries"].as_array().unwrap().iter();
    let plans = kinds.filter(|entry| entry["kind"] == "plan");
    // The record, the call, and the correction that nobody approved.
    assert_eq!(plans.count(), 3, "{history}");
    let one = ["graph", "history", "--plan", &plan_id];
    let (code, history) = run_cli(home, &one);
    assert_eq!(code, 0, "{history}");
    assert_eq!(history["entries"].as_array().unwrap().len(), 2, "{history}");

    let (code, health) = run_cli(home, &["graph", "quality", "summary"]);
    assert_eq!(code, 0, "{health}");
    assert_eq!(health["metrics"]["counts"]["claims"], 4);

    // 6. `graph revert` shows a change, and `graph apply-preview` writes it once.
    let head = &commit_id;
    let undo = [
        "graph",
        "revert",
        head,
        "--expected-head",
        head,
        "--preview",
    ];
    let (code, prev) = run_cli(home, &undo);
    assert_eq!(code, 0, "{prev}");
    assert_eq!(prev["status"], "ready");
    // Both services were there before the call.
    assert_eq!(prev["affected_record_count"], 1, "{prev}");
    let preview_id = prev["preview"]["preview_id"].as_str().unwrap().to_string();

    let (code, refused) = run_cli(home, &["graph", "apply-preview", &preview_id]);
    assert_eq!(code, 1, "{refused}");
    let apply = ["graph", "apply-preview", &preview_id, "--yes"];
    let (code, applied) = run_cli(home, &apply);
    assert_eq!(code, 0, "{applied}");
    assert_eq!(applied["replayed"], false);
    let (code, again) = run_cli(home, &apply);
    assert_eq!(code, 0, "{again}");
    assert_eq!(again["replayed"], true);
    assert_eq!(again["commit"], applied["commit"]);

    let (code, shown) = run_cli(home, &["graph", "commit-show", &first, "--limit", "1"]);
    assert_eq!(code, 0, "{shown}");
    assert_eq!(shown["changes"].as_array().unwrap().len(), 1, "{shown}");
    assert_eq!(shown["next_offset"], 1);
    let (code, unknown) = run_cli(home, &["graph", "commit-show", "nope"]);
    assert_eq!(code, 1, "{unknown}");
    assert_eq!(unknown["reasons"][0]["code"], "invalid_detail");
    let (code, page) = run_cli(home, &["graph", "commits", "--limit", "2"]);
    assert_eq!(code, 0, "{page}");
    let cursor = page["next_cursor"].as_str().unwrap();
    let rest = ["graph", "commits", "--limit", "2", "--cursor", cursor];
    let (code, rest) = run_cli(home, &rest);
    assert_eq!(code, 0, "{rest}");
    assert_eq!(rest["headers"].as_array().unwrap().len(), 1, "{rest}");
    let other = ["graph", "commits", "--origin", "x", "--cursor", cursor];
    let (code, other) = run_cli(home, &other);
    assert_eq!(code, 1, "{other}");
    assert_eq!(other["status"], "invalid_history");

    // 7. `status` confirms the 3 recorded claims remain
    let (code, st) = run_cli(home, &["status"]);
    assert_eq!(code, 0, "{st}");
    assert_eq!(st["data_plane"]["counts"]["claims"], 3);

    // 8. `ui --no-open` mints a one-time handoff URL
    let (code, ui_val) = run_cli(home, &["ui", "--no-open"]);
    assert_eq!(code, 0, "{ui_val}");
    assert!(ui_val["url"].as_str().unwrap().contains("&k="));

    // 9. Validation error exits with code 1 and exact JSON envelope
    let wrong = serde_json::json!({
        "op": "link_entities",
        "subject": "service:a",
        "predicate": "NOT_A_REAL_PREDICATE",
        "object": "service:b",
    });
    let (code, val_err) = propose(wrong, &[]);
    assert_eq!(code, 1, "{val_err}");
    assert_eq!(val_err["issues"][0]["code"], "unknown_predicate");

    // 10. `doctor` reports healthy daemon and checks filesystem warnings
    let (code, doc) = run_cli(home, &["doctor"]);
    assert_eq!(code, 0, "{doc}");
    assert_eq!(doc["daemon"]["up"], true);
    assert!(doc["warnings"].is_array());

    // 11. `graph disable-rollback` stops every later restore.
    assert_eq!(run_cli(home, &["graph", "disable-rollback"]).0, 1);
    let (_, status) = run_cli(home, &["graph", "journal-status"]);
    assert_eq!(status["capability"]["rollback_supported"], true, "{status}");
    let (code, dis) = run_cli(home, &["graph", "disable-rollback", "--yes"]);
    assert_eq!(code, 0, "{dis}");
    assert_eq!(dis["state"]["rollback_enabled"], false);
    let (code, denied) = run_cli(home, &undo);
    assert_eq!(code, 1, "{denied}");
    assert_eq!(denied["status"], "rollback_disabled");
    let (code, status) = run_cli(home, &["graph", "journal-status"]);
    assert_eq!(code, 0, "{status}");
    assert_eq!(status["capability"]["rollback_supported"], false);

    // 11b. `graph inbox` and `resource` over the live daemon (LMDB + SQLite FTS5 + SQ8)
    let inbox = |args: &[&str]| run_cli(home, &[&["graph", "inbox"], args].concat());
    let (code, added) = inbox(&["add", "--summary", "Check payment retries"]);
    assert_eq!(code, 0, "{added}");
    let item_id = added["item"]["item_id"].as_str().unwrap();
    let (code, claimed) = inbox(&["claim", item_id, "--by", "agent-1"]);
    assert_eq!(code, 0, "{claimed}");
    assert_eq!(claimed["item"]["status"], "claimed");
    let (code, refused) = inbox(&["close", item_id, "--by", "agent-2", "--reason", "old"]);
    assert_eq!(code, 1, "{refused}");
    assert_eq!(refused["item"]["status"], "claimed");
    let (code, applied) = inbox(&["mark-applied", item_id, "--by", "agent-1", "--plan", "p-1"]);
    assert_eq!(code, 0, "{applied}");
    assert_eq!(applied["item"]["status"], "applied");

    let folder = home.join("runbook");
    std::fs::create_dir_all(folder.join("errors")).unwrap();
    let meta = serde_json::json!({ "sections": [{
        "slug": "errors", "title": "Errors", "summary": "What each error means",
        "chunks": [{ "seq": 0, "label": "Timeouts" }],
    }]});
    std::fs::write(folder.join("meta.json"), meta.to_string()).unwrap();
    std::fs::write(folder.join(".DS_Store"), [0xff]).unwrap();
    let chunk = folder.join("errors/0000.txt");
    std::fs::write(chunk, "Timeouts emit ERR_PAY_TIMEOUT.").unwrap();
    let folder = folder.to_str().unwrap();
    let import = ["resource", "import", folder, "--doc", "payments-runbook"];
    let (code, imported) = run_cli(home, &import);
    assert_eq!(code, 0, "{imported}");
    assert_eq!(imported["manifest"]["sections_added"][0], "errors");
    let id = "potpie://res/payments-runbook/errors/0000@rev1";
    let (code, got) = run_cli(home, &["resource", "get", id]);
    assert_eq!(code, 0, "{got}");
    assert_eq!(got["chunks"][0]["text"], "Timeouts emit ERR_PAY_TIMEOUT.");
    let (code, rsearch) = run_cli(home, &["search", "ERR_PAY_TIMEOUT"]);
    assert_eq!(code, 0, "{rsearch}");
    let passages = rsearch["items"].as_array().unwrap().iter();
    let mut passages = passages.filter(|item| item["include"] == "resources");
    assert_eq!(
        passages.next().unwrap()["payload"]["doc"],
        "payments-runbook"
    );

    // 11c. A snapshot brings back what a reset removed.
    let snapshot = home.join("snapshot.json");
    let snapshot = snapshot.to_str().unwrap();
    let (code, exported) = run_cli(home, &["graph", "export", snapshot]);
    assert_eq!(code, 0, "{exported}");
    assert_eq!(exported["documents"], 1);
    let (code, _) = run_cli(home, &["graph", "export", snapshot]);
    assert_eq!(code, 1, "an export never replaces a file by itself");
    let (code, info) = run_cli(home, &["pot", "info"]);
    assert_eq!(code, 0, "{info}");
    let pot = info["active_pot"]["id"].as_str().unwrap();
    let (code, refused) = run_cli(home, &["pot", "reset", pot]);
    assert_eq!(code, 1, "{refused}");
    let (code, reset) = run_cli(home, &["pot", "reset", pot, "--confirm"]);
    assert_eq!(code, 0, "{reset}");
    assert_eq!(reset["resources_purged"], true);
    let (code, _) = run_cli(home, &["resource", "get", id]);
    assert_ne!(code, 2);
    let (code, merged) = run_cli(home, &["graph", "import", snapshot, "--yes"]);
    assert_eq!(code, 0, "{merged}");
    assert_eq!(merged["claims"], exported["claims"]);
    let (code, got) = run_cli(home, &["resource", "get", id]);
    assert_eq!(code, 0, "{got}");
    assert_eq!(got["chunks"][0]["text"], "Timeouts emit ERR_PAY_TIMEOUT.");

    // 11d. So does a folder in the layout that Potpie 2.1 exported.
    let folder = home.join("snapshot-2.1");
    python_snapshot_folder(&folder, Path::new(snapshot));
    let (code, reset) = run_cli(home, &["pot", "reset", pot, "--confirm"]);
    assert_eq!(code, 0, "{reset}");
    let folder = folder.to_str().unwrap();
    let (code, merged) = run_cli(home, &["graph", "import", folder, "--yes"]);
    assert_eq!(code, 0, "{merged}");
    assert_eq!(merged["claims"], exported["claims"]);
    let (code, got) = run_cli(home, &["resource", "get", id]);
    assert_eq!(code, 0, "{got}");
    assert_eq!(got["chunks"][0]["text"], "Timeouts emit ERR_PAY_TIMEOUT.");

    // 12. Graceful shutdown via `daemon stop`
    let (code, stop_val) = run_cli(home, &["daemon", "stop"]);
    assert_eq!(code, 0, "{stop_val}");
    assert_eq!(stop_val["accepted"], true);

    daemon.wait_and_shutdown().await;
    assert!(!home.join("discovery.json").exists());
}

/// Writes the snapshot of `file` as `_write_folder_atomic` of Potpie 2.1.0 did.
fn python_snapshot_folder(folder: &Path, file: &Path) {
    let payload: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    let resources = payload["resources"]["files"].as_object().unwrap();
    for (name, text) in resources {
        let at = folder.join("resources").join(name);
        std::fs::create_dir_all(at.parent().unwrap()).unwrap();
        std::fs::write(at, text.as_str().unwrap()).unwrap();
    }
    let manifest = serde_json::json!({
        "format_version": "2",
        "pot_id": payload["pot_id"],
        "entities": "entities.json",
        "claims": "claims.json",
        "entity_count": payload["entities"].as_array().unwrap().len(),
        "claim_count": payload["claims"].as_array().unwrap().len(),
        "resources": { "format_version": "1", "files": resources.keys().collect::<Vec<_>>() },
    });
    for (name, value) in [
        ("manifest.json", manifest),
        ("entities.json", payload["entities"].clone()),
        ("claims.json", payload["claims"].clone()),
    ] {
        std::fs::write(
            folder.join(name),
            serde_json::to_string_pretty(&value).unwrap(),
        )
        .unwrap();
    }
    std::fs::write(folder.join("README.md"), "# Potpie graph snapshot\n").unwrap();
}

/// As in `potpie config list | head -1`.
#[test]
fn a_reader_that_stops_early_is_no_failure() {
    let home = tempdir().unwrap();
    for json in [&[][..], &["--json"]] {
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        let mut potpie = Command::new(potpie_bin());
        potpie.arg("--home").arg(home.path()).args(json);
        let ran = potpie.args(["config", "list"]).stdout(writer).output();
        let ran = ran.unwrap();
        assert_eq!(ran.status.code(), Some(0), "{ran:?}");
        assert!(ran.stderr.is_empty(), "{ran:?}");
    }
}

fn git(folder: &Path, args: &[&str]) {
    let done = Command::new("git")
        .arg("-C")
        .arg(folder)
        .args(["-c", "user.name=a", "-c", "user.email=a@example.com"])
        .args(args)
        .output()
        .unwrap();
    assert!(done.status.success(), "{done:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn documents_and_code_are_read_on_this_machine() {
    let (dir, checkout) = (tempdir().unwrap(), tempdir().unwrap());
    let (home, root) = (dir.path(), checkout.path());
    let at = |name: &str| root.join(name).to_str().unwrap().to_owned();
    std::fs::write(root.join(".gitignore"), "secret.md\n").unwrap();
    std::fs::write(root.join("secret.md"), "# No\n\ntext").unwrap();
    std::fs::write(
        root.join("guide.md"),
        "# Retries\n\nWait for ERR_BACKOFF.\n",
    )
    .unwrap();
    std::fs::write(root.join("rows.csv"), "code,meaning\n7,late\n").unwrap();
    std::fs::write(
        root.join("pay.py"),
        "class Pay:\n    def retry(self):\n        return backoff()\n",
    )
    .unwrap();
    git(root, &["init", "-q"]);
    let origin = "https://user:token@github.com/Example/Pay.git";
    git(root, &["remote", "add", "origin", origin]);
    git(root, &["add", "guide.md"]);
    git(root, &["commit", "-qm", "a"]);

    // None of these needs a daemon.
    let (code, found) = run_cli(home, &["resource", "discover", &at("")]);
    assert_eq!(code, 0, "{found}");
    let expected = serde_json::json!({ "paths": ["guide.md", "rows.csv"], "truncated": false });
    assert_eq!(found, expected);
    let (_, found) = run_cli(home, &["resource", "discover", &at(""), "--limit", "1"]);
    assert_eq!(found["truncated"], true);

    let (code, outline) = run_cli(home, &["code", "outline", &at("pay.py")]);
    assert_eq!(code, 0, "{outline}");
    assert_eq!(outline["items"][1]["name"], "retry");
    assert_eq!(outline["items"][1]["line"], 2);
    let (_, symbols) = run_cli(home, &["code", "symbols", "RETRY", "--root", &at("")]);
    assert_eq!(symbols["items"][0]["path"], "pay.py");
    let (_, hits) = run_cli(home, &["code", "search", "backoff", "--root", &at("")]);
    let hits = hits["items"].as_array().unwrap();
    let hit = hits.iter().find(|hit| hit["path"] == "pay.py").unwrap();
    assert_eq!((&hit["line"], &hit["symbol"]), (&3.into(), &"retry".into()));

    let staged = at("staged");
    let parse = |source: &str| run_cli(home, &["resource", "parse", source, "--out", &staged]);
    let (code, parsed) = parse(&at("guide.md"));
    assert_eq!(code, 0, "{parsed}");
    let cited = parsed["source_ref"].as_str().unwrap();
    let commit = cited.strip_prefix("github.com/example/pay@").unwrap();
    assert_eq!(commit.strip_suffix(":guide.md").unwrap().len(), 40);
    let (code, again) = parse(&at("rows.csv"));
    assert_eq!(
        (code, &again["code"]),
        (1, &"resource_output_exists".into())
    );

    // A changed file is not what the commit has.
    std::fs::write(root.join("guide.md"), "# Retries\n\nWait for ERR_LATER.\n").unwrap();
    let daemon = RunningDaemon::start(DaemonConfig::for_home(home))
        .await
        .unwrap();
    let import = ["resource", "import", &at("guide.md"), "--doc", "guide"];
    let (code, imported) = run_cli(home, &import);
    assert_eq!(code, 0, "{imported}");
    assert_eq!(imported["parsing"]["source_kind"], "markdown");
    let worktree = "github.com/example/pay@worktree:guide.md";
    assert_eq!(imported["parsing"]["source_ref"], worktree);
    let (_, found) = run_cli(home, &["search", "ERR_LATER"]);
    assert!(found.to_string().contains(worktree), "{found}");

    std::fs::write(root.join("broken.pdf"), "%PDF-1.7\n1 0 obj <<").unwrap();
    let import = ["resource", "import", &at("broken.pdf"), "--doc", "broken"];
    let (code, refused) = run_cli(home, &import);
    assert_eq!(
        (code, &refused["code"]),
        (1, &"resource_document_invalid".into())
    );
    daemon.shutdown().await;
}
