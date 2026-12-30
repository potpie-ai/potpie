//! The usage events of the Python release 2.1.0, with its names and
//! properties, so that the dashboards built on them keep working.

use std::sync::Mutex;
use std::time::Instant;

use serde_json::{json, Map, Value};

use super::capture;

/// The ID of the `potpie setup` that runs now.
static SETUP_RUN: Mutex<Option<String>> = Mutex::new(None);

/// The agents and scopes that a skills event may name.
const AGENTS: [&str; 4] = ["claude", "cursor", "opencode", "codex"];
const SCOPES: [&str; 2] = ["global", "project"];

fn properties(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(properties) => properties,
        _ => Map::new(),
    }
}

/// Milliseconds since `started`.
pub fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// The product area of a usage event, if it has one.
fn feature(command: &str, result_kind: &str) -> Option<&'static str> {
    match (command, result_kind) {
        (_, "ui_session") => Some("ui"),
        (_, "graph_command") => Some("graph"),
        (command, _) if command.starts_with("graph.") => Some("graph"),
        ("resolve" | "search" | "record", _) => Some("context"),
        (_, "provider_list" | "provider_selection") => Some("integrations"),
        ("skills install" | "skills update" | "skills remove", _) => Some("skills"),
        ("pot create" | "pot use" | "source add", _) => Some("pots_sources"),
        _ => None,
    }
}

/// `cli_usage_command_succeeded`: a command gave its answer.
pub fn usage(
    command: &str,
    result_kind: &str,
    item_count: Option<usize>,
    provider: Option<&str>,
    extra: Map<String, Value>,
) {
    let mut properties = extra;
    properties.remove("feature");
    properties.insert("command".to_owned(), command.into());
    properties.insert("result_kind".to_owned(), result_kind.into());
    if let Some(count) = item_count {
        properties.insert("item_count".to_owned(), count.into());
    }
    if let Some(provider) = provider {
        properties.insert("provider".to_owned(), provider.into());
    }
    if let Some(feature) = feature(command, result_kind) {
        properties.insert("feature".to_owned(), feature.into());
    }
    capture("cli_usage_command_succeeded", properties);
}

/// An onboarding event, in its phase and entry point.
fn onboarding(name: &str, phase: &str, entrypoint: &str, extra: Value) {
    let mut properties = properties(json!({
        "onboarding_phase": phase,
        "entrypoint": entrypoint,
    }));
    properties.extend(self::properties(extra));
    let run = SETUP_RUN.lock().ok().and_then(|run| run.clone());
    if let Some(run) = run {
        properties.insert("setup_run_id".to_owned(), run.into());
    }
    capture(name, properties);
}

/// What `resolve` or `search` found.
pub fn context_result(command: &str, item_count: usize, confidence: &str) {
    let confidence = match confidence {
        "high" | "medium" | "low" => confidence,
        _ => "unknown",
    };
    let result_kind = if item_count > 0 { "non_empty" } else { "empty" };
    onboarding(
        "cli_onboarding_context_result_returned",
        "activation",
        "direct_command",
        json!({
            "command": command,
            "result_kind": result_kind,
            "item_count": item_count,
            "confidence": confidence,
        }),
    );
    usage(
        command,
        "context_result",
        Some(item_count),
        None,
        Map::new(),
    );
}

/// An accepted `record`. A refused one reports nothing.
pub fn record_succeeded(mutations: usize) {
    usage("record", "record_result", Some(mutations), None, Map::new());
}

/// How `resolve`, `search` or `status` ended. `error` is the code of the
/// error that it answered with.
pub fn activation(command: &str, started: Instant, error: Option<&str>) {
    let result_kind = match command {
        "status" => "status_result",
        _ => "context_result",
    };
    let mut extra = json!({
        "command": command,
        "outcome": if error.is_some() { "expected_failed" } else { "succeeded" },
        "result_kind": result_kind,
        "duration_ms": elapsed_ms(started),
    });
    if let Some(code) = error {
        extra["failure_category"] = failure_category(code).into();
    }
    onboarding(
        "cli_onboarding_activation_command_outcome",
        "activation",
        "direct_command",
        extra,
    );
}

/// The kind of an expected failure, from its error code.
fn failure_category(code: &str) -> &'static str {
    match code {
        "ambiguous_pot" | "no_active_pot" | "pot_archived" | "pot_not_found" => "selection",
        "not_implemented" | "host_outdated" => "not_implemented",
        "unavailable" | "daemon_discovery_unavailable" | "daemon_unavailable" => "unavailable",
        code if code.contains("auth") => "authentication",
        _ => "validation",
    }
}

/// The facts of a setup plan that its events carry. `plan` is the plan that
/// `potpie setup` answers with, and `repo` the `--repo` that it was given.
pub fn setup_plan(plan: &Value, repo: Option<&str>, assume_yes: bool) -> Map<String, Value> {
    let repo = repo.map_or(".", str::trim);
    let repo_kind = match repo {
        "" => "none",
        "." => "current_directory",
        _ => "explicit_path",
    };
    let agent = plan["agent"].as_str().unwrap_or("claude");
    properties(json!({
        "mode": plan["mode"],
        "host_mode": plan["host_mode"],
        "backend": plan["backend"],
        "agent": agent,
        "agent_explicit": agent != "claude",
        "scan_requested": plan["scan"],
        "assume_yes": assume_yes,
        "repo_provided": repo_kind != "none",
        "repo_explicit": repo_kind == "explicit_path",
        "repo_location_kind": repo_kind,
    }))
}

/// `potpie setup` starts. It sets the ID that the events of the run carry.
pub fn setup_started(plan: &Map<String, Value>, json_output: bool, dry_run: bool) {
    if let Ok(mut run) = SETUP_RUN.lock() {
        *run = Some(format!("setup_{}", uuid::Uuid::new_v4().simple()));
    }
    let mut extra = plan.clone();
    // The native setup asks nothing.
    extra.insert("interactive".to_owned(), false.into());
    extra.insert("json_output".to_owned(), json_output.into());
    extra.insert("dry_run".to_owned(), dry_run.into());
    setup("cli_onboarding_setup_started", extra);
}

fn setup(name: &str, extra: Map<String, Value>) {
    onboarding(name, "base_setup", "setup", Value::Object(extra));
}

/// `potpie setup --dry-run` showed its steps.
pub fn setup_previewed(plan: &Map<String, Value>, steps: &[Value]) {
    let mut extra = plan.clone();
    let hard = steps.iter().filter(|step| step["hard"] == true).count();
    extra.insert("dry_run".to_owned(), true.into());
    extra.insert("planned_step_count".to_owned(), steps.len().into());
    extra.insert("hard_step_count".to_owned(), hard.into());
    setup("cli_onboarding_setup_dry_run_completed", extra);
    let attributes = json!({ "result": "dry_run", "dry_run": true });
    setup_metric(plan, attributes);
}

/// One step of setup starts.
pub fn setup_step_started(step: &str, hard: bool) {
    setup(
        "cli_onboarding_setup_step_started",
        properties(json!({ "step": step, "step_hard": hard })),
    );
}

/// One step of setup ended in `state`: `done`, `skipped` or `failed`.
pub fn setup_step_completed(step: &str, state: &str, hard: bool, started: Instant) {
    let mut extra = properties(json!({
        "step": step,
        "step_state": state,
        "step_hard": hard,
        "duration_ms": elapsed_ms(started),
    }));
    setup("cli_onboarding_setup_step_completed", extra.clone());
    if state == "failed" {
        extra.insert("failure_stage".to_owned(), step.into());
        setup("cli_onboarding_setup_step_failed", extra);
    }
    let attributes = json!({ "step": step, "state": state, "hard": hard });
    super::count("ce.setup.step_total", properties(attributes));
}

/// Setup ended. `steps` are the steps of its report.
pub fn setup_completed(plan: &Map<String, Value>, ok: bool, steps: &[Value], started: Instant) {
    let mut extra = plan.clone();
    let soft_warnings = steps
        .iter()
        .filter(|step| step["hard"] == false && step["state"] == "failed")
        .count();
    extra.insert("dry_run".to_owned(), false.into());
    extra.insert("duration_ms".to_owned(), elapsed_ms(started).into());
    extra.insert("soft_warning_count".to_owned(), soft_warnings.into());
    let hard_failure = steps
        .iter()
        .find(|step| step["hard"] == true && step["state"] == "failed");
    if !ok {
        extra.insert("incomplete_kind".to_owned(), "hard_failure".into());
    }
    if let Some(step) = hard_failure {
        extra.insert("failure_stage".to_owned(), step["step"].clone());
    }
    let name = match ok {
        true => "cli_onboarding_setup_completed",
        false => "cli_onboarding_setup_incomplete",
    };
    setup(name, extra);
    let result = if ok { "ok" } else { "degraded" };
    setup_metric(plan, json!({ "result": result, "dry_run": false }));
    if ok {
        project_bound(plan, steps);
    }
}

fn setup_metric(plan: &Map<String, Value>, attributes: Value) {
    let mut attributes = properties(attributes);
    attributes.insert("backend".to_owned(), plan["backend"].clone());
    attributes.insert("host_mode".to_owned(), plan["host_mode"].clone());
    attributes.insert("scan".to_owned(), plan["scan_requested"].clone());
    super::count("ce.setup.runs_total", attributes);
}

/// Whether setup tied the repository and the agent to the pot.
fn project_bound(plan: &Map<String, Value>, steps: &[Value]) {
    let state = |name: &str| {
        let step = steps.iter().find(|step| step["step"] == name);
        step.and_then(|step| step["state"].as_str())
    };
    let (source, skills) = (state("source"), state("skills"));
    if source.is_none() && skills.is_none() {
        return;
    }
    let binding = |name: &str, extra: Value| onboarding(name, "project_binding", "setup", extra);
    binding(
        "cli_onboarding_project_binding_started",
        json!({ "repo_provided": plan["repo_provided"], "agent": plan["agent"] }),
    );
    let finished = |state: Option<&str>| matches!(state, Some("done" | "skipped"));
    let name = match finished(source) && finished(skills) {
        true => "cli_onboarding_project_binding_completed",
        false => "cli_onboarding_project_binding_incomplete",
    };
    binding(
        name,
        json!({
            "source_state": source.unwrap_or("missing"),
            "skills_state": skills.unwrap_or("missing"),
        }),
    );
}

/// `potpie source add` starts.
pub fn source_add_started(kind: &str) {
    source_add(
        "cli_onboarding_repo_source_add_started",
        json!({ "source_kind": kind }),
    );
}

/// `potpie source add` ended. `error` is the code of its error.
pub fn source_add_finished(kind: &str, started: Instant, error: Option<&str>) {
    let duration = elapsed_ms(started);
    match error {
        Some(code) => source_add(
            "cli_onboarding_repo_source_add_failed",
            json!({ "source_kind": kind, "failure_kind": code, "duration_ms": duration }),
        ),
        None => {
            source_add(
                "cli_onboarding_repo_source_add_completed",
                json!({ "source_kind": kind, "step_state": "done", "duration_ms": duration }),
            );
            usage("source add", "source_result", None, None, Map::new());
        }
    }
}

fn source_add(name: &str, extra: Value) {
    onboarding(name, "project_binding", "direct_command", extra);
}

/// How `potpie skills install` ended for a supported agent: `installed`,
/// `already_installed` or `failed`.
pub fn skills_installed(
    agent: &str,
    scope: &str,
    outcome: &str,
    started: Instant,
    failure: Option<&str>,
) {
    let agent = agent.trim().to_lowercase();
    let scope = scope.trim().to_lowercase();
    if !AGENTS.contains(&agent.as_str()) || !SCOPES.contains(&scope.as_str()) {
        return;
    }
    let mut extra = json!({
        "agent": agent,
        "scope": scope,
        "outcome": outcome,
        "duration_ms": elapsed_ms(started),
    });
    if let Some(kind) = failure {
        extra["failure_kind"] = kind.into();
    }
    onboarding(
        "cli_onboarding_agent_skills_install_outcome",
        "agent_skills",
        "direct_command",
        extra,
    );
}

/// One stage of `potpie github login`.
pub fn github(name: &str, extra: Value) {
    onboarding(name, "integration_auth", "direct_github_auth", extra);
}

/// `cli_usage_command_succeeded` for a command of an account, if 2.1.0 sent
/// one for it. `command` is its name, such as `github.repos`.
pub fn account_usage(command: &str, answer: &Value) {
    let (provider, action) = command.split_once('.').unwrap_or((command, ""));
    let kind = match (provider, action) {
        ("github" | "gitlab", "repos") | ("gitlab" | "linear" | "jira" | "confluence", "ls") => {
            "provider_list"
        }
        ("gitlab", "select") => "provider_select",
        ("linear" | "jira" | "confluence", "select") => "provider_selection",
        _ => return,
    };
    // The rows of a list, or the issues and merge requests of a selection.
    let rows = match answer {
        Value::Array(rows) => rows.len(),
        Value::Object(fields) => fields
            .values()
            .filter_map(Value::as_array)
            .map(Vec::len)
            .sum(),
        _ => 0,
    };
    usage(
        &format!("{provider} {action}"),
        kind,
        Some(rows),
        Some(provider),
        Map::new(),
    );
}

/// `cli_usage_command_succeeded` and the metrics of a `potpie graph` command,
/// such as `graph.inbox.add`, from its answer.
pub fn graph(command: &str, answer: &Value, started: Instant, error: Option<&str>) {
    let raw = command.trim_start_matches("graph.").replace('-', "_");
    let mut parts = raw.split('.');
    let family = parts
        .next()
        .filter(|part| !part.is_empty())
        .unwrap_or("unknown");
    let second = parts.next();
    let mut attributes = Map::new();
    let mut put = |key: &str, value: Option<String>| {
        if let Some(value) = value {
            attributes.insert(key.to_owned(), value.into());
        }
    };
    match family {
        "inbox" => put("operation", Some(second.unwrap_or("unknown").to_owned())),
        "quality" => put("report", Some(second.unwrap_or("summary").to_owned())),
        _ => {}
    }
    let field = |value: &Value| match value {
        Value::Null => None,
        Value::String(text) => Some(text.clone()),
        other => Some(other.to_string()),
    };
    for key in [
        "subgraph",
        "view",
        "risk",
        "status",
        "report",
        "action",
        "backend_profile",
        "match_mode",
    ] {
        let target = if key == "action" { "operation" } else { key };
        put(target, field(&answer[key]));
    }
    put("backend_profile", field(&answer["backend"]["profile"]));
    if let Some(ready) = answer["backend"]["ready"].as_bool() {
        put("backend_ready", Some(ready.to_string()));
    }
    put("match_mode", field(&answer["graph_service"]["match_mode"]));
    let duration = started.elapsed().as_secs_f64() * 1000.0;
    let (result, code) = error.map_or(("ok", "none"), |code| (code, code));
    let mut metric = attributes.clone();
    metric.insert("result".to_owned(), result.into());
    metric.insert("error_code".to_owned(), code.into());
    super::count(&format!("ce.graph.{family}_total"), metric.clone());
    super::distribution_ms(&format!("ce.graph.{family}_ms"), duration, metric);
    if error.is_some() {
        return;
    }
    let mut extra = attributes;
    extra.insert("command_family".to_owned(), family.into());
    extra.insert(
        "duration_ms".to_owned(),
        ((duration * 1000.0).round() / 1000.0).into(),
    );
    extra.insert("error_code".to_owned(), "none".into());
    extra.insert("result".to_owned(), "ok".into());
    usage(command, "graph_command", None, None, extra);
}

/// The graph explorer finished its first load in a browser.
pub fn explorer_session(had_graph: Option<bool>) {
    let mut extra = Map::new();
    if let Some(had_graph) = had_graph {
        extra.insert("had_graph".to_owned(), had_graph.into());
    }
    usage("ui", "ui_session", None, None, extra);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_events_name_the_product_area_of_2_1_0() {
        assert_eq!(feature("graph.inbox.add", "graph_command"), Some("graph"));
        assert_eq!(feature("resolve", "context_result"), Some("context"));
        assert_eq!(feature("linear ls", "provider_list"), Some("integrations"));
        // 2.1.0 sent `provider_select` for GitLab, which mapped to no area.
        assert_eq!(feature("gitlab select", "provider_select"), None);
        assert_eq!(feature("skills install", "skills_result"), Some("skills"));
        assert_eq!(feature("source add", "source_result"), Some("pots_sources"));
        assert_eq!(feature("ui", "ui_session"), Some("ui"));
        assert_eq!(feature("pot list", "pot_result"), None);
    }

    #[test]
    fn a_failure_falls_in_the_category_of_2_1_0() {
        assert_eq!(failure_category("pot_not_found"), "selection");
        assert_eq!(failure_category("auth_required"), "authentication");
        assert_eq!(
            failure_category("daemon_discovery_unavailable"),
            "unavailable"
        );
        assert_eq!(failure_category("validation_error"), "validation");
    }

    #[test]
    fn a_setup_plan_reports_where_the_repository_is() {
        let plan =
            json!({ "mode": "local", "host_mode": "daemon", "agent": "cursor", "scan": false });
        let given = setup_plan(&plan, Some("../other"), false);
        assert_eq!(given["repo_location_kind"], "explicit_path");
        assert_eq!(given["agent_explicit"], true);
        let default = setup_plan(&plan, None, true);
        assert_eq!(default["repo_location_kind"], "current_directory");
        assert_eq!(default["repo_explicit"], false);
        assert_eq!(default["assume_yes"], true);
    }
}
