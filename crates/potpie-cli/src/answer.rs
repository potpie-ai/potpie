//! What a command prints, and the envelope of the `graph` commands (CLI-2 and
//! CLI-3 in `spec/rust-port/interfaces.md`).

use potpie_core::protocol::Timestamp;
use serde_json::{json, Map, Value};

use crate::client::ClientError;

const CONTRACT_VERSION: &str = "v2";
/// Fields that the envelope holds, so its result does not repeat them.
const ENVELOPE_FIELDS: [&str; 5] = [
    "ok",
    "graph_contract_version",
    "ontology_version",
    "pot_id",
    "recommended_next_action",
];

/// The answer of a command and its exit code.
pub struct Answer {
    /// What `--json` prints.
    pub json: Value,
    /// What a person reads, when it is not the same.
    pub shown: Option<Value>,
    /// Notes for a person. They go to stderr.
    pub notes: Vec<String>,
    pub exit: i32,
}

impl Answer {
    /// Whether a person asked for the document of `--json` itself.
    pub fn is_machine(&self) -> bool {
        self.shown.as_ref() == Some(&self.json)
    }
}

impl From<Value> for Answer {
    fn from(json: Value) -> Self {
        let refused = json["accepted"] == false;
        Self {
            exit: if refused { crate::EXIT_VALIDATION } else { 0 },
            shown: None,
            notes: Vec::new(),
            json,
        }
    }
}

/// The answer of `search` or `resolve`. A person reads one line for each item,
/// because the whole answer also says how each family was read. Its score tells
/// a close match from the nearest of nothing.
pub fn found(json: Value) -> Answer {
    let items = json["items"].as_array().map(Vec::as_slice);
    let line = |item: &Value| {
        let payload = &item["payload"];
        let text = |name: &str| payload[name].as_str().filter(|text| !text.is_empty());
        let names = ["fact", "description", "text", "snippet", "summary", "title"];
        let said = names.iter().find_map(|name| text(name));
        let said = said.or(item["candidate_key"].as_str()).unwrap_or_default();
        // A record whose summary is its description says it twice.
        let said = match said.split_once(" • ") {
            Some((first, second)) if first == second => first,
            _ => said,
        };
        // One record can make several claims with the same words, such as the
        // bug and the fix of a `fix`, so a claim also names its two ends.
        let said = match (text("subject_key"), text("predicate"), text("object_key")) {
            (Some(subject), Some(predicate), Some(object)) => {
                format!("{subject} {predicate} {object} · {said}")
            }
            _ => said.to_owned(),
        };
        let place = match (text("path"), &payload["line"]) {
            (Some(path), Value::Number(line)) => Some(format!("{path}:{line}")),
            (path, _) => path
                .or(payload["resource_id"].as_str())
                .or(payload["source_refs"][0].as_str())
                .map(str::to_owned),
        };
        let family = item["include"].as_str().unwrap_or_default();
        let score = item["score"].as_f64().map(|score| format!("{score:.2}"));
        let place: Vec<_> = place.into_iter().chain(score).collect();
        let place = match place.is_empty() {
            true => String::new(),
            false => format!(" ({})", place.join(", ")),
        };
        let said: Vec<_> = said.split_whitespace().collect();
        format!("[{family}] {}{place}", said.join(" "))
    };
    let mut lines: Vec<_> = items.unwrap_or_default().iter().map(line).collect();
    if lines.is_empty() {
        lines.push("nothing found".to_owned());
    }
    let profile = &json["metadata"]["search_profile"];
    if !is_empty(profile) {
        lines.push(render(profile));
    }
    let list = |name: &str| json[name].as_array().cloned().unwrap_or_default();
    let warnings = list("warnings").into_iter();
    let warnings = warnings.filter_map(|one| one.as_str().map(|one| format!("warning: {one}")));
    let unread = list("unsupported_includes").into_iter();
    let unread = unread.map(|one| format!("not read: {}", render(&one["name"])));
    Answer {
        shown: Some(lines.join("\n").into()),
        notes: warnings.chain(unread).collect(),
        ..json.into()
    }
}

/// A value that the command changed before it ran, and says so.
pub struct Adjustment {
    pub field: &'static str,
    pub requested: Value,
    pub effective: Value,
    pub reason: &'static str,
    pub message: String,
}

/// What a `graph` command learned next to its result.
#[derive(Default)]
pub struct Notes {
    pub command: String,
    pub pot_id: Option<String>,
    pub adjustments: Vec<Adjustment>,
    pub warnings: Vec<String>,
    pub next: Option<String>,
    /// The write landed, but its check did not pass.
    pub failed: bool,
    /// Rows that a program reads line by line, instead of one document.
    pub rows: Option<Vec<Value>>,
    /// `--format json` asks for the envelope, as `--json` does.
    pub json: bool,
}

impl Notes {
    pub fn adjust(
        &mut self,
        field: &'static str,
        requested: impl Into<Value>,
        effective: impl Into<Value>,
        reason: &'static str,
        message: impl Into<String>,
    ) {
        self.adjustments.push(Adjustment {
            field,
            requested: requested.into(),
            effective: effective.into(),
            reason,
            message: message.into(),
        });
    }

    fn adjusted(&self) -> Value {
        let rows = self.adjustments.iter().map(|one| {
            let mut row = json!({
                "field": one.field,
                "requested": one.requested,
                "effective": one.effective,
                "reason": one.reason,
                "message": one.message,
            });
            if one.reason == "maximum_supported" {
                row["max_supported"] = one.effective.clone();
            }
            row
        });
        rows.collect()
    }

    /// Adds the adjustments to an answer without an envelope.
    pub fn disclose(&self, answer: &mut Value) {
        if !self.adjustments.is_empty() {
            answer["status"] = "adjusted".into();
            answer["adjustments"] = self.adjusted();
        }
    }

    fn envelope(&self, ok: bool, versions: Value, unsupported: Vec<Value>) -> Value {
        json!({
            "ok": ok,
            "command": self.command,
            "request_id": format!("req:{}", uuid::Uuid::new_v4().simple()),
            "pot_id": self.pot_id,
            "graph_contract_version": CONTRACT_VERSION,
            "ontology_version": potpie_core::ontology::ONTOLOGY_VERSION,
            "subgraph_versions": versions,
            "result": null,
            "warnings": self.warnings,
            "unsupported": unsupported,
            "recommended_next_action": self.next,
        })
    }

    /// The lines for a person: what was changed, then what to look at.
    pub fn lines(&self) -> Vec<String> {
        let changed = self.adjustments.iter().map(|one| &one.message);
        let changed = changed.map(|message| format!("~ {message}"));
        let warned = self.warnings.iter().map(|warning| format!("! {warning}"));
        let next = self.next.iter().map(|next| format!("next: {next}"));
        changed.chain(warned).chain(next).collect()
    }

    /// Wraps an error that ended a `graph` command.
    pub fn refuse(self, error: ClientError) -> Answer {
        let mut json = self.envelope(false, json!({}), Vec::new());
        json["recommended_next_action"] = json!(error.next_action);
        json["error"] = json!({
            "code": error.code,
            "message": error.message,
            "detail": error.detail,
        });
        Answer {
            json,
            shown: Some(Value::Null),
            notes: error.lines(),
            exit: error.exit_code,
        }
    }

    /// Wraps the result of a `graph` command. One with `ok: false` is an error.
    pub fn wrap(mut self, result: Value) -> Answer {
        let Value::Object(mut result) = result else {
            return self.refuse(crate::client::wrong_answer());
        };
        let refused = result.get("ok") == Some(&Value::Bool(false));
        let (code, message) = refusal(&result);
        let mut take = |name: &str| result.remove(name).unwrap_or_default();
        let versions = match take("subgraph_versions") {
            Value::Object(versions) => Value::Object(versions),
            _ => json!({}),
        };
        if let Value::Array(warnings) = take("warnings") {
            let texts = warnings.iter().filter_map(Value::as_str);
            self.warnings.extend(texts.map(str::to_owned));
        }
        let mut unsupported = Vec::new();
        for name in ["unsupported", "unsupported_includes"] {
            if let Value::Array(rows) = take(name) {
                unsupported.extend(rows);
            }
        }
        if let Value::String(next) = take("recommended_next_action") {
            self.next.get_or_insert(next);
        }
        for name in ENVELOPE_FIELDS {
            result.remove(name);
        }
        let mut json = self.envelope(!refused, versions, unsupported);
        let mut notes = self.lines();
        if refused {
            notes.insert(0, format!("error [{code}]: {message}"));
            json["error"] = json!({ "code": code, "message": message, "detail": result });
        } else {
            json["result"] = Value::Object(result.clone());
            self.disclose(&mut json);
        }
        Answer {
            json,
            shown: Some(Value::Object(result)),
            notes,
            exit: match refused || self.failed {
                true => crate::EXIT_VALIDATION,
                false => crate::EXIT_OK,
            },
        }
    }
}

/// The code and the message of a refused result.
fn refusal(result: &Map<String, Value>) -> (String, String) {
    let first = |list: &str, field: &str| {
        let row = result.get(list)?.get(0)?;
        row.get(field)?.as_str().map(str::to_owned)
    };
    let text = |field: &str| result.get(field)?.as_str().map(str::to_owned);
    let status = text("status").unwrap_or_else(|| "graph_command_failed".to_owned());
    let message = text("message")
        .or_else(|| first("reasons", "message"))
        .or_else(|| text("detail"))
        .or_else(|| first("issues", "message"))
        .unwrap_or_else(|| format!("Graph command failed with status '{status}'."));
    (first("issues", "code").unwrap_or(status), message)
}

/// Shows a value to a person as indented lines. Empty fields are left out.
pub fn render(value: &Value) -> String {
    let mut lines = Vec::new();
    write_lines(value, 0, &mut lines);
    match lines.is_empty() {
        true => "(nothing)".to_owned(),
        false => lines.join("\n"),
    }
}

fn is_empty(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::String(text) => text.is_empty(),
        Value::Array(items) => items.is_empty(),
        Value::Object(fields) => fields.values().all(is_empty),
        _ => false,
    }
}

/// A value that fits on one line.
fn inline(value: &Value) -> Option<String> {
    match value {
        Value::Null => Some("none".to_owned()),
        // Text from a store could hold codes that a terminal obeys.
        Value::String(text) if !text.contains('\n') => Some(printable(text)),
        Value::Bool(_) | Value::Number(_) => Some(value.to_string()),
        Value::Array(items) if items.iter().all(|one| !one.is_object() && !one.is_array()) => {
            let items: Option<Vec<_>> = items.iter().map(inline).collect();
            Some(items?.join(", "))
        }
        _ => None,
    }
}

pub fn printable(text: &str) -> String {
    let safe = |c: char| {
        if c.is_control() && c != '\t' {
            '\u{fffd}'
        } else {
            c
        }
    };
    text.chars().map(safe).collect()
}

fn write_lines(value: &Value, depth: usize, lines: &mut Vec<String>) {
    let pad = "  ".repeat(depth);
    if let Some(text) = inline(value) {
        lines.push(format!("{pad}{text}"));
        return;
    }
    match value {
        Value::Object(fields) => {
            for (name, field) in fields.iter().filter(|(_, field)| !is_empty(field)) {
                match inline(field) {
                    Some(text) => lines.push(format!("{pad}{name}: {text}")),
                    None => {
                        lines.push(format!("{pad}{name}:"));
                        write_lines(field, depth + 1, lines);
                    }
                }
            }
        }
        Value::Array(items) => {
            for item in items.iter().filter(|item| !is_empty(item)) {
                let start = lines.len();
                write_lines(item, depth + 1, lines);
                // The first line of an item carries its mark.
                if let Some(line) = lines.get_mut(start) {
                    line.replace_range(pad.len()..pad.len() + 2, "- ");
                }
            }
        }
        Value::String(text) => {
            lines.extend(text.lines().map(|line| format!("{pad}{}", printable(line))));
        }
        _ => {}
    }
}

/// Reads `--since`, `--until` and `--time-window`. Every change is disclosed,
/// and reversed bounds are refused and never swapped.
pub fn time_bounds(
    since: Option<&str>,
    until: Option<&str>,
    window: Option<&str>,
    notes: &mut Notes,
) -> Result<(Option<Timestamp>, Option<Timestamp>), ClientError> {
    let invalid = |message: String| ClientError::validation("validation_error", message);
    let read = |text: Option<&str>| match text.filter(|text| !text.is_empty()) {
        None => Ok(None),
        Some(text) => Timestamp::parse(text.trim())
            .map(Some)
            .ok_or_else(|| invalid(format!("invalid timestamp '{text}'; expected ISO 8601"))),
    };
    let (since, until) = (read(since)?, read(until)?);
    if let (Some(first), Some(last)) = (since, until) {
        if first.utc_micros() > last.utc_micros() {
            return Err(invalid(
                "--since is after --until, so the window is empty; swap the bounds or drop one"
                    .to_owned(),
            ));
        }
    }
    let Some(window) = window.filter(|window| !window.is_empty()) else {
        return Ok((since, until));
    };
    if since.is_some() {
        let message = format!("--time-window {window} ignored: the explicit --since was applied");
        notes.adjust(
            "time_window",
            window,
            Value::Null,
            "explicit_since",
            message,
        );
        return Ok((since, until));
    }
    let (micros, canonical) = read_window(window).ok_or_else(|| {
        invalid(
            "--time-window must look like 30m, 24h, 7d, or 2w (minutes/hours/days/weeks are \
             accepted spellings)"
                .to_owned(),
        )
    })?;
    let end = until.unwrap_or_else(Timestamp::now).utc_micros();
    let start = end.checked_sub(micros).and_then(Timestamp::from_utc_micros);
    let start = start.ok_or_else(|| invalid("--time-window is too large".to_owned()))?;
    if canonical != window.trim() {
        let message = format!("--time-window '{window}' read as {canonical}");
        notes.adjust("time_window", window, canonical, "unit_alias", message);
    }
    Ok((Some(start), until))
}

/// The microseconds of `7 days`, and its short spelling `7d`.
fn read_window(text: &str) -> Option<(i64, String)> {
    let text = text.trim().to_lowercase();
    let digits = text.find(|c: char| !c.is_ascii_digit())?;
    let (number, unit) = text.split_at(digits);
    let (unit, seconds) = match unit.trim() {
        "m" | "min" | "mins" | "minute" | "minutes" => ("m", 60),
        "h" | "hr" | "hrs" | "hour" | "hours" => ("h", 3_600),
        "d" | "day" | "days" => ("d", 86_400),
        "w" | "wk" | "wks" | "week" | "weeks" => ("w", 604_800),
        _ => return None,
    };
    let number: i64 = number.parse().ok()?;
    let micros = number.checked_mul(seconds)?.checked_mul(1_000_000)?;
    Some((micros, format!("{number}{unit}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refused_result_becomes_an_error() {
        let notes = Notes {
            command: "graph.propose".to_owned(),
            ..Notes::default()
        };
        let answer = notes.wrap(json!({
            "ok": false,
            "status": "invalid",
            "issues": [{ "code": "unknown_predicate", "message": "no such predicate" }],
            "warnings": ["w"],
            "subgraph_versions": { "_global": 3 },
        }));
        assert_eq!(answer.exit, 1);
        assert_eq!(answer.json["result"], Value::Null);
        assert_eq!(answer.json["error"]["code"], "unknown_predicate");
        assert_eq!(answer.json["error"]["detail"]["status"], "invalid");
        assert_eq!(answer.json["warnings"], json!(["w"]));
        assert_eq!(answer.json["subgraph_versions"]["_global"], 3);
    }

    #[test]
    fn a_window_ends_at_until_and_an_explicit_start_wins() {
        let mut notes = Notes::default();
        let until = Some("2026-01-08T00:00:00Z");
        let (since, _) = time_bounds(None, until, Some("7 days"), &mut notes).unwrap();
        let expected = Timestamp::parse("2026-01-01T00:00:00Z").unwrap();
        assert_eq!(since.unwrap().utc_micros(), expected.utc_micros());
        assert_eq!(notes.adjustments[0].effective, "7d");

        let mut notes = Notes::default();
        let early = Some("2025-01-01");
        let (since, _) = time_bounds(early, until, Some("7d"), &mut notes).unwrap();
        assert!(since.unwrap().utc_micros() < expected.utc_micros());
        assert_eq!(notes.adjustments[0].reason, "explicit_since");
        assert!(time_bounds(until, early, None, &mut notes).is_err());
        for wrong in ["7", "d", "-1d", "7 fortnights", "99999999999999d"] {
            assert!(time_bounds(None, None, Some(wrong), &mut notes).is_err());
        }
    }

    #[test]
    fn a_person_reads_one_line_for_each_item() {
        let fix = |predicate: &str, subject: &str, object: &str| {
            let fact = "Fixed the loop • Fixed the loop";
            let claim = json!({ "subject_key": subject, "predicate": predicate, "object_key": object, "fact": fact });
            json!({ "include": "prior_bugs", "score": 0.712, "payload": claim })
        };
        let answer = found(json!({
            "items": [
                { "include": "decisions", "score": 0.3, "payload": { "fact": "a • b", "source_refs": ["pr:1"] } },
                { "include": "code", "payload": { "path": "b.py", "line": 3, "snippet": "x\n y" } },
                fix("REPRODUCES", "bug_pattern:loop", "service:auth"),
                fix("RESOLVED", "fix:loop", "bug_pattern:loop"),
            ],
            "unsupported_includes": [{ "name": "wish", "reason": "unknown_include" }],
        }));
        let shown = [
            "[decisions] a • b (pr:1, 0.30)",
            "[code] x y (b.py:3)",
            "[prior_bugs] bug_pattern:loop REPRODUCES service:auth · Fixed the loop (0.71)",
            "[prior_bugs] fix:loop RESOLVED bug_pattern:loop · Fixed the loop (0.71)",
        ];
        assert_eq!(answer.shown, Some(shown.join("\n").into()));
        assert_eq!(answer.notes, ["not read: wish"]);
        assert_eq!(found(json!({})).shown, Some("nothing found".into()));
    }

    #[test]
    fn a_person_reads_lines_without_terminal_codes() {
        let value = json!({
            "items": [{ "key": "a", "refs": ["x", "y"] }, { "key": "b\u{1b}[31m" }],
            "none": null,
        });
        let shown = "items:\n  - key: a\n    refs: x, y\n  - key: b\u{fffd}[31m";
        assert_eq!(render(&value), shown);
    }
}
