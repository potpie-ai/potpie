//! `potpie graph read` and `potpie timeline recent`: how a view is asked for,
//! and how its answer is shown.

use std::collections::{HashMap, HashSet};

use clap::Args;
use potpie_core::protocol::requests::ReadRequest;
use potpie_core::protocol::results::GraphReadResult;
use potpie_core::protocol::{JsonMap, OperationResult, Payload, Timestamp};
use potpie_core::workbench;
use potpie_engine::view::document;
use serde_json::{json, Value};

use crate::answer::{time_bounds, Answer, Notes};
use crate::client::{wrong_answer, ClientError};
use crate::parse_scope;
use crate::session::Session;

/// The most bytes of an answer that an agent reads, without its envelope.
pub const BUDGET_BYTES: usize = 32_768 - 2_048;
const TIMELINE: &str = "recent_changes.timeline";
const FORMATS: [&str; 6] = ["auto", "raw", "events", "table", "jsonl", "json"];
const DETAILS: [&str; 3] = ["compact", "full", "summary"];

#[derive(Debug, Args)]
pub struct Presentation {
    /// `events` and `jsonl` list what happened; `json` is the envelope of
    /// `--json`.
    #[arg(long, default_value = "auto", value_parser = FORMATS, ignore_case = true)]
    format: String,
    #[arg(long, default_value = "compact", value_parser = DETAILS, ignore_case = true)]
    detail: String,
    #[arg(long, default_value = "summary", value_parser = ["summary", "full"], ignore_case = true)]
    relations: String,
}

#[derive(Debug, Args)]
pub struct Bounds {
    /// Only claims that start at or after this ISO time.
    #[arg(long)]
    since: Option<String>,
    #[arg(long)]
    until: Option<String>,
    /// How far to look back, such as 24h, 7d or 2w.
    #[arg(long, visible_alias = "window")]
    time_window: Option<String>,
}

#[derive(Debug, Args)]
pub struct ReadArgs {
    /// A subgraph, such as `debugging`.
    #[arg(long, default_value = "")]
    subgraph: String,
    /// A view of the subgraph, such as `prior_occurrences`.
    #[arg(long)]
    view: String,
    #[arg(long)]
    query: Option<String>,
    /// The least similarity to the query, from 0 to 1.
    #[arg(long, value_parser = parse_threshold)]
    query_threshold: Option<f64>,
    /// `key:value[,key:value]`, such as `service:web`.
    #[arg(long)]
    scope: Option<String>,
    /// Use the pot of the current repository. It always does.
    #[arg(long)]
    current: bool,
    /// Only this repository: `owner/repo`, a URL or `current`.
    #[arg(long)]
    repo: Option<String>,
    #[command(flatten)]
    bounds: Bounds,
    #[arg(long)]
    environment: Option<String>,
    /// Only claims that cite this source. Repeat it for more.
    #[arg(long = "source-ref")]
    source_refs: Vec<String>,
    /// How many claims away from the scope to look.
    #[arg(long, value_parser = clap::value_parser!(i64).range(1..))]
    depth: Option<i64>,
    /// `out`, `in` or `both`.
    #[arg(long, value_parser = ["out", "in", "both"], ignore_case = true)]
    direction: Option<String>,
    #[arg(long, default_value_t = 12, value_parser = clap::value_parser!(i64).range(1..))]
    limit: i64,
    /// The order of timeline events.
    #[arg(long, default_value = "auto", value_parser = ["auto", "score", "occurred_at"], ignore_case = true)]
    sort: String,
    /// Which timeline events count as one.
    #[arg(long, default_value = "auto", value_parser = ["auto", "none", "source_ref", "activity"], ignore_case = true)]
    dedupe: String,
    #[command(flatten)]
    presentation: Presentation,
}

#[derive(Debug, clap::Subcommand)]
pub enum TimelineCmd {
    /// What happened in the project, newest first, across its repositories.
    Recent(RecentArgs),
}

#[derive(Debug, Args)]
pub struct RecentArgs {
    #[arg(long)]
    query: Option<String>,
    /// The least similarity to the query, from 0 to 1. The timeline orders by
    /// time, so a host may refuse it.
    #[arg(long, value_parser = parse_threshold)]
    query_threshold: Option<f64>,
    #[command(flatten)]
    bounds: Bounds,
    /// Only what touched this service.
    #[arg(long)]
    service: Option<String>,
    #[arg(long, default_value_t = 12, value_parser = clap::value_parser!(i64).range(1..))]
    limit: i64,
    #[command(flatten)]
    presentation: Presentation,
}

fn parse_threshold(text: &str) -> Result<f64, String> {
    let value = text.parse().ok();
    value
        .filter(|value| (0.0..=1.0).contains(value))
        .ok_or_else(|| "expected a number from 0.0 to 1.0".to_owned())
}

/// How the answer is laid out, after every alias was read.
struct Layout {
    format: String,
    sort: String,
    dedupe: String,
    limit: usize,
}

impl Presentation {
    fn detail(&self, notes: &mut Notes) -> String {
        if self.detail.eq_ignore_ascii_case("summary") {
            let message = "--detail summary is spelled compact here; returned the compact detail";
            notes.adjust(
                "detail",
                &*self.detail,
                "compact",
                "canonical_alias",
                message,
            );
            return "compact".to_owned();
        }
        self.detail.to_lowercase()
    }

    fn layout(
        &self,
        timeline: bool,
        (sort, dedupe): (&str, &str),
        limit: i64,
        notes: &mut Notes,
    ) -> Layout {
        let mut format = self.format.to_lowercase();
        if format == "json" {
            machine_format("json", notes);
            format = "auto".to_owned();
        }
        if format == "auto" {
            format = if timeline { "events" } else { "raw" }.to_owned();
        }
        Layout {
            format,
            sort: sort.to_lowercase(),
            dedupe: dedupe.to_lowercase(),
            limit: usize::try_from(limit).unwrap_or(usize::MAX),
        }
    }
}

/// `--format json` is `--json`, and says so.
pub fn machine_format(typed: &str, notes: &mut Notes) {
    notes.json = true;
    let message = "--format json prints what the --json flag prints; the layout stays auto";
    notes.adjust("format", typed, "auto", "machine_json", message);
}

pub async fn read(
    session: &Session,
    args: ReadArgs,
    notes: &mut Notes,
) -> Result<Value, ClientError> {
    let (subgraph, view, max_depth) = selector(&args.subgraph, &args.view, notes);
    let mut depth = args.depth;
    if let (Some(asked), Some(most)) = (depth, max_depth) {
        if asked > most {
            let message = format!(
                "Depth {asked} exceeds the supported maximum {most}; returned depth-{most} context."
            );
            notes.adjust("depth", asked, most, "maximum_supported", message);
            depth = Some(most);
        }
    }
    let bounds = &args.bounds;
    let (since, until) = bounds.read(notes)?;
    let mut scope = parse_scope(args.scope.as_deref())?;
    if let Some(repo) = &args.repo {
        let repo = crate::pots::repository(session, repo).await?;
        scope.insert("repo".to_owned(), repo.into());
    }
    let timeline = format!("{subgraph}.{view}") == TIMELINE;
    let order = (&*args.sort, &*args.dedupe);
    let layout = args.presentation.layout(timeline, order, args.limit, notes);
    let request = ReadRequest {
        subgraph,
        view,
        scope,
        since,
        until,
        depth,
        direction: args.direction.map(|one| one.to_lowercase()),
        environment: args.environment,
        source_refs: args.source_refs,
        detail: args.presentation.detail(notes),
        relations: args.presentation.relations.to_lowercase(),
        query_threshold: args.query_threshold,
        ..question(args.query, timeline, &layout)
    };
    ask(session, request, &layout, notes).await
}

pub async fn recent(session: &Session, args: RecentArgs) -> Answer {
    let mut notes = Notes::default();
    match read_recent(session, args, &mut notes).await {
        Ok(mut answer) => {
            notes.disclose(&mut answer);
            if let Some(warnings) = answer["warnings"].as_array() {
                let texts = warnings.iter().filter_map(Value::as_str);
                notes.warnings.extend(texts.map(str::to_owned));
            }
            Answer {
                shown: notes.rows.take().map(Value::Array),
                notes: notes.lines(),
                exit: crate::EXIT_OK,
                json: answer,
            }
        }
        Err(error) => Answer {
            json: error.to_json(),
            shown: Some(Value::Null),
            notes: error.lines(),
            exit: error.exit_code,
        },
    }
}

async fn read_recent(
    session: &Session,
    args: RecentArgs,
    notes: &mut Notes,
) -> Result<Value, ClientError> {
    let (since, until) = args.bounds.read(notes)?;
    let mut scope = JsonMap::new();
    if let Some(service) = args.service.filter(|service| !service.is_empty()) {
        scope.insert("service".to_owned(), service.into());
    }
    let order = ("occurred_at", "source_ref");
    let layout = args.presentation.layout(true, order, args.limit, notes);
    let request = ReadRequest {
        subgraph: "recent_changes".to_owned(),
        view: "timeline".to_owned(),
        scope,
        since,
        until,
        detail: args.presentation.detail(notes),
        relations: args.presentation.relations.to_lowercase(),
        query_threshold: args.query_threshold,
        ..question(args.query, true, &layout)
    };
    let mut answer = ask(session, request, &layout, notes).await?;
    if answer["ok"] == false {
        // An empty timeline would read as "nothing happened".
        let code = answer["status"].as_str().unwrap_or("read_refused");
        let message = answer["message"]
            .as_str()
            .unwrap_or("The read was refused.");
        let error = ClientError::validation(code, message);
        return Err(error.with_detail(answer.take()));
    }
    Ok(answer)
}

impl Bounds {
    fn read(
        &self,
        notes: &mut Notes,
    ) -> Result<(Option<Timestamp>, Option<Timestamp>), ClientError> {
        time_bounds(
            self.since.as_deref(),
            self.until.as_deref(),
            self.time_window.as_deref(),
            notes,
        )
    }
}

/// The name of a view as the contract spells it, and its deepest walk. A name
/// that this version does not know goes to the host as it is.
pub fn selector(subgraph: &str, view: &str, notes: &mut Notes) -> (String, String, Option<i64>) {
    let (subgraph, view) = (subgraph.trim(), view.trim());
    let Ok(known) = workbench::view(subgraph, view) else {
        return (subgraph.to_owned(), view.to_owned(), None);
    };
    if !subgraph.is_empty() && subgraph != known.subgraph {
        let message = format!("--subgraph '{subgraph}' read as '{}'", known.subgraph);
        let reason = spelling(subgraph, &known.subgraph);
        notes.adjust("subgraph", subgraph, &*known.subgraph, reason, message);
    }
    if view != known.view {
        let message = format!(
            "--view '{view}' read as --subgraph {} --view {}",
            known.subgraph, known.view
        );
        let reason = spelling(view, &known.view);
        notes.adjust("view", view, &*known.view, reason, message);
    }
    let names = (known.subgraph.clone(), known.view.clone());
    (names.0, names.1, known.max_depth())
}

fn spelling(typed: &str, known: &str) -> &'static str {
    match typed.eq_ignore_ascii_case(known) {
        true => "canonical_case",
        false => "canonical_alias",
    }
}

/// The parts of a request that depend on the layout. Several claims can tell
/// of one event, so a timeline reads more claims than it shows events.
fn question(query: Option<String>, timeline: bool, layout: &Layout) -> ReadRequest {
    let limit = i64::try_from(layout.limit).unwrap_or(i64::MAX);
    let fresh = timeline && query.as_deref().is_none_or(str::is_empty);
    ReadRequest {
        limit: match timeline && layout.format != "raw" {
            true => limit.saturating_mul(8).clamp(40, 200),
            false => limit,
        },
        freshness_preference: if fresh { "fresh" } else { "balanced" }.to_owned(),
        query,
        ..Default::default()
    }
}

async fn ask(
    session: &Session,
    request: ReadRequest,
    layout: &Layout,
    notes: &mut Notes,
) -> Result<Value, ClientError> {
    let fetched = usize::try_from(request.limit).unwrap_or(usize::MAX);
    let OperationResult::Read(result) = session.run(Payload::Read(request)).await? else {
        return Err(wrong_answer());
    };
    let mut answer = Value::Object(document(&result));
    let timeline = result.view == TIMELINE;
    if !result.ok || layout.format == "raw" || (!timeline && layout.format != "jsonl") {
        fit(&mut answer, "items");
        return Ok(answer);
    }
    let mut events = match timeline {
        true => events(&result, layout),
        false => answer["items"].as_array().cloned().unwrap_or_default(),
    };
    let omitted = events.len().saturating_sub(layout.limit);
    events.truncate(layout.limit);
    if result.detail != "full" {
        answer.as_object_mut().map(|fields| fields.remove("items"));
    }
    let (list, count, shape) = match layout.format.as_str() {
        "jsonl" => ("rows", "row_count", "jsonl"),
        _ => ("events", "event_count", "events"),
    };
    if timeline && layout.format != "jsonl" {
        answer["freshness"] = freshness(&events);
    }
    answer["read_shape"] = shape.into();
    answer[count] = events.len().into();
    answer["omitted_event_count"] = omitted.into();
    answer["more_events_may_exist"] = (result.items.len() >= fetched).into();
    if layout.format == "jsonl" {
        notes.rows = Some(events.clone());
    }
    answer[list] = events.into();
    fit(&mut answer, list);
    Ok(answer)
}

/// Cuts the end of a list until the answer fits the budget of an agent, and
/// says how many rows are gone.
pub fn fit(answer: &mut Value, list: &str) -> usize {
    let size = |value: &Value| value.to_string().len();
    let mut total = size(answer);
    if total <= BUDGET_BYTES {
        return 0;
    }
    let Some(rows) = answer[list].as_array_mut() else {
        return 0;
    };
    let before = rows.len();
    // One row stays, so that a long one is never taken for an empty answer.
    while total > BUDGET_BYTES && rows.len() > 1 {
        total -= rows.pop().map_or(0, |row| size(&row) + 1);
    }
    let omitted = before - rows.len();
    if omitted > 0 {
        answer["output_budget"] = json!({
            "max_bytes": BUDGET_BYTES,
            "omitted_rows": omitted,
            "truncated": true,
        });
        let note = format!("{omitted} of {before} {list} left out to fit the output budget");
        match answer["warnings"].as_array_mut() {
            Some(warnings) => warnings.push(note.into()),
            None => answer["warnings"] = json!([note]),
        }
    }
    omitted
}

fn text<'a>(map: &'a Value, name: &str) -> &'a str {
    map[name].as_str().unwrap_or_default()
}

/// The events that the claims of a timeline tell of, without repetitions.
fn events(result: &GraphReadResult, layout: &Layout) -> Vec<Value> {
    let mut known: HashMap<String, usize> = HashMap::new();
    let mut events: Vec<Value> = Vec::new();
    for item in &result.items {
        let score = item.get("score").and_then(Value::as_f64).unwrap_or(0.0);
        let told = match item.get("relations") {
            Some(Value::Array(relations)) => {
                let told = relations.iter().filter(|one| {
                    let refs = one["source_refs"].as_array();
                    let cited = refs.is_some_and(|refs| !refs.is_empty());
                    cited || !text(one, "fact").is_empty() || !activity(one).is_empty()
                });
                told.map(|one| from_relation(one, score)).collect()
            }
            _ => vec![from_item(item, score)],
        };
        for event in told {
            let same = identity(&event, &layout.dedupe);
            match same.as_ref().and_then(|same| known.get(same)) {
                Some(&at) if score_of(&event) > score_of(&events[at]) => events[at] = event,
                Some(_) => {}
                None => {
                    if let Some(same) = same {
                        known.insert(same, events.len());
                    }
                    events.push(event);
                }
            }
        }
    }
    let when = |event: &Value| {
        let time = Timestamp::parse(text(event, "occurred_at"));
        time.map_or(i64::MIN, Timestamp::utc_micros)
    };
    let by_score = |a: &Value, b: &Value| score_of(b).total_cmp(&score_of(a));
    match layout.sort.as_str() {
        "score" => events.sort_by(by_score),
        _ => events.sort_by(|a, b| when(b).cmp(&when(a)).then_with(|| by_score(a, b))),
    }
    events
}

fn score_of(event: &Value) -> f64 {
    event["score"].as_f64().unwrap_or(0.0)
}

fn identity(event: &Value, dedupe: &str) -> Option<String> {
    let some = |name| Some(text(event, name).to_owned()).filter(|text| !text.is_empty());
    match dedupe {
        "none" => None,
        "activity" => some("activity_key"),
        _ => {
            let refs = event["source_refs"].as_array();
            let refs = refs.into_iter().flatten().filter_map(Value::as_str);
            let mut refs: Vec<_> = refs.collect();
            refs.sort_unstable();
            if refs.is_empty() {
                return some("activity_key").or_else(|| some("fact"));
            }
            Some(format!("source_ref:{}", refs.join("|")))
        }
    }
}

fn activity(relation: &Value) -> &str {
    let (from, to) = (text(relation, "from_key"), text(relation, "to_key"));
    match text(relation, "predicate") {
        "TOUCHED" | "MENTIONS" => from,
        "PERFORMED" | "AUTHORED" => to,
        _ if from.starts_with("activity:") => from,
        _ => to,
    }
}

fn from_relation(relation: &Value, item_score: f64) -> Value {
    let predicate = text(relation, "predicate");
    let only = |names: [&str; 2], end| names.contains(&predicate).then(|| text(relation, end));
    let score = relation["score"].as_f64().filter(|score| *score > 0.0);
    json!({
        "activity_key": activity(relation),
        "occurred_at": occurred_at(relation),
        "source_refs": relation["source_refs"].as_array().cloned().unwrap_or_default(),
        "fact": text(relation, "fact"),
        "predicate": predicate,
        "actor_key": only(["PERFORMED", "AUTHORED"], "from_key"),
        "target_key": only(["TOUCHED", "MENTIONS"], "to_key"),
        "related_key": text(relation, "related_key"),
        "related_name": text(&relation["related_entity"], "name"),
        "truth": text(relation, "truth"),
        "evidence_strength": text(relation, "evidence_strength"),
        "source_system": text(relation, "source_system"),
        "score": score.unwrap_or(item_score),
    })
}

/// An item without relations. Its claim fills the fields that it lacks.
fn from_item(item: &JsonMap, score: f64) -> Value {
    let mut whole = item
        .get("claim")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    whole.extend(item.clone());
    let whole = Value::Object(whole);
    let fact = Some(text(&whole, "fact")).filter(|fact| !fact.is_empty());
    json!({
        "activity_key": text(&whole, "activity_key"),
        "occurred_at": occurred_at(&whole),
        "source_refs": whole["source_refs"].as_array().cloned().unwrap_or_default(),
        "fact": fact.unwrap_or(text(&whole, "summary")),
        "predicate": text(&whole, "predicate"),
        "actor_key": null,
        "target_key": text(&whole, "object_key"),
        "related_key": text(&whole, "object_key"),
        "related_name": null,
        "truth": text(&whole, "truth"),
        "evidence_strength": text(&whole, "evidence_strength"),
        "source_system": text(&whole, "source_system"),
        "score": score,
    })
}

fn occurred_at(claim: &Value) -> Option<&str> {
    let times = [
        &claim["occurred_at"],
        &claim["properties"]["occurred_at"],
        &claim["valid_at"],
    ];
    let mut times = times.into_iter().filter_map(Value::as_str);
    times.find(|time| !time.trim().is_empty())
}

fn freshness(events: &[Value]) -> Value {
    let dated = events
        .iter()
        .filter_map(|event| event["occurred_at"].as_str());
    let latest = dated.max_by_key(|time| Timestamp::parse(time).map(Timestamp::utc_micros));
    let refs = events
        .iter()
        .filter_map(|event| event["source_refs"].as_array());
    let refs: HashSet<_> = refs.flatten().filter_map(Value::as_str).collect();
    json!({
        "latest_event_at": latest,
        "source_refs_count": refs.len(),
        "local_worktree_included": false,
        "note": "A timeline has the recorded events of the whole pot. It has no uncommitted \
                 local change unless someone recorded it.",
    })
}
