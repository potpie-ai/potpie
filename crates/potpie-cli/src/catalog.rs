//! What `potpie graph catalog` shows of the contract of the graph.

use std::collections::BTreeSet;

use serde_json::{json, Value};

use crate::graph::quote;

pub const COMMANDS: [&str; 18] = [
    "status",
    "catalog",
    "describe",
    "search-entities",
    "read",
    "neighborhood",
    "propose",
    "commit",
    "bulk",
    "history",
    "journal-status",
    "commits",
    "commit-show",
    "revert",
    "rollback",
    "apply-preview",
    "inbox",
    "quality",
];
const ADMIN_COMMANDS: [&str; 5] = [
    "disable-rollback",
    "rebuild-commits",
    "repair",
    "export",
    "import",
];
/// What a reader needs. The first six commands read and never write.
const READ_COMMANDS: usize = 6;
/// Fields that only a writer needs.
const WRITE_FIELDS: [&str; 5] = [
    "mutation_operations",
    "review_required_operations",
    "deferred_operations",
    "entity_types",
    "predicates",
];

/// Adds the commands, puts the views for `task` first, and for a reader
/// leaves out what only a writer needs.
pub fn present(
    mut catalog: Value,
    task: Option<&str>,
    for_reading: bool,
    pot: Option<&str>,
) -> Value {
    let version = catalog["graph_contract_version"].take();
    catalog["data_plane_graph_contract_version"] = version;
    catalog["workbench_graph_contract_version"] = "v2".into();
    catalog["profile"] = if for_reading { "read" } else { "full" }.into();
    catalog["commands"] = match for_reading {
        true => json!(COMMANDS[..READ_COMMANDS]),
        false => json!(COMMANDS),
    };
    if let Some(task) = task.filter(|task| !task.trim().is_empty()) {
        let ranking = rank(&mut catalog["views"], task);
        catalog["task"] = task.into();
        catalog["task_ranking"] = ranking;
    }
    if !for_reading {
        catalog["admin_commands"] = json!(ADMIN_COMMANDS);
        return catalog;
    }
    if let Some(fields) = catalog.as_object_mut() {
        fields.retain(|name, _| !WRITE_FIELDS.contains(&name.as_str()));
    }
    for view in catalog["views"].as_array_mut().into_iter().flatten() {
        let (command, template) = next_read(view, pot);
        let kept = [
            "name",
            "subgraph",
            "view",
            "backed",
            "description",
            "required_scope",
            "required_any_scope",
            "supported_filters",
        ];
        if let Some(fields) = view.as_object_mut() {
            fields.retain(|name, _| kept.contains(&name.as_str()));
        }
        view["next_read"] = command.into();
        view["next_read_is_template"] = template.into();
    }
    catalog
}

/// The command that reads a view, and whether it has places to fill in.
fn next_read(view: &Value, pot: Option<&str>) -> (String, bool) {
    let names = |field: &str| {
        let names = view[field].as_array().into_iter().flatten();
        names.filter_map(Value::as_str).collect::<Vec<_>>()
    };
    let mut scope = names("required_scope");
    // One of these is enough.
    scope.extend(names("required_any_scope").first());
    let takes_query = scope.contains(&"query");
    let scope: Vec<_> = scope.iter().filter(|name| **name != "query").collect();
    let mut command = format!(
        "potpie graph read --subgraph {} --view {}",
        view["subgraph"].as_str().unwrap_or_default(),
        view["view"].as_str().unwrap_or_default(),
    );
    if takes_query {
        command.push_str(" --query '<query>'");
    }
    if !scope.is_empty() {
        let pairs: Vec<_> = scope
            .iter()
            .map(|name| format!("{name}:<{name}>"))
            .collect();
        command.push_str(&format!(" --scope '{}'", pairs.join(",")));
    }
    if let Some(pot) = pot {
        command.push_str(&format!(" --pot {}", quote(pot)));
    }
    (command, takes_query || !scope.is_empty())
}

fn words(text: &str) -> BTreeSet<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        // The plural and the singular are the same word here.
        .map(|word| word.strip_suffix('s').unwrap_or(word).to_owned())
        .filter(|word| word.len() > 2)
        .collect()
}

/// Sorts the views by the words that they share with a task. A word in the
/// name of a view counts more than one in its description.
fn rank(views: &mut Value, task: &str) -> Value {
    let task = words(task);
    let Some(views) = views.as_array_mut() else {
        return json!([]);
    };
    let scored = std::mem::take(views).into_iter().map(|view| {
        let text = |field: &str| words(view[field].as_str().unwrap_or_default());
        let (name, description) = (text("name"), text("description"));
        let matched: Vec<_> = task
            .iter()
            .filter(|word| name.contains(*word) || description.contains(*word))
            .cloned()
            .collect();
        let score = matched.len() + 2 * task.intersection(&name).count();
        (score, matched, view)
    });
    let mut scored: Vec<_> = scored.collect();
    scored.sort_by_key(|(score, ..)| std::cmp::Reverse(*score));
    let ranking = scored
        .iter()
        .enumerate()
        .map(|(at, (score, matched, view))| {
            json!({
                "rank": at + 1,
                "view": view["name"],
                "subgraph": view["subgraph"],
                "score": score,
                "matched_terms": matched,
            })
        });
    let ranking = ranking.collect();
    views.extend(scored.into_iter().map(|(.., view)| view));
    ranking
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reader_gets_the_views_for_a_task_and_nothing_to_write_with() {
        let catalog = json!({
            "views": [
                { "name": "a.owners", "subgraph": "a", "view": "owners", "description": "Who owns it",
                  "required_scope": [], "required_any_scope": [] },
                { "name": "b.bugs", "subgraph": "b", "view": "bugs", "description": "Prior failures",
                  "required_scope": ["service"], "required_any_scope": ["query", "path"] },
            ],
            "predicates": [1],
        });
        let shown = present(catalog, Some("fix the bug"), true, Some("p 1"));
        assert_eq!(shown["views"][0]["name"], "b.bugs");
        assert_eq!(shown["task_ranking"][0]["matched_terms"], json!(["bug"]));
        assert_eq!(
            shown["views"][0]["next_read"],
            "potpie graph read --subgraph b --view bugs \
            --query '<query>' --scope 'service:<service>' --pot 'p 1'"
        );
        assert_eq!(shown["views"][1]["next_read_is_template"], false);
        assert!(shown.get("predicates").is_none());
    }
}
