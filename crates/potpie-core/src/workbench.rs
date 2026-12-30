//! What the graph workbench offers: its subgraphs, views, types and writes.
//!
//! Enforces `WB-1` and `WB-2` from `spec/rust-port/core-invariants.md`. The
//! contract is data, in `workbench.json`.

use std::sync::LazyLock;

use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::include::Include;
use crate::ontology::ONTOLOGY_VERSION;

type JsonMap = Map<String, Value>;

#[derive(Deserialize)]
struct Document {
    commands: Vec<String>,
    truth_classes: Vec<String>,
    mutation_operations: Vec<String>,
    review_required_operations: Vec<String>,
    deferred_operations: Vec<String>,
    mutation_policies: Vec<JsonMap>,
    source_authority_rules: Vec<JsonMap>,
    entity_types: Vec<JsonMap>,
    relation_types: Vec<JsonMap>,
    views: Vec<DocumentView>,
    subgraphs: Vec<Subgraph>,
}

#[derive(Deserialize)]
struct DocumentView {
    inputs: Value,
    description: String,
    contract: JsonMap,
}

#[derive(Deserialize)]
struct Subgraph {
    name: String,
    purpose: String,
    when_to_use: Value,
    entity_types: Vec<String>,
    relation_types: Vec<String>,
    examples: Vec<Value>,
}

/// One view of a subgraph.
#[derive(Deserialize)]
pub struct View {
    /// `<subgraph>.<view>`.
    pub name: String,
    /// Graph partition containing this view.
    pub subgraph: String,
    /// The name inside its subgraph.
    pub view: String,
    /// The context family that `search` and `resolve` read it by.
    #[serde(rename = "v1_include")]
    include: String,
    /// Whether the view has a backing implementation.
    pub backed: bool,
    /// Structure of the returned data.
    pub result_shape: String,
    /// Relationships included with each result.
    pub inline_relations: Vec<String>,
    /// In the order of their names.
    pub supported_filters: Vec<String>,
    /// Selectors that must all be present.
    pub required_scope: Vec<String>,
    /// Selectors of which at least one must be present.
    pub required_any_scope: Vec<String>,
    #[serde(skip)]
    contract: JsonMap,
}

impl View {
    fn new(contract: JsonMap) -> Self {
        let mut view: Self = serde_json::from_value(Value::Object(contract.clone()))
            .expect("workbench.json is part of the build, and a test reads it");
        view.supported_filters.sort_unstable();
        Self { contract, ..view }
    }

    /// Returns the context family behind this view.
    pub fn family(&self) -> Include {
        Include::from_name(&self.include).expect("a test compares the families with the views")
    }

    /// The deepest walk of a view that has a limit for it.
    pub fn max_depth(&self) -> Option<i64> {
        self.contract.get("extra")?.get("max_depth")?.as_i64()
    }
}

/// What `catalog` lists.
pub struct Catalog {
    /// Available workbench commands.
    pub commands: Vec<String>,
    /// Accepted origins of assertions.
    pub truth_classes: Vec<String>,
    /// Names of semantic changes.
    pub mutation_operations: Vec<String>,
    /// Changes that require explicit review.
    pub review_required_operations: Vec<String>,
    /// Changes reserved for later support.
    pub deferred_operations: Vec<String>,
    /// Accepted categories of supporting sources.
    pub source_authorities: Vec<String>,
    /// Entity names and identity rules.
    pub entity_types: Vec<JsonMap>,
    /// Relationships and endpoint rules.
    pub predicates: Vec<JsonMap>,
    views: Vec<JsonMap>,
}

struct Workbench {
    catalog: Catalog,
    views: Vec<View>,
    subgraphs: Vec<Subgraph>,
    entity_types: Vec<JsonMap>,
    relation_types: Vec<JsonMap>,
    mutation_policies: Vec<JsonMap>,
    source_authority_rules: Vec<JsonMap>,
}

static WORKBENCH: LazyLock<Workbench> = LazyLock::new(|| {
    let document: Document = serde_json::from_str(include_str!("workbench.json"))
        .expect("workbench.json is part of the build, and a test reads it");
    Workbench::new(document)
});

fn text(map: &JsonMap, field: &str) -> String {
    map[field].as_str().unwrap_or_default().to_owned()
}

/// Some fields of `map` as `(new name, name)`, where `a.b` is `b` inside `a`.
fn pick(map: &JsonMap, fields: &[(&str, &str)]) -> JsonMap {
    let picked = fields.iter().map(|&(name, path)| {
        let value = match path.split_once('.') {
            Some((outer, inner)) => &map[outer][inner],
            None => &map[path],
        };
        (name.to_owned(), value.clone())
    });
    picked.collect()
}

impl Workbench {
    fn new(document: Document) -> Self {
        let public = |rows: &[JsonMap], fields: &[(&str, &str)]| {
            let rows = rows.iter().filter(|row| row["public"] == true);
            rows.map(|row| pick(row, fields)).collect()
        };
        let same = |name: &'static str| (name, name);
        let entity_fields = [
            same("label"),
            same("description"),
            ("key_prefix", "identity.key_prefix"),
            ("identity_policy", "identity.identity_policy"),
            same("category"),
            ("scope", "identity.scope"),
        ];
        let predicate_fields = [
            "name",
            "description",
            "category",
            "allowed_pairs",
            "required_properties",
            "singleton",
        ]
        .map(same);
        let view_fields = [
            "name",
            "subgraph",
            "view",
            "v1_include",
            "backed",
            "inline_relations",
            "ranking_inputs",
            "traversal",
            "extra",
            "supported_filters",
            "required_scope",
            "required_any_scope",
        ]
        .map(same);
        let entries = document.views.iter().map(|view| {
            let mut entry = pick(&view.contract, &view_fields);
            entry.insert("inputs".to_owned(), view.inputs.clone());
            entry.insert("description".to_owned(), json!(view.description));
            entry
        });
        let mut authorities: Vec<_> = document
            .source_authority_rules
            .iter()
            .map(|rule| text(rule, "authority"))
            .collect();
        authorities.sort_unstable();
        let catalog = Catalog {
            views: entries.collect(),
            commands: document.commands,
            truth_classes: document.truth_classes,
            mutation_operations: document.mutation_operations,
            review_required_operations: document.review_required_operations,
            deferred_operations: document.deferred_operations,
            source_authorities: authorities,
            entity_types: public(&document.entity_types, &entity_fields),
            predicates: public(&document.relation_types, &predicate_fields),
        };
        let unlisted = |mut rows: Vec<JsonMap>| {
            for row in &mut rows {
                row.remove("public");
            }
            rows
        };
        Self {
            catalog,
            views: document
                .views
                .into_iter()
                .map(|view| View::new(view.contract))
                .collect(),
            subgraphs: document.subgraphs,
            entity_types: unlisted(document.entity_types),
            relation_types: unlisted(document.relation_types),
            mutation_policies: document.mutation_policies,
            source_authority_rules: document.source_authority_rules,
        }
    }

    /// The view that a caller meant by names that do not fit (WB-2).
    fn guess(&'static self, subgraph: &str, view: &str) -> Option<Guess> {
        let only = |name: &str| {
            let mut found = self.views.iter().filter(|one| one.view == name);
            found.next().filter(|_| found.next().is_none())
        };
        for name in [view, subgraph] {
            if let Some(view) = only(name) {
                return Some(Guess::new(view, name, false));
            }
        }
        let known = self.subgraphs.iter().any(|one| one.name == subgraph);
        let families = [(!known).then_some(subgraph), Some(view)];
        families.into_iter().flatten().find_map(|name| {
            let view = self.views.iter().find(|one| one.include == name)?;
            Some(Guess::new(view, name, true))
        })
    }
}

/// A view that the caller may have meant.
struct Guess {
    view: &'static View,
    matched: String,
    by_family: bool,
}

impl Guess {
    fn new(view: &'static View, matched: &str, by_family: bool) -> Self {
        Self {
            view,
            matched: matched.to_owned(),
            by_family,
        }
    }

    fn read_command(&self) -> String {
        format!(
            "potpie graph read --subgraph {} --view {}",
            self.view.subgraph, self.view.view
        )
    }
}

/// A refusal of a name that the contract does not have (WB-2).
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("{message}")]
pub struct UnknownView {
    /// Explanation of the failed lookup.
    pub message: String,
    /// The view that the caller may have meant.
    pub did_you_mean: Option<Value>,
    /// Suggested way to find a valid view.
    pub next_action: Option<String>,
}

impl UnknownView {
    fn new(message: String, guess: Option<Guess>, command: fn(&Guess) -> String) -> Self {
        let Some(guess) = guess else {
            return Self {
                message,
                did_you_mean: None,
                next_action: None,
            };
        };
        let (view, command) = (guess.view, command(&guess));
        let hint = if guess.by_family {
            format!(
                "The context include family '{}' is served by view '{}'; try `{command}`.",
                view.include, view.name
            )
        } else {
            format!("Did you mean '{}'? Try `{command}`.", view.name)
        };
        Self {
            message: format!("{message} {hint}"),
            did_you_mean: Some(json!({
                "view": view.name,
                "subgraph": view.subgraph,
                "view_name": view.view,
                "matched": guess.matched,
                "matched_include": guess.by_family.then_some(&view.include),
                "read_command": guess.read_command(),
            })),
            next_action: Some(command),
        }
    }
}

fn sorted_list<'a>(names: impl Iterator<Item = &'a str>) -> String {
    let mut names: Vec<_> = names.collect();
    names.sort_unstable();
    names.dedup();
    names.join(", ")
}

/// Everything that `catalog` lists.
pub fn catalog() -> &'static Catalog {
    &WORKBENCH.catalog
}

/// The full contract of one entity type.
pub(crate) fn entity_type(label: &str) -> Option<&'static JsonMap> {
    let mut types = WORKBENCH.entity_types.iter();
    types.find(|one| one["label"] == label)
}

impl Catalog {
    /// The views of one subgraph, or all of them.
    pub fn views(&self, subgraph: Option<&str>) -> Result<Vec<JsonMap>, UnknownView> {
        let Some(subgraph) = subgraph.filter(|name| !name.is_empty()).map(str::trim) else {
            return Ok(self.views.clone());
        };
        let of_subgraph = self
            .views
            .iter()
            .filter(|view| view["subgraph"] == subgraph);
        let views: Vec<_> = of_subgraph.cloned().collect();
        if views.is_empty() {
            let known = sorted_list(WORKBENCH.views.iter().map(|one| one.subgraph.as_str()));
            return Err(UnknownView::new(
                format!("unknown graph subgraph '{subgraph}'. Known subgraphs: {known}."),
                WORKBENCH.guess(subgraph, ""),
                Guess::read_command,
            ));
        }
        Ok(views)
    }
}

/// The view that shows a context family.
pub fn view_of(family: Include) -> Option<&'static View> {
    WORKBENCH.views.iter().find(|view| view.family() == family)
}

/// The view to read, by any of its exact spellings (VW-1).
///
/// `view` is a name in the subgraph, or `<subgraph>.<view>`.
pub fn view(subgraph: &str, view: &str) -> Result<&'static View, UnknownView> {
    let workbench = &*WORKBENCH;
    let (mut group, mut name) = (subgraph.trim(), view.trim());
    if let Some((named_group, rest)) = name.split_once('.') {
        if !group.is_empty() && !group.eq_ignore_ascii_case(named_group.trim()) {
            return Err(UnknownView {
                message: format!(
                    "--view '{name}' names subgraph '{named_group}' but --subgraph is \
                     '{group}'; pass one or make them agree"
                ),
                did_you_mean: None,
                next_action: Some(format!(
                    "potpie graph read --subgraph {named_group} --view {rest}"
                )),
            });
        }
        (group, name) = (named_group.trim(), rest.trim());
    }
    let views = &workbench.views;
    if let Some(known) = views
        .iter()
        .find(|one| one.subgraph.eq_ignore_ascii_case(group))
    {
        group = &known.subgraph;
    }
    if let Some(view) = views
        .iter()
        .find(|one| one.subgraph == group && one.view.eq_ignore_ascii_case(name))
    {
        return Ok(view);
    }
    let is_spelling = |guess: &Guess| {
        let View {
            name: full,
            subgraph,
            view,
            include,
            ..
        } = guess.view;
        [group, name].into_iter().all(|token| {
            token.is_empty()
                || [full, subgraph, view, include]
                    .into_iter()
                    .any(|one| one.eq_ignore_ascii_case(token))
        })
    };
    if let Some(guess) = workbench
        .guess(group, name)
        .filter(|guess| !name.is_empty() && is_spelling(guess))
    {
        return Ok(guess.view);
    }
    let known = sorted_list(views.iter().map(|one| one.name.as_str()));
    Err(UnknownView::new(
        format!("unknown graph view '{group}.{name}'. Known views: {known}."),
        workbench.guess(subgraph.trim(), view.trim()),
        Guess::read_command,
    ))
}

/// The contract of a subgraph, or of one of its views.
///
/// `view` is a name in the subgraph, or `<subgraph>.<view>`.
pub fn describe(
    subgraph: &str,
    view: Option<&str>,
    include_examples: bool,
) -> Result<JsonMap, UnknownView> {
    let workbench = &*WORKBENCH;
    let name = subgraph.trim();
    let asked = view.unwrap_or_default().trim();
    let refuse = |message| {
        UnknownView::new(message, workbench.guess(name, asked), |guess| {
            let View { subgraph, view, .. } = guess.view;
            format!("potpie graph describe {subgraph} --view {view}")
        })
    };
    let Some(found) = workbench.subgraphs.iter().find(|one| one.name == name) else {
        let known = sorted_list(workbench.subgraphs.iter().map(|one| one.name.as_str()));
        return Err(refuse(format!(
            "unknown graph subgraph '{name}'. Known subgraphs: {known}."
        )));
    };
    let mut views: Vec<_> = workbench
        .views
        .iter()
        .filter(|one| one.subgraph == name)
        .collect();
    views.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    if !asked.is_empty() {
        let full = match asked.contains('.') {
            true => asked.to_owned(),
            false => format!("{name}.{asked}"),
        };
        if !views.iter().any(|one| one.name == full) {
            let known = sorted_list(views.iter().map(|one| one.name.as_str()));
            return Err(refuse(format!(
                "unknown graph view '{full}' for subgraph '{name}'. Known views: {known}."
            )));
        }
        views.retain(|one| one.name == full);
    }

    let with_examples = |mut map: JsonMap| {
        if !include_examples {
            let examples = map.remove("examples");
            let count = examples.and_then(|one| one.as_array().map(Vec::len));
            map.insert("example_count".to_owned(), json!(count));
        }
        map
    };
    let views: Vec<_> = views
        .into_iter()
        .map(|one| with_examples(one.contract.clone()))
        .collect();
    let select = |rows: &[JsonMap], field: &str, names: &[String]| -> Vec<Value> {
        let find = |name: &String| rows.iter().find(|row| row[field] == name.as_str());
        names
            .iter()
            .filter_map(find)
            .map(|row| json!(row))
            .collect()
    };
    let policies = workbench.mutation_policies.iter().cloned().map(|mut one| {
        one.insert("applies_to_subgraphs".to_owned(), json!([name]));
        one
    });
    let mut answer = JsonMap::from_iter([
        (
            "contract_kind".to_owned(),
            json!("graph_workbench_ontology"),
        ),
        ("ontology_version".to_owned(), json!(ONTOLOGY_VERSION)),
        ("extensions".to_owned(), json!({})),
    ]);
    if !asked.is_empty() {
        answer.insert("view".to_owned(), json!(views[0]));
    }
    let contract = [
        ("name", json!(found.name)),
        ("purpose", json!(found.purpose)),
        ("when_to_use", found.when_to_use.clone()),
        (
            "entity_types",
            json!(select(
                &workbench.entity_types,
                "label",
                &found.entity_types
            )),
        ),
        (
            "relation_types",
            json!(select(
                &workbench.relation_types,
                "name",
                &found.relation_types
            )),
        ),
        ("views", json!(views)),
        ("mutation_policies", policies.collect()),
        (
            "source_authority_rules",
            json!(workbench.source_authority_rules),
        ),
        ("truth_classes", json!(workbench.catalog.truth_classes)),
        ("examples", json!(found.examples)),
    ];
    let contract = contract.map(|(field, value)| (field.to_owned(), value));
    let contract = with_examples(JsonMap::from_iter(contract));
    answer.insert("subgraph".to_owned(), Value::Object(contract));
    Ok(answer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ontology::{EdgeType, EntityLabel};

    /// WB-1: the contract and the tables that writes are checked against.
    #[test]
    fn the_contract_agrees_with_the_ontology() {
        let mut ours = EntityLabel::ALL.map(|label| {
            let spec = label.spec();
            (
                spec.name.to_owned(),
                spec.key_prefix.to_owned(),
                spec.category.to_owned(),
            )
        });
        let contract = WORKBENCH.entity_types.iter().map(|row| {
            let prefix = row["identity"]["key_prefix"].as_str().unwrap().to_owned();
            (text(row, "label"), prefix, text(row, "category"))
        });
        let mut contract: Vec<_> = contract.collect();
        ours.sort_unstable();
        contract.sort_unstable();
        assert_eq!(contract, ours);

        let mut ours = EdgeType::ALL.map(|edge| {
            let spec = edge.spec();
            (
                spec.name.to_owned(),
                spec.category.to_owned(),
                spec.singleton,
            )
        });
        let contract = WORKBENCH.relation_types.iter().map(|row| {
            let singleton = row["singleton"].as_bool().unwrap();
            (text(row, "name"), text(row, "category"), singleton)
        });
        let mut contract: Vec<_> = contract.collect();
        ours.sort_unstable();
        contract.sort_unstable();
        assert_eq!(contract, ours);

        let mut views: Vec<_> = WORKBENCH
            .views
            .iter()
            .map(|view| (view.include.as_str(), view.name.as_str()))
            .collect();
        views.sort_unstable();
        assert_eq!(views, Include::ALL.map(|one| (one.as_str(), one.view())));
    }

    /// VW-1.
    #[test]
    fn a_view_answers_to_its_exact_spellings_only() {
        let name = |subgraph, one| view(subgraph, one).map(|found| found.name.as_str());
        let documents = Ok("knowledge.document_context");
        assert_eq!(name(" Knowledge", "DOCUMENT_context"), documents);
        assert_eq!(name("", "knowledge.document_context"), documents);
        assert_eq!(name("knowledge", "docs"), documents);
        assert_eq!(name("", "x.y").unwrap_err().next_action, None);

        // `timeline` is a family, but its view is in another subgraph.
        let elsewhere = name("knowledge", "timeline").unwrap_err();
        let command = "potpie graph read --subgraph recent_changes --view timeline";
        assert_eq!(elsewhere.next_action.as_deref(), Some(command));
        let conflict = name("features", "recent_changes.timeline").unwrap_err();
        assert_eq!(conflict.next_action.as_deref(), Some(command));
    }

    /// WB-2.
    #[test]
    fn a_wrong_name_leads_to_the_right_view() {
        let next = |subgraph, view| describe(subgraph, view, false).unwrap_err().next_action;
        let documents = "potpie graph describe knowledge --view document_context";
        assert_eq!(next("docs", None).as_deref(), Some(documents));
        assert_eq!(next("knowledge", Some("docs")).as_deref(), Some(documents));
        // `decisions` is a family too, but here it is the subgraph.
        assert_eq!(next("decisions", Some("nearly")), None);
        let refused = catalog().views(Some("prior_occurrences")).unwrap_err();
        let command = "potpie graph read --subgraph debugging --view prior_occurrences";
        assert_eq!(refused.next_action.as_deref(), Some(command));
    }
}
