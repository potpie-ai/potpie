//! The include families against those of the Python engine (INC-1, INC-3).
//! `tests/contracts/test_include_reference.py` keeps them true.

use potpie_core::include::{Include, Intent, Reads};
use serde_json::{json, Map, Value};

#[test]
fn the_families_are_those_of_the_reference() {
    let frozen = include_str!("../../../tests/contracts/include_families.json");
    let frozen: Value = serde_json::from_str(frozen).unwrap();
    let includes = Include::ALL.map(|include| {
        let predicates = match include.reads() {
            Reads::Claims(predicates) => predicates,
            _ => &[],
        };
        let weights = Intent::ALL.map(|intent| {
            let weight = json!(include.weight(intent));
            (intent.as_str().to_owned(), weight)
        });
        let family = json!({
            "predicates": predicates,
            "view": include.view(),
            "weights": Map::from_iter(weights),
        });
        (include.as_str().to_owned(), family)
    });
    let intents = Intent::ALL.map(|intent| {
        let defaults = intent.default_includes().iter();
        let defaults: Value = defaults.map(|one| one.as_str()).collect();
        (intent.as_str().to_owned(), defaults)
    });
    let ours = json!({
        "includes": Map::from_iter(includes),
        "intents": Map::from_iter(intents),
    });
    assert_eq!(ours, frozen);
}

#[test]
fn a_request_reads_what_it_names_and_reports_the_rest() {
    let names = |names: &[&str]| -> Vec<String> { names.iter().map(|n| n.to_string()).collect() };
    let (families, unknown) = Include::requested(
        Intent::Debugging,
        &names(&[" Owners", "wishes", "docs", "owners", "timeline"]),
        &names(&["DOCS"]),
    );
    assert_eq!(families, [Include::Owners, Include::Timeline]);
    assert_eq!(unknown, ["wishes"]);

    let (families, unknown) = Include::requested(Intent::Debugging, &[], &names(&["timeline"]));
    assert_eq!(families, [Include::PriorBugs, Include::InfraTopology]);
    assert!(unknown.is_empty());
}
