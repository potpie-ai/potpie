//! What a large pot answers when it reads only some of its claims (`RET-4`),
//! compared with an engine that reads all of them.

use std::sync::Arc;

use potpie_cli::runtime::local::open_stores;
use potpie_core::mutations::{EdgeUpsert, EntityUpsert, MutationBatch};
use potpie_core::ontology::EntityLabel;
use potpie_core::protocol::{decode_payload, Operation};
use potpie_engine::embed::ConfigurableEmbedder;
use potpie_engine::{Engine, ScopedPot, Stores};
use potpie_store::memory::{MemoryGraphStore, MemoryPlanStore};
use potpie_store::{LocalStoreOptions, MutationId, PotId, PreparedMutation};
use serde_json::{json, Value};

const CLAIMS: usize = 4_000;
const THINGS: [&str; 12] = [
    "webhook", "invoice", "ledger", "login", "export", "schema", "worker", "region", "token",
    "queue", "cache", "alert",
];
const TROUBLES: [&str; 10] = [
    "times out",
    "deadlocks",
    "needs a retry",
    "leaks memory",
    "drops events",
    "is slow",
    "loses its order",
    "double charges",
    "rejects unicode",
    "forgets its lock",
];
const PLACES: [&str; 9] = [
    "in staging",
    "after a deploy",
    "under load",
    "on Fridays",
    "without network",
    "during failover",
    "for new users",
    "with large files",
    "at midnight",
];
const STRENGTHS: [&str; 3] = ["attested", "stated", "inferred"];

fn fact(number: usize) -> String {
    let pick = |words: &[&'static str], by: usize| words[(number * by / 7 + number) % words.len()];
    let (thing, trouble, place) = (pick(&THINGS, 1), pick(&TROUBLES, 3), pick(&PLACES, 5));
    format!("ticket{number}: the {thing} {trouble} {place}")
}

fn claims() -> MutationBatch {
    let mut batch = MutationBatch::default();
    for number in 0..CLAIMS {
        let (service, team) = (
            format!("service:s{number}"),
            format!("team:t{}", number % 50),
        );
        for (key, label) in [(&service, EntityLabel::Service), (&team, EntityLabel::Team)] {
            batch.entity_upserts.push(EntityUpsert {
                entity_key: key.clone(),
                labels: vec![label],
                properties: Default::default(),
            });
        }
        let properties = json!({
            "claim_key": format!("claim:{service}"),
            "fact": fact(number),
            "evidence_strength": STRENGTHS[number % 3],
            "valid_at": "2026-01-01T00:00:00Z",
        });
        batch.edge_upserts.push(EdgeUpsert {
            edge_type: "RELATED_TO".into(),
            from_entity_key: service,
            to_entity_key: team,
            properties: serde_json::from_value(properties).unwrap(),
        });
    }
    batch
}

fn filled(stores: Stores) -> ScopedPot {
    let engine = Engine::new(stores);
    let pot = PotId::from("pot");
    let graph = &engine.stores().graph;
    let revision = graph.current_version(&pot).unwrap();
    let batch = PreparedMutation::from_batch(Some(MutationId::from("all")), claims());
    graph
        .compare_and_apply(&pot, revision, &batch, None)
        .unwrap();
    let embedder = engine.stores().embedder.as_deref().unwrap();
    graph.embed_claims(&pot, embedder, usize::MAX).unwrap();
    engine.pot(pot, "test")
}

fn search(pot: &ScopedPot, query: &str, max_items: usize) -> Value {
    let payload = json!({ "query": query, "max_items": max_items }).to_string();
    let payload = decode_payload(Operation::Search, &payload).unwrap();
    serde_json::to_value(pot.execute(payload).unwrap()).unwrap()
}

fn keys(answer: &Value) -> Vec<&str> {
    let items = answer["items"].as_array().unwrap().iter();
    items
        .map(|item| item["candidate_key"].as_str().unwrap())
        .collect()
}

#[test]
fn a_bounded_search_finds_what_a_whole_one_finds() {
    let embedder = ConfigurableEmbedder::local_hash;
    let home = tempfile::TempDir::new().unwrap();
    let options = LocalStoreOptions::default();
    let bounded = filled(open_stores(home.path(), options, Some(embedder())).unwrap());
    let whole = filled(Stores {
        graph: Arc::new(MemoryGraphStore::new()),
        plans: Arc::new(MemoryPlanStore::new()),
        embedder: Some(Arc::new(embedder())),
        inbox: None,
        resources: None,
        profile: "memory",
    });

    let mut queries: Vec<String> = (0..10).map(|n| format!("ticket{}", n * 397)).collect();
    for number in 0..10 {
        let (thing, trouble) = (THINGS[number], TROUBLES[(number * 3) % 10]);
        queries.push(format!("why does the {thing} say it {trouble}"));
        queries.push(format!("{thing} {}", PLACES[number % 9]));
    }
    let (mut found, mut wanted) = (0, 0);
    for query in &queries {
        let (some, all) = (search(&bounded, query, 5), search(&whole, query, 5));
        let unread = some["metadata"]["claims_not_read"].as_u64().unwrap();
        assert!(unread > 3_000, "{query}: {unread}");
        assert_eq!(
            some["metadata"]["readers"]["raw_graph"]["completeness"],
            "bounded"
        );
        assert_eq!(all["metadata"]["claims_not_read"], Value::Null);
        let some = keys(&some);
        if query.starts_with("ticket") {
            assert_eq!(some[0], keys(&all)[0], "{query}");
        }
        wanted += 5;
        found += keys(&all).iter().filter(|key| some.contains(key)).count();
    }
    assert!(found * 100 >= wanted * 95, "recall@5: {found} of {wanted}");
}
