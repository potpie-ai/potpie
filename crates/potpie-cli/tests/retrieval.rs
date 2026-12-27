//! Bounded and exact search on the local stores (`RET-4`, `RET-5`).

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

fn claims(count: usize) -> MutationBatch {
    let mut batch = MutationBatch::default();
    for number in 0..count {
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

fn filled(stores: Stores, claims: MutationBatch) -> ScopedPot {
    let engine = Engine::new(stores);
    let pot = PotId::from("pot");
    let graph = &engine.stores().graph;
    let revision = graph.current_version(&pot).unwrap();
    let batch = PreparedMutation::from_batch(Some(MutationId::from("all")), claims);
    graph
        .compare_and_apply(&pot, revision, &batch, None)
        .unwrap();
    let embedder = engine.stores().embedder.as_deref().unwrap();
    graph.embed_claims(&pot, embedder, usize::MAX).unwrap();
    engine.pot(pot, "test")
}

fn search(pot: &ScopedPot, request: &Value) -> Value {
    let payload = decode_payload(Operation::Search, &request.to_string()).unwrap();
    serde_json::to_value(pot.execute(payload).unwrap()).unwrap()
}

fn keys(answer: &Value) -> Vec<&str> {
    let items = answer["items"].as_array().unwrap().iter();
    items
        .map(|item| item["candidate_key"].as_str().unwrap())
        .collect()
}

/// RET-5: the 500th closer claim in another service displaces the only
/// in-scope vector. The claim still competes with the unmeasured score.
#[test]
fn the_similarity_limit_precedes_the_service_filter() {
    let request = json!({"query": "billing queue", "scope": {"service": "s0"}});
    for outside in [499, 500] {
        let home = tempfile::TempDir::new().unwrap();
        let embedder = ConfigurableEmbedder::local_hash();
        let stores = open_stores(home.path(), Default::default(), Some(embedder)).unwrap();
        let mut batch = claims(outside + 1);
        for (i, edge) in batch.edge_upserts.iter_mut().enumerate() {
            let text = if i == 0 { "billing " } else { "billing queue " };
            edge.properties
                .insert("fact".into(), json!(text.repeat(16)));
        }
        let answer = search(&filled(stores, batch), &request);
        assert_eq!(keys(&answer), ["claim:service:s0"]);
        let score = answer["items"][0]["breakdown"]["semantic_similarity"]
            .as_f64()
            .unwrap();
        if outside == 499 {
            assert!(score > 0.5);
        } else {
            assert_eq!(score, 0.5);
        }
    }
}

#[test]
fn a_bounded_search_finds_what_a_whole_one_finds() {
    let embedder = ConfigurableEmbedder::local_hash;
    let home = tempfile::TempDir::new().unwrap();
    let options = LocalStoreOptions::default();
    let local = open_stores(home.path(), options, Some(embedder())).unwrap();
    let bounded = filled(local, claims(CLAIMS));
    let memory = Stores {
        graph: Arc::new(MemoryGraphStore::new()),
        plans: Arc::new(MemoryPlanStore::new()),
        embedder: Some(Arc::new(embedder())),
        inbox: None,
        resources: None,
        profile: "memory",
    };
    let whole = filled(memory, claims(CLAIMS));

    let mut queries: Vec<String> = (0..10).map(|n| format!("ticket{}", n * 397)).collect();
    for number in 0..10 {
        let (thing, trouble) = (THINGS[number], TROUBLES[(number * 3) % 10]);
        queries.push(format!("why does the {thing} say it {trouble}"));
        queries.push(format!("{thing} {}", PLACES[number % 9]));
    }
    let (mut found, mut wanted) = (0, 0);
    for query in &queries {
        let request = json!({"query": query, "max_items": 5});
        let (some, all) = (search(&bounded, &request), search(&whole, &request));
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
