//! How calls of several callers share one engine.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Barrier, Mutex};

use potpie_engine::{Engine, ScopedPot, Stores};
use potpie_protocol::requests::RecordRequest;
use potpie_protocol::{decode_payload, LifecycleState, Operation};
use potpie_store_api::{ClaimIndex, ClaimIndexStatus, Embedder, LocalStoreOptions, StoreError};
use potpie_store_lmdb::LmdbStore;
use potpie_store_memory::{HashEmbedder, MemoryGraphStore, MemoryPlanStore};
use serde_json::{json, Value};

/// Says when a write embeds its claim, and waits until it may go on.
struct Gate {
    entered: Mutex<Sender<()>>,
    open: Mutex<Receiver<()>>,
}

impl Embedder for Gate {
    fn embedder_id(&self) -> &str {
        "gate"
    }

    fn dimensions(&self) -> usize {
        1
    }

    fn embed(&self, _: &str) -> Result<Vec<f32>, StoreError> {
        self.entered.lock().unwrap().send(()).unwrap();
        self.open.lock().unwrap().recv().unwrap();
        Ok(vec![1.0])
    }
}

fn note() -> RecordRequest {
    serde_json::from_value(json!({
        "record_type": "preference", "summary": "use uv",
        "details": { "policy_kind": "tooling", "prescription": "use uv" },
    }))
    .unwrap()
}

/// A caller that goes away does not stop its write halfway, and a drain waits
/// for that write.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_started_write_outlives_its_caller_and_holds_back_a_drain() {
    let (entered, has_entered) = channel();
    let (go_on, open) = channel();
    let engine = Engine::new(Stores {
        graph: Arc::new(MemoryGraphStore::new()),
        plans: Arc::new(MemoryPlanStore::new()),
        embedder: Some(Arc::new(Gate {
            entered: Mutex::new(entered),
            open: Mutex::new(open),
        })),
        inbox: None,
        resources: None,
        profile: "memory",
    });
    let pot = engine.pot("pot".into(), "test");
    let caller = tokio::spawn({
        let pot = pot.clone();
        async move { pot.record(note()).await }
    });
    let has_entered = tokio::task::spawn_blocking(move || {
        has_entered.recv().unwrap();
        has_entered
    });
    let _has_entered = has_entered.await.unwrap();
    caller.abort();
    assert!(caller.await.unwrap_err().is_cancelled());

    // The drain refuses new calls. A call from before it would wait for the write.
    assert_eq!(engine.coordinator().in_flight_count(), 1);
    let drain = tokio::spawn({
        let engine = engine.clone();
        async move { engine.coordinator().drain_and_stop().await }
    });
    while engine.coordinator().lifecycle_state() != LifecycleState::Draining {
        tokio::task::yield_now().await;
    }
    assert_eq!(pot.status().await.unwrap_err().code, "daemon_draining");
    assert!(!drain.is_finished());

    go_on.send(()).unwrap();
    drain.await.unwrap();
    assert_eq!(engine.coordinator().in_flight_count(), 0);
    let index = engine.stores().graph.claim_index_status(pot.pot_id());
    let embedder = Some(("gate".to_owned(), 1));
    let pending = 0;
    assert_eq!(index.unwrap(), ClaimIndexStatus { pending, embedder });
    assert_eq!(
        engine
            .stores()
            .graph
            .current_version(pot.pot_id())
            .unwrap()
            .0,
        1
    );
}

/// Embeds only while its model is there.
struct Model(Arc<AtomicBool>);

impl Embedder for Model {
    fn embedder_id(&self) -> &str {
        "model"
    }

    fn dimensions(&self) -> usize {
        1
    }

    fn embed(&self, _: &str) -> Result<Vec<f32>, StoreError> {
        match self.0.load(Ordering::Relaxed) {
            true => Ok(vec![1.0]),
            false => Err(StoreError::Internal("the model is gone".to_owned())),
        }
    }
}

/// `IDX-2`: a write that cannot embed has landed and says so. The status names
/// what waits, and the next write brings it up to date.
#[tokio::test]
async fn a_failed_embedding_never_changes_the_answer_of_a_write() {
    let is_there = Arc::new(AtomicBool::new(false));
    let engine = Engine::new(Stores {
        graph: Arc::new(MemoryGraphStore::new()),
        plans: Arc::new(MemoryPlanStore::new()),
        embedder: Some(Arc::new(Model(is_there.clone()))),
        inbox: None,
        resources: None,
        profile: "memory",
    });
    let pot = engine.pot("pot".into(), "test");
    let graph = &engine.stores().graph;
    let pending = || graph.claim_index_status(pot.pot_id()).unwrap().pending;

    let first = pot.record(note()).await.unwrap();
    assert!(first.accepted, "{first:?}");
    assert_eq!(graph.current_version(pot.pot_id()).unwrap().0, 1);
    let waiting = pending();
    assert!(waiting > 0);
    let detail = pot.status().await.unwrap().detail;
    let said = format!("{waiting} claims wait for their vectors");
    assert_eq!(detail, Some(said));

    is_there.store(true, Ordering::Relaxed);
    let mut second = note();
    second.summary = "use ruff".to_owned();
    assert!(pot.record(second).await.unwrap().accepted);
    assert_eq!(pending(), 0);
    assert_eq!(pot.status().await.unwrap().detail, None);
}

/// `IDX-9`.
#[tokio::test]
async fn another_embedder_takes_over_the_claims_of_the_last_one() {
    let graph = Arc::new(MemoryGraphStore::new());
    let with = |embedder: Arc<dyn Embedder>| {
        let engine = Engine::new(Stores {
            graph: graph.clone(),
            plans: Arc::new(MemoryPlanStore::new()),
            embedder: Some(embedder),
            inbox: None,
            resources: None,
            profile: "memory",
        });
        engine.pot("pot".into(), "test")
    };
    let first = with(Arc::new(HashEmbedder::default()));
    first.record(note()).await.unwrap();
    let mut other = note();
    other.summary = "use ruff".to_owned();
    first.record(other).await.unwrap();
    let status = || graph.claim_index_status(first.pot_id()).unwrap();
    let before = status();
    first.take_over_vectors().unwrap();
    assert_eq!(status(), before);

    let second = with(Arc::new(Model(Arc::new(AtomicBool::new(true)))));
    assert!(second.catch_up(1).is_ok_and(|more| !more));
    second.take_over_vectors().unwrap();
    let waiting = status().pending;
    assert!(waiting >= 2 && status().embedder.is_none());
    assert!(second.catch_up(1).unwrap());
    assert_eq!(status().pending, waiting - 1);
    while second.catch_up(1).unwrap() {}
    let embedder = Some(("model".to_owned(), 1));
    assert_eq!(
        status(),
        ClaimIndexStatus {
            pending: 0,
            embedder
        }
    );
}

/// Two engines over the same stores, as two processes have them, so that no lock
/// of an engine keeps their writes apart.
fn two_engines(stores: impl Fn() -> Stores) -> [Engine; 2] {
    [Engine::new(stores()), Engine::new(stores())]
}

fn ask(pot: &ScopedPot, operation: &str, payload: Value) -> Value {
    let operation = Operation::from_name(operation).unwrap();
    let payload = decode_payload(operation, &payload.to_string()).unwrap();
    serde_json::to_value(pot.execute(payload).unwrap()).unwrap()
}

/// Asks all at once, each of them through the next engine.
fn ask_together(engines: &[Engine; 2], pot: &str, asks: &[(&str, Value)]) -> Vec<Value> {
    let start = Barrier::new(asks.len());
    std::thread::scope(|threads| {
        let calls: Vec<_> = asks
            .iter()
            .enumerate()
            .map(|(caller, (operation, payload))| {
                let pot = engines[caller % 2].pot(pot.into(), "test");
                let start = &start;
                threads.spawn(move || {
                    start.wait();
                    ask(&pot, operation, payload.clone())
                })
            })
            .collect();
        calls.into_iter().map(|call| call.join().unwrap()).collect()
    })
}

/// PLN-3 and PLN-7: of several callers with one key, one writes and says so.
#[test]
fn callers_that_race_for_one_key_write_once() {
    let (graph, plans) = (MemoryGraphStore::new(), MemoryPlanStore::new());
    let (graph, plans) = (Arc::new(graph), Arc::new(plans));
    let memory = two_engines(|| Stores {
        graph: graph.clone(),
        plans: plans.clone(),
        embedder: None,
        inbox: None,
        resources: None,
        profile: "memory",
    });
    let home = tempfile::tempdir().unwrap();
    let store = LmdbStore::open(home.path(), LocalStoreOptions::default()).unwrap();
    let store = Arc::new(store);
    let lmdb = two_engines(|| Stores {
        graph: store.clone(),
        plans: store.clone(),
        embedder: None,
        inbox: None,
        resources: None,
        profile: "lmdb",
    });

    for engines in [memory, lmdb] {
        let revision = |pot: &str| {
            let graph = &engines[0].stores().graph;
            graph.current_version(&pot.into()).unwrap().0
        };
        for round in 0..8 {
            let pot = format!("record-{round}");
            let note = serde_json::to_value(note()).unwrap();
            let answers = ask_together(&engines, &pot, &vec![("record", note); 4]);
            let said = |status: &str| answers.iter().filter(|one| one["status"] == status).count();
            assert_eq!((said("recorded"), said("duplicate")), (1, 3), "{answers:?}");
            assert_eq!(revision(&pot), 1);

            // Two requests ask for a key whose plan failed. Only the request
            // that had it gets it again.
            let pot = format!("retry-{round}");
            let link = |object: &str, key: Value| {
                json!({ "mutation": {
                    "op": "link_entities", "subject": "service:web", "predicate": "DEPENDS_ON",
                    "object": object, "description": "web calls it", "idempotency_key": key,
                } })
            };
            let (same, other) = (link("service:a", json!("k")), link("service:b", json!("k")));
            let one = engines[0].pot(pot.as_str().into(), "test");
            let plan = ask(&one, "propose", same.clone());
            ask(&one, "mutate", link("service:c", Value::Null));
            let commit = json!({ "plan_id": plan["plan_id"] });
            assert_eq!(ask(&one, "commit", commit)["status"], "conflict");
            let asks = [&same, &other, &same, &other].map(|one| ("mutate", one.clone()));
            let answers = ask_together(&engines, &pot, &asks);
            for (caller, answer) in answers.iter().enumerate() {
                assert_eq!(answer["ok"], caller % 2 == 0, "{answers:?}");
            }
            assert_eq!(answers[0]["plan_id"], answers[2]["plan_id"]);
            assert_ne!(answers[0]["plan_id"], plan["plan_id"]);
            assert_eq!(revision(&pot), 2);
        }
    }
}
