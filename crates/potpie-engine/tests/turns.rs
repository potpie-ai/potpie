//! How calls of several callers share one engine.

use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

use potpie_engine::{Engine, Stores};
use potpie_protocol::requests::RecordRequest;
use potpie_store_api::{Embedder, StoreError};
use potpie_store_memory::{MemoryGraphStore, MemoryPlanStore, MemoryVectorIndex};
use serde_json::json;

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
        vectors: Arc::new(MemoryVectorIndex::new()),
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

    // A reader of the same pot waits, and is refused when the engine drains.
    assert_eq!(engine.coordinator().in_flight_count(), 1);
    let drain = tokio::spawn({
        let engine = engine.clone();
        async move { engine.coordinator().drain_and_stop().await }
    });
    while pot.status().await.is_ok() {
        tokio::task::yield_now().await;
    }
    assert_eq!(pot.status().await.unwrap_err().code, "daemon_draining");
    assert!(!drain.is_finished());

    go_on.send(()).unwrap();
    drain.await.unwrap();
    assert_eq!(engine.coordinator().in_flight_count(), 0);
    let vectors = &engine.stores().vectors;
    let bound = vectors.bound_embedder(pot.pot_id()).unwrap();
    assert_eq!(bound, Some(("gate".to_owned(), 1)));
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
