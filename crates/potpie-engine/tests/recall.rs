//! What a plain `search` finds of everything that an agent can record.

use std::sync::Arc;

use potpie_core::protocol::{decode_payload, Operation};
use potpie_engine::{Engine, ScopedPot, Stores};
use potpie_store::memory::{MemoryGraphStore, MemoryPlanStore, MemoryResourceStore};
use potpie_store::HashEmbedder;
use serde_json::{json, Value};

/// One record of each type. The first word of a summary is in no other one.
fn records() -> Vec<(&'static str, &'static str, Value)> {
    vec![
        (
            "fix",
            "VelvetHook redelivery caused duplicate charges",
            json!({}),
        ),
        (
            "bug_pattern",
            "CopperLatch deadlocks when two workers start",
            json!({"kind": "deadlock"}),
        ),
        (
            "verification",
            "AmberGate retries were checked in staging",
            json!({"outcome": "worked", "target_ref": "amber"}),
        ),
        (
            "preference",
            "StructLog is the logger for new code",
            json!({"prescription": "use StructLog", "policy_kind": "tooling"}),
        ),
        (
            "policy",
            "OnyxRule forbids secrets in logs",
            json!({"prescription": "follow OnyxRule", "policy_kind": "security"}),
        ),
        (
            "decision",
            "GlacierQueue uses a single consumer",
            json!({"rationale": "it keeps the order"}),
        ),
        (
            "doc_reference",
            "HarborGuide explains the release",
            json!({}),
        ),
        (
            "workflow",
            "LanternDeploy runs tests before building",
            json!({}),
        ),
        (
            "runbook_note",
            "CedarRestart needs the queue drained first",
            json!({}),
        ),
        (
            "diagnostic_signal",
            "IndigoSpike in latency means a cold cache",
            json!({}),
        ),
        (
            "feature_note",
            "MapleExport writes invoices as PDF",
            json!({}),
        ),
        (
            "incident_summary",
            "QuartzOutage took checkout down for an hour",
            json!({}),
        ),
        (
            "integration_note",
            "PearlBridge signs its webhooks",
            json!({}),
        ),
        (
            "investigation",
            "RavenTrace found a leak in the pool",
            json!({}),
        ),
        ("service_note", "TopazBilling owns the ledger", json!({})),
    ]
}

fn ask(pot: &ScopedPot, operation: &str, payload: Value) -> Value {
    let operation = Operation::from_name(operation).unwrap();
    let payload = decode_payload(operation, &payload.to_string()).unwrap();
    serde_json::to_value(pot.execute(payload).unwrap()).unwrap()
}

#[test]
fn a_plain_search_finds_every_type_of_record() {
    for embedder in [None, Some(HashEmbedder::default())] {
        let engine = Engine::new(Stores {
            graph: Arc::new(MemoryGraphStore::new()),
            plans: Arc::new(MemoryPlanStore::new()),
            embedder: embedder.map(|one| Arc::new(one) as _),
            inbox: None,
            resources: Some(Arc::new(MemoryResourceStore::new())),
            profile: "memory",
        });
        let pot = engine.pot("pot".into(), "test");
        for (kind, summary, details) in records() {
            let record = json!({"record_type": kind, "summary": summary, "details": details});
            let answer = ask(&pot, "record", record);
            assert_eq!(answer["accepted"], true, "{kind}: {answer}");
        }
        let mut missed = Vec::new();
        for (kind, summary, _) in records() {
            let word = summary.split(' ').next().unwrap();
            let answer = ask(&pot, "search", json!({"query": word}));
            let first = answer["items"][0]["payload"].to_string();
            if !first.contains(word) {
                missed.push(kind);
            }
        }
        assert_eq!(missed, [""; 0]);
    }
}
