"""End-to-end verification of the unified `potpie-rs` abi3-py312 wheel."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
from pathlib import Path
from typing import Any

import potpie_rs
from potpie_rs import (
    EngineLifecycleError,
    Failure,
    OperationEndpoint,
    Success,
    create_engine,
    make_claim_key,
    mint_entity_key,
    normalize_external_id,
    ontology_catalog,
    operation_catalog_fingerprint,
    parsing,
    pot_dir_name,
    slugify,
    validate_entity_key,
)


def test_core_helpers_and_ontology_catalog() -> None:
    assert potpie_rs.PROTOCOL_VERSION == 3
    assert potpie_rs.GRAPH_CONTRACT_VERSION == "v1.5"
    assert slugify("  Hello, World!  ") == "hello-world"
    assert normalize_external_id("  org/Repo-1  ") == "org/repo-1"
    key = mint_entity_key("Service", "name", "Billing API")
    assert key == "service:billing-api"
    assert validate_entity_key("Service", key) is True
    assert validate_entity_key("Repository", key) is False
    assert ".." not in pot_dir_name("../../evil/pot")
    ck = make_claim_key(
        "pot-1",
        "architecture",
        "service:a",
        "DEPENDS_ON",
        "service:b",
        environment="prod",
    )
    assert ck.startswith("claim:pot-1:architecture:")

    cat = ontology_catalog()
    assert len(cat["entity_labels"]) == 25
    assert len(cat["edge_types"]) == 28
    assert len(cat["record_types"]) == 15
    assert len(operation_catalog_fingerprint()) == 64


def test_lmdb_engine_lifecycle_reopen_persistence_and_rollback(tmp_path: Path) -> None:
    home = tmp_path / "potpie-home"
    engine = create_engine(home_dir=home, backend="lmdb", pot_id="pot-billing")
    assert engine.backend_profile == "lmdb"

    # 1. Mutate + idempotent replay
    r1 = engine.mutate(
        {
            "op": "link_entities",
            "subject": "service:billing-api",
            "predicate": "USES",
            "object": "datastore:invoices-db",
            "description": "billing-api writes invoice rows to invoices-db",
            "idempotency_key": "py-idem-1",
        }
    )
    assert isinstance(r1, Success)
    assert r1.value["status"] == "applied"

    r2 = engine.mutate(
        {
            "op": "link_entities",
            "subject": "service:billing-api",
            "predicate": "USES",
            "object": "datastore:invoices-db",
            "description": "billing-api writes invoice rows to invoices-db",
            "idempotency_key": "py-idem-1",
        }
    )
    assert isinstance(r2, Success)
    assert r2.value["mutation_id"] == r1.value["mutation_id"]

    # 2. A refused mutation is an answer that says why
    bad = engine.mutate(
        {
            "op": "link_entities",
            "subject": "service:billing-api",
            "predicate": "DEPENDS_ON",
            "object": "datastore:invoices-db",
        }
    )
    assert isinstance(bad, Success)
    assert bad.value["ok"] is False
    assert bad.value["issues"][0]["code"] == "invalid_endpoints"

    # 3. Search + propose + commit + revert
    sr = engine.search("billing invoices")
    assert isinstance(sr, Success)
    assert len(sr.value["items"]) == 1

    views = engine.catalog(subgraph="knowledge")
    assert isinstance(views, Success)
    assert [v["view"] for v in views.value["views"]] == [
        "document_context",
        "document_passages",
    ]
    contract = engine.describe("debugging", view="prior_occurrences")
    assert isinstance(contract, Success)
    assert contract.value["view"]["name"] == "debugging.prior_occurrences"

    around = engine.neighborhood("service:billing-api", predicates=["uses"], limit=1)
    assert isinstance(around, Success)
    assert [n["key"] for n in around.value["nodes"]] == [
        "datastore:invoices-db",
        "service:billing-api",
    ]
    assert around.value["edges"][0]["predicate"] == "USES"
    assert engine.graph_slice().value["edges"] == around.value["edges"]
    view = engine.read(
        "infra_topology.service_neighborhood", scope={"service": "billing-api"}
    )
    assert isinstance(view, Success)
    assert {item["entity_key"] for item in view.value["items"]} == {
        "datastore:invoices-db",
        "service:billing-api",
    }
    health = engine.quality()
    assert isinstance(health, Success)
    assert health.value["status"] == "ok"
    assert health.value["metrics"]["counts"]["claims"] == 1
    unknown = engine.quality("vibes")
    assert isinstance(unknown, Failure)
    assert "expected one of: conflicting-claims" in unknown.error.message
    unnamed = engine.neighborhood(" ")
    assert isinstance(unnamed, Failure)
    assert unnamed.error.code == "validation_error"

    prop = engine.propose(
        {
            "op": "link_entities",
            "subject": "service:checkout",
            "predicate": "DEPENDS_ON",
            "object": "service:billing-api",
            "description": "checkout calls billing-api",
        }
    )
    assert isinstance(prop, Success)
    plan_id = prop.value["plan_id"]

    cm = engine.commit(plan_id)
    assert isinstance(cm, Success)
    assert cm.value["new_subgraph_versions"] == {"_global": 2}
    assert engine.commit_status(plan_id).value["status"] == "committed"
    commit_id = engine.commits(limit=1).value["headers"][0]["commit_id"]

    prev = engine.revert_preview(commit_id, expected_head=commit_id)
    assert isinstance(prev, Success)
    applied = engine.apply_preview(prev.value["preview"]["preview_id"])
    assert isinstance(applied, Success)
    assert applied.value["commit"]["origin"] == "revert"

    # 4. Close enforces EngineLifecycleError
    engine.close()
    assert engine.is_closed is True
    after_close = engine.status()
    assert isinstance(after_close, Failure)
    assert isinstance(after_close.error, EngineLifecycleError)
    assert after_close.error.code == "engine_closed"

    # 5. Reopen from disk sees exact persisted state (1 claim)
    reopened = create_engine(home_dir=home, backend="lmdb", pot_id="pot-billing")
    st = reopened.status()
    assert isinstance(st, Success)
    assert st.value["counts"]["claims"] == 1
    reopened.close()


def test_search_entities_resolves_exact_references() -> None:
    engine = create_engine(backend="memory", pot_id="pot-find")

    def add(*keys: str) -> None:
        operations = [
            {
                "op": "upsert_entity",
                "subgraph": "recent_changes",
                "subject": {"key": key, "type": "Activity"},
            }
            for key in keys
        ]
        operations += [
            {
                "op": "link_entities",
                "subgraph": "recent_changes",
                "subject": {"key": key, "type": "Activity"},
                "predicate": "TOUCHED",
                "object": {"key": "repo:github.com/acme/web", "type": "Repository"},
                "truth": "agent_claim",
                "description": "touches the web app",
                "evidence": [{"source_ref": key, "authority": "agent_observation"}],
            }
            for key in keys
        ]
        written = engine.mutate({"pot_id": "pot-find", "operations": operations})
        assert isinstance(written, Success), written

    def find(query: str, **filters: object) -> tuple[str, list[str]]:
        found = engine.search_entities(query, **filters)
        assert isinstance(found, Success), found
        keys = [entity["key"] for entity in found.value["entities"]]
        return found.value["match_status"], keys

    wanted = "activity:github:acme/web:pr-107"
    add(wanted, "activity:github:acme/web:pr-1073")
    assert find("what did PR #107 change?") == ("exact_match", [wanted])
    assert find("PR 10") == ("no_exact_match", [])
    assert find("ENG-107") == ("no_exact_match", [])
    assert find("repo:GitHub.com/acme/web", limit=1) == (
        "exact_match",
        ["repo:github.com/acme/web"],
    )
    # The scope applies before the cut to 100 claims.
    add(*(f"activity:github:acme/web:commit-{n:03}" for n in range(120)))
    status, keys = find("web app", scope={"any": "commit-119"}, type="activity")
    assert (status, keys) == (
        "possible_matches",
        ["activity:github:acme/web:commit-119"],
    )

    add("activity:github:acme/api:pr-107")
    assert find("PR 107")[0] == "ambiguous_exact_match"


def test_memory_engine_async_and_multithreaded_gil_release() -> None:
    with create_engine(backend="memory", pot_id="mem-pot") as engine:
        for i in range(10):
            res = engine.mutate(
                {
                    "op": "link_entities",
                    "subject": f"service:svc-{i}",
                    "predicate": "DEPENDS_ON",
                    "object": "service:shared-core",
                    "description": f"service {i} depends on shared core",
                }
            )
            assert isinstance(res, Success)

        # Async call via asyncio.to_thread
        async_res = asyncio.run(
            engine.acall("search", {"query": "shared core", "max_items": 5})
        )
        assert isinstance(async_res, Success)
        assert len(async_res.value["items"]) == 5

        # Concurrent Python threads releasing the GIL into Rust
        def worker(idx: int) -> int:
            out = engine.search(f"service {idx} shared core", max_items=3)
            assert isinstance(out, Success)
            return len(out.value["items"])

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            counts = list(pool.map(worker, range(8)))
        assert all(c == 3 for c in counts)


def test_managed_host_operation_endpoint_from_python(tmp_path: Path) -> None:
    home = tmp_path / "managed-home"
    # Seed a pot via ContextEngine so `active` selector resolves.
    with create_engine(home_dir=home, backend="lmdb") as eng:
        created = eng.create_pot("default", set_active=True)
        assert created["created"] is True

    token = "s" * 48
    ep = OperationEndpoint(
        home_dir=home,
        bearer_token=token,
        host_id="managed-py-1",
        stateless=True,
        max_request_bytes=1024 * 1024,
    )
    headers = {"Authorization": f"Bearer {token}"}

    # 401 without token
    unauth = ep.handle(
        json.dumps(
            {
                "protocol_version": 3,
                "request_id": "r-401",
                "operation": "daemon.status",
                "payload": {},
            }
        ).encode(),
        {},
    )
    assert unauth.status == 401
    assert unauth.json()["request_id"] == "r-401"

    # 403 on daemon.shutdown for stateless managed host
    sd = ep.handle(
        json.dumps(
            {
                "protocol_version": 3,
                "request_id": "r-sd",
                "operation": "daemon.shutdown",
                "payload": {"reason": "test"},
                "compatibility_ticket": None,
            }
        ).encode(),
        headers,
    )
    assert sd.status == 403
    assert sd.json()["outcome"]["error"]["code"] == "host_control_refused"

    # 200 on stateless engine operation (mutate)
    rec = ep.handle(
        json.dumps(
            {
                "protocol_version": 3,
                "request_id": "r-rec",
                "operation": "mutate",
                "selector": {"kind": "active", "value": None},
                "payload": {
                    "mutation": {
                        "op": "link_entities",
                        "subject": "service:gateway",
                        "predicate": "DEPENDS_ON",
                        "object": "service:auth",
                        "description": "gateway calls auth",
                    }
                },
                "compatibility_ticket": None,
            }
        ).encode(),
        headers,
    )
    assert rec.status == 200
    assert rec.json()["outcome"]["value"]["status"] == "applied"

    # Drain cleanly blocks subsequent operations with 503
    ep.drain_and_stop()
    after = ep.handle(
        json.dumps(
            {
                "protocol_version": 3,
                "request_id": "r-after",
                "operation": "catalog",
                "selector": {"kind": "active", "value": None},
                "payload": {},
                "compatibility_ticket": None,
            }
        ).encode(),
        headers,
    )
    assert after.status == 503


def test_unified_parsing_submodule_in_single_wheel(tmp_path: Path) -> None:
    formats = parsing.document_formats()
    assert "markdown" in formats

    doc = parsing.parse_bytes("README.md", b"# Auth Service\n\nHandles JWT signing.\n")
    assert doc.source_kind == "markdown"
    assert "Auth Service" in doc.to_json()

    src = tmp_path / "sample.py"
    src.write_text(
        "class InvoiceService:\n    def charge(self, amount: int) -> bool:\n        return amount > 0\n"
    )

    outlined = parsing.outline(str(src))
    assert any(sym.name == "InvoiceService" for sym in outlined)
    assert any(sym.name == "charge" for sym in outlined)

    found = parsing.find_symbols(str(tmp_path), "InvoiceService", 10)
    assert any(sym.name == "InvoiceService" for sym in found)


def test_inbox_and_sqlite_fts5_resources_persist_across_reopen(tmp_path: Path) -> None:
    home = tmp_path / "potpie-home"
    with create_engine(home_dir=home, pot_id="pot-full", memory_budget_mb=0) as eng:
        added_out = eng.inbox_add("Verify OAuth token expiry", evidence=["incident-7"])
        assert isinstance(added_out, Success)
        added = added_out.value["item"]
        item_id = added["item_id"]
        assert added["status"] == "pending"

        claimed_out = eng.inbox_claim(item_id, claimed_by="triage-bot")
        assert isinstance(claimed_out, Success)
        assert claimed_out.value["item"]["status"] == "claimed"

        applied_out = eng.inbox_mark_applied(
            item_id, closed_by="triage-bot", linked_plan_id="plan-42"
        )
        assert isinstance(applied_out, Success)
        assert applied_out.value["item"]["status"] == "applied"

        section = {"title": "Errors", "summary": "What each error means"}
        chunks = [{"seq": 0, "label": "Expiry"}, {"seq": 1, "label": "Refresh"}]
        meta = {"sections": [{"slug": "errors", "chunks": chunks, **section}]}
        imp_out = eng.resource_import(
            "oauth-spec",
            {
                "meta.json": json.dumps(meta),
                "errors/0000.txt": "Expired tokens return ERR_OAUTH_EXPIRED.",
                "errors/0001.txt": "Use refresh tokens.",
            },
        )
        assert isinstance(imp_out, Success)
        assert imp_out.value["graph"]["ok"] is True

    # Reopen from disk and confirm LMDB inbox + SQLite FTS5 + disk SQ8 vectors survive.
    with create_engine(home_dir=home, pot_id="pot-full", memory_budget_mb=0) as eng2:
        shown_out = eng2.inbox_show(item_id)
        assert isinstance(shown_out, Success)
        assert shown_out.value["item"]["status"] == "applied"
        assert shown_out.value["item"]["linked_plan_id"] == "plan-42"

        idx_out = eng2.resource_index_status()
        assert isinstance(idx_out, Success)
        assert idx_out.value["chunks"] == 2

        res_out = eng2.search("ERR_OAUTH_EXPIRED")
        assert isinstance(res_out, Success)
        items = res_out.value["items"]
        passages = [one for one in items if one["include"] == "resources"]
        assert passages[0]["payload"]["doc"] == "oauth-spec"

        rebuilt_out = eng2.resource_index_rebuild()
        assert isinstance(rebuilt_out, Success)
        assert rebuilt_out.value["reports"][0]["chunks"] == 2

        removed_out = eng2.resource_rm("oauth-spec")
        assert isinstance(removed_out, Success)
        assert removed_out.value["removed"] is True


def test_record_saves_once_and_reports_a_refusal_as_an_answer() -> None:
    with create_engine(backend="memory", pot_id="mem-pot") as engine:

        def record(**fields: Any) -> dict[str, Any]:
            out = engine.record("fix", "Raise the pool size", **fields)
            assert isinstance(out, Success), out
            return out.value

        saved = record(details={"fix_steps": ["pool_size=20"]})
        assert (saved["status"], saved["mutations_applied"]) == ("recorded", 2)
        again = record(details={"fix_steps": ["pool_size=20"]})
        assert (again["status"], again["mutations_applied"]) == ("duplicate", 0)
        assert again["record_id"] == saved["record_id"]
        assert record(details={"fix_steps": ["pool_size=40"]})["status"] == "recorded"

        assert record(idempotency_key="k")["accepted"] is True
        reused = record(idempotency_key="k", details={"root_cause": "other"})
        assert (reused["accepted"], reused["status"]) == (False, "rejected")

        unknown = engine.record("wish", "s")
        assert isinstance(unknown, Failure)
        assert unknown.error.code == "validation_error"
