"""Protocol acceptance: semantic write → reader → public DTO."""

import json
from dataclasses import replace

import pytest
from potpie_context_engine.core.agent_envelope import DEFAULT_OUTPUT_BUDGET_BYTES
from potpie_context_engine.core.ports.agent_context import ResolveRequest
from potpie_context_engine.core.ports.graph_service import (
    GraphCatalogRequest,
    GraphDescribeRequest,
    GraphReadRequest,
)
from potpie_context_engine.core.protocols import protocol_entity
from tests.protocol_fixture import FIXTURE, large_operations, read, seeded_runtime

from potpie_context_engine.adapters.outbound.graph.backends.in_memory_backend import (
    InMemoryGraphBackend,
)
from potpie_context_engine.api import protocols_definition


@pytest.fixture
def runtime(tmp_path):
    return seeded_runtime(tmp_path, InMemoryGraphBackend())


@pytest.mark.source_contract
def test_committed_fixture_matches_its_generator():
    """``fixture.json`` is generated output: edit the sources or the generator."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[2] / "fixtures" / "protocols" / "generate_fixture.py"
    spec = importlib.util.spec_from_file_location("protocol_fixture_generator", path)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    assert generator.FIXTURE_PATH.read_text(encoding="utf-8") == generator.render()
    assert generator.build_fixture() == FIXTURE


def test_full_read_keeps_order_types_evidence_and_compact_followup(runtime):
    result = read(runtime)
    item = result.to_dict()["items"][0]
    assert [f["path"] for f in item["fields"]] == ["header.Status", "payload.status"]
    status, nested = item["fields"]
    assert status["byte_offset"] == 0 and "byte_offset" not in nested
    assert [
        (type(v["raw_value"]), v["raw_value"]) for v in status["allowed_values"]
    ] == [(int, 0), (int, 2), (str, "2"), (bool, False)]
    assert (
        status["claims"][0]["evidence"][0]["digest"]
        == FIXTURE["evidence"]["metadata"]["digest"]
    )
    assert item["coverage"]["status"] == "complete"
    assert sum(c["predicate"] == "RESPONDS_TO" for c in item["claims"]) == 2
    compact = replace(result, detail="compact").to_dict()["items"][0]
    assert "fields" not in compact
    assert compact["retrieval"]["scope"]["anchor_entity_key"] == item["entity_key"]
    assert read(
        runtime, anchor=compact["retrieval"]["scope"]["anchor_entity_key"]
    ).items


def test_default_resolve_adds_no_protocol_calls_or_payload(tmp_path, monkeypatch):
    from potpie_context_engine.core.runtime import build_graph_runtime

    from potpie_context_engine.adapters.outbound.graph.plan_stores.local_sqlite import (
        LocalSqliteGraphPlanStore,
    )

    backend = InMemoryGraphBackend()
    enabled = seeded_runtime(tmp_path, backend)
    disabled = build_graph_runtime(
        backend=backend, plan_store=LocalSqliteGraphPlanStore(home=tmp_path / "base")
    )
    calls = []
    find_claims = backend.claim_query.find_claims

    def counted(self, filter_):
        calls.append(filter_)
        return find_claims(filter_)

    monkeypatch.setattr(type(backend.claim_query), "find_claims", counted)
    request = ResolveRequest(
        pot_id="protocol-test", task="Why is the unrelated worker failing?"
    )
    baseline = disabled.graph.resolve(request)
    baseline_calls = list(calls)
    calls.clear()
    extended = enabled.graph.resolve(request)
    assert baseline_calls and calls == baseline_calls
    assert [item.payload for item in extended.items] == [
        item.payload for item in baseline.items
    ]
    assert extended.coverage == baseline.coverage
    assert not any(item.family == "protocols" for item in extended.items)


def test_discovery_filters_anchor_routing_and_empty_is_unknown(runtime):
    service = read(runtime, "service:demo")
    assert len(service.items) == 3
    filtered = read(
        runtime,
        "protocol",
        scope={"field_path": "header.Status", "revision": "1", "profile": "Test"},
        query="status",
    )
    assert len(filtered.items) == 1
    assert len(filtered.items[0]["fields"]) == 1
    assert read(runtime, "status").items[0]["fields"][0]["path"] == "header.Status"
    assert read(runtime, "event").items[0]["fields"] == []
    unknown = read(runtime, "service:unknown")
    assert unknown.coverage[0]["metadata"]["source_coverage"] == "unknown"
    assert read(runtime, "unknown").items[0]["coverage"]["status"] != "complete"
    assert not runtime.graph.read(
        GraphReadRequest(
            pot_id="another-pot",
            subgraph="protocols",
            view="message_context",
            scope={"anchor_entity_key": FIXTURE["names"]["request"]},
        )
    ).items


def test_catalog_describe_explicit_include_and_refusals(runtime):
    cat = runtime.graph.catalog(GraphCatalogRequest(pot_id="protocol-test")).to_dict()
    assert cat["extensions"] == {"protocols": "1"}
    describe = runtime.graph.describe(
        GraphDescribeRequest(
            subgraph="protocols", view="message_context", include_examples=True
        )
    )
    assert len(describe["subgraph"]["entity_types"]) == 3
    assert len(describe["subgraph"]["relation_types"]) == 6
    assert describe["view"]["examples"]
    assert describe["view"]["required_scope"] == ["anchor_entity_key"]
    assert not read(runtime, scope={"environment": "prod"}).ok
    assert not read(runtime, query_threshold=0.3).ok
    assert not runtime.graph.read(
        GraphReadRequest(
            pot_id="protocol-test", subgraph="protocols", view="message_context"
        )
    ).ok
    envelope = runtime.graph.resolve(
        ResolveRequest(
            pot_id="protocol-test", task="Demo status", include=("protocols",)
        )
    )
    assert (
        envelope.items
        and envelope.coverage[0].graph_view == "protocols.message_context"
    )
    assert all("fields" not in i.payload for i in envelope.items)


def test_conflict_preserved_and_evidenced_correction(runtime):
    field = protocol_entity(
        "ProtocolField",
        properties={
            "message_key": FIXTURE["names"]["request"],
            "path": "header.Status",
            "type": "uint16",
        },
    )
    proposal = runtime.workbench.propose(
        {
            "operations": [
                {"op": "upsert_entity", "subgraph": "protocols", "subject": field}
            ]
        },
        pot_id="protocol-test",
    )
    assert not proposal.ok
    assert any(
        i["code"] == "protocol_extraction_conflict"
        for i in proposal.to_dict()["issues"]
    )
    assert read(runtime).items[0]["fields"][0]["type"] == "uint8"
    correction = {
        "operations": [
            {
                "op": "patch_entity",
                "subgraph": "protocols",
                "subject": {"key": field["key"], "type": "ProtocolField"},
                "patch": {"type": "uint16"},
                "evidence": [FIXTURE["evidence"]],
            }
        ]
    }
    proposal = runtime.workbench.propose(
        correction, pot_id="protocol-test", approved_by="fixture-user"
    )
    assert proposal.ok, proposal.to_dict()
    receipt = runtime.workbench.commit(
        proposal.plan_id, pot_id="protocol-test", verify=True
    )
    assert receipt.ok and receipt.verification.ok, receipt.to_dict()
    assert read(runtime).items[0]["fields"][0]["type"] == "uint16"
    assert (
        read(runtime).items[0]["fields"][0]["correction_evidence"]["type"][0][
            "source_ref"
        ]
        == FIXTURE["source_ref"]
    )
    assert read(runtime, "revision2").items[0]["fields"][0]["type"] == "uint8"


def test_large_message_has_visible_bounds_and_exact_field_refinement(runtime):
    proposal = runtime.workbench.propose(
        {"operations": large_operations()}, pot_id="protocol-test"
    )
    assert proposal.ok, proposal.to_dict()
    assert runtime.workbench.commit(proposal.plan_id, pot_id="protocol-test").ok
    result = read(runtime, "large").to_dict()
    item = result["items"][0]
    assert (
        item["coverage"]["truncated"] and item["coverage"]["known_total_fields"] == 300
    )
    assert len(item["fields"]) <= 128
    assert [f["ordinal"] for f in item["fields"]] == list(range(len(item["fields"])))
    assert result["coverage"][0]["metadata"]["truncated"]
    assert len(json.dumps(result).encode()) <= DEFAULT_OUTPUT_BUDGET_BYTES
    refined = read(runtime, "large", scope={"field_path": "field.299"})
    assert refined.items[0]["fields"][0]["byte_offset"] == 299


def test_full_layout_fits_the_cli_read_budget_without_generic_clipping(runtime):
    """The reader drops whole fields itself, so the shared bound clips nothing.

    The CLI bounds every graph read body to the shared output budget less a
    2 KiB envelope reserve, by cutting lists and strings. A protocol read that
    reached that bound would lose typed allowed values; staying inside the
    budget here keeps every returned field whole and the truncation explicit.
    """
    from potpie_context_engine.core.ports.graph_service import (
        bound_graph_read_result,
    )

    proposal = runtime.workbench.propose(
        {"operations": large_operations()}, pot_id="protocol-test"
    )
    assert proposal.ok, proposal.to_dict()
    assert runtime.workbench.commit(proposal.plan_id, pot_id="protocol-test").ok
    for anchor in ("large", "request", "service:demo", "protocol"):
        result = read(runtime, anchor)
        bounded = bound_graph_read_result(
            result,
            pot_id="protocol-test",
            max_bytes=DEFAULT_OUTPUT_BUDGET_BYTES - 2048,
        )
        assert not bounded.output_budget, (anchor, bounded.output_budget)
        items = result.to_dict()["items"]
        assert [item["fields"] for item in bounded.to_dict()["items"]] == [
            item["fields"] for item in items
        ]
        for item in items:
            assert item["coverage"]["returned_fields"] == len(item["fields"])
    large = read(runtime, "large").to_dict()["items"][0]
    assert large["fields"] and large["coverage"]["truncated"]
    assert large["coverage"]["status"] == "partial"


def test_modbus_03_request_and_response_are_distinct(runtime):
    request = read(runtime, "modbus_request").items[0]
    response = read(runtime, "modbus_response").items[0]
    assert request["entity_key"] != response["entity_key"]
    assert request["coverage"]["status"] == response["coverage"]["status"] == "complete"
    assert [f["path"] for f in request["fields"]] == [
        "function",
        "starting_address",
        "quantity",
    ]
    assert request["fields"][2]["constraints"] == {"min": 1, "max": 125}
    assert [f["path"] for f in response["fields"]] == [
        "function",
        "byte_count",
        "registers",
    ]
    assert response["fields"][2]["array_length_rule"] == "request.quantity"


def test_native_json_encoding_parity_and_arbitrary_properties_private(runtime):
    from potpie_context_engine.core.protocols import JSON_PROPERTIES

    from potpie_context_engine.application.readers._common import ReadRequest
    from potpie_context_engine.application.readers.protocols import ProtocolsReader
    from potpie_context_engine.domain.ranking import RankingService

    class Encoded:
        def find_claims(self, filter_):
            return runtime.backend.claim_query.find_claims(filter_)

        def entity_properties(self, **kwargs):
            props = dict(runtime.backend.claim_query.entity_properties(**kwargs))
            return {
                **{
                    k: json.dumps(v)
                    if k in JSON_PROPERTIES and isinstance(v, (dict, list))
                    else v
                    for k, v in props.items()
                },
                "secret_token": "must stay private",
            }

    req = ReadRequest(
        pot_id="protocol-test",
        scope={"anchor_entity_key": FIXTURE["names"]["request"]},
        detail="full",
    )
    native = ProtocolsReader(runtime.backend.claim_query, RankingService()).read(req)
    encoded = ProtocolsReader(Encoded(), RankingService()).read(req)
    assert native == encoded
    assert "must stay private" not in json.dumps(encoded.items[0].candidate.payload)


def test_reimport_is_idempotent_and_readback_detects_content_loss(runtime):
    proposal = runtime.workbench.propose(
        {"operations": FIXTURE["operations"]}, pot_id="protocol-test"
    )
    assert proposal.ok
    receipt = runtime.workbench.commit(
        proposal.plan_id, pot_id="protocol-test", verify=True
    )
    assert receipt.ok and receipt.verification.ok
    assert len(read(runtime).items[0]["fields"]) == 2
    from potpie_context_engine.core.protocol_validation import protocol_content_readback

    record = runtime.plan_store.get(pot_id="protocol-test", plan_id=proposal.plan_id)
    from types import SimpleNamespace

    class Broken:
        def entity_properties(self, **kwargs):
            props = dict(runtime.backend.claim_query.entity_properties(**kwargs))
            props.pop("allowed_values", None)
            return props

    check = protocol_content_readback(
        SimpleNamespace(claim_query=Broken()), pot_id="protocol-test", record=record
    )
    assert any(
        "allowed_values" in mismatch["properties"] for mismatch in check["mismatches"]
    )


def test_cited_protocol_resource_requires_explicit_reconciliation(runtime):
    from types import SimpleNamespace

    from potpie_context_engine.core.ports.resource_store import (
        ChunkRef,
        ResourceStoreError,
        SectionManifest,
    )

    from potpie_context_engine.application.services.protocol_resources import (
        protect_protocol_source,
    )

    slug = FIXTURE["source_ref"].split("/")[3]
    store = SimpleNamespace(
        list=lambda **_: (
            SectionManifest(
                slug="contract",
                title="Demo",
                summary="Synthetic",
                ordinal=0,
                content_hash="test",
                chunks=(ChunkRef(seq=0, label="Contract"),),
            ),
        )
    )
    with pytest.raises(ResourceStoreError, match="live protocol"):
        protect_protocol_source(
            store, runtime.backend.claim_query, pot_id="protocol-test", slug=slug
        )
    protect_protocol_source(
        store, runtime.backend.claim_query, pot_id="another-pot", slug=slug
    )


@pytest.mark.parametrize("as_files", [False, True])
@pytest.mark.parametrize("captured_matches", [False, True])
@pytest.mark.parametrize("import_only", [False, True])
def test_protocol_refresh_checks_the_chunks_captured_for_publication(
    runtime, tmp_path, monkeypatch, as_files, captured_matches, import_only
):
    from potpie_context_engine.application.services import protocol_resources
    from potpie_context_engine.application.services.resource_facade import (
        ResourceFacade,
    )
    from potpie_context_engine.core.ports.resource_store import (
        ResourceStoreError,
        read_import_files,
    )

    store = runtime.graph.resource_store

    class ImportOnlyStore:
        prepare_import = None

        def __getattr__(self, name):
            return getattr(store, name)

    facade = ResourceFacade.from_runtime(
        runtime, store=ImportOnlyStore() if import_only else store
    )
    resource_id = FIXTURE["source_ref"]
    slug = resource_id.split("/")[3]
    directory = tmp_path / "import"
    chunk_name = "contract/0000.txt"
    files = read_import_files(directory)
    original = files[chunk_name]
    changed = "Changed protocol evidence"

    def edit_input(text):
        if as_files:
            files[chunk_name] = text
        else:
            (directory / chunk_name).write_text(text, encoding="utf-8")

    edit_input(original if captured_matches else changed)
    protect = protocol_resources.protect_protocol_source

    def edit_then_protect(*args, **kwargs):
        edit_input(changed if captured_matches else original)
        return protect(*args, **kwargs)

    monkeypatch.setattr(
        protocol_resources, "protect_protocol_source", edit_then_protect
    )
    options = {"files": files} if as_files else {"source_dir": directory}
    if captured_matches:
        assert (
            facade.import_dir(
                pot_id="protocol-test", slug=slug, **options
            ).manifest.revision
            == 1
        )
    else:
        with pytest.raises(ResourceStoreError) as error:
            facade.import_dir(pot_id="protocol-test", slug=slug, **options)
        assert error.value.code == "protocol_source_in_use"
    assert store.current_manifest(pot_id="protocol-test", slug=slug).revision == 1
    assert store.get(pot_id="protocol-test", resource_id=resource_id).text == original


def test_missing_or_changed_source_is_not_complete(runtime):
    graph = runtime.graph
    store = graph.resource_store
    slug = FIXTURE["source_ref"].split("/")[3]
    store.delete(pot_id="protocol-test", slug=slug)
    item = read(runtime).items[0]
    assert item["coverage"]["source_verification"] == "missing"
    assert item["coverage"]["status"] != "complete"
    assert all(field["evidence_status"] == "missing" for field in item["fields"])


def test_invalid_stub_identity_and_direct_validator_result(runtime):
    from potpie_context_engine.core.semantic_mutation_validator import (
        validate_semantic_request,
    )
    from potpie_context_engine.core.semantic_mutations import SemanticMutationRequest

    request = SemanticMutationRequest.parse(
        {
            "operations": [
                {
                    "op": "upsert_entity",
                    "subgraph": "protocols",
                    "subject": {"key": "protocol:" + "a" * 64, "type": "Protocol"},
                }
            ]
        },
        pot_id="protocol-test",
    )
    plan = validate_semantic_request(
        request,
        definition=protocols_definition(),
        claim_query=runtime.backend.claim_query,
    )
    assert not plan.ok and plan.decision == "rejected"


def test_exact_revision_filter_precedes_candidate_limit(runtime):
    operations = []
    messages = []
    for index in range(80):
        p = protocol_entity(
            "Protocol",
            properties={
                "namespace": "synthetic",
                "identifier": "Many",
                "revision": str(index),
                "profile": "Test",
            },
        )
        m = protocol_entity(
            "ProtocolMessage",
            properties={
                "protocol_key": p["key"],
                "namespace": "PDU",
                "kind": "request",
                "direction": "out",
                "discriminator": index,
            },
        )
        messages.append((m["key"], str(index)))
        for subject, predicate in [
            (p, "DEFINES_MESSAGE"),
            ({"key": "service:many", "type": "Service", "name": "Many"}, "CAN_SEND"),
        ]:
            operations.append(
                {
                    "op": "assert_claim",
                    "subgraph": "protocols",
                    "subject": subject,
                    "predicate": predicate,
                    "object": m,
                    "truth": "agent_claim",
                    "description": "Synthetic multi-version message",
                    "evidence": [FIXTURE["evidence"]],
                }
            )
    proposal = runtime.workbench.propose(
        {"operations": operations}, pot_id="protocol-test"
    )
    assert proposal.ok, proposal.to_dict()
    assert runtime.workbench.commit(proposal.plan_id, pot_id="protocol-test").ok
    key, revision = max(messages)
    result = read(runtime, "service:many", scope={"revision": revision})
    assert [item["entity_key"] for item in result.items] == [key]


def test_evidence_cannot_verify_a_different_source(runtime):
    from copy import deepcopy

    from potpie_context_engine.application.readers.protocol_sources import (
        ProtocolSources,
    )

    canonical = FIXTURE["source_ref"]
    for metadata in (
        {"source_ref": canonical},
        {"authority": "forged"},
        {"chunk_id": "potpie://res/other/contract/0000"},
    ):
        operation = deepcopy(FIXTURE["operations"][1])
        operation["evidence"][0]["metadata"].update(metadata)
        proposal = runtime.workbench.propose(
            {"operations": [operation]}, pot_id="protocol-test"
        )
        assert not proposal.ok
        assert any(
            issue["code"] == "invalid_protocol_evidence"
            for issue in proposal.to_dict()["issues"]
        )
    verifier = ProtocolSources(runtime.graph.resource_store, "protocol-test")
    assert (
        verifier.status(
            {
                "source_ref": "potpie://res/missing/contract/0000",
                "chunk_id": canonical,
                **{
                    key: value
                    for key, value in FIXTURE["evidence"]["metadata"].items()
                    if key != "chunk_id"
                },
            }
        )
        == "source_mismatch"
    )


def test_correction_only_source_is_protected_and_message_correction_is_verified(
    runtime, tmp_path
):
    import hashlib

    from potpie_context_engine.core.ports.resource_store import ResourceStoreError

    from potpie_context_engine.application.services.protocol_resources import (
        protect_protocol_source,
    )
    from potpie_context_engine.testing import write_import_directory

    text = "Correction source: expected fields are still two."
    slug = "correction-source"
    ref = f"potpie://res/{slug}/contract/0000"
    directory = write_import_directory(
        tmp_path / "correction",
        [
            {
                "slug": "contract",
                "title": "Correction",
                "summary": "Extraction correction",
                "ordinal": 0,
                "content_hash": "correction-v1",
                "chunks": [{"label": "Correction", "text": text}],
            }
        ],
    )
    store = runtime.graph.resource_store
    store.import_dir(pot_id="protocol-test", slug=slug, source_dir=directory)
    evidence = {
        "source_ref": ref,
        "metadata": {
            "digest": hashlib.sha256(text.encode()).hexdigest(),
            "locator": "line 1",
        },
    }
    proposal = runtime.workbench.propose(
        {
            "operations": [
                {
                    "op": "patch_entity",
                    "subgraph": "protocols",
                    "subject": {
                        "key": FIXTURE["names"]["request"],
                        "type": "ProtocolMessage",
                    },
                    "patch": {"expected_field_count": 2},
                    "evidence": [evidence],
                }
            ]
        },
        pot_id="protocol-test",
        approved_by="fixture-user",
    )
    assert proposal.ok, proposal.to_dict()
    assert runtime.workbench.commit(
        proposal.plan_id, pot_id="protocol-test", verify=True
    ).ok
    assert read(runtime).items[0]["coverage"]["status"] == "complete"
    with pytest.raises(ResourceStoreError, match="live protocol"):
        protect_protocol_source(
            store, runtime.backend.claim_query, pot_id="protocol-test", slug=slug
        )
    with pytest.raises(ResourceStoreError, match="live protocol"):
        protect_protocol_source(
            store,
            runtime.backend.claim_query,
            pot_id="protocol-test",
            slug=slug,
            incoming_chunks={("contract", 0): "changed"},
        )
    protect_protocol_source(
        store,
        runtime.backend.claim_query,
        pot_id="protocol-test",
        slug=slug,
        incoming_chunks={("contract", 0): text},
    )
    # Simulate out-of-band byte loss; the new message completeness check must catch it.
    store.delete(pot_id="protocol-test", slug=slug)
    item = read(runtime).items[0]
    assert item["coverage"]["definition_verification"] != "verified"
    assert item["coverage"]["status"] != "complete"


def test_distinct_field_sources_use_bulk_resource_reads(runtime, tmp_path):
    import hashlib

    from potpie_context_engine.application.readers._common import ReadRequest
    from potpie_context_engine.application.readers.protocols import ProtocolsReader
    from potpie_context_engine.domain.ranking import RankingService
    from potpie_context_engine.testing import write_import_directory

    texts = [f"Source for field {index}" for index in range(128)]
    directory = write_import_directory(
        tmp_path / "many-sources",
        [
            {
                "slug": "contract",
                "title": "Distinct evidence",
                "summary": "Bulk evidence fixture",
                "ordinal": 0,
                "content_hash": "many-v1",
                "chunks": [
                    {"label": f"Field {index}", "text": text}
                    for index, text in enumerate(texts)
                ],
            }
        ],
    )
    store = runtime.graph.resource_store
    store.import_dir(pot_id="protocol-test", slug="many-sources", source_dir=directory)
    operations = large_operations()[:130]
    for index, operation in enumerate(operations[2:]):
        operation["evidence"] = [
            {
                "source_ref": f"potpie://res/many-sources/contract/{index:04}",
                "metadata": {
                    "digest": hashlib.sha256(texts[index].encode()).hexdigest(),
                    "locator": f"field {index}",
                },
            }
        ]
    proposal = runtime.workbench.propose(
        {"operations": operations}, pot_id="protocol-test"
    )
    assert proposal.ok, proposal.to_dict()
    assert runtime.workbench.commit(proposal.plan_id, pot_id="protocol-test").ok

    class CountedStore:
        calls = 0
        refs = ()

        def get_many(self, **kwargs):
            self.calls += 1
            self.refs += kwargs["resource_ids"]
            return store.get_many(**kwargs)

        def get(self, **kwargs):
            raise AssertionError("Protocol hot path must batch resource reads")

    counted = CountedStore()
    result = ProtocolsReader(
        runtime.backend.claim_query, RankingService(), counted
    ).read(
        ReadRequest(
            pot_id="protocol-test",
            scope={"anchor_entity_key": FIXTURE["names"]["large"]},
            detail="full",
        )
    )
    assert 0 < len(result.items[0].candidate.payload["fields"]) <= 128
    assert all(
        field["evidence_status"] == "verified"
        for field in result.items[0].candidate.payload["fields"]
    )
    assert counted.calls == 1
    assert len(counted.refs) == 129


def test_byte_budget_keeps_pointer_and_consistent_partial_coverage(runtime):
    from potpie_context_engine.application.readers.protocols import MAX_RESPONSE_BYTES

    proposal = runtime.workbench.propose(
        {
            "operations": [
                {
                    "op": "patch_entity",
                    "subgraph": "protocols",
                    "subject": {
                        "key": FIXTURE["names"]["request"],
                        "type": "ProtocolMessage",
                    },
                    "patch": {"description": "Large description " * MAX_RESPONSE_BYTES},
                    "evidence": [FIXTURE["evidence"]],
                }
            ]
        },
        pot_id="protocol-test",
        approved_by="fixture-user",
    )
    assert proposal.ok, proposal.to_dict()
    assert runtime.workbench.commit(proposal.plan_id, pot_id="protocol-test").ok
    result = read(runtime).to_dict()
    item = result["items"][0]
    assert len(json.dumps(result).encode()) < MAX_RESPONSE_BYTES
    assert item["coverage_status"] == item["coverage"]["status"] == "partial"
    assert (
        item["retrieval"]["scope"]["anchor_entity_key"] == FIXTURE["names"]["request"]
    )


def test_many_fallback_pointers_respect_aggregate_budget(runtime, monkeypatch):
    from potpie_context_engine.application.readers import protocols as reader

    monkeypatch.setattr(reader, "MAX_RESPONSE_BYTES", 60000)
    parent = protocol_entity(
        "Protocol",
        properties={"namespace": "synthetic", "identifier": "Budget", "revision": "1"},
    )
    operations = []
    for index in range(12):
        message = protocol_entity(
            "ProtocolMessage",
            properties={
                "protocol_key": parent["key"],
                "namespace": "budget",
                "kind": "event",
                "direction": "outbound",
                "discriminator": index,
                "description": "oversized" * 10000,
            },
        )
        operations.append(
            {
                "op": "assert_claim",
                "subgraph": "protocols",
                "subject": parent,
                "predicate": "DEFINES_MESSAGE",
                "object": message,
                "description": "Synthetic response budget fixture",
                "evidence": [
                    {"source_ref": f"fixture:{index}:{source}:" + "x" * 980}
                    for source in range(4)
                ],
            }
        )
    proposal = runtime.workbench.propose(
        {"operations": operations}, pot_id="protocol-test"
    )
    assert proposal.ok, proposal.to_dict()
    assert runtime.workbench.commit(proposal.plan_id, pot_id="protocol-test").ok
    result = read(runtime, parent["key"], limit=12).to_dict()
    assert len(json.dumps(result).encode()) < reader.MAX_RESPONSE_BYTES
    assert 0 < len(result["items"]) < 12
    assert result["coverage"][0]["metadata"]["truncated"]
    assert all(
        item["coverage"]["reason"] == "response_budget" for item in result["items"]
    )
