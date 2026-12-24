"""The typed Python client of this repository, against the Rust daemon.

Each operation goes through ``DaemonEngineClient``, so the codec that existing
programs use must accept what the Rust daemon answers. It needs the binary::

    cargo build -p potpie-daemon
    uv run pytest tests/contracts/test_rust_daemon_client.py

``POTPIE_NATIVE`` names another folder with the programs.
"""

# ruff: noqa: S101, S603 - a contract test asserts, and starts the daemon.

from __future__ import annotations

import asyncio
import inspect
import json
import subprocess
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from potpie_context_engine import requests as ask

from potpie.runtime.clients import (
    DaemonEngineClient,
    DestructiveConfirmation,
    EngineClient,
)
from potpie.runtime.codec import encode_http_body, response_from_document
from potpie.runtime.protocol import ProtocolRequest, ProtocolResponse
from potpie.runtime.resource_manager import ContextSelector
from tests.support.native_programs import native_program

SURE = DestructiveConfirmation(confirmed=True)
POTS = '{"active": "pot-1", "pots": {"pot-1": {"pot_id": "pot-1", "name": "shop"}}}'
CALLS = {
    "op": "link_entities",
    "subject": "service:web",
    "predicate": "DEPENDS_ON",
    "object": "service:pay",
    "description": "web calls pay",
}


@pytest.fixture
def home(tmp_path: Path) -> Iterator[Path]:
    binary = native_program("potpie-daemon")
    (tmp_path / "pots.json").write_text(POTS)
    (tmp_path / "config.json").write_text('{"embedder": "local"}')
    daemon = subprocess.Popen([binary, "--home", tmp_path])
    try:
        yield tmp_path
    finally:
        daemon.terminate()
        daemon.wait(timeout=20)


class Transport:
    """Sends each request with the codec of this repository."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client

    async def send(self, request: ProtocolRequest) -> ProtocolResponse:
        content = encode_http_body(request)
        response = await self.client.post("/v1/operations", content=content)
        return response_from_document(response.json(), request=request)


class Session:
    """Calls a client, and remembers which methods it called."""

    def __init__(self, client: DaemonEngineClient) -> None:
        self.client = client
        self.called: set[str] = set()

    async def outcome(self, name: str, *arguments: Any, **more: Any) -> Any:
        self.called.add(name)
        return await getattr(self.client, name)(*arguments, **more)

    async def __call__(self, name: str, *arguments: Any, **more: Any) -> Any:
        outcome = await self.outcome(name, *arguments, **more)
        assert outcome.ok, (name, outcome.error)
        return outcome.value


@asynccontextmanager
async def connect(home: Path) -> AsyncIterator[Session]:
    deadline = time.monotonic() + 20
    while not (home / "discovery.json").is_file():
        assert time.monotonic() < deadline, "the daemon did not start"
        await asyncio.sleep(0.05)
    discovery = json.loads((home / "discovery.json").read_text())
    token = (home / "daemon.credential").read_text().strip()
    async with httpx.AsyncClient(
        transport=httpx.AsyncHTTPTransport(uds=discovery["transport"]["address"]),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {token}"},
        timeout=60,
    ) as http:
        client = DaemonEngineClient(
            selector=ContextSelector(kind="explicit", value="pot-1"),
            transport=Transport(http),
            expected_instance_id=discovery["instance_id"],
        )
        handshake = await client.handshake()
        assert handshake.ok, handshake
        yield Session(client)


@pytest.mark.asyncio
async def test_every_operation_of_the_python_client(home: Path) -> None:
    async with connect(home) as call:
        await graph(call)
        await inbox(call)
        await documents(call)
        await journal(call)
        await upkeep(call)
        members = inspect.getmembers(EngineClient, inspect.isfunction)
        names = {name for name, _ in members if not name.startswith("_")}
        assert names - call.called == set()


async def graph(call: Session) -> None:
    details = {"rationale": "one writer", "affects_refs": ["service:pay"]}
    fields = {"summary": "pay has one ledger", "details": details}
    record = ask.RecordRequest(record_type="decision", **fields)
    first = await call("record", record)
    assert first.status == "recorded"
    assert (await call("record", record)).status == "duplicate"
    wrong = ask.RecordRequest(record_type="wish", summary="no")
    assert not (await call.outcome("record", wrong)).ok

    found = await call("search", ask.SearchRequest(query="one ledger"))
    assert found.items
    found = await call("resolve", ask.ResolveRequest(task="change the ledger of pay"))
    assert found.items
    status = await call("data_plane_status", ask.DataPlaneStatusRequest())
    assert status.counts["claims"] >= 1
    assert (await call("catalog", ask.CatalogRequest())).views
    described = ask.DescribeRequest(subgraph="decisions", include_examples=True)
    await call("describe", described)

    written = await call("mutate", ask.MutateRequest(mutation={"operations": [CALLS]}))
    assert written.ok, written
    read = ask.ReadRequest(
        subgraph="decisions",
        view="active_decisions",
        scope={"service": "pay"},
        detail="full",
        relations="full",
    )
    assert (await call("read", read)).items
    entity = ask.SearchEntitiesRequest(query="service:web", supporting_claims=2)
    assert (await call("search_entities", entity)).entities[0].key == "service:web"
    around = ask.NeighborhoodRequest(entity_key="service:web")
    assert (await call("neighborhood", around)).edges
    await call("inspect", ask.InspectRequest(entity_key="service:web"))
    assert (await call("graph_slice", ask.GraphSliceRequest())).nodes
    await call("quality", ask.QualityRequest())


async def inbox(call: Session) -> None:
    async def add() -> str:
        item = await call("inbox_add", ask.InboxAddRequest(summary="check retries"))
        return item.item.item_id

    one = await add()
    await call("inbox_claim", ask.InboxClaimRequest(item_id=one, claimed_by="a"))
    await call(
        "inbox_mark_applied",
        ask.InboxMarkAppliedRequest(item_id=one, closed_by="a", linked_plan_id="p"),
    )
    two = await add()
    await call("inbox_claim", ask.InboxClaimRequest(item_id=two, claimed_by="a"))
    rejected = ask.InboxMarkRejectedRequest(
        item_id=two, closed_by="a", rejection_reason="old"
    )
    await call("inbox_mark_rejected", rejected)
    three = await add()
    closed = ask.InboxCloseRequest(item_id=three, closed_by="a", rejection_reason="no")
    await call("inbox_close", closed)
    assert (await call("inbox_show", ask.InboxShowRequest(item_id=one))).item
    assert len((await call("inbox_list", ask.InboxListRequest())).items) == 3


async def documents(call: Session) -> None:
    meta = (
        '{"sections": [{"slug": "errors", "title": "Errors", "summary": "All codes",'
        ' "chunks": [{"seq": 0, "label": "Timeouts"}]}]}'
    )
    files = {"meta.json": meta, "errors/0000.txt": "Timeouts emit ERR_PAY."}
    await call("resource_import", ask.ResourceImportRequest(doc="guide", files=files))
    name = "potpie://res/guide/errors/0000@rev1"
    got = await call("resource_get", ask.ResourceGetRequest(resource_ids=(name,)))
    assert got.chunks[0].text == "Timeouts emit ERR_PAY."
    await call("resource_list", ask.ResourceListRequest(doc="guide"))
    await call("resource_status", ask.ResourceStatusRequest())
    await call("resource_index_build", ask.ResourceIndexBuildRequest(wait=True))
    await call("resource_index_rebuild", ask.ResourceIndexRebuildRequest())
    await call("resource_index_status", ask.ResourceIndexStatusRequest())
    unsure = await call.outcome("resource_rm", ask.ResourceRmRequest(doc="guide"))
    assert not unsure.ok
    await call("resource_rm", ask.ResourceRmRequest(doc="guide"), confirmation=SURE)


async def journal(call: Session) -> None:
    mutation = {"operations": [{**CALLS, "object": "service:mail"}]}
    plan = await call("propose", ask.ProposeRequest(mutation=mutation))
    assert plan.ok, plan
    done = await call("commit", ask.CommitRequest(plan_id=plan.plan_id, verify=True))
    assert done.status == "committed"
    await call("commit_status", ask.CommitStatusRequest(plan_id=plan.plan_id))
    await call("verify_commit", ask.VerifyCommitRequest(plan_id=plan.plan_id))
    assert (await call("history", ask.HistoryRequest())).entries

    await call("journal_status", ask.JournalStatusRequest())
    listed = await call("commits", ask.CommitsRequest())
    headers = listed.document["headers"]
    head = headers[0]["commit_id"]
    await call("commit_show", ask.CommitShowRequest(commit_id=head))
    back = ask.RollbackPreviewRequest(
        target_commit_id=headers[1]["commit_id"], expected_head=head
    )
    await call("rollback_preview", back)
    undo = ask.RevertPreviewRequest(commit_id=head, expected_head=head)
    preview = await call("revert_preview", undo)
    preview = preview.document["preview"]["preview_id"]
    apply = ask.ApplyPreviewRequest(preview_id=preview)
    await call("apply_preview", apply, confirmation=SURE)
    await call("rebuild_commits", ask.RebuildCommitsRequest())


async def upkeep(call: Session) -> None:
    await call("nudge", ask.NudgeRequest(event="session_start", session_id="s"))
    repair = ask.RepairRequest(targets=("semantic_index",))
    await call("repair", repair, confirmation=SURE)
    snapshot = await call("export_snapshot", ask.ExportSnapshotRequest(version=2))
    await call("reset_context", ask.ResetContextRequest(), confirmation=SURE)
    back = ask.ImportSnapshotRequest(version=2, payload=snapshot.payload)
    await call("import_snapshot", back, confirmation=SURE)
    await call("disable_rollback", ask.DisableRollbackRequest())

    # A host without a queue refuses these, and never looks unreachable.
    for name, request in [
        ("submit_event", ask.SubmitEventRequest(source_system="s", event_type="e")),
        ("submit_artifact", ask.SubmitArtifactRequest(source_system="s")),
        ("processing_status", ask.ProcessingStatusRequest(event_id="e")),
    ]:
        refused = await call.outcome(name, request)
        assert not refused.ok
        assert refused.error.code == "unavailable", refused.error
