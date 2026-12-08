from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from potpie_context_engine.adapters.outbound.graph import _local_json_atomic as atomic
from potpie_context_engine.adapters.outbound.graph.backends.in_memory_backend import (
    InMemoryGraphBackend,
)
from potpie_context_engine.adapters.outbound.graph.plan_stores.local_json import (
    LocalJsonGraphPlanStore,
)
from potpie_context_engine.core.mutation_execution import MutationPersistenceError
from potpie_context_engine.core.mutation_plan_store import InMemoryGraphPlanStore
from potpie_context_engine.core.workbench_service import GraphWorkbenchService


@pytest.mark.parametrize("persisted_input", [False, True])
def test_datetime_payload_survives_reload_retry_and_commit(tmp_path, persisted_input):
    backend = InMemoryGraphBackend()
    workbench = GraphWorkbenchService(
        backend=backend, plan_store=LocalJsonGraphPlanStore(tmp_path)
    )
    payload = {
        "idempotency_key": "datetime-request",
        "operations": [
            {
                "op": "link_entities",
                "subgraph": "infra_topology",
                "subject": {"key": "service:a", "type": "Service"},
                "predicate": "DEPENDS_ON",
                "object": {"key": "service:b", "type": "Service"},
                "truth": "source_observation",
                "evidence": [{"source_ref": "test:datetime"}],
                "valid_from": datetime(2026, 1, 1, tzinfo=timezone.utc),
            }
        ],
    }
    proposal = workbench.propose(payload, pot_id="p")
    store = LocalJsonGraphPlanStore(tmp_path)
    record = store.get(pot_id="p", plan_id=proposal.plan_id)
    assert (
        record.original_payload["operations"][0]["valid_from"]
        == "2026-01-01T00:00:00+00:00"
    )
    assert store.list(pot_id="p") == (record,)
    reopened = GraphWorkbenchService(backend=backend, plan_store=store)
    retry_payload = record.original_payload if persisted_input else payload
    assert reopened.propose(retry_payload, pot_id="p").plan_id == proposal.plan_id
    committed = reopened.commit(proposal.plan_id, pot_id="p")
    assert committed.ok
    assert (
        reopened.commit(proposal.plan_id, pot_id="p").mutation_id
        == committed.mutation_id
    )
    assert backend.mutation.current_version("p") == 1


def _proposal(store):
    workbench = GraphWorkbenchService(backend=InMemoryGraphBackend(), plan_store=store)
    proposal = workbench.propose(
        {
            "idempotency_key": "reserved",
            "operations": [
                {
                    "op": "upsert_entity",
                    "subject": {"key": "service:a", "type": "Service"},
                }
            ],
        },
        pot_id="p",
    )
    return store.get(pot_id="p", plan_id=proposal.plan_id)


@pytest.mark.parametrize(
    "payload",
    [
        "{",
        "[]",
        "null",
        '{"plans":null}',
        '{"plans":{"p":[]}}',
        '{"plans":{"p":{"bad":null}}}',
        '{"plans":{},"plans":{}}',
        '{"schema_version":99,"plans":{}}',
    ],
)
def test_corrupt_plan_store_fails_closed_without_overwriting(tmp_path, payload):
    store = LocalJsonGraphPlanStore(tmp_path)
    record = _proposal(store)
    store._path.write_text(payload)
    original = store._path.read_bytes()
    operations = [
        lambda: store.get(pot_id="p", plan_id=record.plan_id),
        lambda: store.list(pot_id="p"),
        lambda: store.save(record),
        lambda: store.reserve_idempotency(
            record=record,
            idempotency_key="reserved",
            request_fingerprint=record.prepared.request_fingerprint,
        ),
    ]
    for operation in operations:
        with pytest.raises(MutationPersistenceError):
            operation()
        assert store._path.read_bytes() == original


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("created_at", "bad"),
        ("expires_at", None),
        ("plan_id", "other"),
        ("pot_id", "other"),
        ("status", "unknown"),
        ("expected_subgraph_versions", {"_global": True}),
        ("expected_subgraph_versions", {"_global": -1}),
        ("current_subgraph_versions", []),
        ("original_payload", []),
        ("mutation_id", 7),
    ],
)
def test_invalid_record_is_never_silently_dropped(tmp_path, field, value):
    store = LocalJsonGraphPlanStore(tmp_path)
    record = _proposal(store)
    data = json.loads(store._path.read_text())
    data["plans"]["p"][record.plan_id][field] = value
    store._path.write_text(json.dumps(data))
    before = store._path.read_bytes()
    with pytest.raises(MutationPersistenceError):
        store.get(pot_id="p", plan_id=record.plan_id)
    assert store._path.read_bytes() == before


def test_unreadable_store_is_not_absence(tmp_path, monkeypatch):
    store = LocalJsonGraphPlanStore(tmp_path)
    record = _proposal(store)
    original = Path.read_text

    def denied(path, *args, **kwargs):
        if path == store._path:
            raise PermissionError("denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", denied)
    with pytest.raises(MutationPersistenceError, match="unreadable"):
        store.save(record)


def test_plan_reads_parse_the_file_once_until_it_changes(tmp_path, monkeypatch):
    record = _proposal(LocalJsonGraphPlanStore(tmp_path))
    store = LocalJsonGraphPlanStore(tmp_path)
    reads = []
    original = Path.read_text

    def counted(path, *args, **kwargs):
        if path == store._path:
            reads.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counted)
    for _ in range(5):
        assert store.list(pot_id="p", mutation_id=record.mutation_id) == (record,)
        assert store.get(pot_id="p", plan_id=record.plan_id) == record
    assert len(reads) == 1

    # A caller cannot change what later reads return.
    store.list(pot_id="p")[0].original_payload["operations"].clear()
    assert store.get(pot_id="p", plan_id=record.plan_id) == record

    # A write through the store, and one by another process, are both seen.
    renamed = replace(record, detail="saved here")
    store.save(renamed)
    assert store.get(pot_id="p", plan_id=record.plan_id) == renamed
    data = json.loads(original(store._path))
    data["plans"]["p"][record.plan_id]["detail"] = "written elsewhere"
    store._path.write_text(json.dumps(data))
    assert store.get(pot_id="p", plan_id=record.plan_id).detail == ("written elsewhere")


@pytest.mark.parametrize(
    "changed",
    # Lost read access changes the mode; an edit in place that keeps the size
    # and restores the modification time still changes the change time.
    [{"st_mode": 0o100000}, {"st_ctime_ns": 1}],
    ids=["access", "in-place-edit"],
)
def test_a_warm_plan_cache_sees_lost_access_and_in_place_edits(
    tmp_path, monkeypatch, changed
):
    record = _proposal(LocalJsonGraphPlanStore(tmp_path))
    store = LocalJsonGraphPlanStore(tmp_path)
    assert store.get(pot_id="p", plan_id=record.plan_id) == record
    real = store._path.stat()
    original_stat, original_read = Path.stat, Path.read_text

    def stat(path, *args, **kwargs):
        if path != store._path:
            return original_stat(path, *args, **kwargs)
        fields = {
            name: getattr(real, name)
            for name in ("st_ino", "st_mtime_ns", "st_ctime_ns", "st_size", "st_mode")
        }
        return SimpleNamespace(**{**fields, **changed})

    def denied(path, *args, **kwargs):
        if path == store._path:
            raise PermissionError("denied")
        return original_read(path, *args, **kwargs)

    # Only the mode or the change time differs, and the file can no longer be
    # read: the warm cache must not answer, so the store refuses as a fresh
    # one would.
    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(Path, "read_text", denied)
    with pytest.raises(MutationPersistenceError, match="unreadable"):
        store.get(pot_id="p", plan_id=record.plan_id)


def test_memory_store_detaches_inputs_outputs_and_cas_state():
    store = InMemoryGraphPlanStore()
    record = _proposal(store)
    original = deepcopy(record)
    record.original_payload["idempotency_key"] = "changed"
    record.lowered_batch.entity_upserts.clear()
    assert store.get(pot_id="p", plan_id=record.plan_id) == original
    listed = store.list(pot_id="p")[0]
    listed.original_payload["operations"].clear()
    assert store.get(pot_id="p", plan_id=record.plan_id) == original
    assert not store.compare_and_set(expected=record, replacement=original)
    assert store.compare_and_set(expected=original, replacement=original)
    original.original_payload["operations"].clear()
    assert store.get(pot_id="p", plan_id=record.plan_id).original_payload["operations"]


@pytest.mark.parametrize("failure", ["fsync", "replace"])
def test_failed_durable_replace_preserves_old_bytes(tmp_path, monkeypatch, failure):
    path = tmp_path / "state.json"
    atomic.durable_json_replace(path, {"generation": 1})
    before = path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("injected publication failure")

    monkeypatch.setattr(atomic.os, failure, fail)
    with pytest.raises(OSError):
        atomic.durable_json_replace(path, {"generation": 2})
    assert path.read_bytes() == before
    assert list(tmp_path.glob("*.tmp")) == []


def test_process_lock_unavailable_refuses_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(atomic, "_fcntl", None)
    monkeypatch.setattr(atomic, "_msvcrt", None)
    with pytest.raises(RuntimeError, match="process locking"):
        with atomic.locked_json_store(tmp_path / "state.json"):
            pytest.fail("must not enter an unprotected critical section")


def test_windows_lock_does_not_access_another_process_locked_byte(monkeypatch):
    from types import SimpleNamespace

    calls = []

    class MandatoryRangeFile:
        def seek(self, position):
            calls.append(("seek", position))

        def fileno(self):
            return 7

        def read(self, *_):
            raise PermissionError("another process holds this byte")

        def write(self, *_):
            raise PermissionError("another process holds this byte")

    crt = SimpleNamespace(
        LK_LOCK=1,
        LK_UNLCK=0,
        locking=lambda fd, mode, size: calls.append(("lock", fd, mode, size)),
    )
    monkeypatch.setattr(atomic, "_fcntl", None)
    monkeypatch.setattr(atomic, "_msvcrt", crt)
    stream = MandatoryRangeFile()
    atomic._acquire_process_lock(stream)
    atomic._release_process_lock(stream)
    assert calls == [("seek", 0), ("lock", 7, 1, 1), ("seek", 0), ("lock", 7, 0, 1)]


def test_abrupt_process_exit_after_reservation_preserves_request_identity(tmp_path):
    script = """
import os, sys
from pathlib import Path
from potpie_context_engine.adapters.outbound.graph.backends.in_memory_backend import InMemoryGraphBackend
from potpie_context_engine.adapters.outbound.graph.plan_stores.local_json import LocalJsonGraphPlanStore
from potpie_context_engine.core.workbench_service import GraphWorkbenchService
store=LocalJsonGraphPlanStore(Path(sys.argv[1]))
wb=GraphWorkbenchService(backend=InMemoryGraphBackend(),plan_store=store)
wb.propose({'idempotency_key':'reserved','operations':[{'op':'upsert_entity','subject':{'key':'service:a','type':'Service'}}]},pot_id='p')
os._exit(23)
"""
    child = subprocess.run([sys.executable, "-c", script, str(tmp_path)], timeout=20)
    assert child.returncode == 23
    store = LocalJsonGraphPlanStore(tmp_path)
    prior = store.list(pot_id="p")[0]
    retry = _proposal(store)
    assert retry == prior
