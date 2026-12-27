from __future__ import annotations

from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import random
import sqlite3
import stat
import subprocess
import sys
import time
import uuid

import pytest

from potpie_context_engine.adapters.outbound.graph import _local_json_atomic as atomic
from potpie_context_engine.adapters.outbound.graph.backends.in_memory_backend import (
    InMemoryGraphBackend,
)
from potpie_context_engine.adapters.outbound.graph.plan_stores.local_sqlite import (
    LocalSqliteGraphPlanStore,
)
from potpie_context_engine.core.graph_plans import (
    GraphMutationApproval,
    GraphMutationPlanRecord,
)
from potpie_context_engine.core.mutation_execution import MutationPersistenceError
from potpie_context_engine.core.mutation_plan_store import InMemoryGraphPlanStore
from potpie_context_engine.core.workbench_service import GraphWorkbenchService


@pytest.mark.parametrize("persisted_input", [False, True])
def test_datetime_payload_survives_reload_retry_and_commit(tmp_path, persisted_input):
    backend = InMemoryGraphBackend()
    workbench = GraphWorkbenchService(
        backend=backend, plan_store=LocalSqliteGraphPlanStore(tmp_path)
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
    store = LocalSqliteGraphPlanStore(tmp_path)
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


def _proposal(store, pot_id="p"):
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
        pot_id=pot_id,
    )
    return store.get(pot_id=pot_id, plan_id=proposal.plan_id)


def _not_a_database(path):
    path.write_bytes(b"not a sqlite database\n" * 200)


def _future_schema(path):
    # Closed, so the change is checkpointed into the file before it is read.
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA user_version=99")
        conn.commit()


def _missing_table(path):
    # Closed, so the change is checkpointed into the file before it is read.
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("DROP TABLE plans")
        conn.commit()


@pytest.mark.parametrize("corrupt", [_not_a_database, _future_schema, _missing_table])
def test_corrupt_plan_store_fails_closed_without_overwriting(tmp_path, corrupt):
    record = _proposal(LocalSqliteGraphPlanStore(tmp_path))
    path = tmp_path / "graph_plans.sqlite"
    corrupt(path)
    original = path.read_bytes()
    # A new process opens the damaged file.
    store = LocalSqliteGraphPlanStore(tmp_path)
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
        assert path.read_bytes() == original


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
    store = LocalSqliteGraphPlanStore(tmp_path)
    record = _proposal(store)
    with sqlite3.connect(store._path) as conn:
        data = json.loads(conn.execute("SELECT record FROM plans").fetchone()[0])
        data[field] = value
        conn.execute("UPDATE plans SET record=?", (json.dumps(data),))
        before = conn.execute("SELECT * FROM plans").fetchall()
    with pytest.raises(MutationPersistenceError):
        store.get(pot_id="p", plan_id=record.plan_id)
    with pytest.raises(MutationPersistenceError):
        store.list(pot_id="p")
    with sqlite3.connect(store._path) as conn:
        assert conn.execute("SELECT * FROM plans").fetchall() == before


def test_unreadable_store_is_not_absence(tmp_path, monkeypatch):
    store = LocalSqliteGraphPlanStore(tmp_path)
    record = _proposal(store)

    def denied(*_args, **_kwargs):
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(sqlite3, "connect", denied)
    with pytest.raises(MutationPersistenceError, match="unreadable"):
        store.save(record)


def test_plan_reads_are_detached_and_see_writes_by_other_processes(tmp_path):
    record = _proposal(LocalSqliteGraphPlanStore(tmp_path))
    store = LocalSqliteGraphPlanStore(tmp_path)
    assert store.list(pot_id="p", mutation_id=record.mutation_id) == (record,)

    # A caller cannot change what later reads return.
    store.list(pot_id="p")[0].original_payload["operations"].clear()
    store.get(pot_id="p", plan_id=record.plan_id).original_payload.clear()
    assert store.get(pot_id="p", plan_id=record.plan_id) == record

    # A write through the store, and one by another process, are both seen.
    renamed = replace(record, detail="saved here")
    store.save(renamed)
    assert store.get(pot_id="p", plan_id=record.plan_id) == renamed
    LocalSqliteGraphPlanStore(tmp_path).save(replace(record, detail="elsewhere"))
    assert store.get(pot_id="p", plan_id=record.plan_id).detail == "elsewhere"
    assert store.list(pot_id="p")[0].detail == "elsewhere"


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
from potpie_context_engine.adapters.outbound.graph.plan_stores.local_sqlite import LocalSqliteGraphPlanStore
from potpie_context_engine.core.workbench_service import GraphWorkbenchService
store=LocalSqliteGraphPlanStore(Path(sys.argv[1]))
wb=GraphWorkbenchService(backend=InMemoryGraphBackend(),plan_store=store)
wb.propose({'idempotency_key':'reserved','operations':[{'op':'upsert_entity','subject':{'key':'service:a','type':'Service'}}]},pot_id='p')
os._exit(23)
"""
    child = subprocess.run([sys.executable, "-c", script, str(tmp_path)], timeout=20)
    assert child.returncode == 23
    store = LocalSqliteGraphPlanStore(tmp_path)
    prior = store.list(pot_id="p")[0]
    retry = _proposal(store)
    assert retry == prior


def test_json_plan_store_is_imported_once_and_kept_aside(tmp_path):
    proposed = _proposal(InMemoryGraphPlanStore())
    other_pot = _proposal(InMemoryGraphPlanStore(), pot_id="q")
    legacy = {
        "schema_version": 1,
        "plans": {
            "p": {proposed.plan_id: proposed.to_dict()},
            "q": {other_pot.plan_id: other_pot.to_dict()},
        },
    }
    (tmp_path / "graph_plans.json").write_text(json.dumps(legacy))

    store = LocalSqliteGraphPlanStore(tmp_path)
    assert store.get(pot_id="p", plan_id=proposed.plan_id) == proposed
    assert store.get_reservation(pot_id="p", idempotency_key="reserved") == proposed
    assert store.get_reservation(pot_id="q", idempotency_key="reserved") == other_pot
    assert store.list(pot_id="q") == (other_pot,)
    assert not (tmp_path / "graph_plans.json").exists()
    assert json.loads((tmp_path / "graph_plans.json.migrated").read_text()) == legacy

    # A JSON store that reappears later is not imported again.
    (tmp_path / "graph_plans.json").write_text(
        json.dumps({"schema_version": 1, "plans": {}})
    )
    assert LocalSqliteGraphPlanStore(tmp_path).list(pot_id="q") == (other_pot,)


@pytest.mark.parametrize("release", ["2.0.0", "2.0.1"])
def test_json_plan_store_from_a_release_is_imported(tmp_path, release):
    # Written by `potpie graph propose` on that release, which named no schema.
    fixture = (
        Path(__file__).parents[2]
        / "fixtures"
        / "released_homes"
        / f"graph_plans-{release}.json"
    )
    legacy = json.loads(fixture.read_text())
    (tmp_path / "graph_plans.json").write_text(fixture.read_text())

    store = LocalSqliteGraphPlanStore(tmp_path)
    for pot_id, plans in legacy["plans"].items():
        assert {record.plan_id for record in store.list(pot_id=pot_id)} == set(plans)
        for plan_id, payload in plans.items():
            record = store.get(pot_id=pot_id, plan_id=plan_id)
            assert record is not None
            assert record.status == payload["status"]
            assert record.original_payload == payload["original_payload"]
            assert record.mutation_id == payload["mutation_id"]
    assert json.loads((tmp_path / "graph_plans.json.migrated").read_text()) == legacy


@pytest.mark.parametrize(
    "payload",
    [
        "{",
        '{"schema_version":"1","plans":{}}',
        "[]",
        "null",
        '{"schema_version":1,"plans":null}',
        '{"schema_version":1,"plans":{"p":[]}}',
        '{"schema_version":1,"plans":{"p":{"bad":null}}}',
        '{"schema_version":1,"plans":{},"plans":{}}',
        '{"schema_version":99,"plans":{}}',
    ],
)
def test_invalid_json_plan_store_blocks_the_import(tmp_path, payload):
    legacy = tmp_path / "graph_plans.json"
    legacy.write_text(payload)
    with pytest.raises(MutationPersistenceError):
        LocalSqliteGraphPlanStore(tmp_path).list(pot_id="p")
    assert legacy.read_text() == payload
    assert not (tmp_path / "graph_plans.json.migrated").exists()
    with sqlite3.connect(tmp_path / "graph_plans.sqlite") as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 0


def test_stored_plan_with_a_duplicated_key_is_invalid(tmp_path):
    store = LocalSqliteGraphPlanStore(tmp_path)
    record = _proposal(store)
    with sqlite3.connect(store._path) as conn:
        (raw,) = conn.execute("SELECT record FROM plans").fetchone()
        # A lenient parser keeps the last value, which here is the valid one.
        conn.execute("UPDATE plans SET record=?", ('{"status":"bogus",' + raw[1:],))
    with pytest.raises(MutationPersistenceError, match="duplicate storage key"):
        store.get(pot_id="p", plan_id=record.plan_id)


def test_every_connection_requests_full_sync(tmp_path, monkeypatch):
    connections = []
    connect = sqlite3.connect

    def tracing(*args, **kwargs):
        conn = connect(*args, **kwargs)
        connections.append([])
        conn.set_trace_callback(connections[-1].append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", tracing)
    store = LocalSqliteGraphPlanStore(tmp_path)
    # The first connection creates the store and persists this reservation.
    _proposal(store)
    store.list(pot_id="p")
    assert len(connections) > 1
    for statements in connections:
        first_transaction = next(
            index for index, sql in enumerate(statements) if sql.startswith("BEGIN")
        )
        assert "PRAGMA synchronous=FULL" in statements[:first_transaction]


def test_offset_free_history_bounds_are_utc(tmp_path, monkeypatch):
    # A host west of UTC would read a local bound as later, east as earlier.
    # Windows cannot switch zones in process; its strict run may not skip.
    zoned = hasattr(time, "tzset")
    if zoned:
        monkeypatch.setenv("TZ", "America/New_York")
        time.tzset()
    try:
        store = LocalSqliteGraphPlanStore(tmp_path)
        record = _proposal(store)
        created = record.created_at.astimezone(timezone.utc).replace(tzinfo=None)
        assert store.list(pot_id="p", since=created) == (record,)
        assert store.list(pot_id="p", until=created) == (record,)
        later = created + timedelta(seconds=1)
        assert store.list(pot_id="p", since=later) == ()
    finally:
        monkeypatch.undo()
        if zoned:
            time.tzset()


def test_store_files_are_owner_only(tmp_path):
    # Windows has no owner-only mode bits, but the store must still open and
    # write there; its strict run may not skip.
    posix = os.name != "nt"
    old_umask = os.umask(0o022)
    try:
        store = LocalSqliteGraphPlanStore(tmp_path)
        with store._transaction(write=True) as conn:
            conn.execute("DELETE FROM plans WHERE pot='none'")
            for suffix in ("", "-wal", "-shm"):
                path = tmp_path / f"graph_plans.sqlite{suffix}"
                if posix:
                    assert stat.S_IMODE(path.stat().st_mode) == 0o600, suffix
        # A store an earlier build left readable is narrowed on open.
        (tmp_path / "graph_plans.sqlite").chmod(0o644)
        record = _proposal(LocalSqliteGraphPlanStore(tmp_path))
        assert LocalSqliteGraphPlanStore(tmp_path).list(pot_id="p") == (record,)
        if posix:
            mode = (tmp_path / "graph_plans.sqlite").stat().st_mode
            assert stat.S_IMODE(mode) == 0o600
    finally:
        os.umask(old_umask)


def test_emptied_store_next_to_the_import_archive_is_refused(tmp_path):
    proposed = _proposal(InMemoryGraphPlanStore())
    legacy = {
        "schema_version": 1,
        "plans": {"p": {proposed.plan_id: proposed.to_dict()}},
    }
    (tmp_path / "graph_plans.json").write_text(json.dumps(legacy))
    LocalSqliteGraphPlanStore(tmp_path).list(pot_id="p")
    database = tmp_path / "graph_plans.sqlite"
    database.write_bytes(b"")
    with pytest.raises(MutationPersistenceError, match="graph_plans.json.migrated"):
        LocalSqliteGraphPlanStore(tmp_path).get_reservation(
            pot_id="p", idempotency_key="reserved"
        )
    assert database.read_bytes() == b""
    archive = tmp_path / "graph_plans.json.migrated"
    assert json.loads(archive.read_text()) == legacy
    assert not (tmp_path / "graph_plans.json").exists()


def test_emptied_native_store_is_refused(tmp_path):
    database = tmp_path / "graph_plans.sqlite"
    # A first open interrupted before its schema committed leaves an empty
    # file, and the next open still creates the store.
    database.write_bytes(b"")
    store = LocalSqliteGraphPlanStore(tmp_path)
    assert _proposal(store) is not None
    database.write_bytes(b"")
    for sidecar in ("graph_plans.sqlite-wal", "graph_plans.sqlite-shm"):
        (tmp_path / sidecar).unlink(missing_ok=True)
    with pytest.raises(MutationPersistenceError, match="initialized"):
        LocalSqliteGraphPlanStore(tmp_path).get_reservation(
            pot_id="p", idempotency_key="reserved"
        )
    assert database.read_bytes() == b""


def _random_json(rng, depth=0):
    kinds = ("text", "int", "float", "atom", "list", "object")
    kind = rng.choice(kinds if depth < 2 else kinds[:4])
    if kind == "text":
        return rng.choice(["", "x", "café ☕", " padded "])
    if kind == "int":
        return rng.randrange(-3, 4)
    if kind == "float":
        return rng.choice([0.5, 1.0, -2.25, 1e20])
    if kind == "atom":
        return rng.choice([True, False, None])
    if kind == "list":
        return [_random_json(rng, depth + 1) for _ in range(rng.randrange(3))]
    return {f"k{i}": _random_json(rng, depth + 1) for i in range(rng.randrange(3))}


def _random_instant(rng):
    zone = timezone(timedelta(minutes=rng.choice([0, 330, -480])))
    start = datetime(2026, 1, 1, tzinfo=zone)
    return start + timedelta(microseconds=rng.randrange(10**13))


@pytest.mark.parametrize("seed", range(25))
def test_plan_records_survive_the_store_so_compare_and_set_matches(tmp_path, seed):
    # Every workflow transition swaps a plan only when the stored record equals
    # the one the workflow holds. A field that comes back different after the
    # round trip would make each later transition lose.
    rng = random.Random(seed)
    store = LocalSqliteGraphPlanStore(tmp_path)
    workbench = GraphWorkbenchService(backend=InMemoryGraphBackend(), plan_store=store)
    proposal = workbench.propose(
        {
            "operations": [
                {
                    "op": "link_entities",
                    "subgraph": "infra_topology",
                    "subject": {
                        "key": "service:a",
                        "type": "Service",
                        "properties": {"weight": 1.5, "tags": ["x", "y"]},
                    },
                    "predicate": "DEPENDS_ON",
                    "object": {"key": "service:b", "type": "Service"},
                    "truth": "source_observation",
                    "evidence": [{"source_ref": "test:round-trip"}],
                    "valid_from": _random_instant(rng),
                }
            ],
        },
        pot_id="p",
    )
    held = store.get(pot_id="p", plan_id=proposal.plan_id)
    for status in ("committing", "error", "committing", "committed"):
        replacement = replace(
            held,
            status=status,
            approval=GraphMutationApproval(
                approved_by=rng.choice(["alice", "local:owner"]),
                approved_at=_random_instant(rng),
                reason=rng.choice([None, "looks right"]),
            ),
            commit_attempt_id=rng.choice([None, uuid.uuid4().hex]),
            commit_attempt_started_at=rng.choice([None, _random_instant(rng)]),
            committed_at=rng.choice([None, _random_instant(rng)]),
            verification_quality_before=rng.choice(
                [None, {"status": "ok", "extra": _random_json(rng)}]
            ),
            current_subgraph_versions={"_global": rng.randrange(5)},
            final_subgraph_versions=rng.choice([{}, {"_global": rng.randrange(5)}]),
            warnings=tuple(rng.choice(["w", "x"]) for _ in range(rng.randrange(3))),
            detail=rng.choice([None, "backend_exception: café"]),
        )
        assert GraphMutationPlanRecord.from_dict(replacement.to_dict()) == replacement
        assert store.compare_and_set(expected=held, replacement=replacement)
        held = replacement
    assert store.get(pot_id="p", plan_id=proposal.plan_id) == held
