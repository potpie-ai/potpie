"""The reference decoder's decisions, frozen for the Rust protocol crate.

``protocol_requests/decisions.json`` records what ``potpie.runtime.codec``
does with requests, so the Rust decoder is compared with the reference and not
with a reading of it:

* ``fields``: for every request field, which JSON probes it accepts;
* ``datetimes``: which datetime strings decode, and how they are written back;
* ``cases``: whole envelopes, each with the exact refusal or the canonical
  request it decodes to.

This test keeps the record true. After a deliberate protocol change::

    uv run python -m tests.contracts.test_protocol_reference
"""

# ruff: noqa: S101 - pytest contract tests use assertions intentionally.

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from potpie.runtime.codec import decode_request, encode_request
from potpie_context_engine import Success

DIRECTORY = Path(__file__).with_name("protocol_requests")
DECISIONS = DIRECTORY / "decisions.json"
RELEASES = ("2.0.1", "2.0.2", "2.1.0")

PROBES: dict[str, Any] = {
    "null": None,
    "boolean": True,
    "integer": 3,
    "whole_number": 3.0,
    "number": 3.5,
    "string": "text",
    "empty_string": "",
    "datetime": "2026-01-02T03:04:05Z",
    "empty_array": [],
    "string_array": ["text"],
    "integer_array": [3],
    "empty_object": {},
    "string_object": {"key": "text"},
    "integer_object": {"key": 3},
}

DATETIMES = (
    "2026-01-02",
    "20260102",
    "2026-01-02T03",
    "2026-01-02T03:04",
    "2026-01-02T03:04:05",
    "2026-01-02 03:04:05",
    "20260102T030405",
    "2026-01-02T03:04:05Z",
    "2026-01-02T03:04:05z",
    "2026-01-02T03:04:05.6",
    "2026-01-02T03:04:05,678",
    "2026-01-02T03:04:05.678901+00:00",
    "2026-01-02T03:04:05.6789019Z",
    "2026-01-02T03:04:05+05:30",
    "2026-01-02T03:04:05-0530",
    "2026-01-02T03:04:05+05",
    "2026-01-02T03:04:05+05:30:15",
    "2024-02-29",
    "2026-02-29",
    "2026-13-01",
    "2026-01-02T24:01",
    "2026-01-02T03:60",
    "2026-01-02T03:04:05+24:00",
    "2026-01-02T03:04:05 Z",
    " 2026-01-02",
    "2026-1-2",
    "2026-01-02T",
    "0001-01-01",
    "9999-12-31T23:59:59.999999",
    "yesterday",
    "",
)


def released(release: str) -> dict[str, Any]:
    path = DIRECTORY / f"potpie-{release}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _bases() -> dict[str, dict[str, Any]]:
    return {item["request_id"]: item for item in released("2.1.0")["requests"]}


def _field_decisions(bases: dict[str, dict[str, Any]]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for request_id, base in bases.items():
        if not request_id.endswith(":filled"):
            continue
        accepted: dict[str, list[str]] = {}
        for name in sorted(base["payload"]):
            accepted[name] = []
            for probe, value in PROBES.items():
                body = copy.deepcopy(base)
                body["payload"][name] = value
                outcome = decode_request(body, host_operations=True)
                if isinstance(outcome, Success):
                    accepted[name].append(probe)
                else:
                    # A wrong value is malformed; it is never "unsupported"
                    # unless an object brought unknown fields along.
                    assert outcome.error.code in {
                        "operation_payload_malformed",
                        "request_fields_unsupported",
                    }
        if accepted:
            found[base["operation"]] = accepted
    return found


def _datetime_decisions(base: dict[str, Any]) -> dict[str, str | None]:
    found = {}
    for text in DATETIMES:
        body = copy.deepcopy(base)
        body["payload"] = {"as_of": text}
        outcome = decode_request(body)
        found[text] = (
            encode_request(outcome.value)["payload"]["as_of"]
            if isinstance(outcome, Success)
            else None
        )
    return found


def _envelopes(bases: dict[str, dict[str, Any]]) -> dict[str, tuple[bool, Any]]:
    """Named ``(serves host operations, document)`` pairs."""

    found: dict[str, tuple[bool, Any]] = {}

    def add(name: str, base: str, *, host: bool = False, **changes: Any) -> None:
        body = copy.deepcopy(bases[base])
        for key, value in changes.items():
            if value is ...:
                body.pop(key, None)
            else:
                body[key] = value
        found[name] = (host, body)

    read, apply = "search:filled", "apply_preview:filled"
    found["not an object"] = (False, [])
    found["null document"] = (False, None)
    add("unknown envelope field", read, actor="someone-else")
    add("unknown operation", read, operation="search_everything")
    add("operation in another case", read, operation="SEARCH")
    add("unregistered extension", read, host=True, operation="ext.example.lookup")
    add("host operation on a local daemon", "host.pot_status:filled")
    add("host operation on a managed host", "host.pot_status:filled", host=True)
    for key in sorted(bases[apply]):
        add(f"missing {key}", apply, **{key: ...})
    for value in ("3", 3.0, True, None):
        add(f"protocol version {value!r}", read, protocol_version=value)
    add("another protocol version", read, protocol_version=2)
    for value in ("", "  ", 7, None):
        add(f"request id {value!r}", read, request_id=value)
        add(f"operation {value!r}", read, operation=value)
    for name, selector in {
        "explicit": {"kind": "explicit", "value": "pot-1"},
        "explicit without a value": {"kind": "explicit", "value": None},
        "explicit blank": {"kind": "explicit", "value": " "},
        "explicit number": {"kind": "explicit", "value": 7},
        "active": {"kind": "active", "value": None},
        "active with an empty value": {"kind": "active", "value": ""},
        "active with a value": {"kind": "active", "value": "pot-1"},
        "active without a value field": {"kind": "active"},
        "repository": {"kind": "repository", "value": "github.com/acme/api"},
        "repository without a value": {"kind": "repository", "value": None},
        "draft pot_id kind": {"kind": "pot_id", "value": "pot-1"},
        "extra field": {"kind": "active", "value": None, "org": "acme"},
        "string": "active",
        "null": None,
    }.items():
        add(f"selector {name}", read, selector=selector)
    for value in (None, [], "text"):
        add(f"payload {value!r}", read, payload=value)
    add("payload unknown field", read, payload={"query": "x", "limit": 5})
    add("payload unknown fields sorted", read, payload={"z": 1, "a": 2, "query": 3})
    actor = {"user_id": "u", "surface": "cli"}
    submit = "submit_event:filled"
    add("nested defaults left off", submit, payload={"actor": actor})
    add(
        "nested default sent",
        submit,
        payload={"actor": {**actor, "auth_method": "api_key"}},
    )
    add("nested unknown field", submit, payload={"actor": {**actor, "team": "x"}})
    add("nested missing field", submit, payload={"actor": {"user_id": "u"}})
    add("nested unknown literal", submit, payload={"actor": {**actor, "surface": "tv"}})
    add("every default sent", read, payload={"query": "", "max_items": 12, "scope": {}})
    add("free-form keys are not fields", read, payload={"scope": {"team": {"x": 1}}})
    intent = bases[apply]["destructive_intent"]
    add("intent null", apply, destructive_intent=None)
    add("intent on a read", read, destructive_intent=intent)
    for name, change in {
        "unconfirmed": {"confirmed": False},
        "confirmed as a number": {"confirmed": 1},
        "for another operation": {"operation": "repair"},
        "for another request": {"request_id": "other"},
        "with a blank request": {"request_id": ""},
        "with an extra field": {"scope": "all"},
        "with a bad selector": {"selector": {"kind": "all", "value": None}},
    }.items():
        add(f"intent {name}", apply, destructive_intent={**intent, **change})
    add("intent as a string", apply, destructive_intent="yes")
    add("ticket null", read, compatibility_ticket=None)
    add("ticket number", read, compatibility_ticket=7)
    handshake = bases["handshake"]["payload"]
    add("handshake with a ticket", "handshake", compatibility_ticket=None)
    add("handshake extra field", "handshake", payload={**handshake, "x": 1})
    add("handshake empty", "handshake", payload={})
    add("handshake zero", "handshake", payload={**handshake, "client_protocol_min": 0})
    add(
        "handshake reversed range",
        "handshake",
        payload={**handshake, "client_protocol_min": 4},
    )
    add(
        "handshake future range",
        "handshake",
        payload={**handshake, "client_protocol_max": 9},
    )
    add("status with a field", "status", payload={"x": 1})
    add("status without a ticket field", "status", compatibility_ticket=...)
    add("status with a selector", "status", selector={"kind": "active", "value": None})
    add("shutdown without a reason", "shutdown", payload={})
    add("shutdown with a blank reason", "shutdown", payload={"reason": ""})
    return found


def _decision(host: bool, document: Any) -> dict[str, Any]:
    outcome = decode_request(document, host_operations=host)
    if isinstance(outcome, Success):
        return {"request": json.loads(json.dumps(encode_request(outcome.value)))}
    error = outcome.error
    return {
        "error": {
            "category": error.category,
            "code": error.code,
            "message": error.message,
            "details": json.loads(json.dumps(dict(error.details))),
            "recommended_next_action": error.recommended_next_action,
            "retry_posture": error.retry_posture,
        }
    }


def current_decisions() -> dict[str, Any]:
    bases = _bases()
    return {
        "probes": PROBES,
        "fields": _field_decisions(bases),
        "datetimes": _datetime_decisions(bases["resolve:filled"]),
        "cases": {
            name: {"host_operations": host, "document": body, **_decision(host, body)}
            for name, (host, body) in _envelopes(bases).items()
        },
    }


def render(document: Any) -> str:
    return json.dumps(document, indent=1, sort_keys=True) + "\n"


def test_the_record_matches_the_reference_decoder() -> None:
    assert DECISIONS.read_text(encoding="utf-8") == render(current_decisions()), (
        "the reference decodes requests differently; if that is deliberate, run "
        "uv run python -m tests.contracts.test_protocol_reference"
    )


@pytest.mark.parametrize("release", RELEASES)
def test_requests_from_released_clients_still_decode(release: str) -> None:
    for request in released(release)["requests"]:
        outcome = decode_request(request, host_operations=True)
        assert isinstance(outcome, Success), (request["request_id"], outcome)


if __name__ == "__main__":
    DECISIONS.write_text(render(current_decisions()), encoding="utf-8")
