import base64
import json
import secrets

import pytest


@pytest.fixture
def ledger_keyring(monkeypatch):
    from event_ledger.payloads import payload_keys

    config = {
        "active": "first",
        "keys": {"first": base64.b64encode(secrets.token_bytes(32)).decode()},
    }
    monkeypatch.setenv("LEDGER_PAYLOAD_KEYRING", json.dumps(config))
    payload_keys.cache_clear()
    yield config
    payload_keys.cache_clear()
