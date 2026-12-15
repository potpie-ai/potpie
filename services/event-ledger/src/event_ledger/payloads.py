"""Authenticated encryption of stored feed records, independent of providers and transport."""

import base64
from functools import lru_cache
import json
import os

from cryptography.hazmat.primitives.ciphers.aead import AESGCM


class PayloadKeys:
    def __init__(self, config):
        self.active = config["active"]
        self.keys = {}
        for name, encoded in config["keys"].items():
            material = base64.b64decode(encoded, validate=True)
            if not name or len(material) != 32:
                raise ValueError("invalid ledger payload key")
            self.keys[name] = AESGCM(material)
        if self.active not in self.keys:
            raise ValueError("missing active ledger payload key")

    @staticmethod
    def _context(identity, key_id):
        return json.dumps(
            ["event-ledger/record/v1", *identity, key_id], separators=(",", ":")
        ).encode()

    def seal(self, record, identity):
        nonce = os.urandom(12)
        body = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode()
        ciphertext = self.keys[self.active].encrypt(
            nonce, body, self._context(identity, self.active)
        )
        return self.active, nonce + ciphertext

    def open(self, key_id, ciphertext, identity):
        key = self.keys.get(key_id)
        if key is None:
            raise RuntimeError("ledger payload key is unavailable")
        sealed = bytes(ciphertext)
        return json.loads(
            key.decrypt(sealed[:12], sealed[12:], self._context(identity, key_id))
        )


@lru_cache(maxsize=1)
def payload_keys():
    if config := os.environ.get("LEDGER_PAYLOAD_KEYRING"):
        return PayloadKeys(json.loads(config))
    from event_ledger.managed import secret_json

    return PayloadKeys(secret_json(os.environ["LEDGER_PAYLOAD_KEYRING_ARN"]))
