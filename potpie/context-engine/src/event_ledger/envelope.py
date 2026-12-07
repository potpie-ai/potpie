"""Versioned wire contract shared by ingress, queue workers and feed readers."""

import json
from datetime import UTC, datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator


class CursorExpired(Exception):
    def __init__(self, floor):
        self.floor = floor
        super().__init__("requested history has expired")


class ReplayGap(RuntimeError):
    """The retained event positions cannot satisfy a cursor read."""


def redact_revocation(record):
    """Revoking a stream requires only its routing and delivery metadata."""
    if (
        isinstance(record, dict)
        and record.get("access") == "revoke"
        and "raw_payload" in record
    ):
        return {**record, "raw_payload": "{}"}
    return record


class Envelope(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    _redact_revocation = model_validator(mode="before")(redact_revocation)

    schema_version: Literal[1] = 1
    feed_id: str = Field(min_length=1)
    account_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    delivery_id: str = Field(min_length=1)
    event_type: str = Field(min_length=1)
    received_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    raw_payload: str
    access: Literal["event", "revoke"] = "event"

    @property
    def event_id(self):
        # Unambiguous even for provider IDs containing punctuation.
        return json.dumps([self.provider, self.delivery_id], separators=(",", ":"))

    def feed_record(self):
        return {**self.model_dump(mode="json"), "event_id": self.event_id}
