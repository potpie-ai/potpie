"""Versioned wire contract shared by ingress, queue workers and feed readers."""

import json
from datetime import UTC, datetime
from typing import Literal
from uuid import UUID, uuid4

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


class GitHubAccessCommand(BaseModel):
    """Internal GitHub recovery command. Only provider envelopes appear in the public feed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feed_id: str = Field(min_length=1)
    account_id: str = Field(pattern=r"^github:[1-9][0-9]*$")
    source_id: str = Field(pattern=r"^github:[1-9][0-9]*$")
    check_id: UUID

    @property
    def start_receipt_id(self):
        return json.dumps(
            ["ledger.github-access-start", str(self.check_id)], separators=(",", ":")
        )

    @property
    def event_id(self):
        return json.dumps(
            ["ledger.github-access", str(self.check_id)], separators=(",", ":")
        )


class AccessCheck(GitHubAccessCommand):
    """Previously queued v1 decisions retain their original version guard."""

    transport: Literal["github-access-v1"] = "github-access-v1"
    check_id: UUID = Field(default_factory=uuid4)
    grant_version: int = Field(ge=1, strict=True)
    allowed: bool = Field(strict=True)


class AccessCheckStart(GitHubAccessCommand):
    transport: Literal["github-access-start-v2"] = "github-access-start-v2"
    accept_from: AwareDatetime | None

    @property
    def event_id(self):
        return self.start_receipt_id


class AccessCheckResult(GitHubAccessCommand):
    transport: Literal["github-access-result-v2"] = "github-access-result-v2"
    allowed: bool = Field(strict=True)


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
