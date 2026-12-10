"""Internal access checks and replay errors, alongside the public event contract."""

import json
from typing import Literal
from uuid import UUID, uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from event_ledger.wire import (
    Envelope as Envelope,
    redact_revocation as redact_revocation,
)


class CursorExpired(Exception):
    def __init__(self, floor):
        self.floor = floor
        super().__init__("requested history has expired")


class ReplayGap(RuntimeError):
    """The retained event positions cannot satisfy a cursor read."""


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
