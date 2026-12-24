"""What a call returns."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeVar, Union

Value = TypeVar("Value")


@dataclass(frozen=True)
class Error:
    """Why an operation failed.

    With ``retry_posture == "unknown"``, a change may have happened. Look before
    you run the operation again.
    """

    code: str
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)
    recommended_next_action: str | None = None
    retry_posture: str = "not_applicable"
    category: str = "protocol_transport"


@dataclass(frozen=True)
class Success(Generic[Value]):
    value: Value
    ok: Literal[True] = True


@dataclass(frozen=True)
class Failure:
    error: Error
    ok: Literal[False] = False


Outcome = Union[Success[Value], Failure]
