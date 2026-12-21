"""Transport-neutral outcomes matching ``potpie_context_engine.outcomes``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Generic, Literal, Mapping, TypeAlias, TypeVar

RetryPosture = Literal["safe", "unsafe", "unknown", "not_applicable"]


@dataclass(frozen=True, slots=True)
class DomainError:
    code: str
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)
    recommended_next_action: str | None = None
    retry_posture: RetryPosture = "not_applicable"
    category: Literal["domain"] = "domain"


@dataclass(frozen=True, slots=True)
class DependencyError:
    code: str
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)
    recommended_next_action: str | None = None
    retry_posture: RetryPosture = "unknown"
    category: Literal["dependency"] = "dependency"


@dataclass(frozen=True, slots=True)
class EngineLifecycleError:
    code: str
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)
    recommended_next_action: str | None = None
    retry_posture: RetryPosture = "not_applicable"
    category: Literal["engine_lifecycle"] = "engine_lifecycle"


EngineError: TypeAlias = DomainError | DependencyError | EngineLifecycleError

T = TypeVar("T")
E = TypeVar("E")


@dataclass(frozen=True, slots=True)
class Success(Generic[T]):
    value: T
    ok: Literal[True] = True


@dataclass(frozen=True, slots=True)
class Failure(Generic[E]):
    error: E
    ok: Literal[False] = False


Outcome: TypeAlias = Success[T] | Failure[EngineError]


def decode_error(raw: Mapping[str, Any]) -> EngineError:
    category = str(raw.get("category", "domain"))
    code = str(raw.get("code", "unknown_error"))
    message = str(raw.get("message", ""))
    details = dict(raw.get("details") or {})
    next_action = raw.get("recommended_next_action")
    retry_posture = raw.get("retry_posture") or "not_applicable"
    if category == "engine_lifecycle":
        return EngineLifecycleError(
            code=code,
            message=message,
            details=details,
            recommended_next_action=next_action,
            retry_posture=retry_posture,
        )
    if category == "dependency":
        return DependencyError(
            code=code,
            message=message,
            details=details,
            recommended_next_action=next_action,
            retry_posture=retry_posture,
        )
    return DomainError(
        code=code,
        message=message,
        details=details,
        recommended_next_action=next_action,
        retry_posture=retry_posture,
    )


__all__ = [
    "DependencyError",
    "DomainError",
    "EngineError",
    "EngineLifecycleError",
    "Failure",
    "Outcome",
    "RetryPosture",
    "Success",
    "decode_error",
]
