"""What ``resolve``, ``search`` and ``record`` report once they have answered.

One place for both ways these commands run, so the events a result produces
do not depend on which one produced it.
"""

from __future__ import annotations

from typing import Literal

from .onboarding_events import capture_context_result_returned
from .usage_events import capture_usage_command_succeeded


def capture_context_result(
    *,
    command: Literal["resolve", "search"],
    item_count: int,
    confidence: str,
) -> None:
    capture_context_result_returned(
        command=command,
        item_count=item_count,
        confidence=confidence,
    )
    capture_usage_command_succeeded(
        command=command,
        result_kind="context_result",
        item_count=item_count,
    )


def capture_record_succeeded(*, item_count: int) -> None:
    """An accepted write; a refused one is not a success and reports nothing."""
    capture_usage_command_succeeded(
        command="record",
        result_kind="record_result",
        item_count=item_count,
    )


__all__ = ["capture_context_result", "capture_record_succeeded"]
