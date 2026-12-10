"""The repository a local caller says it is working in: internal.

A local CLI sends it on each operation request; selection and authorization
run in the same task, so the local authorizer can record it as the source of
what the request writes. Hosts that do not trust their callers (a managed
host) ignore it.
"""

from __future__ import annotations

from contextvars import ContextVar

REQUESTED_REPOSITORY: ContextVar[str | None] = ContextVar(
    "potpie_requested_repository", default=None
)
