"""Flat-file ``StateStorePort`` — the local-profile no-op.

The local profile keeps control-plane state as flat JSON (see
``local_pot_store.py``), so there is no relational store to provision: the step
reports ``skipped``. Data migrations live in ``potpie.setup.data_migrations``.
"""

from __future__ import annotations

from dataclasses import dataclass

from potpie_context_engine.core.lifecycle import SKIPPED, StepResult


@dataclass(slots=True)
class FlatFileStateStore:
    """No relational store on the flat-file profile → ``state_store.provision`` is skipped."""

    def provision(self) -> StepResult:
        return StepResult(
            step="state_store.provision",
            state=SKIPPED,
            detail="flat-file profile: no relational state store to provision",
        )


__all__ = ["FlatFileStateStore"]
