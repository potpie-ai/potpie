"""Event submission and batching round-trip through a REAL Postgres.

A throwaway database is created inside the configured Postgres instance (see
``conftest.pg_test_db``), the context-engine schema is built, and it is
dropped on teardown. Skips when Postgres is unavailable.
"""

from __future__ import annotations

import pytest

from potpie_context_engine.domain.ingestion_event_models import (
    IngestionSubmissionRequest,
)
from potpie_context_engine.domain.ingestion_kinds import (
    INGESTION_KIND_AGENT_RECONCILIATION,
)

pytestmark = pytest.mark.integration


_DEPLOY_EVENT = IngestionSubmissionRequest(
    pot_id="",  # filled per test
    ingestion_kind=INGESTION_KIND_AGENT_RECONCILIATION,
    source_channel="webhook",
    source_system="deploy",
    event_type="deployment",
    action="succeeded",
    payload={
        "service": "auth-svc",
        "environment": "prod",
        "version": "v2.3.1",
        "status": "succeeded",
        "summary": "Deployed service auth-svc version v2.3.1 to the prod environment.",
    },
    source_id="deploy-evt-1",
    repo_name="acme/platform",
)


def _request_for(pot_id: str) -> IngestionSubmissionRequest:
    from dataclasses import replace

    return replace(_DEPLOY_EVENT, pot_id=pot_id)


def _submit(container, sessionmaker, request) -> str:
    """Submit an event (async/debounced) and commit; return the event id."""
    session = sessionmaker()
    try:
        receipt = container.ingestion_submission(session).submit(request, sync=False)
        session.commit()
        return receipt.event_id
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Postgres round-trip (real DB, no LLM)
# ---------------------------------------------------------------------------


def test_postgres_pipeline_event_submission_persists_and_batches(
    db_container, pg_test_db, pot_id
) -> None:
    event_id = _submit(db_container, pg_test_db.sessionmaker, _request_for(pot_id))
    assert event_id

    session = pg_test_db.sessionmaker()
    try:
        batch_repo = db_container.batch_repository(session)
        batch_id = batch_repo.get_latest_batch_id_for_event(event_id)
        assert batch_id, "submitted event was not added to a batch"
        refs = batch_repo.list_events_for_batch(batch_id)
        assert event_id in {r.event_id for r in refs}
    finally:
        session.close()


def test_postgres_pipeline_open_batch_tracked_per_pot(
    db_container, pg_test_db, pot_id
) -> None:
    _submit(db_container, pg_test_db.sessionmaker, _request_for(pot_id))
    session = pg_test_db.sessionmaker()
    try:
        batch_repo = db_container.batch_repository(session)
        assert batch_repo.get_open_batch_id_for_pot(pot_id) is not None
    finally:
        session.close()
