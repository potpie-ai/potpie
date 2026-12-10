"""Shared fixtures for the end-to-end integration tests.

These fixtures are **opt-in**; only the e2e tests that request them use them.
The ingestion server runs on its default backend, FalkorDB, in embedded Lite
mode, so the only live service is the Postgres instance behind
``pg_test_db``, which skips when it is missing.
"""

from __future__ import annotations

import os
import socket
import uuid
from pathlib import Path
from urllib.parse import urlparse

import pytest


def _find_dotenv() -> Path | None:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / ".env"
        if candidate.is_file():
            return candidate
    return None


def _parse_dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            out[key] = value
    return out


@pytest.fixture()
def settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    pytest.importorskip("redislite.falkordb_client")
    for name in (
        "GRAPH_DB_BACKEND",
        "CONTEXT_ENGINE_FALKORDB_URL",
        "FALKORDB_URL",
        "CONTEXT_ENGINE_FALKORDB_MODE",
        "FALKORDB_MODE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CONTEXT_GRAPH_ENABLED", "1")
    monkeypatch.setenv("CONTEXT_ENGINE_EMBEDDER", "none")
    monkeypatch.setenv("CONTEXT_ENGINE_FALKORDB_LITE_PATH", str(tmp_path / "graph.db"))
    from potpie_context_engine.adapters.outbound.settings_env import (
        EnvContextEngineSettings,
    )

    return EnvContextEngineSettings()


@pytest.fixture()
def pot_id() -> str:
    """A unique pot id per test, so live data never collides across tests."""
    return f"e2e_{uuid.uuid4().hex[:12]}"


@pytest.fixture()
def repo_name() -> str:
    return "acme/platform"


@pytest.fixture()
def container(settings, pot_id, repo_name):
    """A fully-wired container on the default graph backend, no LLM / DB / Redis.

    The pot resolves to a single GitHub repo via ``ExplicitPotResolution``.
    """
    from potpie_context_engine.bootstrap.ingestion_server import build_ingestion_server
    from potpie_context_engine.bootstrap.http_projects import ExplicitPotResolution

    c = build_ingestion_server(
        settings=settings,
        pots=ExplicitPotResolution({pot_id: repo_name}),
    )
    yield c
    from potpie_context_engine.adapters.outbound.graph.falkordb_writer import (
        shutdown_embedded_servers,
    )

    shutdown_embedded_servers()


# ---------------------------------------------------------------------------
# Real Postgres test database (created inside the configured instance)
# ---------------------------------------------------------------------------

_DOTENV: dict[str, str] | None = None


def _dotenv() -> dict[str, str]:
    global _DOTENV
    if _DOTENV is None:
        path = _find_dotenv()
        _DOTENV = _parse_dotenv(path) if path else {}
    return _DOTENV


def _env_or_dotenv(*keys: str) -> str | None:
    d = _dotenv()
    for key in keys:
        value = os.environ.get(key) or d.get(key)
        if value:
            return value
    return None


def _pg_url_with_available_driver(url: str) -> str:
    """Pin the SQLAlchemy driver to one that's actually installed.

    The configured URL often uses the bare ``postgresql://`` scheme, which
    SQLAlchemy maps to psycopg2; many environments now ship psycopg v3 only.
    Rewrite to ``postgresql+psycopg://`` when psycopg2 is missing but psycopg
    is present so the DB fixture runs on either driver instead of erroring at
    ``create_engine``.
    """
    from urllib.parse import urlunparse

    parsed = urlparse(url)
    if parsed.scheme in ("postgresql", "postgres"):
        try:
            import psycopg2  # noqa: F401
        except ModuleNotFoundError:
            try:
                import psycopg  # noqa: F401

                parsed = parsed._replace(scheme="postgresql+psycopg")
            except ModuleNotFoundError:
                pass
    return urlunparse(parsed)


class _TestDB:
    def __init__(self, url: str, sessionmaker, engine) -> None:
        self.url = url
        self.sessionmaker = sessionmaker
        self.engine = engine


@pytest.fixture(scope="session")
def pg_test_db():
    """Create a throwaway database in the configured Postgres instance.

    Same instance as ``POSTGRES_SERVER`` (or ``DATABASE_URL``), a brand-new
    database so tests never touch the app database. Schema is built from the
    context-engine ORM ``Base``; the database is dropped on teardown.
    """
    from urllib.parse import urlunparse

    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker

    admin_url = _env_or_dotenv("DATABASE_URL", "POSTGRES_SERVER", "POSTGRES_URL")
    if not admin_url:
        pytest.skip("Postgres not configured (POSTGRES_SERVER / DATABASE_URL)")

    admin_url = _pg_url_with_available_driver(admin_url)
    parsed = urlparse(admin_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 5432
    try:
        with socket.create_connection((host, port), timeout=2):
            pass
    except OSError:
        pytest.skip(f"Postgres not reachable at {host}:{port}")

    test_db = f"ctx_e2e_{uuid.uuid4().hex[:12]}"
    maintenance_url = urlunparse(parsed._replace(path="/postgres"))
    test_url = urlunparse(parsed._replace(path=f"/{test_db}"))

    admin = create_engine(maintenance_url, isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{test_db}"'))

    engine = create_engine(test_url, pool_pre_ping=True)
    from potpie_context_engine.adapters.outbound.postgres.models import Base

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    yield _TestDB(url=test_url, sessionmaker=factory, engine=engine)

    engine.dispose()
    with admin.connect() as conn:
        conn.execute(
            text(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = :db AND pid <> pg_backend_pid()"
            ),
            {"db": test_db},
        )
        conn.execute(text(f'DROP DATABASE IF EXISTS "{test_db}"'))
    admin.dispose()


@pytest.fixture()
def db_container(settings, pg_test_db, pot_id, repo_name):
    """Container with a real (constructed-but-not-invoked) agent + real Postgres.

    Lets the Postgres round-trip tests admit ``agent_reconciliation`` events
    (which require an agent to be *present*) without making any LLM calls, so
    they run even when no API key is configured.
    """
    from potpie_context_engine.bootstrap.ingestion_server import build_ingestion_server
    from potpie_context_engine.bootstrap.http_projects import ExplicitPotResolution
    from potpie_context_engine.domain.ports.context_graph_job_queue import (
        NoOpContextGraphJobQueue,
    )
    from potpie_context_engine.adapters.outbound.reconciliation.pydantic_deep_agent import (
        PydanticDeepReconciliationAgent,
    )

    c = build_ingestion_server(
        settings=settings,
        pots=ExplicitPotResolution({pot_id: repo_name}),
        reconciliation_agent=PydanticDeepReconciliationAgent(),
        jobs=NoOpContextGraphJobQueue(),
    )
    yield c
    from potpie_context_engine.adapters.outbound.graph.falkordb_writer import (
        shutdown_embedded_servers,
    )

    shutdown_embedded_servers()
