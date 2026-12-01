"""Supervised ledger collector. Each lease covers one provider page."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta

import httpx
import psycopg

from potpie_context_engine.ledger_service.github import (
    GitHubCollector,
    RateLimit,
    WithdrawnGrant,
)
from potpie_context_engine.ledger_service.store import Store

logger = logging.getLogger(__name__)


async def collect_once(store: Store, provider: GitHubCollector) -> bool:
    job = await asyncio.to_thread(store.claim_scan)
    if job is None:
        return False
    retry = datetime.now(UTC) + timedelta(
        seconds=min(3600, 30 * 2 ** min(job.failures, 7))
    )
    try:
        page = await provider.fetch_page(job)
    except RateLimit as failure:
        await asyncio.to_thread(
            store.fail_scan, job, "rate_limited", failure.until, shared=True
        )
    except WithdrawnGrant:
        await asyncio.to_thread(
            store.fail_scan, job, "access_withdrawn", retry, withdrawn=True
        )
    except httpx.HTTPStatusError as failure:
        await asyncio.to_thread(
            store.fail_scan, job, f"provider_http_{failure.response.status_code}", retry
        )
    except httpx.TransportError:
        await asyncio.to_thread(store.fail_scan, job, "provider_unreachable", retry)
    except (KeyError, TypeError, ValueError):
        await asyncio.to_thread(store.fail_scan, job, "invalid_provider_data", retry)
    else:
        await asyncio.to_thread(store.finish_scan, job, page.events, more=page.more)
    return True


async def run(store, binding, app_id, private_key):
    async with httpx.AsyncClient(
        base_url="https://api.github.com",
        timeout=15,
        follow_redirects=False,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "Potpie-Event-Ledger",
        },
    ) as http:
        provider = GitHubCollector(http, binding, app_id, private_key)
        while True:
            try:
                busy = await collect_once(store, provider)
            except psycopg.OperationalError:
                logger.warning("Collector database temporarily unavailable")
                busy = False
            await asyncio.sleep(1 if busy else 15)
