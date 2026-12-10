"""A daemon-owned follower for a configured pot and its authorized ledger stream."""

import asyncio
from contextlib import closing, suppress
import logging
import os
import random
import re

import httpx

from potpie.runtime.ledger_follow import (
    legacy_route,
    page_request,
    restart_request,
    open_journal,
    publish_page,
    stream_directory,
    stream_path,
)
from potpie.runtime.ledger_publish import MergePublisher
from potpie.runtime.ownership import RuntimeOwnershipLock

logger = logging.getLogger(__name__)


class DaemonLedgerSync:
    def __init__(self, home, engine_for_pot):
        self.home = home
        self.engine_for_pot = engine_for_pot
        self.task = None
        self.stopping = asyncio.Event()

    def start(self):
        pot = os.getenv("LEDGER_POT_ID", "").strip()
        source = os.getenv("LEDGER_SOURCE", "").strip()
        if not (pot or source):
            return
        endpoint = os.getenv("POTPIE_LEDGER_URL", "").strip().rstrip("/")
        token = os.getenv("POTPIE_LEDGER_TOKEN", "").strip()
        if (
            not pot
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,255}", source)
            or not endpoint
            or not token
        ):
            logger.warning(
                "Ledger sync needs LEDGER_POT_ID, LEDGER_SOURCE, POTPIE_LEDGER_URL and POTPIE_LEDGER_TOKEN"
            )
            return
        feed_id = os.getenv("POTPIE_LEDGER_FEED_ID", "").strip() or pot
        try:
            directory = stream_directory(
                self.home, endpoint, pot, source, feed_id=feed_id
            )
        except ValueError as exc:
            logger.warning("Ledger sync configuration rejected: %s", exc)
            return
        self.task = asyncio.create_task(
            self._run(directory, endpoint, pot, feed_id, source, token)
        )

    async def stop(self):
        self.stopping.set()
        if self.task:
            self.task.cancel()
            with suppress(asyncio.CancelledError):
                await self.task

    async def _run(self, directory, endpoint, pot, feed_id, source, token):
        lock = RuntimeOwnershipLock(directory / "follow.lock")
        loop = asyncio.get_running_loop()

        def run_operation(awaitable):
            return asyncio.run_coroutine_threadsafe(awaitable, loop).result()

        try:
            while not lock.acquire().ok:
                await asyncio.sleep(30)
            path = directory / "work.sqlite3"
            publisher = MergePublisher(self.engine_for_pot(pot), pot, run_operation)

            def apply(page, cursor):
                with closing(open_journal(path)) as writer:
                    return publish_page(
                        writer,
                        page,
                        cursor,
                        source,
                        publisher.propose,
                        publisher.verify,
                        stopping=self.stopping.is_set,
                        feed_id=feed_id,
                    )

            async with httpx.AsyncClient(
                base_url=endpoint + "/",
                headers={"Authorization": "Bearer " + token},
                timeout=15,
                follow_redirects=False,
            ) as http:
                with closing(open_journal(path)) as reader:
                    await self._follow(
                        http, stream_path(feed_id, source) + "/events", reader, apply
                    )
        except Exception as exc:
            logger.error(
                "Ledger sync stopped (%s). Check the stream configuration and journal.",
                type(exc).__name__,
            )
        finally:
            lock.release()

    async def _follow(self, http, route, reader, apply):
        retry_seconds = 30
        idle_seconds = 30
        while True:
            try:
                params = page_request(reader)
                cursor = params["after"]
                response = await http.get(route, params=params)
                page_route = route
                if response.status_code == 404:
                    page_route = legacy_route(route)
                    response = await http.get(page_route, params=params)
                if restart := restart_request(response, params):
                    response = await http.get(page_route, params=restart)
                response.raise_for_status()
                page = response.json()
                batch = asyncio.create_task(asyncio.to_thread(apply, page, cursor))
                try:
                    _, more = await asyncio.shield(batch)
                except asyncio.CancelledError:
                    # Let an in-flight graph commit finish before releasing the pot and lock.
                    with suppress(Exception):
                        await batch
                    raise
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status == 410:
                    logger.warning(
                        "Ledger history expired before the saved cursor. Inspect earliest_cursor and reconcile the missing interval before restarting."
                    )
                    return
                if status in {401, 403}:
                    logger.warning(
                        "Ledger sync paused on HTTP %d. Restore access and restart the daemon.",
                        status,
                    )
                    return
                logger.warning(
                    "Ledger sync received HTTP %d. Retrying the saved cursor.", status
                )
            except Exception as exc:
                # Journal entries without a verified receipt stay pending for the next pass.
                logger.warning(
                    "Ledger sync could not finish its page (%s). Retrying.",
                    type(exc).__name__,
                )
            else:
                retry_seconds = 30
                if page["events"] or more:
                    idle_seconds = 30
                if not more:
                    await asyncio.sleep(random.uniform(0.9, 1.0) * idle_seconds)  # noqa: S311
                    idle_seconds = min(300, idle_seconds * 2)
                continue
            await asyncio.sleep(retry_seconds)
            retry_seconds = min(300, retry_seconds * 2)
