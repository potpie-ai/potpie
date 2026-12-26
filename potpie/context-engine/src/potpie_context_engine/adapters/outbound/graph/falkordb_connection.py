"""Select the transaction client for both FalkorDB driver shapes, and batch reads."""

import random
import time
from typing import Any

from potpie_context_engine.core.errors import GraphWriteContention

_MISSING = object()

# How often a WATCH bracket is retried while other writers keep changing its
# pot, and the longest random pause between two attempts.
WATCH_ATTEMPTS = 32
WATCH_BACKOFF_CAP_SECONDS = 0.25


def watch_backoff(attempt: int) -> None:
    """Sleep a random, growing time so competing writers stop colliding."""
    time.sleep(random.uniform(0, min(WATCH_BACKOFF_CAP_SECONDS, 0.001 * 2**attempt)))


def watch_contention(operation: str) -> GraphWriteContention:
    return GraphWriteContention(
        f"{operation} lost {WATCH_ATTEMPTS} consecutive races with concurrent "
        "writes to its pot"
    )


def watch_attempts(operation: str):
    """Yield one turn per WATCH bracket; raise once every turn lost its race.

    Callers ``continue`` on ``WatchError`` and ``return`` on success.
    """
    for attempt in range(WATCH_ATTEMPTS):
        if attempt:
            watch_backoff(attempt - 1)
        yield attempt
    raise watch_contention(operation)


def transaction_client(graph):
    client = graph.client
    # Server Graph.client is FalkorDB(connection=Redis); Lite Graph.client
    # may already be Redis, whose optional connection attribute is None.
    connection = getattr(client, "connection", None)
    return client if connection is None else connection


class WatchedReads:
    """Reads made while a write holds its WATCH, several per round trip.

    Stands in for the watching pipeline wherever a read takes one. The reads
    travel on their own connection, and the WATCH still covers them: it fails
    the write's EXEC on any change to the graph since the WATCH, whichever
    connection read in between.
    """

    def __init__(self, graph) -> None:
        self._graph = graph
        self._client = transaction_client(graph)
        self._ready: dict[str, Any] = {}

    def prefetch(self, requests) -> None:
        """Send the ``(query, params)`` reads later steps will make, together.

        ``None`` entries are skipped, as are reads already waiting. A failed
        read raises when the step that asked for it reads it.
        """
        graph = self._graph
        texts = dict.fromkeys(
            graph._build_params_header(params) + query
            for query, params in (request for request in requests if request)
        )
        texts = [text for text in texts if text not in self._ready]
        if not texts:
            return
        batch = self._client.pipeline(transaction=False)
        for text in texts:
            batch.execute_command("GRAPH.RO_QUERY", graph.name, text, "--compact")
        self._ready.update(zip(texts, batch.execute(raise_on_error=False)))

    def execute_command(self, *args):
        response = self._ready.pop(args[2], _MISSING) if len(args) > 2 else _MISSING
        if response is _MISSING:
            return self._client.execute_command(*args)
        if isinstance(response, Exception):
            raise response
        return response


def prefetch(pipe, requests) -> None:
    """Batch ``requests`` when ``pipe`` can; other pipes read one at a time."""
    if isinstance(pipe, WatchedReads):
        pipe.prefetch(requests)
