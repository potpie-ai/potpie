"""Select the transaction client for both FalkorDB driver shapes."""

import random
import time

from potpie_context_engine.core.errors import GraphWriteContention

# Every pot shares one graph key, so a write to any pot invalidates another
# pot's WATCH bracket. Bound the retries and spread competing writers out.
WATCH_ATTEMPTS = 25
_BACKOFF_BASE_SECONDS = 0.005
_BACKOFF_CAP_SECONDS = 0.25


def transaction_client(graph):
    client = graph.client
    # Server Graph.client is FalkorDB(connection=Redis); Lite Graph.client
    # may already be Redis, whose optional connection attribute is None.
    connection = getattr(client, "connection", None)
    return client if connection is None else connection


def watch_attempts(operation: str, attempts: int = WATCH_ATTEMPTS):
    """Yield one turn per WATCH bracket; raise once every turn lost its race.

    Callers ``continue`` on ``WatchError`` and ``return`` on success.
    """
    for attempt in range(attempts):
        if attempt:
            delay = min(_BACKOFF_CAP_SECONDS, _BACKOFF_BASE_SECONDS * 2**attempt)
            time.sleep(random.uniform(0, delay))
        yield attempt
    raise GraphWriteContention(
        f"{operation} lost {attempts} consecutive races with concurrent graph writes"
    )
