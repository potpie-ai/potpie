"""Persist one SQS delivery. The ECS dispatcher and standalone Lambda share this code."""

import atexit
from functools import lru_cache
import json
import logging
import os
from pathlib import Path
import tempfile
from threading import Lock

from event_ledger.envelope import GitHubAccessCommand
from event_ledger.transport import aws_client, overflow_bucket, stream_group, unpack
from event_ledger.store import Binding, Store, connection_pool

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def runtime_dsn():
    if dsn := os.environ.get("DATABASE_URL"):
        return dsn
    if secret := os.environ.get("DATABASE_SECRET_ARN"):
        from event_ledger.managed import database_dsn

        return database_dsn(secret)
    client = aws_client("secretsmanager")
    dsn_arn, ca_arn = (
        os.environ["LEDGER_DB_SECRET_ARN"],
        os.environ["LEDGER_CA_SECRET_ARN"],
    )
    secret = client.get_secret_value(SecretId=dsn_arn)["SecretString"]
    ca_secret = (
        secret
        if ca_arn == dsn_arn
        else client.get_secret_value(SecretId=ca_arn)["SecretString"]
    )

    def field(raw, name):
        return json.loads(raw)[name] if raw.lstrip().startswith("{") else raw

    # Reuse the existing ECS database secret and RDS CA. Each execution environment has private /tmp.
    with tempfile.NamedTemporaryFile(mode="w", dir="/tmp", delete=False) as ca:
        ca.write(field(ca_secret, "ca"))
    target = Path(tempfile.gettempdir()) / "event-ledger-rds-ca.pem"
    Path(ca.name).replace(target)
    os.environ["PGSSLROOTCERT"] = str(target)
    return field(secret, "dsn")


_pool_lock = Lock()
_writer_pool = None


@atexit.register
def close_writer_pool():
    if _writer_pool is not None:
        _writer_pool.close()


def writer_pool(dsn):
    global _writer_pool
    with _pool_lock:
        if _writer_pool is None or _writer_pool.conninfo != dsn:
            if _writer_pool is not None:
                _writer_pool.close()
            _writer_pool = connection_pool(dsn)
        return _writer_pool


def persist(envelope):
    import psycopg

    try:
        binding = Binding(envelope.feed_id, envelope.account_id, envelope.source_id)
        dsn = runtime_dsn()
        store = Store(dsn, binding, pool=writer_pool(dsn))
        if isinstance(envelope, GitHubAccessCommand):
            store.apply_access_check(envelope)
        else:
            store.append_delivery(envelope)
    except psycopg.OperationalError:
        runtime_dsn.cache_clear()
        raise


@lru_cache(maxsize=1)
def overflow_client():
    return aws_client("s3")


def write_message(body, group):
    bucket = overflow_bucket()
    item = unpack(body, bucket=bucket, s3=overflow_client() if bucket else None)
    if stream_group(item) != group:
        raise ValueError("message group does not match ledger stream")
    persist(item)


def handler(event, context):
    failures = []
    blocked = set()
    for record in event["Records"]:
        group = record["attributes"]["MessageGroupId"]
        if group in blocked:
            failures.append({"itemIdentifier": record["messageId"]})
            continue
        try:
            write_message(record["body"], group)
        except Exception as exc:
            blocked.add(group)
            logger.warning(
                "ledger_dispatch_failed error=%s message=%s group=%s",
                type(exc).__name__,
                record["messageId"],
                group,
            )
            failures.append({"itemIdentifier": record["messageId"]})
    return {"batchItemFailures": failures}
