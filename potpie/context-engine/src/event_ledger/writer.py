"""Persist one SQS delivery. The ECS dispatcher and standalone Lambda share this code."""

from functools import lru_cache
import json
import logging
import os
from pathlib import Path
import tempfile

from event_ledger.transport import aws_client, overflow_bucket, unpack
from event_ledger.store import Binding, Store

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def runtime_dsn():
    if dsn := os.environ.get("DATABASE_URL"):
        return dsn
    if secret := os.environ.get("DATABASE_SECRET_ARN"):
        from event_ledger.managed import database_dsn

        return database_dsn(secret)
    import boto3
    from botocore.config import Config

    client = boto3.client(
        "secretsmanager",
        config=Config(
            connect_timeout=2,
            read_timeout=3,
            retries={"total_max_attempts": 2, "mode": "standard"},
        ),
    )
    config = json.loads(
        client.get_secret_value(SecretId=os.environ["LEDGER_DB_SECRET_ARN"])[
            "SecretString"
        ]
    )
    ca_arn = os.environ["LEDGER_CA_SECRET_ARN"]
    ca_config = (
        config
        if ca_arn == os.environ["LEDGER_DB_SECRET_ARN"]
        else json.loads(client.get_secret_value(SecretId=ca_arn)["SecretString"])
    )
    # Reuse the existing ECS database secret and RDS CA. Each execution environment has private /tmp.
    with tempfile.NamedTemporaryFile(mode="w", dir="/tmp", delete=False) as ca:
        ca.write(ca_config["ca"])
    target = Path(tempfile.gettempdir()) / "event-ledger-rds-ca.pem"
    Path(ca.name).replace(target)
    os.environ["PGSSLROOTCERT"] = str(target)
    return config["dsn"]


def persist(envelope):
    import psycopg

    try:
        binding = Binding(envelope.feed_id, envelope.account_id, envelope.source_id)
        Store(runtime_dsn(), binding).append_delivery(envelope)
    except psycopg.OperationalError:
        runtime_dsn.cache_clear()
        raise


@lru_cache(maxsize=1)
def overflow_client():
    return aws_client("s3")


def write_message(body):
    bucket = overflow_bucket()
    persist(unpack(body, bucket=bucket, s3=overflow_client() if bucket else None))


def handler(event, context):
    failures = []
    for record in event["Records"]:
        try:
            write_message(record["body"])
        except Exception as exc:
            logger.warning(
                "Ledger write failed (%s), message %s",
                type(exc).__name__,
                record["messageId"],
            )
            failures.append({"itemIdentifier": record["messageId"]})
    return {"batchItemFailures": failures}
