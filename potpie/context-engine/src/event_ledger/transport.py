"""Inline SQS deliveries and integrity-checked references for oversized bodies."""

import base64
from contextlib import closing
import hashlib
import json
import logging
import os
import re
import zlib

from event_ledger.envelope import (
    AccessCheck,
    AccessCheckResult,
    AccessCheckStart,
    Envelope,
    GitHubAccessCommand,
)

SQS_LIMIT = 1_048_576
RAW_LIMIT = 25 * 1024 * 1024
logger = logging.getLogger(__name__)


class PayloadTooLarge(ValueError):
    pass


def queue_url():
    url = os.environ.get("LEDGER_QUEUE_URL") or os.environ["SQS_QUEUE_URL"]
    if not url.endswith(".fifo"):
        raise ValueError("the ledger requires a FIFO ingress queue")
    return url


def stream_group(item):
    return identity_hash([item.feed_id, item.account_id, item.source_id])


def identity_hash(parts):
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def check_ingress(sqs, url):
    attrs = sqs.get_queue_attributes(
        QueueUrl=url, AttributeNames=["FifoQueue", "RedrivePolicy"]
    )["Attributes"]
    if attrs.get("FifoQueue") != "true" or attrs.get("RedrivePolicy"):
        raise ValueError("FIFO ingress requires operator-controlled quarantine")


def overflow_bucket():
    if configured := os.environ.get("LEDGER_OVERFLOW_BUCKET"):
        return configured
    if os.environ.get("LEDGER_ENABLE_OVERFLOW", "false").lower() == "true":
        return os.environ["PAYLOAD_S3_BUCKET"]
    return None


def object_key(metadata, digest):
    identity = [
        metadata[k]
        for k in ("feed_id", "account_id", "source_id", "provider", "delivery_id")
    ]
    return (
        "overflow/v1/"
        + hashlib.sha256(
            json.dumps([*identity, digest], separators=(",", ":")).encode()
        ).hexdigest()
    )


def aws_client(service, *, read_timeout=5):
    import boto3
    from botocore.config import Config

    config = Config(
        connect_timeout=2,
        read_timeout=read_timeout,
        retries={"total_max_attempts": 2, "mode": "standard"},
    )
    return boto3.client(service, config=config)


class QueueTransport:
    def __init__(self, sqs, url, *, bucket=None, s3=None):
        self.sqs = sqs
        self.url = url
        self.bucket = bucket
        self.s3 = s3

    @classmethod
    def from_env(cls):
        bucket = overflow_bucket()
        return cls(
            aws_client("sqs"),
            queue_url(),
            bucket=bucket,
            s3=aws_client("s3") if bucket else None,
        )

    def check(self):
        check_ingress(self.sqs, self.url)

    def _enqueue(self, item, body):
        group = stream_group(item)
        self.sqs.send_message(
            QueueUrl=self.url,
            MessageBody=body,
            MessageGroupId=group,
            MessageDeduplicationId=identity_hash([group, item.event_id]),
        )

    def send(self, envelope: Envelope | GitHubAccessCommand):
        if isinstance(envelope, GitHubAccessCommand):
            self._enqueue(envelope, envelope.model_dump_json())
            return
        raw = envelope.raw_payload.encode("utf-8")
        if len(raw) > RAW_LIMIT:
            raise PayloadTooLarge
        metadata = envelope.model_dump(mode="json", exclude={"raw_payload"})
        if len(raw) < SQS_LIMIT:
            body = json.dumps(
                {**metadata, "raw_payload": envelope.raw_payload},
                ensure_ascii=True,
                separators=(",", ":"),
            )
            if len(body) <= SQS_LIMIT:
                self._enqueue(envelope, body)
                return
        packed = zlib.compress(raw, level=1)
        if len(packed) <= SQS_LIMIT * 3 // 4:
            body = json.dumps(
                {
                    "transport": "deflate-v1",
                    "envelope": metadata,
                    "body": base64.b64encode(packed).decode("ascii"),
                },
                separators=(",", ":"),
            )
            if len(body) <= SQS_LIMIT:
                self._enqueue(envelope, body)
                return
        if not self.bucket:
            raise PayloadTooLarge
        digest = hashlib.sha256(raw).digest()
        self.s3.put_object(
            Bucket=self.bucket,
            Key=object_key(metadata, digest.hex()),
            Body=raw,
            ContentLength=len(raw),
            ChecksumSHA256=base64.b64encode(digest).decode("ascii"),
            ServerSideEncryption="AES256",
            ContentType="application/json",
        )
        pointer = {
            "transport": "s3-v1",
            "envelope": metadata,
            "sha256": digest.hex(),
            "bytes": len(raw),
        }
        self._enqueue(envelope, json.dumps(pointer, separators=(",", ":")))
        logger.info("ledger_payload_overflow bytes=%d", len(raw))


def unpack(body, *, bucket=None, s3=None):
    data = json.loads(body)
    transport = data.get("transport")
    if transport == "github-access-v1":
        return AccessCheck.model_validate(data)
    if transport == "github-access-start-v2":
        return AccessCheckStart.model_validate(data)
    if transport == "github-access-result-v2":
        return AccessCheckResult.model_validate(data)
    if transport == "deflate-v1":
        decoder = zlib.decompressobj()
        raw = decoder.decompress(
            base64.b64decode(data["body"], validate=True), RAW_LIMIT + 1
        )
        if len(raw) > RAW_LIMIT or not decoder.eof or decoder.unused_data:
            raise ValueError("invalid packed delivery")
    elif transport == "s3-v1":
        size = data["bytes"]
        digest = data["sha256"]
        if (
            not bucket
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or type(size) is not int
            or not 0 < size <= RAW_LIMIT
        ):
            raise ValueError("invalid overflow reference")
        result = s3.get_object(Bucket=bucket, Key=object_key(data["envelope"], digest))
        with closing(result["Body"]) as stream:
            if result["ContentLength"] != size:
                raise ValueError("overflow length mismatch")
            raw = stream.read(size + 1)
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("overflow checksum mismatch")
    else:
        return Envelope.model_validate(data)
    return Envelope.model_validate(
        {**data["envelope"], "raw_payload": raw.decode("utf-8")}
    )
