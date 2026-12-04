"""The managed ECS writer long-polls its SQS queue and acknowledges committed deliveries."""

import logging
import os
import signal
from threading import Event

from event_ledger.transport import aws_client
from event_ledger.writer import write_message

logger = logging.getLogger(__name__)


def dispatch_batch(sqs, url, stop):
    response = sqs.receive_message(
        QueueUrl=url, MaxNumberOfMessages=5, WaitTimeSeconds=20, VisibilityTimeout=180
    )
    for message in response.get("Messages", []):
        if stop.is_set():
            break
        try:
            write_message(message["Body"])
            sqs.delete_message(QueueUrl=url, ReceiptHandle=message["ReceiptHandle"])
        except Exception as exc:
            # Failed writes and uncertain deletes are retried through SQS visibility/redrive.
            logger.warning(
                "ledger_dispatch_failed message=%s error=%s",
                message["MessageId"],
                type(exc).__name__,
            )


def run():
    from botocore.exceptions import BotoCoreError, ClientError

    url = os.environ.get("SQS_QUEUE_URL") or os.environ["LEDGER_QUEUE_URL"]
    sqs = aws_client("sqs", read_timeout=30)
    stop = Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    delay = 1
    while not stop.is_set():
        try:
            dispatch_batch(sqs, url, stop)
            delay = 1
        except (ClientError, BotoCoreError) as exc:
            logger.warning("ledger_receive_failed error=%s", type(exc).__name__)
            stop.wait(delay)
            delay = min(30, delay * 2)
