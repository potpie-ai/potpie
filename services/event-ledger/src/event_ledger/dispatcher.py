"""The managed ECS writer long-polls its SQS queue and acknowledges committed deliveries."""

import logging
import signal
from threading import Event

from event_ledger.transport import aws_client, check_ingress, queue_url
from event_ledger.writer import write_message

logger = logging.getLogger(__name__)


def dispatch_batch(sqs, url, stop):
    response = sqs.receive_message(
        QueueUrl=url,
        MaxNumberOfMessages=5,
        WaitTimeSeconds=20,
        VisibilityTimeout=180,
        MessageSystemAttributeNames=["MessageGroupId"],
    )
    blocked = set()
    for message in response.get("Messages", []):
        if stop.is_set():
            break
        group = message["Attributes"]["MessageGroupId"]
        if group in blocked:
            continue
        try:
            write_message(message["Body"], group)
            sqs.delete_message(QueueUrl=url, ReceiptHandle=message["ReceiptHandle"])
        except Exception as exc:
            blocked.add(group)
            # A failed write or uncertain delete fences the rest of this group for the batch.
            logger.warning(
                "ledger_dispatch_failed message=%s group=%s error=%s",
                message["MessageId"],
                group,
                type(exc).__name__,
            )


def run():
    from botocore.exceptions import BotoCoreError, ClientError

    url = queue_url()
    sqs = aws_client("sqs", read_timeout=30)
    check_ingress(sqs, url)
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
