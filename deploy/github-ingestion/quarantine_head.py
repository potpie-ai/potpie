"""Move one identified failed FIFO head to quarantine after an operator chooses to skip it."""

import argparse
import json


def is_ordinary_delivery(body):
    try:
        message = json.loads(body)
    except ValueError:
        return False
    if not isinstance(message, dict):
        return False
    transport = message.get("transport")
    if transport in ("deflate-v1", "s3-v1"):
        message = message.get("envelope")
    elif transport is not None:
        return False
    return (
        isinstance(message, dict)
        and message.get("schema_version") == 1
        and message.get("access") == "event"
    )


def quarantine(sqs, source, target, expected_id, expected_group):
    def attributes(url):
        return sqs.get_queue_attributes(QueueUrl=url, AttributeNames=["All"])[
            "Attributes"
        ]

    ingress, destination = attributes(source), attributes(target)
    a, b = ingress["QueueArn"], destination["QueueArn"]
    if a == b or a.rsplit(":", 1)[0] != b.rsplit(":", 1)[0]:
        raise ValueError("choose distinct queues in the same region and account")
    for attrs in (ingress, destination):
        if (
            attrs.get("FifoQueue") != "true"
            or attrs.get("RedrivePolicy")
            or not (
                attrs.get("SqsManagedSseEnabled") == "true"
                or attrs.get("KmsMasterKeyId")
            )
        ):
            raise ValueError(
                "both queues must be encrypted FIFO queues without automatic redrive"
            )
    response = sqs.receive_message(
        QueueUrl=source,
        MaxNumberOfMessages=1,
        WaitTimeSeconds=2,
        VisibilityTimeout=120,
        MessageSystemAttributeNames=["MessageGroupId"],
    )
    messages = response.get("Messages", [])
    if not messages:
        raise RuntimeError("no visible head; wait for its visibility timeout")
    message = messages[0]
    handle = message["ReceiptHandle"]
    if (
        message["MessageId"] != expected_id
        or message["Attributes"]["MessageGroupId"] != expected_group
    ):
        sqs.change_message_visibility(
            QueueUrl=source, ReceiptHandle=handle, VisibilityTimeout=0
        )
        raise RuntimeError("another head was received and released unchanged")
    if not is_ordinary_delivery(message["Body"]):
        sqs.change_message_visibility(
            QueueUrl=source, ReceiptHandle=handle, VisibilityTimeout=0
        )
        raise ValueError("repair the failed access change or unknown envelope in place")
    # Copy before acknowledging. Retries use the same deduplication ID on the destination.
    copy = sqs.send_message(
        QueueUrl=target,
        MessageBody=message["Body"],
        MessageGroupId=expected_group,
        MessageDeduplicationId=expected_id,
    )
    copy_id = copy["MessageId"]
    sqs.delete_message(QueueUrl=source, ReceiptHandle=handle)
    return {
        "source_message_id": expected_id,
        "quarantine_message_id": copy_id,
        "group": expected_group,
    }


def main():
    import boto3

    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("region", "queue-url", "quarantine-url", "message-id", "group"):
        parser.add_argument("--" + option, required=True)
    parser.add_argument("--confirm-release-group", action="store_true", required=True)
    args = parser.parse_args()
    result = quarantine(
        boto3.client("sqs", region_name=args.region),
        args.queue_url,
        args.quarantine_url,
        args.message_id,
        args.group,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
