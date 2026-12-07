"""Read the managed schedule, queue and RDS configuration without fetching events or secrets."""

import argparse
import json


def recovery_target(schedule, cluster_arn, task, *, queue_url=None):
    target = schedule["Target"]
    if (
        schedule["State"] != "ENABLED"
        or schedule["ScheduleExpression"] != "rate(6 hours)"
    ):
        return False
    if target["Arn"] != cluster_arn or target["EcsParameters"].get("TaskCount", 1) != 1:
        return False
    overrides = json.loads(target.get("Input") or "{}").get("containerOverrides", [])
    by_name = {entry["name"]: entry for entry in overrides}
    for container in task["containerDefinitions"]:
        override = by_name.get(container["name"], {})
        if not container.get("essential", True) or override.get(
            "command", container.get("command")
        ) not in (["collector"], ["recover"]):
            continue
        env = {
            v["name"]: v["value"]
            for config in (container, override)
            for v in config.get("environment", [])
        }
        if (
            queue_url is None
            or (env.get("LEDGER_QUEUE_URL") or env.get("SQS_QUEUE_URL")) == queue_url
        ):
            return True
    return False


def encrypted(attrs):
    return attrs.get("SqsManagedSseEnabled") == "true" or bool(
        attrs.get("KmsMasterKeyId")
    )


def main():
    import boto3

    parser = argparse.ArgumentParser(description=__doc__)
    for option in (
        "region",
        "schedule",
        "cluster",
        "queue-url",
        "quarantine-url",
        "db-instance",
    ):
        parser.add_argument("--" + option, required=True)
    parser.add_argument("--group", default="default")
    args = parser.parse_args()
    session = boto3.Session(region_name=args.region)
    schedule = session.client("scheduler").get_schedule(
        Name=args.schedule, GroupName=args.group
    )
    ecs = session.client("ecs")
    cluster = ecs.describe_clusters(clusters=[args.cluster])["clusters"][0][
        "clusterArn"
    ]
    task_ref = schedule["Target"].get("EcsParameters", {}).get("TaskDefinitionArn")
    task = (
        ecs.describe_task_definition(taskDefinition=task_ref)["taskDefinition"]
        if task_ref
        else None
    )

    sqs = session.client("sqs")

    def attributes(url):
        return sqs.get_queue_attributes(QueueUrl=url, AttributeNames=["All"])[
            "Attributes"
        ]

    ingress = attributes(args.queue_url)
    dlq = attributes(args.quarantine_url)
    db = session.client("rds").describe_db_instances(
        DBInstanceIdentifier=args.db_instance
    )["DBInstances"][0]
    consumers = (
        session.client("lambda")
        .get_paginator("list_event_source_mappings")
        .paginate(EventSourceArn=ingress["QueueArn"])
    )
    checks = {
        "no_competing_lambda_writer": all(
            mapping["State"] == "Disabled"
            for page in consumers
            for mapping in page["EventSourceMappings"]
        ),
        "enabled_six_hour_ecs_collector": bool(
            task and recovery_target(schedule, cluster, task, queue_url=args.queue_url)
        ),
        "ingress_encrypted": encrypted(ingress),
        "dlq_encrypted": encrypted(dlq),
        "ingress_four_days": ingress.get("MessageRetentionPeriod") == "345600",
        "dlq_fourteen_days": dlq.get("MessageRetentionPeriod") == "1209600",
        "ordered_ingress": ingress.get("FifoQueue") == "true"
        and not ingress.get("RedrivePolicy"),
        "operator_quarantine": (
            dlq.get("FifoQueue") == "true"
            and not dlq.get("RedrivePolicy")
            and dlq["QueueArn"] != ingress["QueueArn"]
            and dlq["QueueArn"].rsplit(":", 1)[0]
            == ingress["QueueArn"].rsplit(":", 1)[0]
        ),
        "rds_storage_encrypted": db["StorageEncrypted"],
    }
    print(
        json.dumps(
            {
                "checks": checks,
                "schedule_expression": schedule["ScheduleExpression"],
                "ingress_retention_seconds": ingress.get("MessageRetentionPeriod"),
                "dlq_retention_seconds": dlq.get("MessageRetentionPeriod"),
                "rds_automated_backup_days": db["BackupRetentionPeriod"],
            },
            indent=2,
        )
    )
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
