"""Read the managed schedule, queue and RDS configuration without fetching events or secrets."""

import argparse
import json


def recovery_target(schedule, cluster_arn, task):
    target = schedule["Target"]
    if (
        schedule["State"] != "ENABLED"
        or schedule["ScheduleExpression"] != "rate(6 hours)"
    ):
        return False
    if target["Arn"] != cluster_arn or target["EcsParameters"].get("TaskCount", 1) != 1:
        return False
    overrides = json.loads(target.get("Input") or "{}").get("containerOverrides", [])
    commands = {
        entry["name"]: entry["command"] for entry in overrides if "command" in entry
    }
    return any(
        commands.get(c["name"], c.get("command")) in (["collector"], ["recover"])
        for c in task["containerDefinitions"]
        if c.get("essential", True)
    )


def encrypted(attrs):
    return attrs.get("SqsManagedSseEnabled") == "true" or bool(
        attrs.get("KmsMasterKeyId")
    )


def main():
    import boto3

    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("region", "schedule", "cluster", "queue-url", "db-instance"):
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
    redrive = json.loads(ingress.get("RedrivePolicy", "{}"))
    dlq = {}
    if arn := redrive.get("deadLetterTargetArn"):
        parts = arn.split(":")
        url = sqs.get_queue_url(QueueName=parts[-1], QueueOwnerAWSAccountId=parts[-2])[
            "QueueUrl"
        ]
        dlq = attributes(url)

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
            task and recovery_target(schedule, cluster, task)
        ),
        "ingress_encrypted": encrypted(ingress),
        "dlq_encrypted": encrypted(dlq),
        "ingress_four_days": ingress.get("MessageRetentionPeriod") == "345600",
        "dlq_fourteen_days": dlq.get("MessageRetentionPeriod") == "1209600",
        "redrive_after_five_receives": str(redrive.get("maxReceiveCount")) == "5",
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
