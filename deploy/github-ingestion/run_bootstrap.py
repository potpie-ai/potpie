"""Run schema bootstrap once in the same private network and image as the migration task."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True)
    parser.add_argument("--cluster", required=True)
    parser.add_argument(
        "--migration-task", required=True, help="MigrationTaskDefinition stack output"
    )
    parser.add_argument("--db-instance", required=True)
    parser.add_argument("--schema", required=True)
    parser.add_argument(
        "--runtime-dsn-secret",
        required=True,
        help="Runtime DSN ARN, including any JSON key selector",
    )
    parser.add_argument("--subnets", required=True, nargs="+")
    parser.add_argument("--security-group", required=True)
    args = parser.parse_args()
    cli = shutil.which("aws")
    if not cli:
        parser.error("Install the AWS CLI before running bootstrap.")

    def aws(*params):
        result = subprocess.check_output(  # noqa: S603 - fixed AWS CLI argument vector
            [
                cli,
                "--region",
                args.region,
                "--no-cli-pager",
                *params,
                "--output",
                "json",
            ]
        )
        return json.loads(result)

    source = aws(
        "ecs", "describe-task-definition", "--task-definition", args.migration_task
    )["taskDefinition"]
    migration = next(
        c for c in source["containerDefinitions"] if c["name"] == "migrate"
    )
    refs = {s["name"]: s["valueFrom"] for s in migration["secrets"]}
    db = aws(
        "rds", "describe-db-instances", "--db-instance-identifier", args.db_instance
    )["DBInstances"][0]
    if not db.get("DBName") or not db.get("MasterUserSecret", {}).get("SecretArn"):
        parser.error(
            "The instance needs a named database and an RDS-managed login secret."
        )
    secrets = {
        "LEDGER_ADMIN_JSON": db["MasterUserSecret"]["SecretArn"],
        "LEDGER_DB_CA_PEM": refs["LEDGER_DB_CA_PEM"],
        "LEDGER_MIGRATION_DSN": refs["DATABASE_URL"],
        "LEDGER_RUNTIME_DSN": args.runtime_dsn_secret,
    }
    env = {
        "LEDGER_SCHEMA": args.schema,
        "LEDGER_DATABASE_NAME": db["DBName"],
        "LEDGER_DATABASE_HOST": db["Endpoint"]["Address"],
        "LEDGER_DATABASE_PORT": str(db["Endpoint"]["Port"]),
    }
    bootstrap = {
        "name": "bootstrap",
        "image": migration["image"],
        "essential": True,
        "entryPoint": ["/opt/ledger/bin/python", "-c"],
        "command": [Path(__file__).with_name("bootstrap_database.py").read_text()],
        "environment": [{"name": k, "value": v} for k, v in env.items()],
        "secrets": [{"name": k, "valueFrom": v} for k, v in secrets.items()],
        "logConfiguration": migration["logConfiguration"],
    }
    definition = {
        k: source[k]
        for k in (
            "executionRoleArn",
            "networkMode",
            "cpu",
            "memory",
            "requiresCompatibilities",
            "runtimePlatform",
        )
    }
    definition.update(
        family=source["family"][:245] + "-bootstrap", containerDefinitions=[bootstrap]
    )
    network = {
        "awsvpcConfiguration": {
            "subnets": args.subnets,
            "securityGroups": [args.security_group],
            "assignPublicIp": "DISABLED",
        }
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as file:
        json.dump(definition, file)
        file.flush()
        arn = aws(
            "ecs", "register-task-definition", "--cli-input-json", "file://" + file.name
        )["taskDefinition"]["taskDefinitionArn"]
    try:
        run = aws(
            "ecs",
            "run-task",
            "--cluster",
            args.cluster,
            "--task-definition",
            arn,
            "--launch-type",
            "FARGATE",
            "--network-configuration",
            json.dumps(network),
            "--count",
            "1",
        )
        if run.get("failures") or not run["tasks"]:
            raise SystemExit(f"Bootstrap could not start: {run.get('failures')}")
        task = run["tasks"][0]["taskArn"]
        print(task, flush=True)
        subprocess.run(  # noqa: S603 - fixed ECS waiter, no shell
            [
                cli,
                "--region",
                args.region,
                "ecs",
                "wait",
                "tasks-stopped",
                "--cluster",
                args.cluster,
                "--tasks",
                task,
            ],
            check=True,
        )
        final = aws(
            "ecs", "describe-tasks", "--cluster", args.cluster, "--tasks", task
        )["tasks"][0]
        container = next(c for c in final["containers"] if c["name"] == "bootstrap")
        if container.get("exitCode") != 0:
            raise SystemExit(
                f"Bootstrap failed. Inspect the task and its migration log stream. {final.get('stoppedReason', '')}"
            )
        print("Database bootstrap completed.")
    finally:
        aws("ecs", "deregister-task-definition", "--task-definition", arn)


if __name__ == "__main__":
    main()
