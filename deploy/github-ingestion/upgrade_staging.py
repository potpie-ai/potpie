"""Preview or update an existing Event Ledger stack with a digest from its current ECR repository."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import shutil
import time

from run_bootstrap import wait_for_bootstrap

HERE = Path(__file__).resolve().parent


def check_legacy_queue(read, queue_url):
    def attributes(url):
        return read(
            "sqs",
            "get-queue-attributes",
            "--queue-url",
            url,
            "--attribute-names",
            "All",
        )["Attributes"]

    def require_empty(attrs):
        if any(
            int(attrs[key])
            for key in (
                "ApproximateNumberOfMessages",
                "ApproximateNumberOfMessagesNotVisible",
                "ApproximateNumberOfMessagesDelayed",
            )
        ):
            raise RuntimeError(
                "legacy queue still contains work; keep ingress gated and drain or reconcile it before cutover"
            )

    attrs = attributes(queue_url)
    require_empty(attrs)
    if policy := attrs.get("RedrivePolicy"):
        arn = json.loads(policy)["deadLetterTargetArn"].split(":")
        old_dlq = read(
            "sqs",
            "get-queue-url",
            "--queue-name",
            arn[-1],
            "--queue-owner-aws-account-id",
            arn[-2],
        )["QueueUrl"]
        require_empty(attributes(old_dlq))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--stack", default="potpie-ledger-staging")
    parser.add_argument("--routing-stack", default="potpie-ledger-staging-routing")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--recovery-hours", type=int, choices=range(1, 25), default=6)
    parser.add_argument(
        "--payload-keyring-arn",
        help="Secrets Manager ARN, required on first encryption rollout",
    )
    parser.add_argument(
        "--runtime-role",
        help="Existing restricted database login to receive the ledger table grants.",
    )
    parser.add_argument(
        "--registry-bucket", help="Existing private capture registration bucket."
    )
    parser.add_argument(
        "--registry-admin-role",
        help="Existing registration operator ECS task role ARN.",
    )
    overflow = parser.add_mutually_exclusive_group()
    overflow.add_argument(
        "--with-overflow",
        dest="overflow",
        action="store_const",
        const="true",
        help="Enable private S3 storage for oversized deliveries.",
    )
    overflow.add_argument(
        "--without-overflow",
        dest="overflow",
        action="store_const",
        const="false",
        help="Disable S3 overflow after draining any queued object references.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Execute the update. The default creates a change set for inspection.",
    )
    args = parser.parse_args()
    executable = shutil.which("aws")
    if not executable:
        parser.error("install the AWS CLI before deploying")
    cli = [executable, "--region", args.region, "--no-cli-pager"]

    def read(*cmd):
        result = subprocess.check_output([*cli, *cmd, "--output", "json"], text=True)  # noqa: S603 - argv only, fixed AWS subcommands
        return json.loads(result) if result.strip() else None

    def stack(name):
        res = read("cloudformation", "describe-stacks", "--stack-name", name)["Stacks"][
            0
        ]
        return {p["ParameterKey"]: p["ParameterValue"] for p in res["Parameters"]}, {
            o["OutputKey"]: o["OutputValue"] for o in res.get("Outputs", [])
        }

    def deploy(name, template, params, *, preview=False):
        command = [
            *cli,
            "cloudformation",
            "deploy",
            "--stack-name",
            name,
            "--template-file",
            str(HERE / template),
            "--capabilities",
            "CAPABILITY_IAM",
            "--no-fail-on-empty-changeset",
            "--parameter-overrides",
            *params,
        ]
        if preview:
            command.append("--no-execute-changeset")
        subprocess.run(command, check=True)  # noqa: S603 - argv only, fixed deployment command

    existing, old_outputs = stack(args.stack)
    old_queue = old_outputs.get("QueueUrl")
    from_standard = bool(old_queue and not old_queue.endswith(".fifo"))
    if "CandidateImage" in existing:
        parser.error(
            "this stack uses the managed ECS release phases; use its existing composite template"
        )
    registry, sep, digest = args.image.partition("@sha256:")
    account = read("sts", "get-caller-identity")["Account"]
    if not (
        sep
        and re.fullmatch(r"[0-9a-f]{64}", digest)
        and registry == existing["Image"].split("@")[0]
        and registry.startswith(f"{account}.dkr.ecr.{args.region}.")
    ):
        parser.error(
            "supply an image digest in this stack's existing ECR repository, region and AWS account"
        )
    params = [
        f"Image={args.image}",
        f"MigrationImage={args.image}",
        "EnableService=true",
        "EnableCollector=true",
        f"RecoveryHours={args.recovery_hours}",
    ]
    if from_standard:
        params.append("KeepLegacyQueues=true")
    for name, value, option in (
        ("RegistrationBucketName", args.registry_bucket, "--registry-bucket"),
        (
            "RegistrationAdminTaskRole",
            args.registry_admin_role,
            "--registry-admin-role",
        ),
    ):
        if value:
            params.append(f"{name}={value}")
        elif not existing.get(name):
            parser.error(f"supply {option} for the first capture registry rollout")
    if args.overflow is not None:
        params.append(f"EnableOverflow={args.overflow}")
    if args.payload_keyring_arn:
        params.append(f"PayloadKeyringSecret={args.payload_keyring_arn}")
    elif not existing.get("PayloadKeyringSecret"):
        parser.error("supply --payload-keyring-arn for the first encryption rollout")
    role = args.runtime_role or existing.get("RuntimeDatabaseRole")
    if not role or not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_$]{0,62}", role):
        parser.error(
            "supply --runtime-role with the existing restricted PostgreSQL login"
        )
    params.append(f"RuntimeDatabaseRole={role}")
    target = existing.get("TargetGroup")
    pause_params = None
    if target:
        groups = read("elbv2", "describe-target-groups", "--target-group-arns", target)[
            "TargetGroups"
        ]
        lbs = groups[0]["LoadBalancerArns"]
        if len(lbs) != 1:
            parser.error(
                "the staging target group must belong to one existing load balancer"
            )
        params.append("LoadBalancerFullName=" + lbs[0].split(":loadbalancer/", 1)[1])
        routing, outputs = stack(args.routing_stack)
        if outputs.get("TargetGroup") != target:
            parser.error("routing stack points at a different target group")
        if routing.get("PauseTraffic") != "true":
            pause_params = ["PauseTraffic=true"]
    # Keep the running image while disabling consumers. Only the one-off migration uses the candidate.
    prepare = [p for p in params if not p.startswith("Image=")] + [
        "MigrationPause=true"
    ]
    if not args.apply:
        deploy(args.stack, "staging.yaml", prepare, preview=True)
        return

    if pause_params:
        deploy(args.routing_stack, "staging-routing.yaml", pause_params)
    if from_standard:
        if not target:
            parser.error(
                "gate every old webhook producer before the Standard to FIFO cutover"
            )
        # Old writers remain live while the gate is closed. SQS counts take at least
        # a minute to converge after producers stop. Inspect the old DLQ as well.
        time.sleep(65)
        check_legacy_queue(read, old_queue)
    deploy(args.stack, "staging.yaml", prepare)
    settings, outputs = stack(args.stack)
    cluster = settings["Cluster"]
    if old_collector := old_outputs.get("CollectorTaskDefinition"):
        family = old_collector.split("/")[-1].split(":")[0]
        running = read("ecs", "list-tasks", "--cluster", cluster, "--family", family)[
            "taskArns"
        ]
        if running:
            read(
                "ecs",
                "wait",
                "tasks-stopped",
                "--cluster",
                cluster,
                "--tasks",
                *running,
            )
    if legacy := outputs.get("LegacyQueueUrl"):
        check_legacy_queue(read, legacy)
    network = {
        "awsvpcConfiguration": {
            "subnets": settings["PrivateSubnets"].split(","),
            "securityGroups": [settings["TaskSecurityGroup"]],
            "assignPublicIp": "DISABLED",
        }
    }
    run = read(
        "ecs",
        "run-task",
        "--cluster",
        cluster,
        "--launch-type",
        "FARGATE",
        "--task-definition",
        outputs["MigrationTaskDefinition"],
        "--network-configuration",
        json.dumps(network),
    )
    if run.get("failures") or not run["tasks"]:
        raise RuntimeError("could not start the ledger migration task")
    final = wait_for_bootstrap(read, cluster, run["tasks"][0]["taskArn"])
    if not any(
        c.get("name") == "migrate" and c.get("exitCode") == 0
        for c in final["containers"]
    ):
        raise RuntimeError(
            "ledger migration failed, inspect the migration task logs before replay"
        )
    deploy(args.stack, "staging.yaml", [*params, "MigrationPause=false"])
    if pause_params:
        deploy(args.routing_stack, "staging-routing.yaml", ["PauseTraffic=false"])


if __name__ == "__main__":
    main()
