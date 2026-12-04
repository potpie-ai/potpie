"""Preview or update an existing Event Ledger stack with a digest from its current ECR repository."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import shutil

from run_bootstrap import wait_for_bootstrap

HERE = Path(__file__).resolve().parent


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

    existing, _ = stack(args.stack)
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
    if args.overflow is not None:
        params.append(f"EnableOverflow={args.overflow}")
    if args.payload_keyring_arn:
        params.append(f"PayloadKeyringSecret={args.payload_keyring_arn}")
    elif not existing.get("PayloadKeyringSecret"):
        parser.error("supply --payload-keyring-arn for the first encryption rollout")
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
            listeners = read(
                "elbv2", "describe-listeners", "--load-balancer-arn", lbs[0]
            )["Listeners"]
            listener = routing.get("HttpsListenerArn") or next(
                v["ListenerArn"] for v in listeners if v["Port"] == 443
            )
            rules = read("elbv2", "describe-rules", "--listener-arn", listener)["Rules"]
            used = {int(r["Priority"]) for r in rules if r["Priority"] != "default"}
            priority = next(
                (
                    n
                    for n in range(int(routing["RulePriority"]) - 1, 0, -1)
                    if n not in used
                ),
                None,
            )
            if priority is None:
                parser.error(
                    "reserve an unused priority before the staging host rule for the temporary webhook gate"
                )
            pause_params = ["PauseTraffic=true", f"PausePriority={priority}"]
    if not args.apply:
        deploy(args.stack, "staging.yaml", params, preview=True)
        return

    if pause_params:
        deploy(args.routing_stack, "staging-routing.yaml", pause_params)
    try:
        deploy(args.stack, "staging.yaml", params)
        settings, outputs = stack(args.stack)
        cluster = settings["Cluster"]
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
    finally:
        if pause_params:
            deploy(args.routing_stack, "staging-routing.yaml", ["PauseTraffic=false"])


if __name__ == "__main__":
    main()
