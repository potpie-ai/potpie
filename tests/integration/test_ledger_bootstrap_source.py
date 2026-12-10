"""Exercise the operator's ECS bootstrap runner without launching a cloud task."""

# ruff: noqa: S101 -- pytest assertions
import runpy
import subprocess
from pathlib import Path

import pytest


@pytest.mark.source_contract
def test_bootstrap_waits_through_waiter_timeout(monkeypatch):
    runner = (
        Path(__file__).resolve().parents[2] / "deploy/github-ingestion/run_bootstrap.py"
    )
    wait_for_bootstrap = runpy.run_path(str(runner))["wait_for_bootstrap"]
    states = iter(["RUNNING", "STOPPED"])
    calls = []

    def aws(service, command, *args):
        assert service == "ecs"
        calls.append(command)
        if command == "wait":
            raise subprocess.CalledProcessError(255, "aws")
        assert command == "describe-tasks"
        return {
            "tasks": [{"lastStatus": next(states), "containers": [{"exitCode": 7}]}]
        }

    monkeypatch.setattr("time.sleep", lambda _: None)
    stopped = wait_for_bootstrap(aws, "cluster", "task")
    assert calls == ["wait", "describe-tasks", "wait", "describe-tasks"]
    assert stopped["lastStatus"] == "STOPPED"
    assert stopped["containers"][0]["exitCode"] == 7


@pytest.mark.source_contract
def test_managed_recovery_check_rejects_five_minutes_or_the_wrong_worker():
    script = (
        Path(__file__).resolve().parents[2]
        / "deploy/github-ingestion/verify_managed.py"
    )
    check = runpy.run_path(str(script))["recovery_target"]
    task = {"containerDefinitions": [{"name": "ledger", "command": ["collector"]}]}
    target = {"Arn": "cluster", "EcsParameters": {"TaskCount": 1}}
    schedule = {
        "State": "ENABLED",
        "ScheduleExpression": "rate(6 hours)",
        "Target": target,
    }
    assert check(schedule, "cluster", task)
    assert not check(schedule, "cluster", task, queue_url="ingress.fifo")
    container = task["containerDefinitions"][0]
    container["environment"] = [{"name": "SQS_QUEUE_URL", "value": "ingress.fifo"}]
    assert check(schedule, "cluster", task, queue_url="ingress.fifo")
    assert not check(
        dict(schedule, ScheduleExpression="rate(5 minutes)"), "cluster", task
    )
    assert not check(dict(schedule, State="DISABLED"), "cluster", task)
    assert not check(schedule, "another", task)
    assert not check(
        dict(
            schedule,
            Target={
                **target,
                "Input": '{"containerOverrides":[{"name":"ledger","command":["dispatcher"]}]}',
            },
        ),
        "cluster",
        task,
    )


@pytest.mark.source_contract
@pytest.mark.parametrize("mode", ["preview", "success", "failed-migration"])
def test_upgrade_gates_priority_one_and_enables_consumers_after_migration(
    monkeypatch, mode
):
    import json
    import sys

    directory = Path(__file__).resolve().parents[2] / "deploy/github-ingestion"
    monkeypatch.syspath_prepend(str(directory))
    script = directory / "upgrade_staging.py"
    repository = "000000000000.dkr.ecr.us-east-1.amazonaws.com/ledger"
    digest = repository + "@sha256:" + "a" * 64
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--image",
            digest,
            "--runtime-role",
            "ledger_reader",
            "--registry-bucket",
            "private-capture",
            "--registry-admin-role",
            "arn:aws:iam::000000000000:role/registry",
            *(["--apply"] if mode != "preview" else []),
        ],
    )
    monkeypatch.setattr("shutil.which", lambda _: "/aws")
    calls = []

    def read(argv, **kwargs):
        service, action = argv[4:6]
        if action == "describe-stacks":
            routing = "potpie-ledger-staging-routing" in argv
            params = (
                {"PauseTraffic": "false", "RulePriority": "1"}
                if routing
                else {
                    "Image": repository + "@sha256:" + "b" * 64,
                    "PayloadKeyringSecret": "keyring",
                    "TargetGroup": "target",
                    "Cluster": "cluster",
                    "PrivateSubnets": "a,b",
                    "TaskSecurityGroup": "sg",
                }
            )
            return json.dumps(
                {
                    "Stacks": [
                        {
                            "Parameters": [
                                {"ParameterKey": k, "ParameterValue": v}
                                for k, v in params.items()
                            ],
                            "Outputs": [
                                {
                                    "OutputKey": "TargetGroup"
                                    if routing
                                    else "MigrationTaskDefinition",
                                    "OutputValue": "target" if routing else "revision",
                                }
                            ],
                        }
                    ]
                }
            )
        if action == "get-caller-identity":
            return '{"Account":"000000000000"}'
        if action == "describe-target-groups":
            return '{"TargetGroups":[{"LoadBalancerArns":["arn:test:loadbalancer/app/staging/id"]}]}'
        if (service, action) == ("ecs", "run-task"):
            calls.append("migrate")
            return '{"tasks":[{"taskArn":"task"}]}'
        if action == "wait":
            return ""
        if action == "describe-tasks":
            return json.dumps(
                {
                    "tasks": [
                        {
                            "lastStatus": "STOPPED",
                            "containers": [
                                {
                                    "name": "migrate",
                                    "exitCode": int(mode == "failed-migration"),
                                }
                            ],
                        }
                    ]
                }
            )
        pytest.fail(f"unexpected lookup: {action}")

    def deploy(argv, **kwargs):
        gates = [v for v in argv if v.startswith(("PauseTraffic=", "MigrationPause="))]
        assert len(gates) == 1
        if gates[0] == "MigrationPause=true":
            assert not any(v.startswith("Image=") for v in argv)
            assert f"MigrationImage={digest}" in argv
        if gates[0] == "MigrationPause=false":
            assert f"Image={digest}" in argv
        calls.append(
            gates[0] + (" preview" if "--no-execute-changeset" in argv else "")
        )

    monkeypatch.setattr(subprocess, "check_output", read)
    monkeypatch.setattr(subprocess, "run", deploy)
    main = runpy.run_path(str(script))["main"]
    if mode == "failed-migration":
        with pytest.raises(RuntimeError, match="migration failed"):
            main()
    else:
        main()
    expected = ["PauseTraffic=true", "MigrationPause=true", "migrate"]
    if mode == "success":
        expected += ["MigrationPause=false", "PauseTraffic=false"]
    assert calls == (["MigrationPause=true preview"] if mode == "preview" else expected)


@pytest.mark.parametrize(
    "failed", ["different-head", "quarantine-send", "access-change", "none"]
)
def test_operator_quarantine_only_releases_the_exact_head_after_copy(failed):
    path = (
        Path(__file__).resolve().parents[2]
        / "deploy/github-ingestion/quarantine_head.py"
    )
    quarantine = runpy.run_path(str(path))["quarantine"]
    calls = []

    body = (
        '{"transport":"github-access-v1","allowed":false}'
        if failed == "access-change"
        else '{"schema_version":1,"access":"event","raw_payload":"{}"}'
    )

    class Queue:
        def get_queue_attributes(self, *, QueueUrl, AttributeNames):
            return {
                "Attributes": {
                    "QueueArn": "arn:aws:sqs:test:123:" + QueueUrl,
                    "FifoQueue": "true",
                    "SqsManagedSseEnabled": "true",
                }
            }

        def receive_message(self, **kwargs):
            return {
                "Messages": [
                    {
                        "MessageId": "head",
                        "ReceiptHandle": "receipt",
                        "Body": body,
                        "Attributes": {"MessageGroupId": "group"},
                    }
                ]
            }

        def change_message_visibility(self, **kwargs):
            calls.append("release")

        def delete_message(self, **kwargs):
            calls.append("delete")

        def send_message(self, **kwargs):
            calls.append("copy")
            assert (
                kwargs["MessageBody"],
                kwargs["MessageGroupId"],
                kwargs["MessageDeduplicationId"],
            ) == (body, "group", "head")
            if failed == "quarantine-send":
                raise TimeoutError
            return {"MessageId": "copy"}

    queue = Queue()
    if failed == "different-head":
        with pytest.raises(RuntimeError, match="another head"):
            quarantine(queue, "in.fifo", "out.fifo", "someone-else", "group")
        assert calls == ["release"]
    elif failed == "access-change":
        with pytest.raises(ValueError, match="repair the failed access change"):
            quarantine(queue, "in.fifo", "out.fifo", "head", "group")
        assert calls == ["release"]
    elif failed == "quarantine-send":
        with pytest.raises(TimeoutError):
            quarantine(queue, "in.fifo", "out.fifo", "head", "group")
        assert calls == ["copy"]
    else:
        assert (
            quarantine(queue, "in.fifo", "out.fifo", "head", "group")[
                "quarantine_message_id"
            ]
            == "copy"
        )
        assert calls == ["copy", "delete"]


def test_quarantine_only_releases_known_delivery_types():
    import json

    path = (
        Path(__file__).resolve().parents[2]
        / "deploy/github-ingestion/quarantine_head.py"
    )
    ordinary = runpy.run_path(str(path))["is_ordinary_delivery"]
    for access, permitted in (("event", True), ("revoke", False)):
        envelope = {"schema_version": 1, "access": access}
        assert ordinary(json.dumps(envelope)) is permitted
        for transport in ("deflate-v1", "s3-v1"):
            assert (
                ordinary(json.dumps({"transport": transport, "envelope": envelope}))
                is permitted
            )
    for unknown in (
        "invalid",
        "null",
        "{}",
        '{"transport":"future-v2","access":"event","schema_version":1}',
    ):
        assert not ordinary(unknown)


def test_cutover_checks_visible_inflight_delayed_and_dead_letters():
    import json
    import sys
    from unittest.mock import patch

    directory = Path(__file__).resolve().parents[2] / "deploy/github-ingestion"
    with patch.object(sys, "path", [str(directory), *sys.path]):
        check = runpy.run_path(str(directory / "upgrade_staging.py"))[
            "check_legacy_queue"
        ]
    empty = {
        k: "0"
        for k in (
            "ApproximateNumberOfMessages",
            "ApproximateNumberOfMessagesNotVisible",
            "ApproximateNumberOfMessagesDelayed",
        )
    }

    def read(*args):
        if args[1] == "get-queue-url":
            return {"QueueUrl": "legacy-dlq"}
        return {"Attributes": state[args[3]]}

    for key in empty:
        for url in ("legacy", "legacy-dlq"):
            state = {
                "legacy": {
                    **empty,
                    "RedrivePolicy": json.dumps(
                        {"deadLetterTargetArn": "arn:aws:sqs:x:1:old"}
                    ),
                },
                "legacy-dlq": empty.copy(),
            }
            state[url][key] = "1"
            with pytest.raises(RuntimeError, match="contains work"):
                check(read, "legacy")
            state[url][key] = "0"
            check(read, "legacy")
