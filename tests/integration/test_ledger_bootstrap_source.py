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
