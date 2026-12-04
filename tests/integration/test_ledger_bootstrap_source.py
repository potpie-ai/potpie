"""Exercise the operator's ECS bootstrap runner without launching a cloud task."""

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
