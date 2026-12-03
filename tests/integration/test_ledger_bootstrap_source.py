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
