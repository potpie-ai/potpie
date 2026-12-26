"""Unit tests for bootstrap ``status`` host routing."""

from __future__ import annotations

from dataclasses import dataclass
import json
import platform
import sys
from types import SimpleNamespace
from typing import Union
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from potpie.cli import main as cli_main
from potpie.cli.commands import _common, bootstrap
from potpie.cli.commands._common import EXIT_DEGRADED
from potpie.cli.telemetry import product_analytics
from potpie.cli.telemetry.context import TelemetryContext
from potpie.cli.telemetry.product_analytics import ProductAnalyticsEvent
from potpie.runtime.composition import default_host_mode
from potpie_context_engine.core.lifecycle import (
    DONE,
    FAILED,
    PlannedSetupStep,
    SetupPlan,
    SetupPreview,
    SetupReport,
    StepResult,
)
from potpie_context_engine.core.graph_quality import (
    GraphQualityFinding,
    GraphQualityResult,
)
from potpie_context_engine.core.ports.agent_context import StatusReport
from potpie_context_engine.core.ports.graph.backend import BackendCapabilities
from potpie_context_engine.core.ports.graph.mutation import BackendReadiness
from potpie_context_engine.core.ports.graph_service import DataPlaneStatus
from potpie.pots.contracts import (
    PotAggregateStatus,
    PotInfo,
)

runner = CliRunner()


@pytest.mark.parametrize(
    ("platform_name", "machine", "backend"),
    [
        ("win32", "AMD64", "ladybug"),
        ("darwin", "x86_64", "ladybug"),
        ("darwin", "arm64", "falkordb_lite"),
        ("linux", "x86_64", "falkordb_lite"),
    ],
)
def test_setup_plan_defaults_to_platform_backend(
    monkeypatch, platform_name, machine, backend
) -> None:
    monkeypatch.setattr(sys, "platform", platform_name)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    assert SetupPlan().backend == backend


@dataclass(frozen=True)
class _MetricCall:
    name: str
    attributes: dict[str, Union[str, bool]]


class _FakeSetupMetrics:
    def __init__(self) -> None:
        self.calls: list[_MetricCall] = []

    def count(
        self,
        name: str,
        *,
        attributes: dict[str, Union[str, bool]] | None = None,
    ) -> None:
        self.calls.append(_MetricCall(name, {} if attributes is None else attributes))


@dataclass
class _FakeProductSink:
    events: list[ProductAnalyticsEvent]

    def capture(self, event: ProductAnalyticsEvent) -> None:
        self.events.append(event)


def _install_product_sink(
    monkeypatch: pytest.MonkeyPatch,
) -> list[ProductAnalyticsEvent]:
    events: list[ProductAnalyticsEvent] = []
    monkeypatch.setattr(product_analytics, "_sink", _FakeProductSink(events))
    monkeypatch.setattr(
        product_analytics,
        "configure_product_analytics",
        lambda _settings: None,
    )
    monkeypatch.setattr(
        product_analytics,
        "current_telemetry_context",
        lambda: TelemetryContext(
            anonymous_install_id="install_123",
            invocation_id="invoke_456",
            daemon_session_id="daemon_123",
            environment="staging",
            command="status",
            subcommand=None,
            output_mode="text",
            cli_version="0.1.0",
            python_version="3.13.0",
            os="darwin",
            arch="arm64",
        ),
    )
    return events


def _patch_local_setup_host(
    monkeypatch: pytest.MonkeyPatch,
    mock_host: MagicMock,
) -> None:
    monkeypatch.delenv("CONTEXT_ENGINE_EMBEDDER", raising=False)
    monkeypatch.delenv("CONTEXT_ENGINE_EMBEDDING_MODEL", raising=False)
    monkeypatch.setattr(
        bootstrap,
        "_build_local_setup_host",
        lambda **_kwargs: (
            mock_host,
            mock_host.backend.profile,
            mock_host.daemon.in_process,
        ),
    )
    monkeypatch.setattr(bootstrap, "configured_embedder_choice", lambda: "local")
    monkeypatch.setattr(bootstrap, "configured_embedding_model", lambda: "test-model")


def _configure_status_host(mock_host: MagicMock, report: StatusReport) -> None:
    active = (
        PotInfo(pot_id=report.pot_id, name=report.active_pot, active=True)
        if report.active_pot
        else None
    )
    counts = dict(report.data_plane.get("counts", {}))
    mock_host.profile = report.profile
    mock_host.backend.profile = str(
        report.data_plane.get("backend_profile", "embedded")
    )
    mock_host.pots.list_pots.return_value = [active] if active else []
    mock_host.pots.active_pot.return_value = active
    mock_host.pots.aggregate_status.return_value = PotAggregateStatus(
        active_pot=active,
        pot_count=int(report.pot_summary.get("pot_count", bool(active))),
    )
    mock_host.graph.data_plane_status.return_value = DataPlaneStatus(
        pot_id=report.pot_id,
        backend_profile=mock_host.backend.profile,
        backend_ready=report.backend_ready,
        counts=counts,
    )
    mock_host.skills.nudge.return_value = report.skills
    mock_host.daemon.status.return_value = {"up": report.daemon_up}
    mock_host.graph_workbench.quality.return_value = _quality_summary()


def _quality_summary(*findings: GraphQualityFinding) -> GraphQualityResult:
    return GraphQualityResult(
        ok=True,
        pot_id="foo-pot",
        report="summary",
        status="watch" if findings else "ok",
        findings=findings,
        metrics={
            "total_findings": len(findings),
            "quality_counts": {"conflicting_claims": len(findings)},
        },
    )


def test_status_reports_open_quality_findings_and_names_them_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The backend's quality projection only counts claims; status asks the
    same summary ``graph quality`` answers, so open findings are visible and
    the next action names them."""
    report = StatusReport(
        pot_id="foo-pot",
        profile="local",
        daemon_up=True,
        active_pot="foo-pot",
        backend_ready=True,
        data_plane={"counts": {"claims": 3}},
    )
    mock_host = MagicMock()
    _configure_status_host(mock_host, report)
    mock_host.graph_workbench.quality.return_value = _quality_summary(
        GraphQualityFinding(
            finding_id="quality:conflicting-claims:owners",
            kind="conflicting-claims",
            severity="warning",
            summary="payments-api has two owners",
        )
    )
    _common.set_runtime(mock_host)
    monkeypatch.setattr(
        bootstrap, "resolve_pot_id", lambda _host, pot: pot or "foo-pot"
    )

    human = runner.invoke(cli_main.app, ["status"])
    machine = runner.invoke(cli_main.app, ["--json", "status"])

    assert human.exit_code == 0, human.stdout
    text = " ".join(human.stdout.split())
    assert "quality: watch (1 open findings)" in text
    assert "potpie graph quality summary --json" in text
    assert machine.exit_code == 0, machine.stdout
    payload = json.loads(machine.stdout)
    block = payload["data_plane"]["quality"]
    assert block["source"] == "quality_summary"
    assert block["open_findings"] == 1
    assert block["quality_counts"] == {"conflicting_claims": 1}
    assert "1 open graph quality finding(s)" in payload["recommended_next_action"]
    request = mock_host.graph_workbench.quality.call_args.kwargs
    assert request["report"] == "summary"


def test_status_survives_an_unavailable_quality_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = StatusReport(
        pot_id="foo-pot",
        profile="local",
        daemon_up=True,
        active_pot="foo-pot",
        backend_ready=True,
        data_plane={"counts": {"claims": 3}},
    )
    mock_host = MagicMock()
    _configure_status_host(mock_host, report)
    mock_host.graph_workbench.quality.side_effect = RuntimeError("store offline")
    _common.set_runtime(mock_host)
    monkeypatch.setattr(
        bootstrap, "resolve_pot_id", lambda _host, pot: pot or "foo-pot"
    )

    result = runner.invoke(cli_main.app, ["--json", "status"])

    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["data_plane"]["quality"]["findings_status"] == "unavailable"
    assert 'potpie resolve "<task>"' in payload["recommended_next_action"]


def test_status_default_emits_host_report(monkeypatch: pytest.MonkeyPatch) -> None:
    report = StatusReport(
        pot_id="foo-pot",
        profile="local",
        daemon_up=True,
        active_pot="foo-pot",
        backend_ready=True,
        data_plane={"counts": {"nodes": 3}},
        recommended_next_action="potpie ingest",
    )
    mock_host = MagicMock()
    _configure_status_host(mock_host, report)

    _common.set_runtime(mock_host)
    monkeypatch.setattr(
        bootstrap, "resolve_pot_id", lambda _host, pot: pot or "foo-pot"
    )

    result = runner.invoke(cli_main.app, ["status"])

    assert result.exit_code == 0, result.stdout
    assert "profile=local" in result.stdout
    assert "daemon=up" in result.stdout
    assert 'potpie resolve "<task>"' in result.stdout
    mock_host.graph.data_plane_status.assert_called_once_with("foo-pot")
    mock_host.skills.nudge.assert_called_once_with(agent="claude")


def test_status_uses_canonical_activation_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = StatusReport(
        pot_id="foo-pot",
        profile="local",
        daemon_up=True,
        active_pot="foo-pot",
        backend_ready=True,
        data_plane={"counts": {"nodes": 3}},
    )
    mock_host = MagicMock()
    _configure_status_host(mock_host, report)
    captured: list[dict[str, str]] = []

    class _CaptureOutcome:
        def __enter__(self):
            return None

        def __exit__(self, *_args) -> None:
            return None

    def _activation_outcome(**properties):
        captured.append(properties)
        return _CaptureOutcome()

    _common.set_runtime(mock_host)
    monkeypatch.setattr(
        bootstrap, "resolve_pot_id", lambda _host, pot: pot or "foo-pot"
    )
    monkeypatch.setattr(
        bootstrap,
        "activation_command_outcome",
        _activation_outcome,
    )

    result = runner.invoke(cli_main.app, ["status"])

    assert result.exit_code == 0, result.stdout
    assert captured == [{"command": "status", "result_kind": "status_result"}]


def test_status_host_flag_remains_compatible(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``status --host managed`` is the global option typed after the command."""
    from potpie.config import host_registry
    from tests.support.pot_directories import two_hosts

    report = StatusReport(
        pot_id="foo-pot",
        profile="local",
        daemon_up=True,
        active_pot="foo-pot",
        backend_ready=True,
    )
    mock_host = MagicMock()
    _configure_status_host(mock_host, report)
    _common.set_runtime(mock_host)
    monkeypatch.setattr(bootstrap, "resolve_pot_id", lambda _host, pot: pot or "pot_m2")
    two_hosts(monkeypatch)
    # The managed host's engine answers from the same in-process double; the
    # selector it is asked for is what proves the command went there.
    engine = _common.get_engine_client(runtime=mock_host)
    selectors: list[object] = []

    def _engine(selector: object) -> object:
        selectors.append(selector)
        return engine

    monkeypatch.setattr(
        _common, "_managed_connection", lambda: SimpleNamespace(engine=_engine)
    )

    cli_main.run_cli(["--json", "status", "--host", "managed"])

    payload = json.loads(capsys.readouterr().out)
    assert payload["profile"] == "managed"
    assert payload["active_pot"] == "api"
    assert len(selectors) == 1
    # One invocation only: the active host stays local.
    assert host_registry.persisted_origin() == "local"


def test_status_host_flag_without_a_value_names_the_global_option(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import typer

    with pytest.raises(typer.Exit) as exc_info:
        cli_main.run_cli(["--json", "status", "--host"])

    assert exc_info.value.exit_code == _common.EXIT_VALIDATION
    payload = json.loads(capsys.readouterr().out)
    assert payload["code"] == "usage_error"
    assert "global option" in payload["message"]


def test_status_non_default_pot_triggers_host_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called: list[bool] = []

    def _integration_status(*, verify: bool = False) -> None:
        called.append(True)

    monkeypatch.setattr(
        "potpie.cli.auth.auth_commands.integration_status",
        _integration_status,
    )
    report = StatusReport(
        pot_id="custom-pot",
        profile="local",
        daemon_up=False,
        active_pot="custom-pot",
        backend_ready=False,
    )
    mock_host = MagicMock()
    _configure_status_host(mock_host, report)
    _common.set_runtime(mock_host)
    monkeypatch.setattr(
        bootstrap,
        "resolve_pot_id",
        lambda _host, pot: pot or "custom-pot",
    )

    result = runner.invoke(cli_main.app, ["status", "--pot", "custom-pot"])

    assert result.exit_code == 0, result.stdout
    assert called == []
    assert "daemon=down" in result.stdout
    mock_host.graph.data_plane_status.assert_called_once_with("custom-pot")


def test_status_names_the_pot_it_reports_on_not_the_active_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = StatusReport(
        pot_id="pot-shop",
        profile="local",
        daemon_up=True,
        active_pot="personal",
        backend_ready=True,
    )
    mock_host = MagicMock()
    _configure_status_host(mock_host, report)
    mock_host.pots.list_pots.return_value = [
        PotInfo(pot_id="pot-personal", name="personal", active=True),
        PotInfo(pot_id="pot-shop", name="shop"),
    ]
    _common.set_runtime(mock_host)
    # The current repo is linked to `shop`, so status reports on it.
    monkeypatch.setattr(bootstrap, "resolve_pot_id", lambda _host, pot: "pot-shop")

    result = runner.invoke(cli_main.app, ["--json", "status"])

    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout)["active_pot"] == "shop"


def test_status_reports_daemon_down_when_its_lock_file_is_unreadable() -> None:
    report = StatusReport(
        pot_id="pot-shop",
        profile="local",
        daemon_up=True,
        active_pot="shop",
        backend_ready=True,
    )
    mock_host = MagicMock()
    _configure_status_host(mock_host, report)
    mock_host.daemon.status.side_effect = PermissionError("start lock")
    _common.set_runtime(mock_host)

    result = runner.invoke(cli_main.app, ["--json", "status"])

    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout)["daemon_up"] is False


def test_status_host_json_output(monkeypatch: pytest.MonkeyPatch) -> None:
    report = StatusReport(
        pot_id="foo-pot",
        profile="managed",
        daemon_up=True,
        active_pot="foo-pot",
        backend_ready=True,
    )
    mock_host = MagicMock()
    _configure_status_host(mock_host, report)
    _common.set_runtime(mock_host)
    monkeypatch.setattr(bootstrap, "resolve_pot_id", lambda _host, pot: "foo-pot")

    result = runner.invoke(cli_main.app, ["--json", "status"])

    assert result.exit_code == 0, result.stdout
    assert '"profile": "managed"' in result.stdout
    assert '"daemon_up": true' in result.stdout


def test_status_verify_points_to_auth_status() -> None:
    result = runner.invoke(cli_main.app, ["--json", "status", "--verify"])

    assert result.exit_code == 1, result.stdout
    payload = json.loads(result.stdout)
    assert payload["code"] == "validation_error"
    assert "potpie auth status --verify" in payload["recommended_next_action"]


def test_status_verify_emits_expected_failure_activation_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _install_product_sink(monkeypatch)

    result = runner.invoke(cli_main.app, ["status", "--verify"])

    assert result.exit_code == 1, result.stdout
    outcome_events = [
        event
        for event in events
        if event.name == "cli_onboarding_activation_command_outcome"
    ]
    assert len(outcome_events) == 1
    assert outcome_events[0].properties["command"] == "status"
    assert outcome_events[0].properties["outcome"] == "expected_failed"
    assert outcome_events[0].properties["result_kind"] == "status_result"
    assert outcome_events[0].properties["failure_category"] == "validation"


def test_doctor_json_includes_backend_readiness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Pot:
        pot_id = "foo-pot"

    class _LedgerStatus:
        available = True
        binding = "none"

    mock_host = MagicMock()
    mock_host.daemon.status.return_value = {"mode": "in_process"}
    mock_host.backend.profile = "memory"
    mock_host.backend.capabilities.return_value = BackendCapabilities(
        profile="memory",
        mutation=True,
        claim_query=True,
    )
    mock_host.backend.mutation.readiness.return_value = BackendReadiness(
        profile="memory",
        ready=False,
        detail="mutation store is unavailable",
        capability_ready={"mutation": False},
    )
    mock_host.pots.active_pot.return_value = _Pot()
    mock_host.ledger.status.return_value = _LedgerStatus()
    _common.set_runtime(mock_host)

    result = runner.invoke(cli_main.app, ["--json", "doctor"])

    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["backend_ready"] is False
    assert payload["backend_readiness"]["detail"] == "mutation store is unavailable"
    assert payload["backend_readiness"]["capability_ready"] == {"mutation": False}
    assert payload["active_pot"] == "foo-pot"
    assert "graph status" in payload["recommended_next_action"]


def test_default_host_mode_rejects_invalid_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONTEXT_ENGINE_HOST_MODE", "deamon")

    with pytest.raises(ValueError, match="CONTEXT_ENGINE_HOST_MODE"):
        default_host_mode()


def test_setup_help_names_the_embedding_extras() -> None:
    result = runner.invoke(
        cli_main.app,
        ["setup", "--help"],
        color=False,
        env={"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "200"},
    )

    assert result.exit_code == 0, result.output
    # Rich wraps long option help across panel borders; drop the box glyphs
    # before joining so a phrase split over two lines still matches.
    text = " ".join(result.stdout.replace("│", " ").split())
    assert "potpie[embeddings] or potpie[embeddings-gpu] extra" in text


def test_setup_dry_run_preview(monkeypatch: pytest.MonkeyPatch) -> None:
    metrics = _FakeSetupMetrics()

    mock_host = MagicMock()
    mock_host.profile = "local"
    mock_host.backend.profile = "falkordb"
    mock_host.daemon.in_process = True
    preview = SetupPreview(
        plan=SetupPlan(mode="local", host_mode="in_process", backend="falkordb"),
        steps=(
            PlannedSetupStep(
                "config",
                hard=True,
                owner="config",
                action="write config",
            ),
        ),
    )
    mock_host.setup.preview.return_value = preview

    _patch_local_setup_host(monkeypatch, mock_host)
    monkeypatch.setattr(
        "potpie.cli.ui.setup_ux.rich_enabled",
        lambda **_k: False,
    )
    monkeypatch.setattr(bootstrap, "sentry_metrics_runtime", metrics, raising=False)
    migrated = []
    monkeypatch.setattr(
        bootstrap, "_migrate_home_before_setup", lambda: migrated.append(True)
    )

    result = runner.invoke(cli_main.app, ["setup", "--dry-run"])

    assert result.exit_code == 0, result.stdout
    mock_host.setup.preview.assert_called_once()
    mock_host.setup.run.assert_not_called()
    assert migrated == []  # a preview never upgrades or backs up the home
    assert "config" in result.stdout or "steps" in result.stdout
    assert metrics.calls == [
        _MetricCall(
            "ce.setup.runs_total",
            {
                "result": "dry_run",
                "backend": "falkordb",
                "host_mode": "in_process",
                "scan": False,
                "dry_run": True,
            },
        ),
    ]


def test_setup_success_emits_run_and_step_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = _FakeSetupMetrics()
    steps = (
        StepResult("config", DONE, hard=True),
        StepResult("source", DONE, hard=False),
    )
    mock_host = MagicMock()
    mock_host.profile = "local"
    mock_host.backend.profile = "falkordb"
    mock_host.daemon.in_process = False

    _patch_local_setup_host(monkeypatch, mock_host)
    monkeypatch.setattr(
        bootstrap.setup_ux,
        "run_setup_plain",
        lambda _setup, plan, **_kwargs: SetupReport(plan=plan, steps=steps),
    )
    monkeypatch.setattr(
        "potpie.cli.ui.setup_ux.rich_enabled",
        lambda **_k: False,
    )
    monkeypatch.setattr(bootstrap, "sentry_metrics_runtime", metrics, raising=False)

    result = runner.invoke(
        cli_main.app,
        [
            "setup",
            "--repo",
            "/private/project",
            "--pot",
            "customer-pot",
            "--agent",
            "gpt-9",
            "--scan",
            "--yes",
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert metrics.calls == [
        _MetricCall(
            "ce.setup.runs_total",
            {
                "result": "ok",
                "backend": "falkordb",
                "host_mode": "daemon",
                "scan": True,
                "dry_run": False,
            },
        ),
        _MetricCall(
            "ce.setup.step_total",
            {"step": "config", "state": "done", "hard": True},
        ),
        _MetricCall(
            "ce.setup.step_total",
            {"step": "source", "state": "done", "hard": False},
        ),
    ]
    for call in metrics.calls:
        assert "repo" not in call.attributes
        assert "pot" not in call.attributes
        assert "agent" not in call.attributes
        assert "/private/project" not in call.attributes.values()
        assert "customer-pot" not in call.attributes.values()
        assert "gpt-9" not in call.attributes.values()


def test_setup_degraded_report_preserves_exit_code_and_emits_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = _FakeSetupMetrics()
    steps = (StepResult("backend.provision", FAILED, hard=True),)
    report = SetupReport(plan=SetupPlan(), steps=steps)
    assert not report.ok
    mock_host = MagicMock()
    mock_host.profile = "local"
    mock_host.backend.profile = "falkordb"
    mock_host.daemon.in_process = False

    _patch_local_setup_host(monkeypatch, mock_host)
    monkeypatch.setattr(
        bootstrap.setup_ux,
        "run_setup_plain",
        lambda _setup, plan, **_kwargs: SetupReport(plan=plan, steps=steps),
    )
    monkeypatch.setattr(
        "potpie.cli.ui.setup_ux.rich_enabled",
        lambda **_k: False,
    )
    monkeypatch.setattr(bootstrap, "sentry_metrics_runtime", metrics, raising=False)

    result = runner.invoke(cli_main.app, ["setup", "--yes"])

    assert result.exit_code == EXIT_DEGRADED, result.stdout
    assert metrics.calls == [
        _MetricCall(
            "ce.setup.runs_total",
            {
                "result": "degraded",
                "backend": "falkordb",
                "host_mode": "daemon",
                "scan": False,
                "dry_run": False,
            },
        ),
        _MetricCall(
            "ce.setup.step_total",
            {"step": "backend.provision", "state": "failed", "hard": True},
        ),
    ]


def test_setup_interrupt_emits_cancelled_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_host = MagicMock()
    mock_host.profile = "local"
    mock_host.backend.profile = "falkordb"
    mock_host.daemon.in_process = False
    captured: list[tuple[str, str, bool]] = []

    def _interrupt_setup(_setup, _plan, **kwargs) -> None:
        kwargs["observer"].step_started(step="backend.provision", hard=True)
        raise KeyboardInterrupt

    def _capture_incomplete(
        *,
        plan: SetupPlan,
        incomplete_kind: str,
        duration_ms: int,
        failure_stage: str,
        dry_run: bool = False,
    ) -> None:
        del plan, duration_ms
        captured.append((incomplete_kind, failure_stage, dry_run))

    _patch_local_setup_host(monkeypatch, mock_host)
    monkeypatch.setattr(
        bootstrap.setup_ux,
        "run_setup_plain",
        _interrupt_setup,
    )
    monkeypatch.setattr(
        "potpie.cli.ui.setup_ux.rich_enabled",
        lambda **_k: False,
    )
    monkeypatch.setattr(
        bootstrap,
        "capture_setup_incomplete",
        _capture_incomplete,
    )

    result = runner.invoke(cli_main.app, ["setup", "--yes"])

    assert result.exit_code == 130
    assert captured == [("cancelled", "backend.provision", False)]


def _capture_setup_incomplete_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, str, bool]]:
    captured: list[tuple[str, str, bool]] = []

    def _capture_incomplete(
        *,
        plan: SetupPlan,
        incomplete_kind: str,
        duration_ms: int,
        failure_stage: str,
        dry_run: bool = False,
    ) -> None:
        del plan, duration_ms
        captured.append((incomplete_kind, failure_stage, dry_run))

    monkeypatch.setattr(bootstrap, "capture_setup_incomplete", _capture_incomplete)
    return captured


def test_setup_dry_run_interrupt_during_preview_emits_cancelled_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_host = MagicMock()
    mock_host.profile = "local"
    mock_host.backend.profile = "falkordb"
    mock_host.daemon.in_process = True
    mock_host.setup.preview.side_effect = KeyboardInterrupt
    captured = _capture_setup_incomplete_calls(monkeypatch)

    _patch_local_setup_host(monkeypatch, mock_host)
    monkeypatch.setattr(
        "potpie.cli.ui.setup_ux.rich_enabled",
        lambda **_k: False,
    )

    result = runner.invoke(cli_main.app, ["setup", "--dry-run"])

    assert result.exit_code == 130
    assert captured == [("cancelled", "setup_execution", True)]
    mock_host.setup.run.assert_not_called()


def test_setup_dry_run_interrupt_during_daemon_status_emits_cancelled_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_host = MagicMock()
    mock_host.profile = "local"
    mock_host.backend.profile = "falkordb"
    mock_host.daemon.in_process = False
    mock_host.daemon.status.side_effect = KeyboardInterrupt
    captured = _capture_setup_incomplete_calls(monkeypatch)

    _patch_local_setup_host(monkeypatch, mock_host)
    monkeypatch.setattr(
        "potpie.cli.ui.setup_ux.rich_enabled",
        lambda **_k: False,
    )

    result = runner.invoke(cli_main.app, ["setup", "--dry-run"])

    assert result.exit_code == 130
    assert captured == [("cancelled", "setup_execution", True)]
    mock_host.setup.preview.assert_not_called()
    mock_host.setup.run.assert_not_called()


def test_doctor_emits_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_caps = MagicMock()
    mock_caps.implemented.return_value = ["graph.read", "graph.write"]
    mock_host = MagicMock()
    mock_host.backend.profile = "falkordb"
    mock_host.backend.capabilities.return_value = mock_caps
    mock_host.backend.mutation.readiness.return_value = BackendReadiness(
        profile="falkordb",
        ready=True,
        capability_ready={"mutation": True},
    )
    mock_host.pots.active_pot.return_value = None
    mock_host.daemon.status.return_value = {"mode": "in_process", "up": True}
    mock_host.ledger.status.return_value = MagicMock(available=True, binding="local")

    _common.set_runtime(mock_host)

    result = runner.invoke(cli_main.app, ["doctor"])

    assert result.exit_code == 0, result.stdout
    assert "falkordb" in result.stdout
    assert "graph.read" in result.stdout


# ---------------------------------------------------------------------------
# doctor — audit-26: effective repo pot fields
# ---------------------------------------------------------------------------


def _make_doctor_host(
    *,
    active_pot_id: str | None,
    repo_default: str | None,
) -> MagicMock:
    class _Pot:
        def __init__(self, pid: str) -> None:
            self.pot_id = pid

    class _LedgerStatus:
        available = True
        binding = "none"

    mock_host = MagicMock()
    mock_host.backend.profile = "memory"
    mock_host.backend.capabilities.return_value = BackendCapabilities(
        profile="memory", mutation=True, claim_query=True
    )
    mock_host.backend.mutation.readiness.return_value = BackendReadiness(
        profile="memory", ready=True, capability_ready={"mutation": True}
    )
    mock_host.daemon.status.return_value = {"mode": "in_process", "up": True}
    mock_host.ledger.status.return_value = _LedgerStatus()
    mock_host.pots.active_pot.return_value = (
        _Pot(active_pot_id) if active_pot_id else None
    )
    mock_host.pots.repo_default.return_value = repo_default
    known_pot_ids = {pid for pid in (active_pot_id, repo_default) if pid}
    mock_host.pots.list_pots.return_value = [_Pot(pid) for pid in sorted(known_pot_ids)]
    # Repo→pot resolution reads the pot service's one-call repo source index;
    # a bare MagicMock would answer it with an empty iterator anyway.
    mock_host.pots.list_repo_sources.return_value = []
    return mock_host


def test_doctor_json_includes_effective_and_default_repo_pot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """doctor JSON includes effective_current_repo_pot and repo_default_pot."""
    mock_host = _make_doctor_host(
        active_pot_id="pot-active", repo_default="pot-default"
    )
    _common.set_runtime(mock_host)
    monkeypatch.setattr(
        bootstrap, "current_repo_identity_for_cli", lambda: "github.com/acme/shop"
    )

    result = runner.invoke(cli_main.app, ["--json", "doctor"])

    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["active_pot"] == "pot-active"
    assert payload["repo_default_pot"] == "pot-default"
    # effective uses repo default when set
    assert payload["effective_current_repo_pot"] == "pot-default"


def test_doctor_json_effective_falls_back_to_active_when_no_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When no repo default is set, effective_current_repo_pot equals active_pot."""
    mock_host = _make_doctor_host(active_pot_id="pot-active", repo_default=None)
    _common.set_runtime(mock_host)
    monkeypatch.setattr(
        bootstrap, "current_repo_identity_for_cli", lambda: "github.com/acme/shop"
    )

    result = runner.invoke(cli_main.app, ["--json", "doctor"])

    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["repo_default_pot"] is None
    assert payload["effective_current_repo_pot"] == "pot-active"


def test_doctor_json_effective_prefers_single_linked_repo_pot_over_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When exactly one linked repo pot exists, doctor matches CLI resolution."""

    class _NamedPot:
        def __init__(self, pid: str, name: str) -> None:
            self.pot_id = pid
            self.name = name

    class _RepoSource:
        pot_id = "pot-linked"
        pot_name = "linked"
        name = "github.com/acme/shop"
        location = "github.com/acme/shop"

    mock_host = _make_doctor_host(
        active_pot_id="pot-active",
        repo_default=None,
    )
    mock_host.graph.data_plane_status.side_effect = AssertionError(
        "doctor effective-pot lookup should not fetch graph counts"
    )
    mock_host.pots.list_pots.return_value = [
        _NamedPot("pot-active", "active"),
        _NamedPot("pot-linked", "linked"),
    ]
    mock_host.pots.list_repo_sources.return_value = [_RepoSource()]
    _common.set_runtime(mock_host)
    monkeypatch.setattr(
        bootstrap, "current_repo_identity_for_cli", lambda: "github.com/acme/shop"
    )
    monkeypatch.setattr(
        _common, "_current_git_remote", lambda cwd: "github.com/acme/shop"
    )

    result = runner.invoke(cli_main.app, ["--json", "doctor"])

    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["repo_default_pot"] is None
    assert payload["active_pot"] == "pot-active"
    assert payload["effective_current_repo_pot"] == "pot-linked"


def test_doctor_json_no_repo_identity_leaves_effective_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Outside a git repo, effective_current_repo_pot and repo_default_pot are None."""
    mock_host = _make_doctor_host(active_pot_id="pot-active", repo_default=None)
    _common.set_runtime(mock_host)
    monkeypatch.setattr(bootstrap, "current_repo_identity_for_cli", lambda: None)

    result = runner.invoke(cli_main.app, ["--json", "doctor"])

    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["repo_default_pot"] is None
    assert payload["effective_current_repo_pot"] is None


def test_doctor_human_output_includes_repo_line_when_in_repo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plain-text doctor output includes a repo → effective-pot line."""
    mock_host = _make_doctor_host(
        active_pot_id="pot-active", repo_default="pot-default"
    )
    _common.set_runtime(mock_host)
    monkeypatch.setattr(
        bootstrap, "current_repo_identity_for_cli", lambda: "github.com/acme/shop"
    )

    result = runner.invoke(cli_main.app, ["doctor"])

    assert result.exit_code == 0, result.stdout
    assert "github.com/acme/shop" in result.stdout
    assert "pot-default" in result.stdout


def test_doctor_reports_embedded_graph_servers_for_the_lite_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Leaked embedded graph servers are reported, never stopped, by doctor."""
    from potpie_context_engine.adapters.outbound.graph import falkordb_writer

    report = {
        "running": 2,
        "for_this_graph": 1,
        "unattributed": [{"pid": 4242, "started_at": 0.0}],
        "detail": "1 embedded graph server(s) are running that this graph does not use",
    }
    paths: list[str] = []

    def _report(path: str) -> dict:
        paths.append(path)
        return report

    monkeypatch.setattr(falkordb_writer, "embedded_server_report", _report)
    db_path = str(tmp_path / "doctor-graph.db")
    monkeypatch.setenv("FALKORDB_LITE_PATH", db_path)
    mock_host = _make_doctor_host(active_pot_id="pot-active", repo_default=None)
    mock_host.backend.profile = "falkordb_lite"
    _common.set_runtime(mock_host)
    monkeypatch.setattr(bootstrap, "current_repo_identity_for_cli", lambda: None)

    result = runner.invoke(cli_main.app, ["--json", "doctor"])

    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout)["embedded_graph_servers"] == report
    assert paths == [db_path]

    human = runner.invoke(cli_main.app, ["doctor"])
    assert human.exit_code == 0, human.stdout
    assert "embedded servers: 1 embedded graph server(s)" in human.stdout


def test_doctor_reports_no_embedded_graph_servers_for_other_profiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_host = _make_doctor_host(active_pot_id="pot-active", repo_default=None)
    _common.set_runtime(mock_host)
    monkeypatch.setattr(bootstrap, "current_repo_identity_for_cli", lambda: None)

    result = runner.invoke(cli_main.app, ["--json", "doctor"])

    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout)["embedded_graph_servers"] is None
