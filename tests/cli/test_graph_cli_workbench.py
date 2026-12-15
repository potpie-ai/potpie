"""Graph CLI proposal, commit, bulk ingestion and history contracts."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from potpie_context_engine.core.graph_history import (
    GraphHistoryEntry,
    GraphHistoryResult,
)
from potpie_context_engine.core.graph_plans import (
    GraphIngestionVerificationResult,
)
from typer.testing import CliRunner

from potpie.cli.commands import _common, graph
from tests.graph_cli_results import _commit_result
from tests.graph_cli_support import (
    _assert_graph_envelope,
    _bulk_mutation_payload,
    _Graph,
    _Host,
    _plain_cli_output,
    _valid_mutation_payload,
)
from tests.graph_cli_support import graph_cli_state as graph_cli_state
from tests.graph_cli_workbench_doubles import (
    CommitRecorder,
    ProposalRecorder,
    _proposal,
)

pytestmark = pytest.mark.unit


def test_graph_propose_rejection_emits_result_without_committing(tmp_path) -> None:
    _common.set_json(True)
    proposal = _proposal(
        ok=False,
        status="invalid",
        issues=(
            {
                "code": "invalid_endpoints",
                "message": "invalid endpoint pair",
                "severity": "error",
                "op_index": 0,
            },
        ),
    )
    workbench = BulkRecorder(proposal=proposal, commit_result=_commit_result())
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))
    payload_file = tmp_path / "mutation.json"
    payload_file.write_text(json.dumps(_valid_mutation_payload()), encoding="utf-8")

    result = CliRunner().invoke(
        graph.graph_app,
        ["propose", "--file", str(payload_file)],
    )

    assert result.exit_code == 1
    emitted = json.loads(result.output)
    detail = _assert_graph_envelope(emitted, "graph.propose", ok=False)
    assert detail == {}
    assert emitted["error"]["code"] == "invalid_endpoints"
    assert emitted["error"]["detail"]["status"] == "invalid"
    assert emitted["error"]["detail"]["issues"][0]["code"] == "invalid_endpoints"
    assert workbench.commit_calls == []


def test_graph_propose_returns_persisted_plan_envelope(tmp_path) -> None:
    _common.set_json(True)
    workbench = ProposalRecorder(proposal=_proposal())
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))
    payload_file = tmp_path / "mutation.json"
    payload_file.write_text(json.dumps(_valid_mutation_payload()), encoding="utf-8")

    result = CliRunner().invoke(
        graph.graph_app,
        ["propose", "--file", str(payload_file), "--ttl", "30m"],
    )

    assert result.exit_code == 0, result.output
    emitted = json.loads(result.output)
    body = _assert_graph_envelope(emitted, "graph.propose")
    assert body["plan_id"] == "mutation-plan:test"
    assert body["status"] == "validated"
    assert workbench.propose_calls[0][1:] == ("p", 1800)


def test_graph_propose_passes_approved_by_through(tmp_path) -> None:
    _common.set_json(True)
    workbench = ProposalRecorder(proposal=_proposal(status="validated", risk="medium"))
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))
    payload_file = tmp_path / "mutation.json"
    payload_file.write_text(json.dumps(_valid_mutation_payload()), encoding="utf-8")

    result = CliRunner().invoke(
        graph.graph_app,
        ["propose", "--file", str(payload_file), "--approved-by", "user:alice"],
    )

    assert result.exit_code == 0, result.output
    assert workbench.propose_approvals == ["user:alice"]


def test_graph_propose_without_the_flag_sends_no_approval(tmp_path) -> None:
    _common.set_json(True)
    workbench = ProposalRecorder(proposal=_proposal())
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))
    payload_file = tmp_path / "mutation.json"
    payload_file.write_text(json.dumps(_valid_mutation_payload()), encoding="utf-8")

    result = CliRunner().invoke(
        graph.graph_app, ["propose", "--file", str(payload_file)]
    )

    assert result.exit_code == 0, result.output
    assert workbench.propose_approvals == [None]


def test_graph_propose_help_names_pre_approval() -> None:
    result = CliRunner().invoke(graph.graph_app, ["propose", "--help"])

    assert result.exit_code == 0
    text = " ".join(re.sub(r"[│╭╮╰╯─]", " ", _plain_cli_output(result.output)).split())
    assert "--approved-by" in text
    assert "pre-approves" in text


def test_graph_commit_applies_plan_id_only() -> None:
    _common.set_json(True)
    workbench = CommitRecorder(commit_result=_commit_result())
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))

    result = CliRunner().invoke(
        graph.graph_app,
        ["commit", "mutation-plan:test"],
    )

    assert result.exit_code == 0, result.output
    emitted = json.loads(result.output)
    body = _assert_graph_envelope(emitted, "graph.commit")
    assert body["status"] == "committed"
    assert body["mutation_id"] == "mutation-1"
    assert workbench.commit_calls == [("mutation-plan:test", "p", None, False)]


def test_graph_commit_verify_passes_hard_gate_flag() -> None:
    _common.set_json(True)
    workbench = CommitRecorder(commit_result=_commit_result())
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))

    result = CliRunner().invoke(
        graph.graph_app,
        ["commit", "mutation-plan:test", "--verify"],
    )

    assert result.exit_code == 0, result.output
    emitted = json.loads(result.output)
    body = _assert_graph_envelope(emitted, "graph.commit")
    assert body["status"] == "committed"
    assert body["verification"]["status"] == "ok"
    assert workbench.commit_calls == [("mutation-plan:test", "p", None, True)]
    # The receipt comes back before the readback, which runs as its own read.
    assert workbench.deferred_verification == [True]
    assert workbench.verify_calls == [("mutation-plan:test", "p")]


def test_graph_commit_verify_exits_nonzero_when_gate_fails() -> None:
    _common.set_json(True)
    verification = GraphIngestionVerificationResult(
        ok=False,
        status="degraded",
        plan_id="mutation-plan:test",
        pot_id="p",
        claim_keys=("claim:test",),
        missing_claim_keys=("claim:test",),
        quality_status="ok",
        detail="committed plan did not read back all expected claim keys",
        recommended_next_action="Inspect graph history for the plan.",
    )
    workbench = CommitRecorder(commit_result=_commit_result(verification=verification))
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))

    result = CliRunner().invoke(
        graph.graph_app,
        ["commit", "mutation-plan:test", "--verify"],
    )

    assert result.exit_code == 1
    emitted = json.loads(result.output)
    body = _assert_graph_envelope(emitted, "graph.commit")
    assert body["status"] == "committed"
    assert body["verification"]["ok"] is False
    assert body["verification"]["missing_claim_keys"] == ["claim:test"]


def test_graph_commit_rejects_raw_payload_option() -> None:
    _common.set_json(True)
    workbench = CommitRecorder(commit_result=_commit_result())
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))

    result = CliRunner().invoke(
        graph.graph_app,
        ["commit", "mutation-plan:test", "--file", "mutation.json"],
    )

    assert result.exit_code != 0
    assert workbench.commit_calls == []


def test_graph_commit_verify_exits_zero_when_only_quality_regressed() -> None:
    """The commit landed (`ok: true`); a quality regression is a warning, not a
    failed write, so a script never retries a commit that went through."""
    _common.set_json(True)
    verification = GraphIngestionVerificationResult(
        ok=False,
        status="degraded",
        plan_id="mutation-plan:test",
        pot_id="p",
        claim_keys=("claim:test",),
        readback_claim_keys=("claim:test",),
        readback_count=1,
        quality_status="watch",
        quality_regressions={"conflicting_claims": {"before": 0, "after": 1}},
        detail="quality findings increased after commit",
        recommended_next_action="Run the affected graph quality reports.",
    )
    workbench = CommitRecorder(commit_result=_commit_result(verification=verification))
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))

    result = CliRunner().invoke(
        graph.graph_app,
        ["commit", "mutation-plan:test", "--verify"],
    )

    assert result.exit_code == 0, result.output
    emitted = json.loads(result.output)
    body = _assert_graph_envelope(emitted, "graph.commit")
    assert body["status"] == "committed"
    assert body["verification"]["status"] == "degraded"
    assert body["verification"]["ok"] is False
    assert any(
        "post-commit verification degraded: quality findings increased" in warning
        for warning in emitted["warnings"]
    )


def test_graph_commit_verify_exits_nonzero_when_a_committed_claim_is_missing() -> None:
    _common.set_json(True)
    verification = GraphIngestionVerificationResult(
        ok=False,
        status="failed",
        plan_id="mutation-plan:test",
        pot_id="p",
        claim_keys=("claim:test",),
        missing_claim_keys=("claim:test",),
        readback_count=0,
        detail="committed claim did not read back",
    )
    workbench = CommitRecorder(commit_result=_commit_result(verification=verification))
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))

    result = CliRunner().invoke(
        graph.graph_app,
        ["commit", "mutation-plan:test", "--verify"],
    )

    assert result.exit_code == _common.EXIT_VALIDATION, result.output


def test_graph_commit_verify_help_says_what_exits_nonzero() -> None:
    result = CliRunner().invoke(graph.graph_app, ["commit", "--help"])

    assert result.exit_code == 0
    # Rich wraps option help inside a bordered panel, so the border glyphs
    # land mid-sentence; drop them before looking for the phrase.
    text = " ".join(re.sub(r"[│╭╮╰╯─]", " ", _plain_cli_output(result.output)).split())
    assert "a quality regression alone is reported" in text


class BulkRecorder(ProposalRecorder, CommitRecorder):
    def __init__(self, *, proposal, commit_result):
        ProposalRecorder.__init__(self, proposal=proposal)
        CommitRecorder.__init__(self, commit_result=commit_result)


def test_graph_bulk_apply_chunks_and_commits(tmp_path) -> None:
    _common.set_json(True)
    workbench = BulkRecorder(proposal=_proposal(), commit_result=_commit_result())
    graph_service = _Graph()
    _common.set_runtime(_Host(graph_service, graph_workbench=workbench))
    payload_file = tmp_path / "bulk.json"
    manifest_file = tmp_path / "manifest.json"
    payload_file.write_text(json.dumps(_bulk_mutation_payload(3)), encoding="utf-8")

    result = CliRunner().invoke(
        graph.graph_app,
        [
            "bulk",
            "apply",
            "--file",
            str(payload_file),
            "--chunk-size",
            "2",
            "--manifest",
            str(manifest_file),
            "--verify",
        ],
    )

    assert result.exit_code == 0, result.output
    emitted = json.loads(result.output)
    body = _assert_graph_envelope(emitted, "graph.bulk.apply")
    assert body["status"] == "committed"
    assert body["chunks_total"] == 2
    assert body["chunks_attempted"] == 2
    assert body["chunks_committed"] == 2
    assert body["operations_committed"] == 3
    assert body["verification"]["counts"] == {"claims": 3}
    assert len(workbench.propose_calls) == 2
    assert len(workbench.commit_calls) == 2
    assert len(workbench.propose_calls[0][0]["operations"]) == 2
    assert len(workbench.propose_calls[1][0]["operations"]) == 1
    assert workbench.propose_calls[0][0]["idempotency_key"] == "bulk:test:chunk-0001"
    assert workbench.propose_calls[1][0]["idempotency_key"] == "bulk:test:chunk-0002"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["status"] == "committed"
    assert manifest["chunks_committed"] == 2
    # Chunks commit like `graph commit`: the receipt first, verification after.
    assert workbench.deferred_verification == [True, True]
    assert len(workbench.verify_calls) == 2


class _DaemonDropsOnSecondProposal(BulkRecorder):
    def propose(self, payload, **kwargs):
        if len(self.propose_calls) == 1:
            self.propose_calls.append((payload, None, None))
            raise ConnectionError("daemon went away")
        return super().propose(payload, **kwargs)


def test_graph_bulk_apply_records_a_daemon_error_in_the_manifest(tmp_path) -> None:
    # A daemon error mid-run used to escape the loop and leave the manifest at
    # `ok: true, status: running`, with no record of which chunk failed.
    _common.set_json(True)
    workbench = _DaemonDropsOnSecondProposal(
        proposal=_proposal(), commit_result=_commit_result()
    )
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))
    payload_file = tmp_path / "bulk.json"
    manifest_file = tmp_path / "manifest.json"
    payload_file.write_text(json.dumps(_bulk_mutation_payload(3)), encoding="utf-8")

    result = CliRunner().invoke(
        graph.graph_app,
        [
            "bulk",
            "apply",
            "--file",
            str(payload_file),
            "--chunk-size",
            "1",
            "--manifest",
            str(manifest_file),
        ],
    )

    assert result.exit_code == 1, result.output
    _assert_graph_envelope(json.loads(result.output), "graph.bulk.apply", ok=False)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["ok"] is False
    assert manifest["status"] == "partial"
    assert manifest["chunks_committed"] == 1
    assert [chunk["status"] for chunk in manifest["chunks"]] == [
        "committed",
        "proposal_failed",
    ]
    assert manifest["issues"][0]["chunk"] == 2
    assert len(workbench.propose_calls) == 2


def _run_bulk(tmp_path, *flags):
    payload_file = tmp_path / "bulk.json"
    manifest_file = tmp_path / "manifest.json"
    payload_file.write_text(json.dumps(_bulk_mutation_payload(2)), encoding="utf-8")
    result = CliRunner().invoke(
        graph.graph_app,
        [
            "bulk",
            "apply",
            "--file",
            str(payload_file),
            "--chunk-size",
            "1",
            "--manifest",
            str(manifest_file),
            *flags,
        ],
    )
    return result, json.loads(manifest_file.read_text(encoding="utf-8"))


def test_graph_bulk_apply_keeps_an_unknown_commit_outcome_visible(
    tmp_path, monkeypatch
) -> None:
    # A lost commit response may still have applied the chunk; recording it as
    # a plain failure invites a resume that applies it twice.
    from potpie.cli import commit_recovery

    def lost_response(*_args, history_command, **_kwargs):
        raise _common.EngineClientError(
            SimpleNamespace(
                code="transport_failed",
                message="response lost",
                category="protocol_transport",
                details={"outcome_unknown": True},
                recommended_next_action=history_command,
            )
        )

    monkeypatch.setattr(commit_recovery, "commit_with_recovery", lost_response)
    _common.set_json(True)
    workbench = BulkRecorder(proposal=_proposal(), commit_result=_commit_result())
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))

    result, manifest = _run_bulk(tmp_path)

    assert result.exit_code == 1, result.output
    chunk = manifest["chunks"][0]
    assert chunk["status"] == "commit_outcome_unknown"
    assert chunk["outcome_unknown"] is True
    assert "graph history --plan" in chunk["history_command"]
    assert manifest["issues"][0]["code"] == "commit_outcome_unknown"
    emitted = json.loads(result.output)
    assert "may already be applied" in emitted["recommended_next_action"]


def test_graph_bulk_apply_records_a_failed_verify_status_in_the_manifest(
    tmp_path,
) -> None:
    _common.set_json(True)
    graph_service = _Graph()

    def unavailable(pot_id):
        raise ConnectionError("daemon went away")

    graph_service.data_plane_status = unavailable
    workbench = BulkRecorder(proposal=_proposal(), commit_result=_commit_result())
    _common.set_runtime(_Host(graph_service, graph_workbench=workbench))

    result, manifest = _run_bulk(tmp_path, "--verify")

    assert result.exit_code == 1, result.output
    assert manifest["ok"] is False
    assert manifest["status"] == "partial"
    assert manifest["chunks_committed"] == 2
    assert manifest["verification"]["status"] == "unavailable"
    assert manifest["issues"][-1]["code"] == "verification_unavailable"
    next_action = json.loads(result.output)["recommended_next_action"]
    assert "do not rerun" in next_action
    assert "graph status --pot p" in next_action


def test_graph_bulk_recovery_commands_name_a_managed_host(
    tmp_path, monkeypatch
) -> None:
    # Suggested commands run later without --host; a bare pot ID would send
    # them to the local host instead of the managed one this run used.
    monkeypatch.setattr(graph, "current_origin", lambda: "managed")
    _common.set_json(True)
    graph_service = _Graph()

    def unavailable(pot_id):
        raise ConnectionError("daemon went away")

    graph_service.data_plane_status = unavailable
    workbench = BulkRecorder(proposal=_proposal(), commit_result=_commit_result())
    _common.set_runtime(_Host(graph_service, graph_workbench=workbench))

    result, _manifest = _run_bulk(tmp_path, "--verify")

    next_action = json.loads(result.output)["recommended_next_action"]
    assert "graph status --pot managed:p" in next_action


def test_graph_bulk_dry_run_with_failed_verify_does_not_claim_commits(
    tmp_path,
) -> None:
    _common.set_json(True)
    graph_service = _Graph()

    def unavailable(pot_id):
        raise ConnectionError("daemon went away")

    graph_service.data_plane_status = unavailable
    workbench = BulkRecorder(proposal=_proposal(), commit_result=_commit_result())
    _common.set_runtime(_Host(graph_service, graph_workbench=workbench))

    result, manifest = _run_bulk(tmp_path, "--dry-run", "--verify")

    assert result.exit_code == 1, result.output
    assert manifest["chunks_committed"] == 0
    assert workbench.commit_calls == []
    next_action = json.loads(result.output)["recommended_next_action"]
    assert "committed" not in next_action.replace("nothing was committed", "")
    assert "without --dry-run" in next_action


def test_graph_bulk_apply_manifest_is_not_terminal_while_verifying(tmp_path) -> None:
    # An interrupted status read must not leave a committed-and-done manifest.
    _common.set_json(True)
    graph_service = _Graph()
    seen = {}
    manifest_file = tmp_path / "manifest.json"
    real_status = graph_service.data_plane_status

    def observe(pot_id):
        seen.update(json.loads(manifest_file.read_text(encoding="utf-8")))
        return real_status(pot_id)

    graph_service.data_plane_status = observe
    workbench = BulkRecorder(proposal=_proposal(), commit_result=_commit_result())
    _common.set_runtime(_Host(graph_service, graph_workbench=workbench))

    result, manifest = _run_bulk(tmp_path, "--verify")

    assert result.exit_code == 0, result.output
    assert seen["status"] == "running"
    assert seen["chunks_committed"] == 2
    assert seen["verification"] == {"status": "pending"}
    assert manifest["status"] == "committed"
    assert manifest["verification"]["counts"]


def test_graph_bulk_apply_dry_run_does_not_commit(tmp_path) -> None:
    _common.set_json(True)
    workbench = BulkRecorder(proposal=_proposal(), commit_result=_commit_result())
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))
    payload_file = tmp_path / "bulk.ndjson"
    lines = [json.dumps(op) for op in _bulk_mutation_payload(2)["operations"]]
    payload_file.write_text("\n".join(lines), encoding="utf-8")

    result = CliRunner().invoke(
        graph.graph_app,
        [
            "bulk",
            "apply",
            "--file",
            str(payload_file),
            "--chunk-size",
            "1",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    emitted = json.loads(result.output)
    body = _assert_graph_envelope(emitted, "graph.bulk.apply")
    assert body["status"] == "validated"
    assert body["chunks_validated"] == 2
    assert body["operations_validated"] == 2
    assert workbench.commit_calls == []


def test_graph_bulk_apply_stops_on_failed_proposal(tmp_path) -> None:
    _common.set_json(True)
    proposal = _proposal(
        ok=False,
        status="invalid",
        issues=(
            {
                "code": "invalid_endpoints",
                "message": "invalid endpoint pair",
                "severity": "error",
                "op_index": 0,
            },
        ),
    )
    workbench = BulkRecorder(proposal=proposal, commit_result=_commit_result())
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))
    payload_file = tmp_path / "bulk.json"
    payload_file.write_text(json.dumps(_bulk_mutation_payload(3)), encoding="utf-8")

    result = CliRunner().invoke(
        graph.graph_app,
        [
            "bulk",
            "apply",
            "--file",
            str(payload_file),
            "--chunk-size",
            "1",
        ],
    )

    assert result.exit_code == 1
    emitted = json.loads(result.output)
    body = _assert_graph_envelope(emitted, "graph.bulk.apply", ok=False)
    assert body == {}
    assert emitted["error"]["code"] == "invalid_endpoints"
    assert emitted["error"]["detail"]["status"] == "failed"
    assert emitted["error"]["detail"]["chunks_attempted"] == 1
    assert workbench.commit_calls == []


def test_graph_bulk_verify_reports_content_loss_separately_from_committed_count(
    tmp_path,
) -> None:
    _common.set_json(True)
    verification = GraphIngestionVerificationResult(
        ok=False,
        status="degraded",
        plan_id="mutation-plan:test",
        pot_id="p",
        content_readback={
            "checked_entities": ["service:fixture"],
            "mismatches": [
                {
                    "entity_key": "service:fixture",
                    "properties": ["description"],
                }
            ],
        },
        detail="content readback differs from the committed plan",
    )
    workbench = BulkRecorder(
        proposal=_proposal(), commit_result=_commit_result(verification=verification)
    )
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))
    payload_file = tmp_path / "bulk.json"
    payload_file.write_text(json.dumps(_bulk_mutation_payload(3)), encoding="utf-8")
    result = CliRunner().invoke(
        graph.graph_app,
        ["bulk", "apply", "--file", str(payload_file), "--chunk-size", "2", "--verify"],
    )
    assert result.exit_code != 0
    _assert_graph_envelope(json.loads(result.output), "graph.bulk.apply", ok=False)
    body = json.loads(result.output)["error"]["detail"]
    assert body["chunks_committed"] == 1
    assert body["chunks_attempted"] == 1
    assert body["chunks"][0]["commit"]["verification"]["content_readback"][
        "mismatches"
    ][0]["properties"] == ["description"]
    assert body["issues"][0]["code"] == "verification_failed"
    # The chunk is applied, so the advice is not to rerun it.
    next_action = json.loads(result.output)["recommended_next_action"]
    assert "Chunk 1 committed but did not verify; do not rerun it." in next_action
    assert "--start-chunk 2" in next_action
    # Every chunk commit was asked to verify itself.
    assert all(call[3] is True for call in workbench.commit_calls)


class _FirstChunkFailsVerification(BulkRecorder):
    def verify_commit(self, plan_id, *, pot_id):
        self.verify_calls.append((plan_id, pot_id))
        if len(self.verify_calls) == 1:
            return GraphIngestionVerificationResult(
                ok=False,
                status="degraded",
                plan_id=plan_id,
                pot_id=pot_id,
                detail="content readback differs from the committed plan",
                recommended_next_action=(
                    "Inspect content_readback and graph history before proposing "
                    "a correction."
                ),
            )
        return GraphIngestionVerificationResult(
            ok=True, status="ok", plan_id=plan_id, pot_id=pot_id
        )


def test_graph_bulk_advice_never_resumes_into_committed_chunks(tmp_path) -> None:
    # With --continue-on-error, chunk 2 commits after chunk 1 fails to verify.
    # Advising --start-chunk 2 would propose chunk 2 a second time.
    _common.set_json(True)
    workbench = _FirstChunkFailsVerification(
        proposal=_proposal(), commit_result=_commit_result()
    )
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))

    result, manifest = _run_bulk(tmp_path, "--verify", "--continue-on-error")

    assert result.exit_code == 1, result.output
    assert manifest["chunks_committed"] == 2
    next_action = json.loads(result.output)["recommended_next_action"]
    assert "--start-chunk" not in next_action
    assert "Chunk 1 committed but did not verify; do not rerun it." in next_action
    # The engine's prose stays prose; the runnable retry is its own command.
    assert "Inspect content_readback and graph history" in next_action
    assert (
        "Recheck it with 'potpie --json graph commit mutation-plan:test "
        "--verify --pot p'"
    ) in next_action


class _FirstProposalRejected(BulkRecorder):
    def propose(self, payload, **kwargs):
        if not self.propose_calls:
            self.propose_calls.append((payload, None, None))
            return _proposal(
                ok=False,
                status="invalid",
                issues=(
                    {"code": "invalid_endpoints", "message": "bad", "op_index": 0},
                ),
            )
        return super().propose(payload, **kwargs)


def test_graph_bulk_advice_does_not_resume_past_an_unknown_commit(
    tmp_path, monkeypatch
) -> None:
    # Chunk 1 fails to propose, then chunk 2's commit response is lost. If
    # chunk 2 landed, --start-chunk 1 would propose it a second time.
    from potpie.cli import commit_recovery

    def lost_response(*_args, history_command, **_kwargs):
        raise _common.EngineClientError(
            SimpleNamespace(
                code="transport_failed",
                message="response lost",
                category="protocol_transport",
                details={"outcome_unknown": True},
                recommended_next_action=history_command,
            )
        )

    monkeypatch.setattr(commit_recovery, "commit_with_recovery", lost_response)
    _common.set_json(True)
    workbench = _FirstProposalRejected(
        proposal=_proposal(), commit_result=_commit_result()
    )
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))

    result, manifest = _run_bulk(tmp_path, "--continue-on-error")

    assert result.exit_code == 1, result.output
    assert [c["status"] for c in manifest["chunks"]] == [
        "proposal_failed",
        "commit_outcome_unknown",
    ]
    next_action = json.loads(result.output)["recommended_next_action"]
    assert "Chunk 2 may already be applied" in next_action
    # The test payload carries an idempotency key, so chunk 2 reuses its plan.
    assert "only with the original input and flags unchanged" in next_action
    assert "exactly as the first run passed or omitted it" in next_action
    assert "fix their input and rerun" not in next_action


def test_graph_bulk_advice_refuses_resume_past_an_unkeyed_unknown_commit(
    tmp_path, monkeypatch
) -> None:
    # Without a key, a resumed chunk 2 would get a new plan and write again.
    from potpie.cli import commit_recovery

    def lost_response(*_args, history_command, **_kwargs):
        raise _common.EngineClientError(
            SimpleNamespace(
                code="transport_failed",
                message="response lost",
                category="protocol_transport",
                details={"outcome_unknown": True},
                recommended_next_action=history_command,
            )
        )

    monkeypatch.setattr(commit_recovery, "commit_with_recovery", lost_response)
    _common.set_json(True)
    workbench = _FirstProposalRejected(
        proposal=_proposal(), commit_result=_commit_result()
    )
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))
    payload = _bulk_mutation_payload(2)
    payload.pop("idempotency_key", None)
    payload_file = tmp_path / "bulk.json"
    payload_file.write_text(json.dumps(payload), encoding="utf-8")

    result = CliRunner().invoke(
        graph.graph_app,
        [
            "bulk",
            "apply",
            "--file",
            str(payload_file),
            "--chunk-size",
            "1",
            "--continue-on-error",
        ],
    )

    assert result.exit_code == 1, result.output
    assert workbench.propose_calls[1][0].get("idempotency_key") is None
    next_action = json.loads(result.output)["recommended_next_action"]
    assert "Do not rerun with --start-chunk 1" in next_action
    assert "Retry chunks 1 on their own" in next_action


class HistoryRecorder:
    def __init__(self, *, history_result):
        self.history_result = history_result
        self.history_calls = []

    def history(self, **kwargs):
        self.history_calls.append(kwargs)
        return self.history_result


def _history_result() -> GraphHistoryResult:
    return GraphHistoryResult(
        ok=True,
        pot_id="p",
        filters={"plan": "mutation-plan:test", "limit": 50},
        entries=(
            GraphHistoryEntry(
                kind="plan",
                id="mutation-plan:test",
                status="committed",
                plan_id="mutation-plan:test",
                mutation_id="mutation-1",
                occurred_at=datetime(2026, 6, 15, tzinfo=timezone.utc),
                source_refs=("repo:manifest",),
                summary="mutation plan committed",
            ),
        ),
        subgraph_versions={"_global": 1},
    )


def test_graph_history_plan_returns_envelope() -> None:
    _common.set_json(True)
    workbench = HistoryRecorder(history_result=_history_result())
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))

    result = CliRunner().invoke(
        graph.graph_app,
        ["history", "--plan", "mutation-plan:test"],
    )

    assert result.exit_code == 0, result.output
    emitted = json.loads(result.output)
    body = _assert_graph_envelope(emitted, "graph.history")
    assert emitted["subgraph_versions"] == {"_global": 1}
    assert body["entry_count"] == 1
    assert body["entries"][0]["plan_id"] == "mutation-plan:test"
    assert workbench.history_calls == [
        {
            "pot_id": "p",
            "entity_key": None,
            "claim_key": None,
            "subgraph": None,
            "plan_id": "mutation-plan:test",
            "mutation_id": None,
            "since": None,
            "until": None,
            "until_plan_id": None,
            "limit": 50,
            "include_claims": True,
        }
    ]


@pytest.mark.parametrize(
    ("app_name", "argv"),
    [
        ("graph", ["propose", "--file", "{file}"]),
        (
            "root",
            ["record", "--type", "feature_note", "--summary", "retry with backoff"],
        ),
    ],
)
def test_engine_calls_go_to_the_pot_the_cli_resolved(
    monkeypatch, tmp_path, app_name, argv
) -> None:
    """The engine is asked for the pot the CLI resolved, not for raw ``--pot``.

    Without ``--pot`` the engine used to receive a repository selector it
    matched differently (exact keys only, else the active pot), so a command
    run in a subdirectory of a linked repo reported one pot and wrote another.
    """
    from potpie.cli.commands import query
    from potpie.cli.main import app as root_app

    seen: list[str | None] = []

    class _Stop(Exception):
        pass

    def _client(pot=None, **_kwargs):
        seen.append(pot)
        raise _Stop

    monkeypatch.setattr(graph, "get_root_runtime", lambda: None)
    for module in (graph, query):
        monkeypatch.setattr(module, "resolve_pot_id", lambda *_a, **_k: "pot_linked")
        monkeypatch.setattr(module, "get_engine_client", _client)
    payload_file = tmp_path / "mutation.json"
    payload_file.write_text(json.dumps(_valid_mutation_payload()), encoding="utf-8")
    argv = [arg.format(file=payload_file) for arg in argv]

    CliRunner().invoke(graph.graph_app if app_name == "graph" else root_app, argv)

    assert seen == ["pot_linked"]


def test_a_failed_repo_lookup_is_refused_not_sent_to_the_active_pot(
    monkeypatch, tmp_path
) -> None:
    """The resolved pot is authoritative now, so a failed lookup cannot guess."""
    from types import SimpleNamespace

    def _down():
        raise OSError("store down")

    directory = SimpleNamespace(
        active_pot=lambda: SimpleNamespace(pot_id="pot_active"),
        list_pots=lambda: [],
        repo_default=lambda repo: None,
        list_repo_sources=_down,
    )
    monkeypatch.setattr(_common, "_directory", lambda host=None: directory)
    monkeypatch.setattr(_common, "_current_repo_identity", lambda: "/srv/shop")

    with pytest.raises(_common.CliExpectedFailureExit) as raised:
        _common.resolve_pot_id(None)

    assert raised.value.error_code == "context_selection_unavailable"
    assert raised.value.exit_code == _common.EXIT_UNAVAILABLE

    # An unreadable pots.json is the user's file to repair, not a daemon outage.
    from potpie.config.local_state import LocalStateUnreadableError

    def _corrupt():
        raise LocalStateUnreadableError(tmp_path / "pots.json", "not JSON")

    directory.list_repo_sources = _corrupt
    with pytest.raises(LocalStateUnreadableError):
        _common.resolve_pot_id(None)


def test_a_failed_pot_listing_does_not_mark_the_repo_default_stale(
    monkeypatch,
) -> None:
    """A default that cannot be checked is refused, not skipped for the active pot."""
    from types import SimpleNamespace

    def _down():
        raise OSError("store down")

    directory = SimpleNamespace(
        active_pot=lambda: SimpleNamespace(pot_id="pot_active"),
        list_pots=_down,
        repo_default=lambda repo: "pot_default",
        list_repo_sources=lambda: [],
    )
    monkeypatch.setattr(_common, "_directory", lambda host=None: directory)
    monkeypatch.setattr(_common, "_current_repo_identity", lambda: "/srv/shop")

    with pytest.raises(_common.CliExpectedFailureExit) as raised:
        _common.resolve_pot_id(None)

    assert raised.value.error_code == "context_selection_unavailable"


def test_https_and_ssh_defaults_on_port_443_stay_separate(monkeypatch) -> None:
    """``host:443/o/r`` is the SSH origin's key, never an HTTPS fallback.

    Older versions stored ``https://host:443/o/r`` under that key too, so it
    cannot say whose default it holds; reading or clearing it for the HTTPS
    origin would act on the SSH default.
    """
    from types import SimpleNamespace

    from potpie.cli import repo_location
    from potpie.cli.commands import pots
    from potpie.cli.main import app

    defaults = {
        "git.example.com/o/r": "pot_https",
        "git.example.com:443/o/r": "pot_ssh",
    }

    def _clear(*, repo):
        return defaults.pop(repo, None) is not None

    directory = SimpleNamespace(
        active_pot=lambda: SimpleNamespace(pot_id="pot_active"),
        list_pots=lambda: [
            SimpleNamespace(pot_id=pid, name=pid, archived=False)
            for pid in ("pot_https", "pot_ssh", "pot_active")
        ],
        repo_default=lambda repo: defaults.get(repo),
        clear_repo_default=_clear,
        list_repo_sources=lambda: [],
        list_sources=lambda pot_id: [],
    )
    monkeypatch.setattr(_common, "_directory", lambda host=None: directory)
    monkeypatch.setattr(pots, "pot_directory", lambda **_k: directory)
    monkeypatch.setattr(pots, "get_root_runtime", lambda: None)
    https = "https://git.example.com:443/o/r"
    ssh = "ssh://git.example.com:443/o/r"

    def _clear_https():
        result = CliRunner().invoke(
            app, ["--json", "pot", "default", "clear", "--repo", https]
        )
        assert result.exit_code == 0, result.output
        return json.loads(result.output)["cleared"]

    assert _clear_https() is True
    assert _clear_https() is False
    assert defaults == {"git.example.com:443/o/r": "pot_ssh"}
    assert (
        _common.repo_pot_candidates(None, https, include_counts=False)["default_pot_id"]
        is None
    )
    assert (
        _common.repo_pot_candidates(None, ssh, include_counts=False)["default_pot_id"]
        == "pot_ssh"
    )

    # Routing from an HTTPS clone does not pick up the SSH default either.
    monkeypatch.setattr(
        repo_location, "run_git_probe", lambda *_a, **_k: https + ".git"
    )
    assert _common.resolve_pot_scope(None) == ("pot_active", "active_pot")
    monkeypatch.setattr(repo_location, "run_git_probe", lambda *_a, **_k: ssh)
    assert _common.resolve_pot_scope(None) == ("pot_ssh", "repo_default")


def test_an_ssh_source_on_port_443_never_links_an_https_clone(monkeypatch) -> None:
    """Both HTTPS spellings of one endpoint route alike; the SSH clone links."""
    from types import SimpleNamespace

    from potpie.cli import repo_location

    ssh = "ssh://git.example.com:443/o/r.git"
    directory = SimpleNamespace(
        active_pot=lambda: SimpleNamespace(pot_id="pot_active"),
        list_pots=lambda: [
            SimpleNamespace(pot_id=pid, name=pid, archived=False)
            for pid in ("pot_ssh", "pot_active")
        ],
        repo_default=lambda repo: None,
        list_repo_sources=lambda: [
            SimpleNamespace(pot_id="pot_ssh", pot_name="ssh", name=ssh, location=ssh)
        ],
    )
    monkeypatch.setattr(_common, "_directory", lambda host=None: directory)

    for origin, expected in (
        ("https://git.example.com/o/r.git", ("pot_active", "active_pot")),
        ("https://git.example.com:443/o/r.git", ("pot_active", "active_pot")),
        (ssh, ("pot_ssh", "linked_repo")),
    ):
        monkeypatch.setattr(
            repo_location, "run_git_probe", lambda *_a, _o=origin, **_k: _o
        )
        assert _common.resolve_pot_scope(None) == expected, origin


def test_the_daemon_selector_keeps_the_scheme_when_an_older_spelling_exists(
    monkeypatch,
) -> None:
    from potpie.cli import repo_location

    monkeypatch.setattr(
        repo_location,
        "run_git_probe",
        lambda *_a, **_k: "https://user:tok@github.com:443/acme/shop.git",
    )

    selector = _common._context_selector(None)

    assert (selector.kind, selector.value) == (
        "repository",
        "https://github.com:443/acme/shop",
    )


@pytest.mark.parametrize("alias", [" current ", " . ", "  "])
def test_a_padded_current_alias_means_the_current_repo(monkeypatch, alias) -> None:
    monkeypatch.setattr(
        _common, "_current_repo_keys", lambda: ("github.com/acme/shop",)
    )

    assert _common.repo_keys_from_option(alias) == ("github.com/acme/shop",)


def test_an_ipv6_origin_keeps_its_brackets_in_the_daemon_selector(monkeypatch) -> None:
    from pathlib import Path

    from potpie.cli import repo_location
    from potpie_context_engine.core.repository_identity import normalize_repo_ref

    monkeypatch.setattr(
        repo_location,
        "run_git_probe",
        lambda *_a, **_k: "https://[2001:db8::1]:443/acme/shop.git",
    )

    locator = repo_location.current_git_remote_locator(Path("."))

    assert locator == "https://[2001:db8::1]:443/acme/shop"
    assert normalize_repo_ref(locator) == normalize_repo_ref(
        "https://[2001:db8::1]/acme/shop"
    )
