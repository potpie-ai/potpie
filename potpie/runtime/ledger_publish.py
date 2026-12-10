"""Publish a cited merge using the same graph workbench as the interactive CLI."""

from potpie.cli.commands._common import EngineClientError
from potpie.cli.commit_recovery import commit_with_recovery
from potpie.runtime.ledger_follow import UnexecutedPlanError
from potpie_context_engine.requests import ProposeRequest, VerifyCommitRequest


class MergePublisher:
    def __init__(self, engine, pot_id, run):
        self.engine = engine
        self.pot_id = pot_id
        self.run = run

    def _request_plan(self, key, operation):
        outcome = self.run(
            self.engine.propose(
                ProposeRequest(
                    mutation={"idempotency_key": key, "operations": [operation]}
                )
            )
        )
        if not outcome.ok:
            raise EngineClientError(outcome.error)
        return outcome.value

    def propose(self, key, operation):
        plan = self._request_plan(key, operation)
        if plan.status == "invalid" and any(
            i.get("code") == "idempotency_key_reused" for i in plan.issues
        ):
            # A pre-upgrade graph may reserve this key under the original operation fingerprint.
            # Ask for exactly that payload so the workbench can return its original plan.
            citation = operation["evidence"][0]["source_ref"]
            repo = citation.removeprefix("https://github.com/").rsplit("/pull/", 1)[0]
            plan = self._request_plan(
                key,
                {
                    **operation,
                    "subject": {
                        "key": "activity:" + key.split(":after:", 1)[0],
                        "type": "Activity",
                    },
                    "targets": [
                        {"key": "repo:github.com/" + repo, "type": "Repository"}
                    ],
                },
            )
        # A rebuilt journal can rediscover a previous attempt by its key.
        # The commit path reconciles the old receipt before selecting a replacement.
        if plan.status not in {
            "committed",
            "committing",
            "expired",
            "conflict",
            "error",
        } and not (plan.ok and plan.auto_applicable):
            raise ValueError("graph policy did not approve this automatic merge")
        return plan.plan_id

    def verify(self, plan_id):
        receipt = commit_with_recovery(
            self.engine,
            plan_id=plan_id,
            pot_id=self.pot_id,
            approved_by=None,
            verify=True,
            recover_stale=True,
            history_command="inspect graph history for the saved plan ID",
            retry_command="rerun ledger follow",
            run=self.run,
        )
        if not receipt.ok and receipt.status in {"expired", "conflict"}:
            check = self.run(
                self.engine.verify_commit(VerifyCommitRequest(plan_id=plan_id))
            )
            if not check.ok:
                raise EngineClientError(check.error)
            if (
                check.value.plan_id == plan_id
                and check.value.pot_id == self.pot_id
                and check.value.status == "not_committed"
            ):
                raise UnexecutedPlanError(
                    f"Plan {plan_id} is {receipt.status} without a graph write"
                )
        if not receipt.ok or not receipt.verification or not receipt.verification.ok:
            raise ValueError(f"graph write requires attention for plan {plan_id}")
        return {
            "plan_id": plan_id,
            "mutation_id": receipt.mutation_id,
            "verified": True,
        }
