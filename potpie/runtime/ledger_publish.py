"""Publish a cited merge using the same graph workbench as the interactive CLI."""

from potpie.cli.commands._common import EngineClientError
from potpie.cli.commit_recovery import commit_with_recovery
from potpie_context_engine.requests import ProposeRequest


class MergePublisher:
    def __init__(self, engine, pot_id, run):
        self.engine = engine
        self.pot_id = pot_id
        self.run = run

    def propose(self, key, operation):
        outcome = self.run(
            self.engine.propose(
                ProposeRequest(
                    mutation={"idempotency_key": key, "operations": [operation]}
                )
            )
        )
        if not outcome.ok:
            raise EngineClientError(outcome.error)
        plan = outcome.value
        # Replaying an idempotency key returns the original committed plan. It
        # has no new work to approve, but its receipt must still be verified.
        if not plan.ok or (not plan.auto_applicable and plan.status != "committed"):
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
        if not receipt.ok or not receipt.verification or not receipt.verification.ok:
            raise ValueError(f"graph write requires attention for plan {plan_id}")
        return {
            "plan_id": plan_id,
            "mutation_id": receipt.mutation_id,
            "verified": True,
        }
