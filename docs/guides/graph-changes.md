---
title: Review and apply graph changes
description: Read a view, check a proposed relationship, commit it, and preview an undo.
sidebar:
  order: 36
---

Use [record](/products/potpie/guides/using-context/) for a decision or fix. Use a graph plan when you need to review individual relationships before writing them.

## Inspect the graph

Run `potpie --json pot list --local`. Find the intended pot by name and copy its `id` into `POT_ID`. Replace the example ID below. Keep the same local home throughout the procedure.

```bash
POT_ID='pot_aed6db99c480'
POT="local:${POT_ID:?Set POT_ID first}"
```

For a managed pot, use `potpie --json pot list --managed` and set `POT="managed:${POT_ID:?Set POT_ID first}"` instead. Keep the same managed server. A different pot can take the original display name.

List the available views and check which filters a view needs before reading it:

```bash
potpie graph catalog --profile read --pot "$POT"
potpie graph describe decisions --view active_decisions --examples --pot "$POT"
potpie graph read --subgraph decisions --view active_decisions --query webhooks --pot "$POT"
```

## Propose a relationship

1. Check for existing keys with `potpie graph search-entities checkout --pot "$POT"`. Reuse the service keys you find.
2. Save the following JSON as `change.json` only if checkout calls payments. Substitute the actual keys and description for your project.

```json
{
	"operations": [
		{
			"op": "link_entities",
			"subject": "service:checkout",
			"predicate": "DEPENDS_ON",
			"object": "service:payments",
			"description": "Checkout calls payments"
		}
	]
}
```

3. Run `potpie --json graph propose --file change.json --pot "$POT"`. Review `result.status`, `result.risk`, and the proposed operations. This stores the plan without applying it.
4. If the plan is valid and you approve it, replace `<plan-id>` with `result.plan_id`:

```bash
potpie graph commit <plan-id> --verify --pot "$POT"
potpie graph neighborhood --entity service:checkout --pot "$POT"
```

For a plan that requires approval, pass `--approved-by` with the reviewer's name after approval. If the plan expires or conflicts, read the current graph and propose the revised change. If the connection fails, check `potpie graph history --plan <plan-id> --pot "$POT"` before retrying.

## Resume a batch

Set `POT` as in [Inspect the graph](#inspect-the-graph). Record the home or server alongside the batch report.

For a file of JSON mutations, one per line, check the batch without committing it:

```bash
potpie graph bulk apply --pot "$POT" --file changes.ndjson --dry-run
```

The check leaves short-lived plans in history. To apply the batch, choose a unique key for this input and a separate file for the progress report:

```bash
potpie graph bulk apply --pot "$POT" --file changes.ndjson --chunk-size 100 \
	--idempotency-key checkout-import-v1 --manifest progress.json --verify
```

Each chunk commits separately. Keep every report. The CLI replaces the manifest on each run and skips earlier chunks without checking them. A retry can also reuse an existing commit without reapplying its changes.

1. Confirm the original home or server. Rebuild `POT` with the original host prefix and the `pot_id` from `progress.json`. Stop if you cannot confirm the destination.
2. Pause other writers, including automated jobs, until you finish the retry and check the result. If you cannot keep the pot free of other writes, stop. The CLI does not lock the pot across chunks.
3. Review `chunks` in all reports. For an unknown outcome, run `potpie graph history --plan <plan-id> --pot "$POT"`. A failed verification alone does not mean the commit failed.
4. Check the current effects of **every committed chunk**, including later chunks that succeeded after a failure with `--continue-on-error`. For example, check the dependency above with `potpie graph neighborhood --entity service:checkout --pot "$POT"`.
5. If the pot was reset or any prior change is missing or uncertain, **do not resume with `--start-chunk`**. Compare the full input with the current graph and review a new batch for any missing changes.
6. Otherwise, repeat the apply command with the same input, chunk size, and key. Add `--start-chunk N` for the first unfinished chunk, counting from 1. Use a new report path such as `--manifest retry.json`.
7. Check the full batch against the graph before allowing other writes again. A successful retry alone does not verify the skipped chunks.

If another writer changes the pot during recovery, stop and repeat the checks before continuing.

## Undo a commit

1. Run `potpie --json graph commits --pot "$POT"`. Copy the current head from `result.coverage.head` and the target `commit_id` from `result.headers`.
2. Inspect the target with `potpie graph commit-show <commit-id> --pot "$POT"`.
3. To undo just that commit, run `potpie --json graph revert <commit-id> --expected-head <head> --preview --pot "$POT"`. To undo everything **after** the target instead, run `potpie --json graph rollback --to <commit-id> --expected-head <head> --preview --pot "$POT"`.
4. If `result.changes_truncated` is `true`, stop. The preview shows at most 100 changes, but applying it writes the entire undo. Review the full inverse changes independently before proceeding. The original commits alone do not show those changes.
5. Review `result.changes` and `result.preview.conflicts`. If there are no conflicts and the changes match your intent, pass `result.preview.preview_id` to `potpie graph apply-preview <preview-id> --pot "$POT"` and confirm. If the head changes, review a new preview.
