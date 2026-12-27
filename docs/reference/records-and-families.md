---
title: Records, families, and intents
description: Record types and their required details, evidence families, and the families that each resolve intent searches.
sidebar:
  order: 72
---

This page lists the values that `potpie record`, `potpie resolve`, and `potpie search` accept. For how to use these commands, see [Read and record context](/products/potpie/guides/using-context/).

## Record types

`potpie record --type <type>` accepts the following structured types. Potpie rejects a structured record that lacks a required `--detail` key.

| Type | Required `--detail` keys | Read back through family |
| --- | --- | --- |
| `decision` | `rationale` | `decisions` |
| `fix` | none | `prior_bugs` |
| `bug_pattern` | `kind` | `prior_bugs` |
| `verification` | `target_ref`, and `outcome`, which is `worked`, `didnt_work`, or `partial` | `prior_bugs` |
| `preference` | `policy_kind` | `coding_preferences` |
| `policy` | `policy_kind` | `coding_preferences` |

The following free-form types store the summary and the details as a note:

- `diagnostic_signal`
- `doc_reference`, which is read back through the `docs` family
- `feature_note`
- `incident_summary`
- `integration_note`
- `investigation`
- `runbook_note`
- `service_note`
- `workflow`

## Record options

| Option | Format |
| --- | --- |
| `--summary` | One line of text. Required. |
| `--detail` | `key=value`. Repeat the option to add fields. Repeat a key to build a list. |
| `--scope` | `key:value`, such as `service:payments`. Attaches the record to one part of the project. |

## Evidence families

`--include` on `potpie resolve` and `potpie search` takes a comma-separated list of these families:

| Family | Returns |
| --- | --- |
| `decisions` | Decisions, their rationale, and what they affect. |
| `prior_bugs` | Bug patterns, fixes that worked, fixes that failed, and verification outcomes. |
| `coding_preferences` | Coding preferences and policies that apply to the task scope. |
| `owners` | Owners of services and repositories, and team membership. |
| `infra_topology` | Services, environments, deployments, and dependencies. |
| `features` | Features that a repository or service provides, and where they are implemented. |
| `timeline` | Activities that mention the scope, such as pull requests, tickets, deploys, and alerts. |
| `docs` | Documents and document sections, matched on their summaries and text. |
| `resources` | Matching passages from the text of imported documents. |
| `code` | Definitions, files, and lines in the pot's local checkouts that match the query. Off unless requested; see [Search code](#search-code). |

Enabled extensions can add more families. `potpie graph catalog` lists every family that your version supports.

## Intents

Without `--include`, `potpie resolve` infers an intent from the task text and searches that intent's families. `--intent` sets the intent explicitly. Without `--intent`, `potpie search` uses `definition` for a question about an acronym, and `unknown` otherwise.

| Intent | Families searched |
| --- | --- |
| `debugging` | `prior_bugs`, `infra_topology`, `timeline` |
| `definition` | `docs`, `resources`, `features`, `infra_topology` |
| `docs` | `docs`, `resources`, `decisions` |
| `feature` | `coding_preferences`, `features`, `infra_topology`, `decisions`, `owners`, `docs` |
| `onboarding` | `infra_topology`, `coding_preferences`, `docs`, `owners` |
| `operations` | `infra_topology`, `timeline`, `owners` |
| `planning` | `infra_topology`, `decisions`, `timeline`, `docs` |
| `refactor` | `infra_topology`, `coding_preferences`, `timeline` |
| `review` | `coding_preferences`, `decisions`, `timeline`, `owners` |
| `security` | `infra_topology`, `prior_bugs`, `decisions` |
| `test` | `coding_preferences`, `timeline` |
| `unknown` | `infra_topology`, `timeline`, `decisions`, `docs`, `resources` |

## Search code

`potpie search` and `potpie resolve` also search code when asked. `--code` adds the `code` family and `--no-code` removes it. Without either flag, the `search.code` setting decides: `off` (the default), `on`, or `auto`. `auto` searches code when the query is one identifier or path, such as `retry_budget` or `billing/retry.py`, or when the intent is `feature`, `debugging`, `refactor`, `test`, or `review`. To set it for one pot, run `potpie config set search.code auto --pot <pot>`.

Potpie reads code only from checkouts registered to the pot: a repository source registered by path, or the checkout you run the command in when its `origin` remote is registered. Each result is a path, line range, enclosing definition, and snippet. The `metadata.sources.code` field of every result says whether code was searched and why.

When other families also return results, code takes at most `search.code.max_share` of the result limit: 0.33 for `search`, and `search.code.resolve_max_share` (0.25) for `resolve`. `search.fusion` sets how families merge: `score` (the default) sorts by score, and `weighted_rrf` orders by rank within each family.

## Retrieval modes

`--mode` on `potpie resolve` sets the retrieval depth. The values are `fast`, which is the default, `balanced`, `deep`, and `verify`. `potpie search` does not accept `--mode`.
