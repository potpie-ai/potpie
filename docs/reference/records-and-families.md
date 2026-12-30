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

The following free-form types use the summary as the note text. `--detail` can affect the generated record ID, but the note does not store those fields:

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

Run `potpie search "retry_budget" --code` inside a Git checkout registered to the pot. `resolve` accepts the same flag. `--include code` also requests the scan. `--no-code` skips it.

The CLI scans only the current checkout and appends matches to the graph results. It sends no code to the host. For defaults and result limits, see [Code search settings](/products/potpie/reference/configuration/#config-keys).

## Retrieval modes

`--mode` on `potpie resolve` sets the retrieval depth. The values are `fast`, which is the default, `balanced`, `deep`, and `verify`. `potpie search` does not accept `--mode`.
