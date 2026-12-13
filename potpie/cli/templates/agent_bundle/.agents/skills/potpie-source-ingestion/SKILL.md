---
name: potpie-source-ingestion
version: "5"
description: "Use for explicit repository, PR, ticket, incident, document, or web-source ingestion into Potpie. Gather evidence, resolve identities, and write semantic facts through verified graph mutations. Use potpie-resource-document for the document payload itself."
---

# Potpie Source Ingestion

Use this skill for explicit ingestion requests. The harness is the intelligence:
it gathers source data, reads it, decides what is durable, resolves identity, and
writes semantic graph mutations with evidence. Potpie validates and stores; it
does not decide what source material means.

## Non-Negotiables

- Use `potpie code outline`, `potpie code symbols`, or `potpie code search` to
  gather file and line evidence. Use [potpie-resource-document](../potpie-resource-document/SKILL.md)
  when the source payload itself should be searchable and citable.
- Use a todo/checklist for every repository or multi-source ingestion. Do not
  jump directly from a README to graph writes.
- Local inspection is required for repo understanding. Scanner-driven graph
  updates are forbidden. Inspect files with `rg`, `rg --files`, `git`, and
  structured tooling; do not run legacy or deterministic ingestion/scanner
  commands that walk the tree and write graph facts.
- Use subagents only for read-only discovery slices. The main agent owns source
  selection, identity resolution, mutation proposals, commits, and final
  synthesis.
- Do not write until each required discovery lane is complete, explicitly
  unavailable, or intentionally scoped out by the user.
- Every write needs source refs, source authority, truth class, confidence,
  compact summary, and retrieval-grade description.

## Phase 0: Scope And Preflight

1. Define source kind, pot/project, repo/path/URL, time window, and target memory
   shape: baseline, history, docs, infra, debug memory, preferences, or all.
2. Verify Potpie scope and graph availability with one call:

```bash
potpie status
```

It reports the daemon, the active pot, backend readiness and claim counts;
every later read names the pot it used in its header, so do not pre-read
`pot info`, `source list` or `graph status`. Pass `--pot <name-or-id>` on later
calls once the pot is known.

3. If the repo is not registered, register metadata only. Use explicit `--pot`
   when pot scope is ambiguous:

```bash
potpie source add repo . --pot <pot-id-or-name>
```

4. Inspect the full destination ontology before selecting mutation shapes:

```bash
potpie --json graph catalog --profile full --pot <pot>
```

Read the [ontology selection guidance](../potpie-graph/SKILL.md#ontology-selection)
to distinguish facts, decisions, policies, events, and source material. Reuse
this catalog during the task; `--profile read` omits the ontology. Select from
all supported entities and predicates, then use templates for payload shape.
The templates are examples, not an exhaustive list of relationships.
`graph describe --examples` carries read examples only.

```bash
potpie graph mutation-template --kind repo-baseline
potpie graph mutation-template --kind infra-snapshot
potpie graph mutation-template --kind timeline-change
potpie graph mutation-template --kind preference-policy
potpie graph mutation-template --kind bug-fix
```

5. If the CLI is unavailable or broken, continue discovery, build the proposed
   evidence matrix, and stop before committing graph writes.

## Phase 1: Todo Plan

Create and maintain todos with at least these lanes for repository ingestion:

- Scope, pot, source registration, and graph contract preflight.
- Product/docs: README, docs, ADRs, runbooks, public docs, linked websites.
- Local repo map: manifests, packages/apps, entrypoints, route/API surfaces,
  tests, framework config, major modules, generated/API specs.
- Runtime/deploy: Dockerfiles, compose, Kubernetes, Terraform, CI workflows,
  deploy scripts, environment templates, feature flags.
- API/data/integrations: service clients, adapters, datastores, models,
  queues, auth providers, external APIs.
- GitHub/history: repo metadata, topics, releases/tags, recent merged PRs, open
  issues, linked tickets/docs, CI/deploy records.
- Preferences/workflows: explicit coding style, test commands, local dev setup,
  release/deploy/runbook workflows.
- Synthesis: evidence matrix, candidate graph facts, identity resolution,
  proposal, verified commit, and gate-driven follow-up checks.

Update todos as lanes finish. Preserve uncertain findings for the inbox instead
of forcing them into canonical graph claims.

## Phase 2: Parallel Discovery

Parallelize independent read-only slices when tools allow it. Recommended
subagent prompts:

- Docs/product: "Read README, docs, ADRs, runbooks, package metadata, and linked
  product pages. Return product purpose, features, explicit decisions,
  preferences, workflows, and source refs. Do not write mutations."
- Local architecture: "Inspect manifests, top-level apps/packages, entrypoints,
  route/API surfaces, tests, and framework config. Return service/module map,
  likely features, explicit source files, uncertainty, and no mutations."
- Runtime/deploy: "Inspect Docker/compose/Kubernetes/Terraform/CI/deploy/env
  templates. Return environments, deploy shape, config variables, workflows,
  datastores, and source refs. Do not write mutations."
- API/data/integrations: "Inspect route specs, client/adapters, models,
  datastores, queues, auth, and external integrations. Return candidate
  APIContract/DataStore/Adapter/Dependency facts with evidence. No mutations."
- GitHub history: "Use GitHub tools/CLI for repo metadata, releases, recent
  merged PRs, open issues, linked tickets/docs, and CI signal. Return timeline,
  fixes, decisions, bug patterns, and source refs. No mutations."
- Preferences: "Find explicit preferences in docs, config, tests, contribution
  guides, PR templates, and comments. Return only explicit reusable policies
  with evidence. No mutations."

The main agent should continue non-overlapping discovery while subagents run.

## Phase 3: Local Repo Inspection Targets

Use structured, bounded local inspection. Examples:

```bash
rg --files -g 'README*' -g 'docs/**' -g '*ADR*' -g 'package.json' -g 'pyproject.toml' -g 'Cargo.toml' -g 'go.mod'
rg --files -g 'Dockerfile*' -g 'docker-compose*' -g '.github/workflows/**' -g '*.tf' -g 'k8s/**' -g '.env*'
rg -n "FastAPI|APIRouter|express\\(|router\\.|Django|Flask|NextResponse|route\\(" .
rg -n "postgres|mysql|redis|mongo|s3|kafka|rabbit|queue|oauth|stripe|slack|github|linear|jira" .
rg -n "pytest|vitest|jest|playwright|make test|npm test|uv run|cargo test" README* docs .github pyproject.toml package.json Makefile
```

Do not infer durable facts from filenames alone. Use files to locate sources of
truth, then read the relevant snippets or authored docs.

## Phase 4: Hosted/GitHub Hydration

Use the agent's integration tools/connectors, including GitHub app/MCP/CLI
tools when available, not Potpie queue ingestion commands. For GitHub-backed
repo ingestion, gather the items below. Do not use Potpie CLI queue ingestion.

- Repository metadata: full name, default branch, description, topics,
  visibility, homepage, license, archived/fork status.
- Documentation: README, contributing guide, CODEOWNERS, PR/issue templates,
  docs linked from the repo.
- Releases/tags when they describe shipped behavior or deploy cadence.
- Recent merged PRs: title, body, author, merged date, branch, labels, linked
  issues, changed filenames; fetch patches only when author text is insufficient.
- Open/high-signal issues: title, body, labels, state, author, comments when
  available; issues can record requests/bugs but do not prove fixes.
- CI/workflows: workflow files and failed/passing runs only when relevant to
  durable workflows, release process, or recurring failures.
- Linked systems: Linear/Jira/Confluence/Slack/docs mentioned in repo, PRs, or
  issues when corresponding tools are available.

Respect API limits and user scope. Prefer recent/high-signal items over
exhaustive pagination unless the user explicitly asks for full history.

## Phase 5: Evidence Matrix

Before writing, build a compact matrix:

| Candidate | Entity types + predicate + direction | Source refs | Authority | Truth class | Confidence | Action |
|---|---|---|---|---|---|---|
| Worker uses Redis | Service → USES → DataStore | file/doc locator | authoritative_code | authoritative_fact | 0.95 | commit / inbox / skip |

Select type/predicate from the inspected catalog and record the intended read
that should retrieve the fact. Classify meaning independently of authority:
a source-backed behavior is not a preference, and `feature_note` is not a
substitute for a `Feature` with its supported relations.

Guidelines:

- Use `authoritative_fact` for explicit docs/config/code ownership facts.
- Use `source_observation` for observed source material that may not be policy.
- Use `agent_claim` for lower-authority synthesis from multiple weak signals.
- Use `preference` only for explicit reusable project preferences.
- Use `timeline_event` for source-time activity from PRs, tickets, releases, or
  deployments.
- Put uncertain but potentially useful findings into `graph inbox add`.

## Phase 6: Identity Resolution

Resolve before linking — one untyped search per entity you intend to link and
have not already seen in a read (a wrong `--type` guess returns nothing);
narrow by `--source-ref` for tickets and PRs:

```bash
potpie graph search-entities "<repo service feature dependency>" --limit 10
potpie graph search-entities "<github-or-ticket-id>" --source-ref <github-or-ticket-ref> --limit 10
```

Reuse canonical keys. If duplicate candidates appear, stop and use inbox or a
review-required correction flow; do not create near-duplicate entities.

## Phase 7: Write

Author semantic mutation JSON from the `graph mutation-template` skeletons
printed in Phase 0; `propose` validates against the live contract and names
every rejected operation by index. Omit `graph_contract_version` from the
payload. Use the full catalog inspected in Phase 0 for relationships absent
from the templates. Refresh it if the destination or contract changes.

```bash
potpie --json graph propose --file mutation.json
```

Inspect proposal status, diff, warnings, rejected operations, conflicts, and
review flags:

- `invalid` or rejected operations: fix the mutation or skip the weak fact.
- `conflict` or duplicate risk: resolve identity or use inbox.
- `review_required`: ask for approval, then re-run
  `potpie --json graph propose --file mutation.json --approved-by <user-ref>`
  and commit with `--verify`, or commit the plan you have with
  `potpie --json graph commit <plan_id> --approved-by <user-ref> --verify`;
  `commit` without an approval answers `review_required` again.
- `validated` / low-risk: commit with `--verify`.

```bash
potpie --json graph commit <plan_id> --verify
```

`commit --verify` prints the plan id, readback and quality status;
`graph history --plan <plan_id>` is for later inspection.

For large batches of agent-authored mutations, use `graph bulk apply` with
dry-run, chunking, manifest, and verify. Bulk apply must only apply facts the
harness already selected.

## Phase 8: Verify And Quality Gate

`graph commit --verify` reads back committed claims and checks quality. When it
warns or fails, drill down with affected reads and quality reports:

```bash
potpie graph read --subgraph features --view feature_context --scope anchor_entity_key:<repo-key> --limit 50
potpie graph read --subgraph infra_topology --view service_neighborhood --scope service:<service> --depth 2 --direction both --limit 50
potpie graph read --subgraph recent_changes --view timeline --scope repo:<repo> --limit 50 --format table
potpie --json graph quality duplicate-candidates --limit 20
potpie --json graph quality low-confidence --limit 20
potpie --json graph quality conflicting-claims --limit 20
potpie --json graph quality orphan-entities --limit 20
```

`orphan-entities` scans the whole pot, including entities no claim cites.
Check its `complete` field: when it is false, the scan stopped at its cap and
the orphan list is partial.

Then check whether the batch connected to anything. Select the cohort by the
`mutation_id` that `commit --verify` returned, or list the entity keys you
wrote in a file, one per line:

```bash
potpie --json graph stats connectivity --mutation-id <mutation_id>
potpie --json graph stats connectivity --ids-file written-keys.txt --by source-kind
potpie --json graph stats shape --source-system <source-system>
```

- `connectivity` reports components, peer coverage (`covered`/`total`), and a
  gap reason for each uncovered entity. `no_live_edges` or
  `excluded_predicates_only` means revisit extraction; `outside_cohort_only`
  means the entity links only beyond the batch, so widen the cohort before
  calling it isolated. `attachment.attached` near zero means the batch is an
  island. `missing_entity_keys` lists requested keys that never landed.
- SECTION_OF and MENTIONS do not count as links unless `--predicate` names
  them, so document structure cannot make coverage read 100%.
- Uncovered IDs are paged; rerun with the `--uncovered-offset` that
  `recommended_next_action` names. `--scc` adds strongly connected components
  when edge direction matters.
- `shape` counts entities and claims per label, predicate, subgraph, and
  source, and lists the ontology types and sources that are still empty.
- Both report the head `revision` with `scanned`, `total`, and `complete`;
  compare saved reports instead of asking for an older `--revision`, which is
  refused.

To inspect what the batch touched, read several entities in one call, or ask
how two entities connect:

```bash
potpie --json graph neighborhood --entity <key-a> --entity <key-b> --limit 20 --total-limit 100
potpie --json graph path --from <key-a> --to <key-b> --max-depth 4
```

A repeated `--entity` answers each key in the given order; `--limit` caps each
hit and `--total-limit` caps the batch, so a hub cannot crowd out later keys.
`graph path` returns the shortest undirected path with cited steps, or
`no_path` within `--max-depth` (1 to 4); `--predicate` limits which links it
may use.

Verify the selected representation as well as persistence: read each affected
family and confirm the intended typed relationships and evidence. A valid plan
or passing quality report cannot establish that factual prose belongs under
`POLICY_APPLIES_TO`. If a fact is stored but absent from its intended read,
inspect its type, relation, and scope before adding another claim.
If the verified commit misses expected facts, fix the mutation or record an inbox item.
Report what was ingested, what was skipped, and what remains uncertain.

Report it with the commands, not as prose alone: the `propose` and
`commit --verify` you ran, the `plan_id` they returned, and the verify outcome.
An ingestion the reader cannot re-open with `graph history --plan <plan_id>` is
one they have to take on trust, and the whole point of the verified gate is that
they do not have to. Name the reads that came back empty as well — they are why
a slice of the evidence matrix stayed thin.

When the ingested source described a topology — a service map, a deploy shape, a
set of dependencies — draw what you wrote as a mermaid ` ```mermaid ` /
`flowchart LR` block, using the same entity keys and predicates that went into
the mutation, so the picture and the graph can be compared line by line. Nothing else here is a shape: counts, skipped
sources, and open questions belong in a list.

## Repository Baseline

For repository ingestion, run baseline before change history. Use
`potpie-repo-baseline` in deep mode when the user asks to ingest or understand a
repo deeply. Record source-backed purpose, application type, features,
service/module map, API contracts, datastores, integrations, environments,
deploy shape, ownership, and explicit project preferences. Then use
`potpie-change-timeline` for recent or historical activity. Do not infer
baseline architecture from PR titles or issue status.

Represent capabilities as `Feature` entities. Link repositories or services to
features with `PROVIDES`, and use `IMPLEMENTED_IN` only when a source locates
the implementation.

## Document Payloads

When a source is a document whose *content* must stay searchable and citable —
a PDF, a spreadsheet, a long markdown/HTML doc, an exported wiki page — do not
paste its body into summaries, descriptions, or claims. Payloads never enter
the graph. Use the matching per-format skill (`potpie-resource-pdf`,
`potpie-resource-spreadsheet`, `potpie-resource-markdown`): you write an
extraction script, the script emits a chunk directory, and
`potpie resource import` stores the bytes and writes the Document/section
structure to the graph. Agent-authored section summaries index each section
for graph context, and the resource index searches the chunk text. Then link
coverage with `DOCUMENTS` claims, and for structured data derive the durable
facts as ordinary claims citing `potpie://res/...` chunk ids as evidence. Facts
a document *states* (decisions, preferences, infra) are still recorded as
normal graph claims under the rules below — the resource store holds the
evidence payload, not the conclusions.

A document is not a registrable source: `source add` refuses a document kind
with `source_kind_is_a_document`. When only a pointer is wanted and the text
need not be searchable, a `doc_reference` record whose summary says what the
document covers is enough.

## Source Rules

- Tickets and issues can record timeline events, bug patterns, decisions, and
  docs. They do not prove a fix unless tied to a merged PR, commit, deployment,
  or explicit shipped-resolution source.
- Documents can record preferences, decisions, runbook notes, service notes, and
  infra facts only when they explicitly say them. Their payloads belong in the
  resource store (see Document Payloads above), never in graph properties.
- Logs and transcripts can record diagnostic signals, investigations, fixes, and
  verifications. Keep raw logs out of descriptions except for short distinctive
  error text.

## Protocol definitions and codecs

When the source or question concerns telegrams, message layouts, field/value
meanings, revisions or decoder changes, check the catalog for
`protocols.message_context` and, when it is advertised, follow
[the shared protocol reference](../potpie-graph/references/protocols.md). The
extension is opt-in (`potpie config set graph.protocols on`), so a catalog
without it means protocol memory is off. Use explicit protocol reads alongside
existing Service/CodeAsset context. Preserve immutable source evidence and
partial coverage; capabilities do not establish traffic.
