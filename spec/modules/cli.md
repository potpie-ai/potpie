---
id: SPEC-CLI
title: Potpie CLI Contract
kind: module-spec
revision: 2
maturity: accepted
owners:
  - team:potpie
depends_on:
  - SPEC-GLOSSARY
  - SPEC-SYSTEM
  - SPEC-DAEMON
change_ref: SPEC-CHANGE-0013
---

# Potpie CLI Contract

## Purpose

The Potpie CLI is the product presentation and user-intent boundary. It uses
the external daemon controller for process creation and observation, then
invokes finite typed daemon-client operations for readiness, runtime control,
and product behavior.

## Ownership And Boundaries

The CLI owns:

- Command and option parsing.
- Explicit selectors and permitted environmental hints.
- Credential-acquisition interactions.
- Human prompting, progress, readable output, and remediation.
- Machine-mode non-interactivity and structured output.
- Standard-output and standard-error discipline.
- Mapping typed outcomes to process exits.
- Explicit human or automation confirmation for destructive requests.

It excludes final context resolution, authorization enforcement, resource or
engine construction, daemon controller/runtime internals, and domain semantics.

## Scope And Non-Goals

This revision defines controller/client selection plus shared, human, and
machine presentation boundaries. It does not freeze the complete command tree,
exact JSON fields, numeric nonzero exit-code table, prompt wording, or exact
destructive-confirmation flag.

Revision 2 also defines when the fast daemon client serves an invocation in
place of the full typed daemon client. It adds no command, option, output
field, or exit code. It does not bind how the fast daemon client obtains the
operation catalog it presents in its handshake.

## Terms

This contract introduces two narrower terms under `GLOSS-001`. The glossary
defines a typed daemon client by what it exposes, "a finite set of typed
control and product operations without manufacturing methods through
reflection", and not by which implementation provides it. Each term below
names a typed daemon client in that sense.

### Full typed daemon client

The CLI's general-purpose typed daemon-client API for the daemon runtime of
its own Potpie runtime scope, which exposes every typed control and product
operation of the daemon's operation contract. More than one client object may
provide it. An invocation that the CLI runs in-process or against another
host does not use it.

### Fast daemon client

The CLI's invocation-scoped typed daemon-client API for the `resolve`,
`search`, and `record` commands, comprising command selection, request
construction, transport, and outcome decoding. It exposes one control
operation, the authenticated readiness handshake, and three product
operations: the one typed operation that each of those commands sends, with
the request, result, and error types of the daemon's operation contract. It
exposes no other operation.

The fast daemon client serves an invocation once it has begun sending that
invocation's product-operation request. Until then its use is an attempt.

## Actors And Permissions

| Actor | Interaction |
|---|---|
| Human user | Supplies command intent, selectors, credentials, and confirmation |
| Automation caller | Supplies complete non-interactive input and consumes structured output |
| CLI | Parses, presents, selects controller or client, and maps typed outcomes |
| Daemon controller | Starts and observes the external foreground runtime |
| Full typed daemon client | Performs authenticated readiness, runtime, and product operations |
| Fast daemon client | Performs authenticated readiness and the one product operation of a `resolve`, `search`, or `record` invocation |

## Normative Requirements

CLI-001 [active]: CLI commands in the canonical hosted domain path MUST invoke finite typed daemon-client operations.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ SYS-001
  @ DAEMON-004

CLI-002 [active]: CLI code MUST NOT manufacture remote methods dynamically or depend on reflection RPC.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  > observation [active]: code:potpie/daemon/client.py@a341978880b9d4c1b403831931279ccedf6184ae
  @ CLI-001
  @ DAEMON-005

CLI-003 [active]: The CLI MUST capture explicit context selectors and permitted environmental hints while leaving final context resolution to Potpie's resource-management boundary.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0004
  @ SYS-004
  ~ potpie/cli/commands/_common.py

CLI-004 [active]: The CLI MUST use the external Potpie daemon controller for daemon process creation and external-process observation.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ SYS-013
  @ DAEMON-030

CLI-005 [active]: The CLI MUST NOT construct Context Engine directly in the canonical Potpie-hosted path.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0004
  @ SYS-001
  @ SYS-004

CLI-006 [active]: The CLI MUST NOT implement or override Context Engine domain semantics.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0004
  @ SYS-002

CLI-007 [active]: CLI credential acquisition MUST NOT substitute for lower-boundary authentication and authorization enforcement.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ DAEMON-016

CLI-008 [active]: Human mode MAY prompt, show progress, render prose or tables, and provide remediation guidance.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005

CLI-009 [active]: A destructive human action MUST require explicit affirmative confirmation or an explicit non-interactive confirmation flag before request dispatch.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ CLI-008

CLI-010 [active]: The CLI MUST convert destructive confirmation or explicit automation intent into an untrusted typed destructive-intent assertion bound to the requested operation and exact context-selection input.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ SYS-020

CLI-011 [active]: Human cancellation MUST remain a typed non-success outcome distinct from every error category in SYS-007.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ CLI-008
  @ SYS-007

CLI-012 [active]: The CLI MUST NOT report an operation as cancelled when the typed lower boundary reports an unknown or still-running outcome.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ CLI-011

CLI-013 [active]: Human-facing error presentation MUST be derived from typed result and error categories.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ DAEMON-022

CLI-014 [active]: Machine mode MUST NOT prompt.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005

CLI-015 [active]: A completed machine-mode invocation MUST emit exactly one complete machine-readable JSON value to standard output.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ CLI-014

CLI-016 [active]: Machine-mode progress and diagnostics MUST NOT contaminate standard output.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ CLI-015

CLI-017 [active]: Non-interactive execution MUST NOT block while waiting for human input.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ CLI-014

CLI-018 [active]: A destructive machine-mode invocation without explicit destructive intent MUST fail before dispatching the destructive operation.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ CLI-010
  @ CLI-014

CLI-019 [active]: Process exit code zero MUST represent success.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005

CLI-020 [active]: CLI failure categorization and exit mapping MUST be based on typed result or error codes.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ CLI-013
  @ CLI-019

CLI-021 [active]: This revision MUST NOT define the exact machine JSON fields.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0006
  @ CLI-015

CLI-022 [active]: CLI code MUST NOT invoke daemon server symbols, HostShell, or RemoteHostShell in the canonical hosted path.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ CLI-001

CLI-023 [retired]: After an endpoint candidate exists, the CLI MUST use the typed daemon client for authenticated readiness and supported runtime operations, including graceful stop when exposed by the typed operation contract.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ CLI-004
  @ DAEMON-011

CLI-024 [active]: This revision MUST NOT define the complete numeric nonzero exit-code mapping.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0006
  @ CLI-019
  @ CLI-020

CLI-025 [active]: CLI human output, machine output, and diagnostics MUST exclude credentials.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005

CLI-026 [active]: CLI failure presentation MUST NOT classify failures through exception-message string matching.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ CLI-013

CLI-027 [active]: The CLI MUST NOT automatically replay a mutation whose typed lower-boundary outcome is unknown.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ CLI-012
  @ DAEMON-021

CLI-028 [active]: Machine-mode diagnostics MUST be written to standard error or suppressed.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ CLI-016

CLI-029 [active]: CLI telemetry MUST exclude credentials and sensitive result payloads by default.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005

CLI-030 [active]: Human cancellation before dispatch MUST terminate locally without sending the typed operation.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ CLI-011

CLI-031 [active]: Every CLI failure outcome MUST use a nonzero process exit code.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ CLI-019

CLI-032 [active]: One CLI invocation MUST select exactly one human or machine presentation mode.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ CLI-008
  @ CLI-014

CLI-033 [active]: A missing destructive-intent assertion detected before dispatch MUST return PresentationError.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  @ CLI-018
  @ SYS-007

CLI-034 [active]: After an endpoint candidate exists, the CLI MUST use the full typed daemon client for authenticated readiness and supported runtime operations, including graceful stop when exposed by the typed operation contract, except where it uses the fast daemon client as `CLI-035` permits.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0005
  > decision [active]: decision:ADR-0014
  @ CLI-004
  @ DAEMON-011
  @ SYS-021

CLI-035 [active]: The CLI MAY use the fast daemon client for the authenticated readiness and the one product operation of a single `resolve`, `search`, or `record` invocation that would otherwise use the full typed daemon client and in which it has not yet used the daemon controller.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0014
  @ CLI-001
  @ CLI-034

CLI-036 [active]: The CLI MUST NOT use the fast daemon client for any readiness or operation that `CLI-035` does not permit.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0014
  @ CLI-035

CLI-037 [active]: The CLI MUST NOT send a product operation through the fast daemon client until that client's own authenticated readiness handshake, performed during the same invocation, has returned the daemon instance identity claimed by the discovery record it connected through, the ready lifecycle state, compatible protocol semantics, and a daemon operation catalog equal to the one that client presented.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0014
  @ CLI-035
  @ DAEMON-011
  @ DAEMON-040
  @ DAEMON-041
  @ DAEMON-042

CLI-038 [active]: For an invocation the fast daemon client serves, the CLI MUST send, to the daemon it would address through the full typed daemon client, the typed product operation, context-selection input, and request payload that it would send through that client for the same arguments and invocation environment.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0014
  @ CLI-003
  @ CLI-035

CLI-039 [active]: Unless the invocation is cancelled, when an attempt to use the fast daemon client ends before it begins sending a product-operation request, the CLI MUST run the whole invocation as it does without the fast daemon client.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0014
  @ CLI-004
  @ CLI-030
  @ CLI-035
  @ CLI-037

CLI-040 [active]: Before the fast daemon client begins sending a product-operation request, an attempt to use it MUST NOT write to standard output or standard error.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0014
  @ CLI-039

CLI-041 [active]: Once the fast daemon client has begun sending a product-operation request, the CLI MUST NOT send another product-operation request during that invocation through either client.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0014
  @ CLI-027
  @ CLI-035

CLI-042 [active]: Given the same invocation, presentation environment, and typed outcome of a product operation that the fast daemon client has begun sending, the CLI MUST present the outcome category, standard-output content, and process exit code that it presents through the full typed daemon client.
  > authority [active]: user:dsantra
  > decision [active]: decision:ADR-0014
  @ CLI-013
  @ CLI-015
  @ CLI-020
  @ CLI-031
  @ CLI-035

## Invocation Model

The target command flow summarizes the behaviors above:

```text
parse
  -> collect permitted input
  -> confirm destructive intent when applicable
  -> use controller if process creation or observation is required
  -> use the full typed client for readiness, runtime control, or product
     operation, or the fast daemon client for one resolve, search, or record
  -> receive one typed outcome
  -> render one presentation mode
  -> exit
```

Human cancellation before dispatch remains local. Cancellation after dispatch
uses the lower-boundary outcome and never invents successful cancellation.

The fast daemon client is an optimistic path under `CLI-034` through
`CLI-042`. It sends the request the full typed daemon client would send, to
the same daemon. Until it begins sending that request it writes nothing, and
an uncancelled invocation it does not serve runs in full as if it had not
been tried: parsing, controller use, readiness, and dispatch through
whichever client the invocation otherwise uses. Once it has begun sending, no
further product-operation request is sent in that invocation, and the CLI
presents the outcome category, standard output, and exit code that it
presents for that outcome through the full typed daemon client.

## Human And Machine Presentation

Exactly one mode is selected under `CLI-032`. Human mode can prompt and render
readable guidance. Machine mode never prompts,
produces one JSON value on standard output for a completed invocation, and
keeps diagnostics on standard error or suppresses them. Presentation does not
change the underlying typed category.

## Failure Summary

| Condition | CLI behavior |
|---|---|
| Local parse or input failure | PresentationError without dispatch |
| Missing non-interactive destructive intent | PresentationError without dispatch under `CLI-033` |
| Human cancellation before dispatch | Typed cancellation outcome without dispatch |
| Lower-boundary error | Preserve the primary category and render safely |
| Unknown mutation outcome | Avoid claiming cancellation, rollback, or safe replay |
| Fast daemon client attempt ends before it begins sending | Run the whole invocation without it under `CLI-039`, having written nothing |
| Any outcome after the fast daemon client begins sending | Present the outcome category, standard output, and exit code of the full typed daemon client path, without a second send |

## Compatibility, Migration, And Rollout

Current command names and presentation can remain while their internal
dependency changes from RemoteHostShell to explicit controller and typed-client
operations. Exact JSON and exit-code compatibility receives a later accepted
contract revision before dependent implementation.

Revision 2 leaves the daemon protocol, handshake, operation registry, and
handlers unchanged. Both clients use the same daemon protocol and operation
contract, and the fast daemon client requires no new daemon endpoint or
handler. `CLI-023` is retired and replaced by `CLI-034`, and `CLI-035`
through `CLI-042` bound the fast daemon client.

## Acceptance Criteria

- The CLI selects controller versus typed client at the correct lifecycle point.
- Hosted commands cannot invoke server symbols, HostShell, or Context Engine.
- Human prompting and machine non-interactivity are unambiguous.
- Destructive intent remains untrusted until lower-boundary validation.
- Machine standard output remains one complete JSON value.
- Typed categories, not message matching, determine failure presentation.
- The fast daemon client serves only `resolve`, `search`, and `record`, and
  only after its own authenticated readiness handshake.
- A request sent through the fast daemon client equals the request the full
  typed daemon client sends for the same invocation.
- An uncancelled invocation the fast daemon client does not serve runs as it
  does without that client, with nothing written by the attempt.
- An operation the fast daemon client has begun sending is never sent twice
  in that invocation, and its outcome category, standard output, and exit
  code equal those of the full typed daemon client path.

## Implementation Notes

At base `a341978880b9d4c1b403831931279ccedf6184ae`,
`potpie/cli/commands/_common.py` centralizes part of the output and error
contract while `potpie/daemon/client.py` still manufactures remote surfaces.
Those paths are observations, not conformance.

At `1f9a713c9b01e6d5a8ed4524578bd28cad8183d6`, `potpie/runtime/clients.py`
holds the full typed daemon client, and `potpie/cli/fast_path.py` with
`potpie/runtime/fast_client.py` holds the fast daemon client. Those paths are
also observations, not conformance.
