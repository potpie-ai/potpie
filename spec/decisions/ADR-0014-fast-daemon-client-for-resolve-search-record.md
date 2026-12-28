---
id: ADR-0014
title: Permit A Fast Daemon Client For Resolve, Search, And Record
kind: decision
decision_status: accepted
owners:
  - team:potpie
initiated_by: user:dsantra
decision_makers:
  - user:dsantra
decided_at: 2026-12-16T18:00:47+05:30
---

# ADR-0014: Permit A Fast Daemon Client For Resolve, Search, And Record

## Context

ADR-0005 selects one typed daemon boundary with a typed client, and ADR-0009
names `DaemonEngineClient` as the client that sends authenticated protocol
requests to the daemon. `CLI-023` requires "the typed daemon client" for
readiness once an endpoint exists. The glossary defines that term by what a
client exposes and not by its implementation, but until now one
implementation has filled the role, and review of `potpie-ai/potpie#1199`
read the phrase as naming it.

`resolve`, `search`, and `record` are the commands agents invoke most often.
Against a running daemon almost all of their time was client start-up. The
handshake carries a fingerprint of the whole typed operation catalog, and the
current full client imports the catalog's request and result types to compute
it. At `9bc52855` a warm `--json search` took 616 ms and 51 MiB in the CLI
process, while the daemon answered the handshake in about 1 ms and the search
in about 7 ms.

A second client-side path that reads the fingerprint from a local record of
the installed catalog brings the same command to about 100 ms and 22 MiB. It
performs the handshake and sends the operation itself, so that review found
it in conflict with `CLI-023` as written, while finding no difference in
output or exit code across the invocations it compared.

## Decision

The CLI may serve one `resolve`, `search`, or `record` invocation through a
fast daemon client. That client is a typed daemon client narrowed to the
authenticated readiness handshake and those three product operations. It
speaks the daemon's existing protocol version, handshake, and operation
envelope, and it requires no new daemon endpoint or handler.

The fast daemon client is the composed client-side path: command selection,
request construction, transport, and outcome decoding together. That path,
and not any one class inside it, is what exposes a finite set of typed
operations. `CLI-001` therefore stays unchanged: each of the three commands
still invokes one explicitly named typed daemon-client operation.

The CLI contract binds these conditions on its use:

- It serves only an invocation that would otherwise use the full typed
  daemon client, and only when the CLI has not yet used the daemon controller
  in that invocation. A command that runs in-process or against another
  host, or that has to start a daemon, runs without it.
- It completes its own authenticated handshake in that invocation, and the
  CLI sends the operation through it only when the handshake returns the
  instance identity the discovery record claims, the ready state, compatible
  protocol semantics, and an operation catalog equal to the one it presented.
- It sends the typed operation, context-selection input, and request payload
  that the full typed daemon client would send for the same invocation, to
  the same daemon.
- Until it begins sending the product-operation request, the attempt writes
  nothing. Unless the user cancels, an invocation it does not serve then runs
  in full as it does without the fast daemon client.
- Once it has begun sending, no other product-operation request is sent in
  that invocation through either client.
- Every outcome of an operation it has begun sending is presented with the
  outcome category, standard output, and exit code of the full typed daemon
  client path.

Two further properties describe the selected implementation and are not
separate contract obligations:

- The fast daemon client takes the fingerprint it presents from a local
  record that the full typed daemon client wrote after a handshake a daemon
  accepted. It uses the record only while its installation-freshness checks
  succeed.
- The CLI presents a success directly from the fast daemon client's result.
  Non-success daemon responses and recorded transport failures are finished
  through the code that decodes and presents outcomes for the full typed
  daemon client, so that presentation keeps one implementation. A local
  interruption and a standard-output failure are handled on the fast path.

Every other command, daemon lifecycle readiness, and graceful stop continue
to use the full typed daemon client.

This decision rejects the reading of ADR-0005 and ADR-0009 under which one
client implementation must perform every live daemon operation: the typed
daemon client is a role that more than one implementation may fill. It does
not change the typed operation surface, the handshake, bearer
authentication, discovery, the error taxonomy, the no-replay rule for
mutations, or CLI ownership of presentation.

## Authority And Sources

> authority [active]: user:dsantra
> decision [active]: decision:ADR-0005
> decision [active]: decision:ADR-0009
> observation [active]: code:potpie/cli/main.py@1f9a713c9b01e6d5a8ed4524578bd28cad8183d6
> observation [active]: code:potpie/cli/fast_path.py@1f9a713c9b01e6d5a8ed4524578bd28cad8183d6
> observation [active]: code:potpie/runtime/fast_client.py@1f9a713c9b01e6d5a8ed4524578bd28cad8183d6
> observation [active]: code:potpie/runtime/catalog_snapshot.py@1f9a713c9b01e6d5a8ed4524578bd28cad8183d6
> rationale [active]: issue:potpie-ai/potpie#1199-discussion-r4927553059

## Consequences

- In the warm, non-interactive local benchmark, `resolve`, `search`, and
  `record` took roughly one-quarter to one-sixth of the baseline time and
  about half the peak client memory. The first run after an install or
  upgrade still pays the full client's start-up, because that run writes the
  record.
- Two client-side implementations of the handshake and request envelope must
  stay in step. Request equality and outcome parity become contract
  obligations.
- A fourth command does not become reachable through the fast daemon client
  without a contract revision, because the contract names the three
  commands.
- The daemon rejects a presented fingerprint that differs from its catalog.
  The fast daemon client relies on a trusted local record to associate that
  fingerprint and its validation data with the installed code. File metadata
  checks detect ordinary changes but do not independently establish that the
  record is correct, so a stale record can cause the fast daemon client to
  accept a daemon the full client would reject.
- An already-running daemon whose catalog differs from the one a client
  presents still needs a restart, as it does for the full client.
- The CLI conformance record derives stale until a successor evaluates
  revision 2.

## Alternatives Considered

### Keep one client and make it cheaper to load

Lazy loading or a verified fingerprint record inside the full client could
remove the catalog import, which was the largest part of the measured
start-up. The command framework and the asynchronous HTTP stack that client
also loads would remain.

### Commit the fingerprint at build time

A committed value can be stale against the installed engine, and the client
would then present a fingerprint for a catalog it does not have.

### Change the protocol

Folding the handshake into the operation request saves about 1 ms. Letting
the daemon render output contradicts ADR-0005.

### Let the fast daemon client present failures

Two implementations would then categorize and describe the same typed
failure, and they could drift.

### Keep the fast path off

This preserves `CLI-023` unchanged and retains the measured client start-up
cost on each affected invocation.

## Affected Behavior IDs

- Retire `CLI-023` and replace it with `CLI-034`.
- Add `CLI-035` to permit the fast daemon client for one `resolve`, `search`,
  or `record` invocation that would otherwise use the full typed daemon
  client and has not yet used the daemon controller.
- Add `CLI-036` to forbid every other use of it.
- Add `CLI-037` to require its own compatible authenticated readiness
  handshake before the CLI sends through it.
- Add `CLI-038` to require the request the full typed daemon client would
  send, to the same daemon.
- Add `CLI-039` to run in full any uncancelled invocation whose attempt ends
  before it begins sending a product-operation request.
- Add `CLI-040` to forbid output from an attempt before that point.
- Add `CLI-041` to forbid a second product-operation request in the same
  invocation.
- Add `CLI-042` to require outcome parity with the full typed daemon client.

## Follow-Up Change Records

- `SPEC-CHANGE-0013`

## Acceptance

Accepted by `user:dsantra` at `2026-12-16T18:00:47+05:30`. This acceptance permits the fast
daemon client for `resolve`, `search`, and `record` under CLI revision 2 and
creates no implementation or verification claim.
