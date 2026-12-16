---
id: SPEC-CHANGE-0013
title: Permit The Fast Daemon Client For Resolve, Search, And Record
kind: spec-change
change_status: accepted
spec_id: SPEC-CLI
from_revision: 1
from_ref: 047cbe067c9c726e7e14f066675453372d8a8406
to_revision: 2
change_type: normative
initiated_by: user:dsantra
authored_by:
  - agent:amp
accepted_by:
  - user:dsantra
accepted_at: 2026-12-16T18:00:47+05:30
---

# SPEC-CHANGE-0013: Permit The Fast Daemon Client For Resolve, Search, And Record

## Intent

Allow the CLI to serve `resolve`, `search`, and `record` through a second,
narrower typed daemon client that avoids loading the whole operation catalog,
and bind the conditions under which that client stays equivalent to the full
typed daemon client.

## Provenance Sources

> authority [active]: user:dsantra
> decision [active]: decision:ADR-0005
> decision [active]: decision:ADR-0009
> decision [active]: decision:ADR-0014
> observation [active]: code:potpie/cli/main.py@1f9a713c9b01e6d5a8ed4524578bd28cad8183d6
> observation [active]: code:potpie/cli/fast_path.py@1f9a713c9b01e6d5a8ed4524578bd28cad8183d6
> observation [active]: code:potpie/runtime/fast_client.py@1f9a713c9b01e6d5a8ed4524578bd28cad8183d6
> observation [active]: code:potpie/runtime/catalog_snapshot.py@1f9a713c9b01e6d5a8ed4524578bd28cad8183d6
> rationale [active]: issue:potpie-ai/potpie#1199-discussion-r4927553059

## Behavior Operations

| Operation | From behavior | To behavior | Reason |
|---|---|---|---|
| replace | CLI-023 | CLI-034 | Name the full typed daemon client for readiness and runtime operations, with the one exception `CLI-035` permits. |
| add | — | CLI-035 | Permit the fast daemon client for the readiness and the one product operation of a `resolve`, `search`, or `record` invocation that would otherwise use the full typed daemon client and has not yet used the daemon controller. |
| add | — | CLI-036 | Forbid every other use of the fast daemon client. |
| add | — | CLI-037 | Require the fast daemon client's own compatible authenticated readiness handshake, in the same invocation, before the CLI sends a product operation through it. |
| add | — | CLI-038 | Require the operation, context-selection input, and payload that the full typed daemon client would send, to the same daemon. |
| add | — | CLI-039 | Run in full, as without the fast daemon client, any uncancelled invocation whose attempt ends before it begins sending a product-operation request. |
| add | — | CLI-040 | Forbid standard-output and standard-error writes from an attempt before that point. |
| add | — | CLI-041 | Forbid another product-operation request in the same invocation once the fast daemon client has begun sending one. |
| add | — | CLI-042 | Require the outcome category, standard output, and exit code of the full typed daemon client path. |

## Semantic Diff

Revision 1 required "the typed daemon client" for authenticated readiness
and runtime operations after an endpoint candidate exists. Revision 2 keeps
that obligation for the full typed daemon client and adds one exception: the
fast daemon client may perform the authenticated readiness of one `resolve`,
`search`, or `record` invocation and send that invocation's one product
operation, provided the invocation would otherwise use the full typed daemon
client and the CLI has not yet used the daemon controller in it.

The contract introduces the terms full typed daemon client and fast daemon
client as narrower forms of the glossary's typed daemon client. Each names a
client-side API and not one class. Seven added behaviors bound the fast
daemon client:

- It serves nothing else.
- The CLI sends through it only after its own compatible handshake.
- It sends the request the full typed daemon client would send, to the same
  daemon.
- An uncancelled invocation whose attempt ends before sending the
  product-operation request runs in full as it does without that client.
- An attempt writes nothing before that point.
- Once it has begun sending, no other product-operation request is sent in
  that invocation.
- Every outcome of such an operation is presented as through the full typed
  daemon client.

All other CLI behaviors are carried forward unchanged.

Revision 2 does not bind how the fast daemon client learns the operation
catalog it presents in the handshake, and it does not bind standard-error
content for an operation that has been sent. It leaves open, as revision 1
does, what `CLI-015` requires of a machine-mode invocation whose standard
output cannot be written.

## Compatibility, Security, And Failure Impact

No command, option, machine output field, or exit code changes. Both clients
use the same daemon protocol and operation contract, and the fast daemon
client requires no new daemon endpoint or handler. Existing catalog
compatibility checks still apply, so a running daemon whose catalog differs
from the one a client presents still needs a restart.

In the observed implementation the fast daemon client authenticates with the
same per-boot credential. The CLI sends through it only after a handshake
that returns the instance identity the discovery record claims, the ready
state, compatible protocol semantics, and the operation catalog it
presented. It adds no retry: `CLI-041` extends the no-replay rule from
mutations of unknown outcome to every product-operation request it has begun
sending, including reads. Typed categories keep driving presentation and exit
mapping, and `CLI-042` requires them to equal those of the full typed daemon
client path. That equality can be met by shared or by separate presentation
code.

## Computed Impact Review

| Artifact or behavior | Required change | No-change reason | Reviewed by |
|---|---|---|---|
| ADR-0005, ADR-0009 | ADR-0014 settles that the typed daemon client is a role more than one implementation may fill. | The immutable accepted ADRs are not edited. | agent:amp |
| SPEC-GLOSSARY / typed daemon client, typed operation | — | The glossary defines the typed daemon client by what it exposes, and `GLOSS-001` lets a contract introduce a narrower term. The fast daemon client exposes a finite set of explicitly named typed operations without reflection. | agent:amp |
| SPEC-SYSTEM / SYS-001, SYS-021 | — | Both require the typed daemon client on the hosted path and for live operations. Under the glossary definition the fast daemon client fills that role, and the handler, lease, and engine steps of the path are unchanged. | agent:amp |
| SPEC-DAEMON / DAEMON-004, DAEMON-005, DAEMON-011, DAEMON-016, DAEMON-021, DAEMON-040 through DAEMON-042 | — | The daemon's operation surface, authentication, readiness handshake, and no-replay rule are unchanged. `CLI-037` requires the same handshake results. | agent:amp |
| SPEC-CLI / CLI-001 | — | It requires finite typed daemon-client operations. `resolve`, `search`, and `record` each remain one explicitly named typed operation, and `CLI-036` forbids any other through the fast daemon client. | agent:amp |
| SPEC-CLI / CLI-002, CLI-003, CLI-013, CLI-020, CLI-026, CLI-027, CLI-030 | — | No dynamic method is introduced, selectors are captured as before, typed categories remain the source of presentation and exit mapping, and cancellation before dispatch still ends locally. | agent:amp |
| `spec/modules/README.md` | — | Its lifecycle line, CLI to typed daemon client to live readiness and runtime operations, holds for either client. | agent:amp |
| CLI implementation | — | The entry shim, fast path, fast client, and catalog record at `1f9a713c9b01e6d5a8ed4524578bd28cad8183d6` are observations. Whether they satisfy revision 2 is a conformance question. | agent:amp |
| CLI conformance | Publish a successor that evaluates CLI revision 2, including `CLI-034` through `CLI-042`, against a pinned accepted specification ref. | Revision 1's record remains immutable at its pinned ref. | agent:amp |
| Cross-system conformance | Reassess its related-contract pin of CLI revision 1 when publishing a successor. | The system contract text is unchanged. | agent:amp |
| Potpie Capabilities conformance | Reassess its related-contract pin of CLI revision 1 when publishing a successor. | The capabilities contract text is unchanged. | agent:amp |
| `spec/index.md` | Update the derived contract, decision, and change registries. | — | agent:amp |

## Conformance Invalidation

On acceptance, `CONF-CLI` derives stale because its contract revision and
behavior coverage no longer match: it pins `SPEC-CLI` revision 1, traces
`CLI-023`, and does not trace `CLI-034` through `CLI-042`. `CONF-SYSTEM` and
`CONF-POTPIE-CAPABILITIES` also pin CLI revision 1 as a related contract.
Their results remain valid at their historical identities but do not
establish compatibility with CLI revision 2. Other module contracts and their
records are unaffected. Existing records remain unchanged at their pinned Git
refs.

## Validation

```text
Structural: passed; 41 active and 1 retired CLI nodes, every dependency edge resolves to an active node, conformance history validation passes
Semantic: reviewed by the author and by an independent model review; permission, scope, handshake gate, request equality, fallback, pre-send silence, single send, and outcome parity are separate obligations
Provenance: reviewed; user authority and ADR-0005/ADR-0009/ADR-0014 lineage are explicit; ADR-0014 is accepted with this change
Historical mutation: reviewed; revision advances 1 to 2, CLI-023 retires with its text, CLI-034 through CLI-042 are unused IDs
Dependency/consistency: reviewed; glossary, system, and daemon contracts need no revision under the glossary's definition of the typed daemon client
Fresh-agent reconstruction: three passes, each on corrected text; the third decided every listed question except a remote-host invocation, which the Terms section now excludes; not repeated after that correction
Independent conformance state: revision 1 currently passed; revision 2 unverified, successor pending
```

## Acceptance

Accepted by `user:dsantra` at `2026-12-16T18:00:47+05:30`. This acceptance
binds CLI revision 2 when committed with ADR-0014 and this change record. It
creates no implementation or verification claim.
