---
title: Event Ledger staging
description: "Capture and replay provider deliveries with an ECS receiver, an ECS queue writer, and incident-driven recovery."
---

When a pull request merges, a Slack message arrives, or a Linear issue changes, the connected provider sends an event to the Event Ledger. AWS keeps collecting these events while the developer’s laptop is off. When Potpie reconnects, it asks for everything since its last saved position. It saves those events in SQLite and adds merged GitHub pull requests to the local context graph.

```mermaid
---
config:
  flowchart:
    nodeSpacing: 22
    rankSpacing: 32
    padding: 10
    subGraphTitleMargin:
      top: 4
      bottom: 10
---
flowchart TD
  accTitle: Event Ledger capture, recovery and local sync
  accDescr: GitHub, Slack and Linear send signed webhooks to AWS. A dashed arrow shows where other providers can connect through new adapters. An ECS dispatcher writes queued events to PostgreSQL. EventBridge schedules GitHub recovery. After reconnecting, Potpie pulls events into SQLite and projects GitHub merges into the local context graph.
  sl["Slack Events API"]
  li["Linear webhooks"]
  more["Other webhook<br/>providers"]
  gh["GitHub App"]
  subgraph aws["AWS ledger"]
    rx["Webhook receiver<br/>(ECS)"]
    q[("Event queue<br/>(SQS FIFO)")]
    dlq[("FIFO quarantine")]
    reg[("Capture registry<br/>(S3)")]
    s3[("S3 overflow<br/>(optional)")]
    writer["Event writer<br/>(ECS dispatcher)"]
    db[("Event store<br/>(RDS PostgreSQL)")]
    api["Ledger API<br/>(ECS)"]
    schedule["EventBridge<br/>Scheduler"]
    recovery["GitHub recovery<br/>(ECS task)"]
    rx -->|Check source| reg
    rx -->|Enqueue| q
    rx -.->|Large body| s3
    q -->|Long poll| writer
    q -.->|Operator move| dlq
    s3 -.->|Stored body| writer
    writer -->|Save event| db
    db -->|Event page| api
    schedule -->|Every 6 hours| recovery
    recovery -->|Access check| q
    recovery -->|Save progress| db
  end
  sl -->|Signed webhook| rx
  li -->|Signed webhook| rx
  more -.->|Future adapter| rx
  style more stroke-dasharray: 5 4
  gh -->|Signed webhook| rx
  gh <-->|Check + retry| recovery
  subgraph local["Developer’s laptop"]
    direction TB
    follower["Potpie follower"]
    inbox[("SQLite inbox")]
    projector["GitHub merge projector"]
    cg[("Local context graph")]
    follower -->|Page + cursor| inbox
    inbox -->|Merge events| projector
    projector -->|Write + verify| cg
  end
  api -->|Cursor replay| local
  api -->|Scoped replay| other["Other consumers"]
```

Each additional provider needs an adapter that verifies its webhook signature and matches the event to an authorized source.

Webhooks and GitHub recovery checks for the same stream enter one FIFO message group. The dispatcher reads that group in order and writes the results to PostgreSQL. For a large webhook, the receiver can put the body in private S3 and queue a reference. Every six hours, recovery also asks GitHub to resend failed deliveries through the receiver. Consumers request authorized event pages after their last saved position (the cursor).

**Network details.** Providers send webhooks and consumers read events over HTTPS on port 443. The load balancer forwards requests to the receiver and API over HTTPS on port 8443. The event writer uses an encrypted PostgreSQL connection (TLS, port 5432 by default).

## Capture and replay

1. GitHub posts to `/webhooks/github`. The receiver checks the HMAC over the original bytes and checks the installation and public repository against its trusted binding. Every subscribed public repository event type can enter the feed. Signed installation and repository access changes are handled separately.
2. For a matching event the receiver acknowledges only after SQS accepts the envelope. GitHub gets HTTP 204. Slack and Linear get HTTP 200. A queue failure returns 503. A delivery with a bad signature returns 401. Delivery bodies and authorization headers stay out of logs.
3. **The ECS dispatcher writes the events.** It waits up to 20 seconds for a batch of up to five messages. It verifies the stream identity and commits the event, receipt and position together in PostgreSQL before acknowledging the message to SQS. If either the write or acknowledgement fails, the dispatcher leaves the remaining messages from that stream for retry. It can finish messages from other streams. A retry after a successful commit uses the existing receipt.
4. A consumer authenticates with its scoped reader token, discovers its feed, and requests events after its saved cursor. Potpie stores the whole page and its cursor together in local SQLite **before** interpreting any events. Its current projector recognizes public GitHub merges. It keeps other event types in the local inbox. Different deliveries about the same merge produce one verified graph fact.
5. A powered-off laptop accumulates no local writes. The hosted services continue to accept deliveries. When the daemon is running again, it pulls successive pages immediately until caught up. Empty reads back off from about 30 seconds to five minutes with jitter. SSE is an optional future wake-up hint. All correctness and recovery work through cursor pull.

The DevOps-managed release runs one writer implementation in the ECS dispatcher service. AWS hosts the service, and our Python code owns queue polling, acknowledgement and database persistence. The collector is a separate one-shot ECS task for provider recovery. Only the local Potpie follower writes to the graph.

The receiver and API share one existing ECS task to keep the pilot small. The API implements bearer authentication, scoped feed discovery, cursor reads and cursor status. Each ingress adapter verifies the signature and source scope for its provider. The graph projection lives in the consumer.

### Install the service

The server lives in `services/event-ledger/` and builds with its own manifest and lockfile. Copy that directory to a clean host and run `uv sync --locked --no-editable` from it. The entry point is `.venv/bin/event-ledger`. The Potpie reader ships only the event contract and GitHub signature helper. CI checks those two files against the server originals. The standalone setup guide is in `services/event-ledger/README.md`.

### Connect a source

Use `LEDGER_PROVIDERS=github,slack,linear` on the API, migration task and scheduled collector, set `LEDGER_READER_AUTH=grants`, then run `migrate`. The default provider is GitHub. Create a reader grant for each stream you want to read. One token grants one stream. Operators can register multiple streams behind the same receiver. For example, set this on the API, migration and GitHub recovery tasks:

```json
[
  {"feed_id":"engineering","account_id":"github:12","source_id":"github:34"},
  {"feed_id":"payments","account_id":"github:12","source_id":"github:56"}
]
```

Use `GITHUB_BINDINGS`, `SLACK_BINDINGS` or `LINEAR_BINDINGS` for the JSON array. The managed template exposes the corresponding `GitHubBindings`, `SlackBindings` and `LinearBindings` parameters. Single-source settings still work. Apply the migration before rolling out the receiver. One provider app can serve many authorized sources. The receiver finds candidate feeds from the signed account and source, then reads the shared capture registration before uploading or queueing each delivery. New routing entries require a rollout. A stop takes effect on running replicas on their next admission check. Multiple Linear organizations require separate keys in the provider secret’s `signing_secrets` map, keyed by `linear:<organization-id>`. Each organization’s key must belong to the subscribed webhook that serves its registered teams.

| Provider | Subscription and scope | Required Secrets Manager fields under `PROVIDER_SECRET_PREFIX` |
| --- | --- | --- |
| GitHub | Subscribe the GitHub App to the pilot repository and send deliveries to `/webhooks/github`. | `github` holds `feed_id`, `installation_id`, `repository_id`, `webhook_secret`. Recovery also uses `app_id` and `private_key`. |
| Slack | Enable Events API HTTP delivery at `/webhooks/slack`. Subscribe to the channel message event for the channel type and give the app access to that channel. The receiver echoes a signed URL-verification challenge without storing it. It accepts callbacks matching the configured app, workspace and channel. A signed app uninstall revokes the stream. | `slack` holds `feed_id`, `workspace_id`, `channel_id`, `app_id`, `signing_secret`. |
| Linear | Create a team-scoped Issue webhook at `/webhooks/linear`. The receiver accepts issue creation, updates and removal for the signed organization and team. Other teams and resource types are ignored. | `linear` holds `feed_id`, `organization_id`, `team_id`, `signing_secret`. |

Slack uses the signed event ID for deduplication. Linear uses the `Linear-Delivery` UUID. Both verify the request body and timestamp before accepting a matching event. Slack normally retries failures almost immediately, then after one and five minutes. Linear retries after one minute, one hour and six hours, and can disable a failing webhook. An outage beyond those attempts can leave a permanent gap in these feeds. The six-hour recovery worker repairs GitHub deliveries only. Set `ReceiverAlarmTopicArn` to an existing monitored SNS topic for a one-minute enqueue failure alarm. Set `ReceiverLoadBalancerFullName` and the receiver target group to alert after two minutes without a healthy target. Verify the public endpoint separately for DNS and TLS outages. When disconnecting a source, disable its binding and remove its reader grants. [Slack request signatures](https://docs.slack.dev/authentication/verifying-requests-from-slack/) · [Slack subscriptions and retries](https://docs.slack.dev/apis/events-api/) · [Linear webhooks](https://linear.app/developers/webhooks)

### Wire contract

`GET /v1/feeds` returns authorized `feed_id` and `source_id` pairs. `GET /v1/feeds/{feed_id}/streams/{source_id}/events?after=0&limit=100` returns `events`, `next_cursor`, and `has_more`. The follower also sends `after_instance`, using an empty string for a new or pre-upgrade journal. The response includes `stream_instance`. A mismatched saved instance returns HTTP 409 with `code=stream_changed` and the current identity. The Potpie follower explicitly requests position zero for that identity. The old cursor stays intact until the new page commits locally. The follower stores the instance and cursor in the same SQLite transaction. Requests that omit the parameter keep the previous API shape. `GET /v1/feeds/{feed_id}/streams/{source_id}/status` returns the captured position. The previous `/v1/bindings/...` routes remain available during the pilot upgrade.

A version-1 event carries the feed, provider account and source IDs, provider, delivery ID, provider event type, receipt time, and the provider payload string. The Slack adapter removes the deprecated top-level verification token after signature verification and before enqueueing. The stable event ID derives from provider and delivery ID. Within one stream, SQS orders messages by when it accepts them. A provider can deliver an older event later. The cursor records PostgreSQL commit order and can be used to replay that stream. Before releasing a page, the API verifies that its positions follow the requested cursor consecutively. A gap returns HTTP 503 with no new cursor. The follower retries its saved position after the data is repaired. Consumers can page by count and the API also bounds page bytes, returning a large first event alone when necessary.

**Capture and read access have separate lifetimes.** An ordinary private GitHub push is ignored. A signed repository privatization, removal or installation suspension produces a metadata-only notice. The writer pauses new capture for that GitHub binding. Authorized readers can still read its previously captured public history. Recovery resumes the same cursor after GitHub confirms that the same installation can see the public repository again. A revoked reader token loses access immediately on its next request. A Slack uninstall disables the entire binding and its reads.

**What happens if the writer is down during a merge?** Suppose SQS accepts a merge, then a pause, then another event for the same repository. When the writer restarts, it saves the merge, applies the pause, and records only a `capture_paused` receipt for the third message. The receipt explains the skip without retaining its body. A later GitHub recovery check can reopen capture. Its authorization version must still match, so a check made before a signed revocation or operator reauthorization cannot reopen the stream. Checks never take a feed position. Explicit erasure and reader revocation take effect in PostgreSQL immediately.

The receiver and recovery worker derive the same SQS message group from the feed, provider account and source. Each stream can progress independently within one shared queue. SQS suppresses repeated sends for its five-minute deduplication window. PostgreSQL receipts also cover later retries. A disabled binding records a `binding_disabled` receipt. A delivery received before explicit reauthorization records `prior_authorization`. An erased binding discards pending messages. [AWS FIFO delivery order](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/FIFO-queues-understanding-logic.html)

### PostgreSQL schema

The schema defaults to `potpie_ledger_staging`. The physical column `pot` holds the API's opaque `feed_id` for compatibility with earlier deployments. A hosted feed can have multiple authorized readers and each can target a different local pot. The triple `(pot, account_id, source_id)` identifies a stream. The migration in `event_ledger/store.py` defines the tables and validates encrypted historical rows.

| Object | What one row means | Columns and constraints |
| --- | --- | --- |
| `ledger_binding` | One configured stream | The stream triple is the primary key. `position bigint` is the last committed cursor. `active` controls reader and writer access. `capture_paused` pauses new events. `accept_from` fences older deliveries after reauthorization. `grant_version` guards concurrent access changes. `retained_after` is the earliest replayable cursor. `erased_at` prevents an erased stream from being re-enabled. During GitHub recovery, `recovery_state jsonb` holds the next page and scoped delivery attempt metadata. Requested retries stay in this checkpoint until the writer records the outcome or the retry window expires. |
| `ledger_delivery` | One handled provider delivery or internal recovery command | Stream triple plus `delivery text` is the primary key. `received_at timestamptz` records receipt time. `event_id text` links a provider receipt to its event. `disposition` records a capture, a skip, or the start or result of a recovery check. On a valid `recovery_check_start` receipt, `access_check_version bigint` records the binding version at that point in FIFO order. |
| `ledger_event` | One replayable event | Stream triple plus `position bigint` is the primary key. `event_id text` is unique within the stream. `captured_at timestamptz` and `captured_via text` describe capture. A check requires `payload_key_id text` and `payload_ciphertext bytea` and requires the historical `event jsonb` field to be null. |
| `ledger_reader_grant` | One reader credential for one stream | Stream triple plus `reader_id text` is the primary key. `token_sha256 bytea` is a unique 32-byte digest. The cleartext bearer token stays with the reader. |
| `ledger_provider_quota` | Earliest time a rate-limited provider account can retry | `account_id text` is the primary key, with `retry_at timestamptz`. |
| `ledger_capture_log` (view) | Receipt and capture metadata for a committed event | Returns one row per event with the earliest retained receipt explicitly linked to that event in the same stream. Scan-only events and historical receipts with no recorded association can have a null receive time. The view omits event contents. |

The delivery, event and reader grant tables reference the binding. One transaction locks the binding, inserts the deduplication receipt, encrypts the event and advances the cursor. A duplicate leaves the cursor unchanged. PostgreSQL holds replay history until an operator removes it. The follower stores its own downloaded cursor and inbox in local SQLite.

**Delivery identity.** The current writer stores one envelope per provider delivery ID within the stream. Repeated attempts with that ID reuse the same position. Two delivery IDs that describe the same PR can produce two ledger events and one local merge observation. The older GitHub collector could link multiple delivery GUIDs to one normalized merge. These receipts explain why the database keeps `ledger_delivery`. If a receipt is missing but the encrypted event survives, a retry can restore a receipt without changing the original event or cursor.

**Migrating an active database.** The capture view uses the existing receipt primary key for current deliveries and a partial index for historical receipts whose delivery and event identifiers differ. For a large active installation that already has `ledger_delivery.event_id`, the migration owner can prebuild that index outside a transaction before running `migrate`. Substitute the installed schema if it differs. The ordinary migration creates it on fresh databases. [PostgreSQL index builds](https://www.postgresql.org/docs/current/sql-createindex.html#SQL-CREATEINDEX-CONCURRENTLY)

```sql
CREATE INDEX CONCURRENTLY IF NOT EXISTS ledger_delivery_alternate_event
    ON potpie_ledger_staging.ledger_delivery (pot, account_id, source_id, event_id, received_at)
    WHERE delivery <> event_id;
```

### What AWS stores and for how long

| Store | Contents | Retention |
| --- | --- | --- |
| PostgreSQL event log | One committed position per feed, provider account, source and event ID. The encrypted record contains the provider, delivery ID, event type, receipt time, access action and original webhook body. Depending on the subscribed event, the body can contain usernames, email addresses, PR text, comments or commit messages. | Keep GitHub and Slack payloads for **7 days in staging**. The **production default is 30 days**. A daily `admin expire` run enforces the configured window for each stream and keeps metadata-only deduplication receipts. Until expiry runs, the payloads remain available. |
| PostgreSQL operational data | Delivery receipts for deduplication, binding status and revocation version, reader identifiers and token hashes in grants mode, and provider rate-limit deadlines. The `ledger_capture_log` view exposes feed, account, source, position, event ID, receive time, database capture time and capture method. Some old rows have incomplete timestamps. | Shares the database lifecycle. A rate-limit deadline stops affecting recovery when it passes. Removing a reader grant stops new reads. |
| SQS FIFO ingress and operator quarantine | Ingress stores the envelope with its body or S3 reference, and internal recovery checks. Both queues use server-side encryption. | Standalone ingress retains messages for **4 days**. Quarantine retains an explicitly copied message for **14 days** starting at the copy. The writer deletes an ingress message after commit. Messages still queued after four days expire, including any waiting behind a blocked head. Alert and intervene before then. |
| Capture registrations | S3 stores a hashed stream identifier and its active or stopped flag. | Keep these records for the lifetime of the deployment. Exclude the registration prefix from expiry and preserve stops during restore. |
| Optional S3 overflow and RDS backups | S3 overflow objects use server-side encryption. RDS snapshots and automated backups have their own retention. Historical backups and WAL can contain pre-migration row contents. | Standalone S3 expiry is **21 days**. Check the managed bucket lifecycle, RDS backup settings and any manual snapshots separately. |

To change a stream’s replay window, update the scheduled command’s `--days` value. The next successful run uses the new cutoff, measured from database capture time. A shorter window can immediately expire older events a follower still needs. A longer window preserves more of the history still in PostgreSQL. Events already expired stay outside the replayable range.

To size retention against actual traffic, run this read-only query in the ledger database. The row count is PostgreSQL's estimate. Total bytes include the table, large values and indexes. WAL and backups are accounted for separately.

```sql
SELECT relname, n_live_tup AS estimated_rows,
       pg_table_size(relid) AS table_bytes, pg_indexes_size(relid) AS index_bytes,
       pg_total_relation_size(relid) AS total_bytes
FROM pg_stat_user_tables
WHERE schemaname = 'potpie_ledger_staging'
ORDER BY total_bytes DESC;
```

The receiver captures the body and selected routing fields. Webhook signatures, authorization headers, GitHub App private keys and reader tokens are excluded from the event record. Content supplied by a provider can itself contain sensitive information. CloudWatch records failures and aggregate recovery counts. An event appears in the PostgreSQL capture log after its transaction commits. Rejected requests, queue failures and database outages remain operational log signals.

For an operator investigating a feed, this query returns delivery metadata without decrypting any customer content. Bind the three scope values using the database client.

```sql
SELECT position, event_id, received_at, captured_at, captured_via
FROM ledger_capture_log
WHERE feed_id = $1 AND account_id = $2 AND source_id = $3
ORDER BY position DESC LIMIT 20;
```

### Payload encryption and key rotation

The store encrypts the complete event record with AES-256-GCM before sending it to PostgreSQL. Feed, account, source, cursor and event ID stay queryable and are authenticated as part of the ciphertext. A database-only reader can inspect delivery metadata. Authorized API callers receive the decrypted original event. A missing key or failed authentication stops the operation. Every connector uses the same storage code. Each provider adapter owns signature and scope checks, the queue handles transport, and the local consumer owns graph interpretation.

For a new keyring, the CloudFormation template `deploy/github-ingestion/managed-keyring.yaml` creates a retained secret and grants read access to its API, dispatcher and migration roles. Initialize the first version through your secret provisioning process before starting tasks. Deployments with an existing keyring should reuse its ARN and key versions.

The Secrets Manager JSON value contains `active` (a key ID) and `keys` (a map from key ID to a base64-encoded, randomly generated 32-byte key). For managed ECS, set `LEDGER_PAYLOAD_KEYRING_ARN` and grant the API, dispatcher and migration task read access to that secret. The recovery task does not need it. The standalone stack accepts `PayloadKeyringSecret` and injects it through the API and migration execution roles. Grant those roles access before rollout. Keep key material out of task definition literals and deployment logs.

Run the new `migrate` command before opening the upgraded feed for reads. It converts historical JSON records into ciphertext one row per transaction, preserves their cursor and event ID, and resumes on retry. A database constraint rejects new plaintext writes. Coordinate the rollout of old consumers and writers. Confirm `SELECT count(*) FROM ledger_event WHERE event IS NOT NULL` returns zero and verify an authorized replay. Enable RDS storage encryption to cover physical storage, logs and snapshots as well. [AWS RDS encryption](https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/Overview.Encryption.html)

Keyrings are cached for the lifetime of each process. For rotation, distribute the new key to all readers and writers while the old key is still active. Restart them, then change the active ID and roll the processes again. Keep older keys available for retained rows and backup restores. A rotation only changes the key used for subsequent writes.

### Multiple readers and customer isolation

Reader grants are the default. Each token authorizes one feed, account and source, even when two installations use the same feed name and source ID. For the original single-stream setup only, an operator can select `LEDGER_READER_AUTH=pilot`. The API and dispatcher each share a pool of up to four PostgreSQL connections per process. Page reads use one consistent database snapshot. The writer serializes position assignment per binding. Benchmark a busy individual stream as well as aggregate traffic.

Run the following image commands with the migration login. The API and dispatcher roles have read-only access to the grant table. Supply the same `--feed`, `--account` and `--source` flags on each command. The example uses a protected token file. The CLI saves only its digest in PostgreSQL.

```sh
mkdir -p "$HOME/.config/event-ledger"
cd "$HOME/.config/event-ledger"
umask 077
openssl rand -hex 32 > reader.token
python -m event_ledger admin issue --feed engineering --account github:12 --source github:34 --reader reporter --token-file reader.token
python -m event_ledger admin revoke --feed engineering --account github:12 --source github:34 --reader reporter
```

- **Rotate a token.** Issue a fresh token file for the same reader and binding. The previous token stops working.
- **Resume an old disabled binding.** After confirming renewed provider consent, run `admin resume --confirm-reauthorized` with the stream flags and issue new reader grants. On GitHub, recovery must confirm access before new capture starts. A previously erased stream cannot be resumed.
- **Expire raw payloads.** Schedule `admin expire --days N` with the stream flags and the approved number of days. It removes the expired prefix using database capture time. A historical row with unknown capture time requires an operator decision. A reader behind the retained range receives HTTP 410 `cursor_expired` with the earliest available cursor. The daemon pauses. After reviewing the gap, run `potpie ledger follow --once --accept-expired` with the normal pot, feed and source flags to consume the remaining history. The hosted API never invents replacements for expired events.
- **Stop capture.** Run `admin stop-capture` with the stream flags. `admin capture-status` then returns `{"capture_enabled":false}`. A later signed callback is acknowledged and discarded before overflow storage or SQS. This operation works during a PostgreSQL outage. Other registered sources continue capturing. Use a new feed identity for a later authorization of a permanently stopped source.
- **Erase a stream.** Run `admin erase --confirm-erase` with the same flags. It verifies the shared stop before deleting grants, receipts and events in one PostgreSQL transaction. If the database step fails, capture stays stopped and erasure can be retried. A request admitted before the stop might already be in flight. The database fence discards delayed writes. Queue messages, overflow objects, backups and downloaded copies follow their separate retention policies.


### Capture registry permissions

All API replicas and the operator must use the same registry and namespace. On AWS, point `RegistrationBucketName` at an existing private bucket. Each candidate delivery makes one S3 HEAD request against `registrations/v1/<namespace>/<stream-hash>`; the registry stores only a flag. The API and recovery task roles need `s3:GetObject` on that prefix. Pass an existing ECS application role as `RegistrationAdminTaskRole` with `s3:GetObject` and `s3:PutObject` on the same prefix. On the managed stack the namespace is `NamePrefix`. On the standalone stack it is the stack name. Grant the managed API and recovery roles access through their existing IAM owner. The collector skips stopped streams before contacting GitHub. Keep the prefix out of deletion and lifecycle rules. Missing records or a registry outage cause HTTP 503 before any payload write.

For self-hosting, set `LEDGER_REGISTRY_DIR` to a durable POSIX directory shared by all receivers and the operator, with the same `LEDGER_REGISTRY_NAMESPACE`. Mount it read-only in the receiver and read-write in the operator. Provision registrations through `migrate` or `migrate-existing`, roll all API tasks, and drain older replicas before enabling removal. Migrations create missing registrations conditionally and preserve previously stopped ones. [S3 conditional writes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html)

### Oversized deliveries and optional payload storage

S3 overflow is off by default. The managed deployment can supply `PAYLOAD_S3_BUCKET` before enabling it. The receiver tries the original envelope, then lossless compression. Both are measured against SQS’s 1 MiB limit **including encoding and metadata**. If neither fits, the receiver returns **HTTP 413** and logs `ledger_payload_too_large_for_queue`. That event never enters the queue or the feed. Our sandbox merge fixture was 26.3 KiB. Large pushes can exceed the limit. [SQS message limits](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/quotas-messages.html) · [GitHub payload limits](https://docs.github.com/en/webhooks/webhook-events-and-payloads)

To accept larger deliveries in the managed environment, grant the receiver write access and the dispatcher read access on the existing private bucket’s `overflow/v1/` prefix. Confirm encryption, blocked public access, and retention covering ingress retries and time in quarantine (21 days in the standalone template). With the managed template, set `OverflowBucketName` to enable dispatcher reads, verify the rollout, then set `WriteOverflow=true` to enable receiver uploads. An externally managed task definition can instead use `PAYLOAD_S3_BUCKET` and `LEDGER_ENABLE_OVERFLOW=true`. An independent CloudFormation installation can opt in using `EnableOverflow=true` or the helper’s `--with-overflow` flag. The receiver uploads the body and queues a reference. The writer verifies its byte count and SHA-256 before committing the original payload. The feed API, clients and database schema stay the same.

After enabling payload overflow, request provider redelivery for recent 413s while the original deliveries are still available. Enabling it alone cannot restore a rejected body. A retry during which the event still exceeds the configured limit will fail again. Before intentionally disabling overflow, reconcile all queued S3 references, including quarantined copies.

## Recovery and the six-hour interval

Before checking GitHub access, the collector sends a start marker to the stream’s FIFO group. It sends the result to the same group after GitHub answers. The writer records the binding’s version when it processes the marker. A signed pause ahead of the marker can therefore be lifted by a fresh check even if the writer was offline. A pause between the marker and the result invalidates that check. Operator reauthorization also invalidates checks from the previous authorization. These internal messages never advance the public feed cursor.

For an existing FIFO installation, run the database migration first. It grants the runtime role permission to update `disposition` and `received_at` on delivery receipts so that a fresh callback can complete a paused delivery. Upgrade every queue writer before switching scheduled or incident-triggered collectors to the new image. The new writer can consume previously queued access checks. Keep it in place until all new-format commands drain if you roll the collector back.

Configure EventBridge Scheduler to launch one short-lived ECS collector at `rate(6 hours)`. The managed schedule and alarm wiring need verification after activation. The same task can run on a receiver crash, an enqueue-error spike, or a receiver-health alarm and its recovery. With the ALB dimensions configured, two unhealthy one-minute intervals or three target 5xx responses in five minutes trigger recovery. An optional existing external HTTPS alarm can cover public DNS and TLS. An advisory lock coalesces overlapping runs for a binding.

After activation, use a Python environment with boto3 to run the read-only check below. It checks for a competing Lambda event-source mapping on the managed queue (requires read-only `lambda:ListEventSourceMappings`). It rejects a five-minute or disabled schedule, a different cluster, worker command or collector queue URL, automatic redrive, a Standard queue, missing queue encryption, retention drift and unencrypted RDS storage. It reports the actual RDS automated backup period. Use the schedule's group if DevOps created it outside `default`.

```sh
python deploy/github-ingestion/verify_managed.py --region "$AWS_REGION" \
  --schedule "$COLLECTOR_SCHEDULE" --group "$SCHEDULE_GROUP" --cluster "$ECS_CLUSTER" \
  --queue-url "$SQS_QUEUE_URL" --quarantine-url "$LEDGER_QUARANTINE_URL" --db-instance "$DB_INSTANCE"
```

Configuration verifies the intended target. To establish execution, correlate two scheduled ECS task starts about six hours apart with successful collector exits and recovery logs. Check incident-triggered starts separately. Five-minute CloudWatch alarm windows measure errors. The dispatcher’s 20-second SQS long poll waits for work already in AWS. Neither makes periodic requests to GitHub.


Before scanning, the GitHub worker checks that the installation exists, is active and can still see the configured public repository. A confirmed loss queues a pause in the same group as signed webhooks. The writer applies it in order. Previously authorized public history remains readable. A successful live check can queue a resume for the same binding. Before scanning failed deliveries, the worker waits up to five seconds for the writer to confirm that this check resumed capture. If the writer is offline or a signed pause invalidated the result, the worker leaves the failures at GitHub for the next run. It checks authorization again before each redelivery request. A missed revocation can remain undetected until a successful check. [GitHub installation access](https://docs.github.com/en/rest/apps/installations#list-repositories-accessible-to-the-app-installation)

The worker saves its place after each history page. Before asking GitHub to retry a delivery, it saves the delivery and attempt IDs. HTTP 2xx confirms that the receiver accepted the callback. The worker checks the PostgreSQL receipt to learn whether the writer captured it. If the writer skipped it during a pause, a later, confirmed resume makes it eligible for retry. A duplicate suppressed by SQS can be retried on the next scan. If GitHub still shows a pending attempt, the worker waits.

On a rate limit it records GitHub’s retry time. An active task can wait up to a 65-minute budget and resume from its checkpoint. Longer cooldowns defer to the next invocation. Each completed scan restarts from the newest history page on the next run, even if an older redelivery request kept failing. Retries older than three days expire. Within the window, the worker requests the oldest outstanding failures first. GitHub sends each redelivery through the signed receiver. A checkpoint cannot restore a body that has aged out of GitHub’s three-day window. [GitHub redelivery window](https://docs.github.com/en/webhooks/testing-and-troubleshooting-webhooks/redelivering-webhooks)

In 30 days, five-minute scheduling means **8,640 starts** and six-hour scheduling means **120 starts**, per scheduled worker. Incident runs and paginated GitHub requests add to those totals. The recorded PR #1123 pilot test had two staging ledger rows in its December 2 snapshot, one first captured by a scan and one by webhook. That sample demonstrates recovery but cannot determine a traffic-based interval. Start at six hours and review the following over a representative week before fixing the production value.

| Read in CloudWatch | Decision it informs |
| --- | --- |
| SQS `NumberOfMessagesSent`, `ApproximateAgeOfOldestMessage`, quarantine depth and dispatcher write errors | Whether ingress and persistence keep up, including bursts |
| Receiver logs `ledger_payload_too_large_for_queue` and `ledger_payload_overflow` | Count rejected oversized deliveries before overflow is enabled and accepted overflow deliveries afterwards |
| Recovery log `ledger_recovery` with pages, scoped attempts, redelivery requests and request errors | How often a safety scan actually repairs a delivery and how many GitHub calls it costs |
| Outage duration, time to replay, and age of oldest failed provider delivery | Whether enough margin remains inside GitHub’s three-day window |
| `RecoveryStale`, ordered ingress age and quarantine depth | Inspect missed recovery runs and blocked streams before any message expires. |

A successful ECS task launch confirms dispatch. The `ledger_recovery_succeeded` log confirms the worker finished its pass. `RecoveryHours` accepts whole hours from 1 through 24. [EventBridge scheduling](https://docs.aws.amazon.com/scheduler/latest/UserGuide/schedule-types.html) · [Lambda partial batch retries](https://docs.aws.amazon.com/lambda/latest/dg/services-sqs-errorhandling.html)

### Recover a blocked stream

Follow the worker log entry `ledger_dispatch_failed` for its SQS message ID, group and error class. First repair the cause and let the same message retry. Other groups can continue. Automatic dead-letter redrive is disabled because removing the failed head lets a later event or pause overtake it. The backlog alarm fires when the oldest message is over five minutes old for two one-minute periods. Connect it to a monitored destination. [AWS guidance on dead-letter queues and order](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-dead-letter-queues.html)

If the operator decides to **skip that position in the queue**, pause the consumer and wait for the head to become visible. Record the incident and the affected stream. Use the following command only after deciding that later messages may proceed.

```sh
python deploy/github-ingestion/quarantine_head.py --region "$AWS_REGION" \
  --queue-url "$SQS_QUEUE_URL" --quarantine-url "$LEDGER_QUARANTINE_URL" \
  --message-id "$MESSAGE_ID" --group "$MESSAGE_GROUP" --confirm-release-group
```

The tool accepts only an ordinary event. Access changes and unknown envelopes must be repaired in place so later deliveries cannot bypass a pending revocation. It copies the identified head to a separate encrypted FIFO queue before deleting the original. SQS can return a different group's head. The tool releases that message unchanged. The operator needs attribute reads on both queues, receive, visibility and delete on ingress, and send on quarantine. Restart the writer after the move. Record whether a later repair is needed. Replaying the quarantined message later places it at the tail. Moving a message to quarantine does not allocate a feed cursor.

## DevOps-managed ECS release

The CloudFormation template `deploy/github-ingestion/managed-prepare.yaml` stages an upgrade of an existing GitHub pilot. It references the installation’s cluster, private subnets, queue, encrypted PostgreSQL database, roles, log groups and secrets. It adds four AMD64 task definitions, an API and dispatcher with desired count zero, and a disabled six-hour recovery schedule. When an application stack already owns the pilot, merge the additions into its current template and inspect an UPDATE change set. Preserve existing logical resources and check that each service name and schedule has one owner.

1. Pin the image by digest. Supply the existing migration owner’s DSN, runtime role name, database target, payload keyring and provider bindings. The three-provider configuration requires explicit Slack and Linear source IDs. Supply GitHub identifiers from the existing binding so its cursor survives the upgrade.
2. Run the migration task privately with its default `check-existing` command. It opens a read-only transaction over verified TLS, checks table ownership and runtime schema privileges, and reports aggregate counts. The existing table owner needs schema CREATE. The runtime role needs schema USAGE and the table permissions applied by the migration.
3. Confirm a restore point. For an existing Standard queue, provision a separate encrypted FIFO ingress and FIFO quarantine. Gate the receiver, disable recovery schedules and incident triggers, and wait for previous recovery tasks to finish. Keep the old writer running until visible, in-flight and delayed messages reach zero and the old dead-letter queue is reconciled. Recheck after SQS metrics settle. Stop the old writer before switching any producer. A Standard queue cannot be converted in place. Preserve the old queues during cutover.
4. Run the same task with the command override `migrate-existing`. It seals historical rows and verifies the old event and receipt counts and each existing binding’s position and access state before granting table access. On failure, keep ingestion paused and inspect the migration logs. The new encryption constraint prevents an old writer from resuming plaintext writes.
5. Configure scoped reader grants, validate the staging certificate in authoritative DNS, and connect the API service to its HTTPS target group. Start one dispatcher, bring up the receiver, and verify an authorized replay. Enable the recovery schedule and receiver incident triggers after the new service is healthy. The managed template defaults to `ReleasePhase=prepare`. After successful migration, set `writer` for one dispatcher, then `serve` with `ReceiverTargetGroupArn` for the API, and `live` for the six-hour schedule. Point the receiver, collector and dispatcher at the same FIFO URL and validate a signed delivery before opening traffic. For rollback, gate producers again and account for both queues before switching consumers. Review each change set in the existing application stack. The platform owns the existing target group, listener, provider subscriptions and incident alarm wiring.

| Managed release contract | Integration point |
| --- | --- |
| GitHub Actions environment and deploy role | Publish from the authorized upstream environment using GitHub OIDC. Keep account-specific resource identifiers in environment variables. |
| Image and API | Build for `linux/amd64` (`LEDGER_IMAGE_ARCH=amd64` in the publish helper). `api` runs the receiver and feed API over HTTPS on port 8443. The ALB checks `GET /healthz`. Capture health checks the queue and reads a registration. Use `/healthz/capture` for capture availability and `/healthz/replay` for the database read path. Grant the managed API task role `sqs:GetQueueAttributes` and `sqs:SendMessage` on that queue before rollout. Verify send permission with a signed delivery. `GET /livez` reports process liveness. The managed API generates its own temporary target certificate inside the container unless a certificate and key are injected. |
| Collector and dispatcher | The one-shot collector needs `sqs:SendMessage` for recovery observations. The dispatcher needs `sqs:GetQueueAttributes`, `sqs:ReceiveMessage` and `sqs:DeleteMessage` on ingress. Both use the same FIFO queue as the receiver. Only the dispatcher consumes it. |
| Database and secrets | The handoff supplies `PGHOST`, `PGPORT`, `PGDATABASE`, `PGSSLMODE=verify-full` and secret ARNs. The image includes the public global RDS CA bundle from the [AWS trust store](https://truststore.pki.rds.amazonaws.com/global/global-bundle.pem), which covers every commercial region. Populate the runtime and migration secrets with `username` and `password` for separate existing database logins (a `dsn` containing those fields is also supported). Only `migrate` reads `DATABASE_ADMIN_SECRET_ARN`. It creates or upgrades the dedicated schema and grants table access to the runtime role. `LEDGER_DB_SCHEMA` defaults to `potpie_ledger_staging`; preserve the existing schema on upgrade. |
| Queue and bucket | Provide a FIFO `SQS_QUEUE_URL`, with automatic redrive disabled, and a separate encrypted FIFO quarantine for operators. A supplied `PAYLOAD_S3_BUCKET` identifies a bucket available for later use. Set `LEDGER_ENABLE_OVERFLOW=true` on the receiver and writer to opt in. |

For the single-source pilot, store a JSON object at `<PROVIDER_SECRET_PREFIX>/github` (one slash). Its keys are `feed_id`, `installation_id`, `repository_id`, `app_id`, `private_key`, `webhook_secret`, and (in pilot authentication mode) `read_token`. Existing explicit task settings still work. For an operator-managed target certificate, inject both `LEDGER_TLS_CERT_PEM` and `LEDGER_TLS_KEY_PEM`. Otherwise the managed API generates an ephemeral self-signed keypair per task in its private temporary directory. Restrict port 8443 to the ALB security group. The ALB supports self-signed certificates on HTTPS targets. [AWS target group routing](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/load-balancer-target-groups.html#target-group-routing-configuration) Verify the public HTTPS hostname and matching listener certificate. Having the AWS resource names alone does not establish a working delivery. Verify a signed delivery, its committed feed position, and a local follower replay.

## Release acceptance

1. **Exercise delivery failures in isolation.** Run the signed callback, recovery, writer and follower integration tests against a disposable PostgreSQL database. Cover stale signatures, other workspaces and teams, duplicate deliveries, a failed queue send, a database commit followed by a failed SQS delete, and resume from SQLite after a restart.
2. **Run the private AWS path.** Use a dedicated encrypted FIFO queue named `ledger-qa-<id>.fifo` and a scratch schema in staging RDS. Give the migration login create access and the runtime login usage on that schema. In a private task with the standalone ledger installed, run `python tests/integration/ledger_provider_probe.py`. The probe checks its queue and schema names, starts the real HTTPS receiver, submits nine signed synthetic requests with the writer stopped, then starts the dispatcher. The expected result is six encrypted events, two readable by each scoped token. The script's module docstring lists its inputs. Remove the scratch resources afterwards.
3. **Verify the public subscriptions.** Activate the managed AMD64 API and dispatcher. Confirm the listener has a healthy target and the agreed staging DNS name has a trusted certificate. With the follower stopped, post one message in the test Slack channel, update one issue in the test Linear team, and merge one test GitHub PR. Record the provider delivery IDs and corresponding feed positions using metadata only. Confirm repeat delivery leaves each cursor unchanged. Restart the follower and check its SQLite inbox against all three IDs. Only the merged PR currently has a local graph projection.
4. **Verify recovery and scale separately.** Observe two successful GitHub recovery tasks about six hours apart. For a 3,000-user rollout, measure the expected concurrent subscriptions, peak deliveries per second and payload sizes, then replay that traffic mix. Measure provider acknowledgement latency, oldest queued event, time to drain after a writer outage, PostgreSQL connections and any missing or cross-stream deliveries. The small correctness probe establishes no capacity estimate.

## Alternative deployment with the standalone CloudFormation stack

For an independent installation that uses Lambda as the writer, reuse the staging CloudFormation stack, ECS cluster, ALB, ECR repository, private subnets, security groups, RDS instance and existing Secrets Manager values. The template adds FIFO ingress, an operator quarantine queue, the Event Writer Lambda and its SQS trigger, recovery schedule, alarm rules, scoped roles and an optional private overflow bucket. The receiver gets SQS send access. The writer gets queue-consumer access and access to the runtime database secret. It trusts RDS through the CA bundle in the image. ECS injects the webhook secret and scoped reader token.

**Where to find the writer.** In CloudFormation, the staging stack’s `WriterFunction` output gives the function name to open in the Lambda console. The stack creates the function as `Writer` and its SQS trigger as `WriterSubscription`. The function reuses the ECS image with the handler `event_ledger.writer.handler`. The trigger is enabled when `EnableService=true` and `MigrationPause=false`. If the trigger is disabled, the receiver can still acknowledge an authorized delivery after enqueueing it, but the new event becomes available through the Ledger API only after the writer commits it.

1. Publish an image digest matching the existing stack architecture. For a fresh database, use `run_bootstrap.py` to create the restricted runtime and migration logins. Existing installations reuse those logins. The writer accepts a plain DSN secret or a JSON secret with a `dsn` field.
2. Preview the update with the command below. It checks the ECR repository and the target group. Inspect the changes and confirm a restore point. Applying the preview alone prepares a paused deployment. Use the helper’s `--apply` option for the full migration sequence.
3. The helper switches the dedicated hostname to HTTP 503 using its existing listener rule, including at priority 1. On a Standard-to-FIFO upgrade it first checks the gated legacy ingress and its dead-letter queue. Queued work stops the cutover so the old writer can drain it. It then pauses the API, writer and recovery triggers, retains the legacy queues, waits for old collectors, and rechecks the legacy backlog. The one-off task runs the candidate migration over private networking and grants table access to the supplied runtime login.
4. Only a zero exit from the migration enables the upgraded services. A failed migration leaves the gate in place. Fix the cause and retry. A route that was already paused at the start stays paused until the operator restores it. Verify a real webhook, cursor advance, local replay and FIFO backlog after reopening.

```sh
python deploy/github-ingestion/upgrade_staging.py --image "$image_digest" --runtime-role "$runtime_role" --payload-keyring-arn "$keyring_arn" --registry-bucket "$registry_bucket" --registry-admin-role "$registry_admin_role"
```

For the consumer, set the existing scoped `POTPIE_LEDGER_URL`, `POTPIE_LEDGER_TOKEN`, `LEDGER_POT_ID` and `LEDGER_SOURCE`. Start the Potpie daemon and use `potpie ledger progress --pot <pot> --source <source>`. One operator can grant several readers access to the same hosted feed. Set `POTPIE_LEDGER_FEED_ID` to that feed ID and `LEDGER_POT_ID` to the destination pot. The standalone `potpie ledger follow` and `potpie ledger progress` commands also accept `--feed <feed-id>`. Each feed, source and destination pot has its own SQLite cursor and ownership lock. When the feed ID defaults to the pot ID, the follower reuses its existing journal. Readers share storage only within the same authorized stream.

After a GitHub App reinstall, configure and grant the new installation binding. An upgraded follower using the same feed name and source detects the changed stream instance and replays it automatically. A legacy follower needs a distinct feed ID or a new journal.
