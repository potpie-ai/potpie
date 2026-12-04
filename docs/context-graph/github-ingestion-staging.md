---
title: Event Ledger staging
description: "Capture and replay provider deliveries with an ECS receiver, an SQS-triggered writer, and incident-driven recovery."
---

The Event Ledger captures signed deliveries for an authorized source and lets consumers replay them by cursor. The first ingress adapter handles one public GitHub repository. The first consumer is the Potpie daemon. The cloud image runs independently of Potpie and its graph engine. An installation can use the feed directly over HTTPS.

```mermaid
flowchart LR
  GH[GitHub App] -->|signed HTTPS POST| RX[ECS receiver]
  RX -->|SendMessage| Q[(SQS)]
  RX -.->|oversized body only| S3[(Private S3)]
  Q -->|SQS event source mapping| W[Event Writer Lambda]
  W -.->|verify referenced bytes| S3
  W -->|TLS transaction| DB[(Existing RDS PostgreSQL)]
  DB --> API[ECS Ledger API]
  API -->|scoped HTTPS cursor page| J[(Consumer SQLite)]
  J --> G[Local graph ingestion]
  AL[Receiver health and errors] -->|state change| R[ECS recovery task]
  SC[EventBridge Scheduler] -->|every six hours by default| R
  R -->|list failed deliveries and request redelivery| GH
```

## Capture and replay

1. GitHub posts to `/webhooks/github`. The receiver checks the HMAC over the original bytes and checks the installation and public repository against its trusted binding. Every subscribed repository event type can enter the feed. Signed installation and repository access changes are handled separately.
2. The receiver returns HTTP 204 after SQS accepts the envelope. A queue failure returns 503. A delivery with a bad signature returns 401. Delivery bodies and authorization headers stay out of logs.
3. The **Event Writer Lambda** is required for SQS deliveries to reach the feed. Its SQS trigger invokes it with up to five messages per batch and at most four concurrent batches. For each authorized event, one PostgreSQL transaction locks the binding, deduplicates the provider delivery ID, stores the envelope including the original UTF-8 JSON, and advances the feed position. A retry after commit adds no row. The Lambda response names individual failed messages for retry. SQS retains the main queue for four days and moves repeatedly failing messages to a 14-day dead-letter queue after five receives.
4. A consumer authenticates with its scoped reader token, discovers its feed, and requests events after its saved cursor. Potpie stores the whole page and its cursor together in local SQLite **before** interpreting any events. Its current projector recognizes public GitHub merges. It keeps other event types in the local inbox. Different deliveries about the same merge produce one verified graph fact.
5. A powered-off laptop accumulates no local writes. The hosted services continue to accept deliveries. When the daemon is running again, it pulls successive pages immediately until caught up. Empty reads back off from about 30 seconds to five minutes with jitter. SSE is an optional future wake-up hint. All correctness and recovery work through cursor pull.

The receiver and API share one existing ECS task to keep the pilot small. The API implements bearer authentication, scoped feed discovery, cursor reads and cursor status. GitHub verification belongs to the ingress adapter. The graph projection lives in the consumer.

### Wire contract

`GET /v1/feeds` returns authorized `feed_id` and `source_id` pairs. `GET /v1/feeds/{feed_id}/streams/{source_id}/events?after=0&limit=100` returns `events`, `next_cursor`, and `has_more`. Treat the cursor as an opaque position scoped to that stream. `GET /v1/feeds/{feed_id}/streams/{source_id}/status` returns the captured position. The previous `/v1/bindings/...` routes remain available during the pilot upgrade.

A version-1 event carries the feed, provider account and source IDs, provider, delivery ID, provider event type, receipt time, and the original payload string. The stable event ID derives from provider and delivery ID. SQS delivery order can differ from provider occurrence order. The cursor records database commit order. Consumers can page by count and the API also bounds page bytes, returning a large first event alone when necessary.

The pilot uses a scoped token per deployed binding. A committed access-revocation event closes reads for that binding. Revocation delivery is asynchronous, so queue lag and dead letters matter for access changes as well as freshness. Previously downloaded local copies follow the consumer's own retention policy.

The test payload for sandbox PR #3 was **26.3 KiB**. A GitHub push can include up to 2,048 commits, and GitHub allows webhook payloads up to 25 MB. The receiver first tries one SQS message. If needed it compresses the body without changing the original bytes. If the packed message still exceeds 1 MiB, it writes the body to private, encrypted S3 and queues a small reference. The writer checks the expected length and SHA-256 before committing to PostgreSQL. S3 objects expire after 21 days so a queue retry or DLQ redrive can read the same bytes. A failed S3 write or queue send returns 503. With `EnableOverflow=false`, the stack omits S3 and returns 413 for bodies that still exceed the queue limit. [GitHub payload limits](https://docs.github.com/en/webhooks/webhook-events-and-payloads) · [SQS message limits](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/quotas-messages.html)

## Recovery and the six-hour interval

The migration removes the continuously running collector service. EventBridge Scheduler launches one short-lived ECS task at `rate(6 hours)`. The same task can run on a receiver crash, an enqueue-error spike, or a receiver-health alarm and its recovery. With the ALB dimensions configured, two unhealthy one-minute intervals or three target 5xx responses in five minutes trigger recovery. An optional existing external HTTPS alarm can cover public DNS and TLS. An advisory lock coalesces overlapping runs for a binding.

The GitHub adapter pages the App’s delivery history, selects failures for the configured source, skips deliveries with a successful attempt or a pending latest attempt, and requests redelivery of the latest failed attempt for each GUID. Redelivery comes back through the normal signed webhook path. A provider rate limit is recorded in PostgreSQL and respected by subsequent runs. The worker exits after each pass. Subscription gaps, events before connection, and failures that age out of GitHub’s available history require a provider-specific backfill outside this delivery-recovery contract. [GitHub failed delivery handling](https://docs.github.com/en/webhooks/using-webhooks/automatically-redelivering-failed-deliveries-for-a-github-app-webhook) · [GitHub delivery history](https://docs.github.com/en/webhooks/testing-and-troubleshooting-webhooks/viewing-webhook-deliveries)

In 30 days, five-minute scheduling means **8,640 starts** and six-hour scheduling means **120 starts**, per scheduled worker. Incident runs and paginated GitHub requests add to those totals. The recorded PR #1123 pilot test had two staging ledger rows in its December 2 snapshot, one first captured by a scan and one by webhook. That sample demonstrates recovery but cannot determine a traffic-based interval. Start at six hours and review the following over a representative week before fixing the production value.

| Read in CloudWatch | Decision it informs |
| --- | --- |
| SQS `NumberOfMessagesSent`, `ApproximateAgeOfOldestMessage`, DLQ depth and Lambda errors | Whether ingress and persistence keep up, including bursts |
| SQS `SentMessageSize` and the receiver log `ledger_payload_overflow` | Frequency of packed deliveries exceeding 1 MiB, without logging their contents |
| Recovery log `ledger_recovery` with pages, scoped attempts, distinct deliveries, redelivery requests and request errors | How often a safety scan actually repairs a delivery and how many GitHub calls it costs |
| Outage duration, time to replay, and age of oldest failed provider delivery | Whether enough margin remains inside GitHub’s three-day window |
| `RecoveryStale` and `DeadLetterAlarm` | An operator should inspect the worker or redrive failed queue messages after fixing the cause |

A successful ECS task launch confirms dispatch. The `ledger_recovery_succeeded` log confirms the worker finished its pass. `RecoveryHours` accepts whole hours from 1 through 24. [EventBridge scheduling](https://docs.aws.amazon.com/scheduler/latest/UserGuide/schedule-types.html) · [Lambda partial batch retries](https://docs.aws.amazon.com/lambda/latest/dg/services-sqs-errorhandling.html)

## Deploy on the existing AWS resources

Reuse the staging CloudFormation stack, ECS cluster, ALB, ECR repository, private subnets, security groups, RDS instance and existing Secrets Manager values. The template adds the delivery queue, DLQ, Event Writer Lambda and its SQS trigger, recovery schedule, alarm rules, scoped roles and an optional private overflow bucket. The receiver gets SQS send access. The writer gets queue-consumer access and access to the runtime database secret and CA. ECS injects the webhook secret and scoped reader token.

**Where to find the writer.** In CloudFormation, the staging stack’s `WriterFunction` output gives the function name to open in the Lambda console. The stack creates the function as `Writer` and its SQS trigger as `WriterSubscription`. The function reuses the ECS image with the handler `event_ledger.writer.handler`. The trigger is enabled when `EnableService=true`, independently of the recovery schedule. If the trigger is disabled, the receiver can still acknowledge an authorized delivery after enqueueing it, but the new event becomes available through the Ledger API only after the writer commits it.

1. Upgrade the local follower first. It reads the old feed representation and the version-1 envelopes and preserves existing stream cursors. Keep the ledger URL, feed ID and source ID stable. The per-feed database sequence and existing graph observations survive the upgrade.
2. Publish the reviewed commit using `deploy/github-ingestion/publish-image.sh <existing-ecr-uri>`. Use the returned image digest and match the image architecture to the staging stack.
3. Update the **existing** service stack from `deploy/github-ingestion/staging.yaml`. Preserve its current parameters and pass `Image=<digest>`, `MigrationImage=<digest>`, `EnableService=true`, `EnableCollector=true`, and `RecoveryHours=6`. If a target group is attached, pass the existing ALB metric dimension as `LoadBalancerFullName=app/name/id`. `ExternalReceiverAlarmName` can reference an existing DNS/TLS availability alarm. Check the change set for reuse of RDS/ECS, replacement of the old collector service by a schedule, and creation of the queue and writer. For an active public pilot, temporarily return HTTP 503 on the dedicated staging webhook route during the mixed-version rollout so GitHub records deliveries for replay.
4. The private subnets must reach SQS, Secrets Manager, S3 when overflow is enabled, the existing RDS server over TLS, and GitHub from the recovery task. The existing runtime secret contains separate `dsn` and `ca` JSON fields as used by the ECS task definition. A fresh installation provisions the restricted schema with `run_bootstrap.py` and runs the `MigrationTaskDefinition` once before enabling consumers. An existing pilot with the previous grant and receipt tables can upgrade in place. Historical normalized rows stay readable.
5. Confirm the writer event source mapping is enabled and the ECS receiver target is healthy. Restore the dedicated route, run the recovery task once or wait for the health recovery edge, and verify a real delivery gets HTTP 204. With the local daemon stopped, check that the scoped API cursor advances. Start the daemon and query the local graph for the same PR citation. Inspect the DLQ and recovery completion log independently.

The upgrade helper verifies the AWS account, region and existing ECR repository. It discovers the current ALB dimensions, preserves the stack parameters, and previews the change set by default. Passing `--apply` performs the update. On a routed pilot it temporarily returns 503 only on the dedicated webhook path, then restores its previous routing state.

```sh
python deploy/github-ingestion/upgrade_staging.py --image "$image_digest"
```

For the consumer, set the existing scoped `POTPIE_LEDGER_URL`, `POTPIE_LEDGER_TOKEN`, `LEDGER_POT_ID` and `LEDGER_SOURCE`. Start the Potpie daemon and use `potpie ledger progress --pot <pot> --source <source>`. The standalone `potpie ledger follow` command remains available. Both take the same per-stream ownership lock.
