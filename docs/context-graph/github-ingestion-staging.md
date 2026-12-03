---
title: GitHub ingestion staging pilot
description: "Deploy the Event Ledger, recover missed merges, and sync them to a local Potpie graph."
---

This pilot captures merged pull requests from one approved public GitHub repository into one Potpie pot. The receiver and scheduled collector run on AWS. The OSS daemon owns the graph follower on the user's machine or a team-owned host. Closing a laptop pauses its graph writes. AWS continues collecting and the follower reads its backlog when it starts again.

## What happens to a merge

| When | What runs | What gets saved |
| --- | --- | --- |
| A PR merges | GitHub sends a signed HTTPS POST to the receiver. The receiver checks the installation, public repository and event type. | One delivery receipt in PostgreSQL `ledger_delivery` and one normalized merge in `ledger_event`, committed before the receiver acknowledges GitHub. The event contains the repository, PR ID, number, merge time and citation. |
| The collector starts | Its Python scheduler checks PostgreSQL for due work every 15 seconds when idle. It leases one page at a time, obtains a repository-scoped GitHub App token and calls the GitHub REST API over HTTPS. | `ledger_scan` holds two jobs. The **follow** job reads recently updated PRs about every five minutes with a ten-minute overlap. The **inventory** job starts at enrollment and runs again about daily, looking for merges back to the chosen history start. |
| A scan finds a merge | The collector checks repository identity and visibility on the response and uses the same merge ID as the webhook receiver. | It commits new merges and the page checkpoint in one PostgreSQL transaction. The event records when and how it was first captured (webhook, follow scan or inventory). A late webhook adds a receipt linked to that event. A duplicate keeps its original feed position. |
| GitHub limits requests, a worker dies, or access is revoked | A rate-limit response delays requests for the installation in `ledger_provider_quota`. Transient failures retry the same page. Another collector can reclaim a lease after two minutes. Confirmed withdrawal disables the binding. | The checkpoint survives a restart. A worker that lost its lease or whose binding was revoked cannot publish its page. Revocation also closes the feed to the follower. |
| The graph host is online | `potpie ledger follow` fetches a page over HTTPS and saves pending work and its feed cursor together. It proposes the cited merge through the graph workbench, commits and verifies. | Local `work.sqlite3` holds the feed cursor, plan ID and verified receipt. The graph stores the cited fact. The provider checkpoint and the graph cursor advance independently. |

**Request cost.** An idle collector checks PostgreSQL every 15 seconds. A due GitHub scan uses one repository-access check and one PR-list request per page, plus an occasional token exchange. A one-page follow every five minutes would use about 576 GitHub requests per day before jitter, token exchanges and inventory. Longer history windows take more pages to reconcile each day. Choose the smallest history window that covers the pilot. The daemon checks the ledger API about every 30 seconds. For the standalone follower, set `--max-idle-seconds 300` to let it back off to five minutes when the feed is empty. It returns to 30 seconds after new work. This reduces idle requests at the cost of up to five minutes of pickup delay.

## What DevOps needs to provide

| Resource | Staging requirement |
| --- | --- |
| AWS account and deployment | Region, staging deploy role, cluster, ECR repository, CloudWatch log group and budget owner. Allow deployment to pass only the relevant ECS roles. |
| Compute | One small Fargate service for the API, one for the scheduled collector, and a migration task that exits. Each task definition requests 0.25 vCPU and 512 MiB. The collector adds one continuously running task while enabled. |
| Network | Existing VPC, two private task subnets, private RDS subnets and security groups. Public ALB accepts HTTPS 443 and forwards HTTPS to the receiver on 8443. Tasks use verified TLS to RDS on TCP 5432. The collector needs outbound HTTPS 443 to GitHub and opens no listener. Provide task access to ECR, S3 image layers, Secrets Manager and logs. |
| Certificates and DNS | Dedicated staging DNS name and an issued certificate covering it in the ALB region. The routing stack can use an existing HTTPS listener or create one. The receiver also needs its own target-side TLS certificate and key. |
| Database | Encrypted PostgreSQL with backups and the RDS CA. Provide separate migration and runtime DSN secrets with `sslmode=verify-full`. The migration user owns the tables. The runtime user needs schema USAGE, SELECT on all five tables, INSERT on `ledger_delivery` and `ledger_event`, UPDATE on `ledger_binding` and `ledger_scan`, and INSERT and UPDATE on `ledger_provider_quota`. |
| Secrets | Store the DB DSNs, CA, webhook secret, random per-binding read token, target TLS cert/key and GitHub App private key in Secrets Manager. Give each ECS execution role access to its task's secrets and required KMS keys. Only the collector receives the GitHub private key. |
| Operations | Set log retention, DB storage and unhealthy target alarms. Use the authenticated scan status below to detect a stale collector independently of receiver health. Agree on budget, backup restore and when to remove staging data. |

The repository owner supplies the public repository's numeric ID, GitHub App ID, installation ID, pot ID and a UTC history start. Install a dedicated App on the selected repository with read-only metadata and pull request permissions. Subscribe to pull request and repository events and configure its signed webhook at `https://<staging-host>/webhooks/github`. Installation lifecycle deliveries also reach this endpoint. Put the App private key directly in the secret store. [GitHub installation tokens](https://docs.github.com/en/apps/creating-github-apps/authenticating-with-a-github-app/generating-an-installation-access-token-for-a-github-app) · [GitHub pull request API](https://docs.github.com/en/rest/pulls/pulls#list-pull-requests)

## When the ALB has no receiver target group

The [routing template](https://github.com/potpie-ai/potpie/blob/main/deploy/github-ingestion/staging-routing.yaml) reuses the ALB and creates one IP target group for the receiver. Choose a dedicated DNS hostname covered by the certificate. Use the command that matches the ALB's current configuration. [AWS HTTPS listeners](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/create-https-listener.html)

**ALB with no listener.** Set the ALB ARN, VPC ID, regional ACM certificate ARN and hostname. This creates an HTTPS listener on port 443. Requests for the staging hostname go to the receiver. Other hostnames get a 404.

```bash
aws cloudformation deploy --region "$AWS_REGION" \
  --stack-name potpie-ledger-staging-routing \
  --template-file deploy/github-ingestion/staging-routing.yaml \
  --parameter-overrides VpcId="$VPC_ID" LoadBalancerArn="$ALB_ARN" \
    CertificateArn="$CERTIFICATE_ARN" LedgerHostname="$LEDGER_HOSTNAME" RulePriority=1
```

**ALB with an existing HTTPS 443 listener.** Confirm the hostname is covered by an attached certificate. Choose an unused rule priority ahead of any wildcard or path rule that would intercept requests for this hostname. [AWS listener rules](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/listener-rules.html)

```bash
aws cloudformation deploy --region "$AWS_REGION" \
  --stack-name potpie-ledger-staging-routing \
  --template-file deploy/github-ingestion/staging-routing.yaml \
  --parameter-overrides VpcId="$VPC_ID" HttpsListenerArn="$HTTPS_LISTENER_ARN" \
    LedgerHostname="$LEDGER_HOSTNAME" RulePriority="$RULE_PRIORITY"
```

After the routing stack finishes, retrieve the target group ARN.

```bash
aws cloudformation describe-stacks --region "$AWS_REGION" \
  --stack-name potpie-ledger-staging-routing \
  --query "Stacks[0].Outputs[?OutputKey=='TargetGroup'].OutputValue | [0]" --output text
```

Pass the returned ARN as `TargetGroup` to the ECS template. Allow inbound HTTPS 443 at the ALB and TCP 8443 from the ALB security group to the receiver task security group. Once the ALB reports a healthy target, publish the DNS alias for the staging hostname and configure the GitHub App webhook. For teardown, remove the ECS service before deleting its routing stack.

## Publish the image

From the staging checkout or extracted source bundle, run the following in AWS CloudShell. The repository URI selects the destination account and region. The current role needs ECR image read and push permissions. The script checks for a tag for this source revision and CPU architecture. On the first run it builds the image, checks the service entry point and collector imports, and pushes it. Copy the resulting `Image` digest and `Architecture` into the ECS stack parameters. [AWS CloudShell Docker guide](https://docs.aws.amazon.com/cloudshell/latest/userguide/tutorial-docker-cli.html)

```bash
bash deploy/github-ingestion/publish-image.sh "$ECR_REPOSITORY_URI"
```

## Deploy and verify

**Existing database and roles.** The optional [access stack](https://github.com/potpie-ai/potpie/blob/main/deploy/github-ingestion/staging-access.yaml) grants the existing execution roles access to the staging image, their own log streams and the indicated configuration secrets. Use separate roles for migration, the receiver and the collector. Supply secret ARNs to the access stack. In the ECS template, a JSON field in a secret uses the form `<secret-arn>:<field>::`. Keep the GitHub App private key in the collector secret and the webhook signing key in the receiver secret. Applications run without an AWS task role.

**Private deployment while DNS is pending.** Leave `TargetGroup` empty to run the receiver on a private task IP. Set `WorkerSecurityGroup`, `CollectorLogGroup` and `MigrationLogGroup` to use the groups provisioned for those tasks. Once the staging certificate is issued, deploy the routing stack and update the ECS stack with its `TargetGroup` output. The ALB should report a healthy target before the GitHub delivery test.

1. Supply the published image digest, its CPU architecture, target group and runtime settings to the [ECS template](https://github.com/potpie-ai/potpie/blob/main/deploy/github-ingestion/staging.yaml).
2. For a new stack, set `EnableService=false`, `EnableCollector=true`, `HistoryFrom` (for example `2026-10-01T00:00:00Z`), `GitHubAppId`, `GitHubAppKeySecret` and `CollectorExecutionRole`. For an existing stack, first keep its running service flags and `Image` digest, set `MigrationImage` to the new digest and supply `HistoryFrom`. This registers the new migration independently of the running services.
3. Run the `MigrationTaskDefinition` output once in the private subnets with the task security group. Require exit code zero and grant the runtime DB permissions above. Rerunning the same history start preserves progress. Changing it restarts the scans from page one and preserves captured events. A revoked binding stays revoked.
4. Set `Image` to the new digest, clear `MigrationImage` if used, and set `EnableService=true` and `EnableCollector=true` with the collector settings. The API and collector now run independently. For webhook-only staging leave `EnableCollector=false` and the history start empty on first enrollment.
5. Check `GET /healthz` on the staging hostname. With the scoped read token as an HTTP bearer credential, call `GET /v1/bindings/<pot-id>/streams/github:<repo-id>/status`. Check each scan's last success, most recent error, current page and next due time. A fresh deployment has no last success until its first scan completes. An unauthenticated events request should return 401.
6. Configure the graph host with the matching OSS build and an existing staging pot. In the environment that launches `potpie daemon start`, set `POTPIE_LEDGER_URL` to the HTTPS ledger origin, `POTPIE_LEDGER_TOKEN` to its scoped reader credential, `LEDGER_POT_ID` to the canonical pot ID and `LEDGER_SOURCE` to `github:<numeric-repo-id>`. Restart a running daemon to load the binding. It immediately requests its saved cursor, then checks about every 30 seconds. It holds one lock per stream and releases that lock on shutdown. An HTTP 401 or 403 pauses the worker. Restore the binding or credential and restart the daemon to resume.
7. To prove offline recovery, stop the staging daemon, merge a sandbox PR and check the feed while the graph host is off. Redeliver the same signed hook. Start the daemon, then run `potpie --json ledger progress --pot "$LEDGER_POT_ID" --source "$LEDGER_SOURCE"` on that host with the same URL and reader credential. For a new binding with one merge, expect `captured_position=1`, `downloaded=1`, `pending=0` and `verified=1`. Read the graph with `potpie --json graph read --pot "$LEDGER_POT_ID" --subgraph recent_changes --view timeline --scope repo:github.com/<owner>/<repo> --detail full`. Verify the PR URL appears once. Restart the daemon and repeat both reads. A second staging check can withhold the webhook on the dedicated test App while leaving its installation active to exercise scheduled repair.
8. To run the follower separately, supply the URL and token to `potpie ledger follow --pot <pot-id> --source github:<repo-id>` or use the [standalone systemd user service](https://github.com/potpie-ai/potpie/blob/main/deploy/github-ingestion/potpie-ledger-follow.service). In this mode set the pot and source for the follower only. The daemon-owned mode needs only the ordinary Potpie daemon running on the graph host.

The authenticated status endpoint reports the highest committed PostgreSQL feed position. The local journal records how many events the host downloaded and how many have a verified graph receipt. A pending event survives a graph error or restart. A successful timeline query confirms the graph can serve the cited fact.

### Bootstrap an empty staging schema on RDS

The [bootstrap runner](https://github.com/potpie-ai/potpie/blob/main/deploy/github-ingestion/run_bootstrap.py) uses the registered migration task's image, execution role, regional RDS CA and log configuration. Run it before the first binding migration. The migration role needs access to the RDS-managed administrator secret, the migration DSN and the runtime DSN. Only the one-off bootstrap task receives the administrator login. The receiver and collector use the restricted runtime DSN.

Choose a schema name, then store two PostgreSQL connection strings in Secrets Manager. Their usernames must be `<schema>_migrate` and `<schema>_runtime`, with independent random passwords. Both must point to the named database on this RDS instance and specify `sslmode=verify-full`. The command creates the roles and schema, applies the ledger DDL, grants table access and verifies the restricted login. Reruns preserve existing events and checkpoints. It refuses to adopt a schema or database role created by a different deployment.

```bash
python3 deploy/github-ingestion/run_bootstrap.py \
  --region "$AWS_REGION" --cluster "$ECS_CLUSTER" \
  --migration-task "$MIGRATION_TASK_DEFINITION" --db-instance "$RDS_INSTANCE_ID" \
  --schema "$LEDGER_SCHEMA" --runtime-dsn-secret "$RUNTIME_DSN_SECRET" \
  --subnets "$PRIVATE_SUBNET_A" "$PRIVATE_SUBNET_B" --security-group "$WORKER_SECURITY_GROUP"
```

The runner prints the ECS task ARN, waits for its exit code and deregisters its temporary task definition. The migration log stream contains the verification result. Run the ordinary migration task next to enroll the pot and schedule its recovery scans.

## Pilot limits

This version supports public GitHub merges for one preconfigured binding. It saves selected merge metadata and accepted delivery IDs. Incoming bodies are capped at 2 MiB. A scan can recover a missed merge while GitHub still exposes the record within the configured history window. It cannot reconstruct a deleted upstream record or a missing delivery ID. A suspended local graph catches up when its host and follower are running. A hosted workflow dispatcher, self-service onboarding, additional provider adapters, historical gap reporting and automatic retention still need implementation.

## When a shared deployment would use SQS

An OSS user can run the receiver and collector against PostgreSQL and keep their graph local. The receiver currently returns HTTP 204 after the delivery receipt and merge commit together. Users who follow a hosted ledger only need a scoped Potpie credential. Their laptops can be offline during capture.

Consider a shared SQS Standard queue when webhook bursts make PostgreSQL writes slow enough that GitHub times out waiting for the receiver. GitHub expects a 2xx response within ten seconds. Record the 95th-percentile acknowledgment time, timeouts and database write latency before changing the deployment. For a 3,000-user load test, 3,000 deliveries in a minute average 50 incoming webhooks per second. Separately, 3,000 online followers checking one stream every 30 seconds generate 100 ledger reads per second even with no deliveries. SQS can absorb the incoming burst. Follower polling and provider recovery scans still need their own capacity. These figures are test scenarios. The pilot exercised one binding. [GitHub webhook guidance](https://docs.github.com/en/webhooks/using-webhooks/best-practices-for-using-webhooks)

With that optional deployment, the receiver would verify the signature and binding, enqueue the permitted event and delivery ID, then acknowledge GitHub. A worker would recheck authorization, commit the receipt and unique merge to PostgreSQL, then delete the message. Standard SQS can repeat deliveries and deliver them out of order. PostgreSQL would continue to deduplicate merges, assign feed positions and serve each laptop from its own cursor. A dead-letter queue and an alarm on the oldest waiting message would surface failed writes. A receiver that cannot establish current authorization during a database outage must withhold acknowledgment. [SQS Standard delivery](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/standard-queues.html)

[GitHub rate limits and retries](https://docs.github.com/en/rest/using-the-rest-api/best-practices-for-using-the-rest-api#handle-rate-limit-errors-appropriately) · [GitHub webhook redelivery](https://docs.github.com/en/webhooks/using-webhooks/handling-failed-webhook-deliveries) · [AWS Fargate networking](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/fargate-task-networking.html) · [RDS PostgreSQL TLS](https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/PostgreSQL.Concepts.General.SSL.html)
