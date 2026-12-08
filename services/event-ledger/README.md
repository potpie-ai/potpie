# Event Ledger

The Event Ledger accepts signed provider webhooks, queues deliveries in SQS FIFO and stores encrypted events in PostgreSQL. Any authorized HTTPS client can discover its feed and replay events after a saved cursor.

## Install

Use Python 3.12–3.14 and uv. From this directory, run:

```sh
uv sync --locked --no-editable
.venv/bin/event-ledger --help
```

To build a source archive and a wheel from it, run `uv build`. ECS deployments run the `api` and `dispatcher` commands as separate services. Run `migrate` once with the migration login before starting them. Schedule `collector` for GitHub recovery. The optional `lambda` extra supports deployments using a Lambda writer.

## Configure one GitHub feed

| Setting | Value |
| --- | --- |
| `LEDGER_FEED_ID`, `LEDGER_ACCOUNT_ID`, `LEDGER_SOURCE_ID` | An opaque feed ID, `github:<installation-id>` and `github:<repository-id>` |
| `GITHUB_WEBHOOK_SECRET` | The app’s webhook signing secret |
| `DATABASE_URL`, `PGSSLROOTCERT` | The connection for this process, with certificate verification and the database CA |
| `LEDGER_PAYLOAD_KEYRING` | A JSON object with an `active` key ID and a `keys` map from key IDs to base64-encoded 32-byte keys. Keep it in the secret store. |
| `SQS_QUEUE_URL` | The FIFO ingress queue URL. The dispatcher handles retries in stream order. |
| `LEDGER_REGISTRY_BUCKET` or `LEDGER_REGISTRY_DIR` | A private S3 bucket or an absolute path on a durable POSIX filesystem shared by all receivers and the operator. Set the same `LEDGER_REGISTRY_NAMESPACE` throughout one deployment. |
| `LEDGER_TLS_CERT_PEM`, `LEDGER_TLS_KEY_PEM` | The target’s certificate and private key for HTTPS on port 8443 |

Run `event-ledger admin issue --feed <feed> --account github:<installation-id> --source github:<repository-id> --reader <reader> --token-file <protected-file>` to grant a reader access. The file must contain a random URL-safe token of at least 32 characters. Use the token as a bearer credential for `GET /v1/feeds`, then request `GET /v1/feeds/{feed}/streams/{source}/events?after=0`. Save the returned `next_cursor` after committing the page locally.

## Remove a source

Use `admin stop-capture` with the feed, account and source flags. It records a permanent stop shared across receiver replicas and reads it back. `admin capture-status` returns `{"capture_enabled":false}` for that registration. Subsequent signed callbacks are acknowledged and discarded before S3 overflow or SQS. Other registrations keep working during a PostgreSQL outage. Registry read failures return HTTP 503 so providers can retry. Use `admin erase --confirm-erase` to stop capture and erase that stream’s primary database records. It can be retried after a database outage. Requests already admitted and copies already downloaded or backed up have separate lifetimes.

The receiver reads registration state on every matching callback. Each registration holds an active or stopped flag. Preserve the registry across restarts, migrations and restores, and exclude its prefix from object expiry. Repeated provisioning preserves a stop. For a rolling upgrade, initialize registrations through the migration and drain every older receiver before relying on source removal.
