---
title: Python SDK
description: Install potpie-sdk, select a pot, read and record context, and handle failed requests.
sidebar:
  order: 75
---

`potpie-sdk` is a synchronous Python client for the local daemon or a managed host. It requires Python 3.10 or later and has no runtime dependencies. It does not install the CLI.

## Installation

For local use, [install the native programs](/products/potpie/installation/) and run `potpie setup`. For a managed host, you need its URL and credentials instead.

From the root of the [Potpie checkout](https://github.com/potpie-ai/potpie), run this command in your Python environment:

```bash
python -m pip install ./sdk/python
```

The PyPI command `python -m pip install potpie-sdk` is pending publication.

## Read and write a decision

This example writes to the local `default` pot that setup creates. Running it again with the same key and content returns `duplicate` without another write.

```python
from potpie_sdk import PotpieClient

client = PotpieClient(pot="default")
written = client.record(
	"decision",
	"Retry webhooks three times",
	details={"rationale": "Allow slow receivers to recover"},
	idempotency_key="webhooks-retry-v1",
)
if not written.ok:
	raise RuntimeError(written.error.message)
if not written.value["accepted"]:
	raise RuntimeError(written.value["detail"])
print(written.value["status"], written.value["record_id"])

found = client.search("webhooks", include=["decisions"], max_items=3)
if found.ok:
	for item in found.value["items"]:
		print(item["payload"]["fact"])
else:
	print(found.error.code, found.error.recommended_next_action)
```

## Connection and pot selection

`PotpieClient()` uses the local daemon and its active pot. The client does not read the CLI's saved managed host or infer a repository from the working directory. All constructor arguments are keyword-only.

| Argument | Behavior |
| --- | --- |
| `pot` | Selects a pot by name or ID. |
| `repository` | Selects a repository's default pot by remote URL. A missing default returns `repository_not_registered`. Use either `pot` or `repository`. |
| `home` | Selects the local home. Defaults to `CONTEXT_ENGINE_HOME`, then `~/.potpie`. |
| `start_daemon` | Defaults to `True`. The client runs `potpie --json daemon start` if needed. Set `False` to require an existing daemon. |
| `timeout` | Timeout in seconds for socket operations and daemon startup. Defaults to `60`. |
| `url`, `token` | Connects to a managed host instead of a local home. Use HTTPS except on loopback. Pass the token separately. |

For example, to use credentials supplied by your environment:

```python
import os
from potpie_sdk import PotpieClient

team = PotpieClient(
	url=os.environ["POTPIE_MANAGED_URL"],
	token=os.environ["POTPIE_MANAGED_TOKEN"],
	pot="payments",
)
print(team.status())
```

Invalid combinations such as `home` with `url`, or `token` without `url`, raise `ValueError` at construction.

## Methods

| Call | Result on success |
| --- | --- |
| `client.status()` | The pot's `pot_id`, `backend_ready`, `counts`, and other storage details. |
| `client.resolve("change webhook retries", mode="deep")` | Task context in `items`, the intent, and evidence coverage. |
| `client.search("webhooks", max_items=3)` | Ranked matches in `items`. Each item has an evidence family in `include` and family-specific data in `payload`. |
| `client.record(record_type, summary, **fields)` | Write status, record ID, and the number of mutations applied. Supply [required details](/products/potpie/reference/records-and-families/#record-types) as a `details` dictionary. |
| `client.call(operation, payload=None, *, confirm=False)` | The named operation's result. For example, `client.call("commits", {"limit": 3})` returns commit headers under `value["document"]["headers"]`. |

`resolve`, `search`, and `record` forward extra keyword arguments as request fields. For `resolve` and `search`, use `max_items` for the CLI's `--limit` and a list of strings for `include`. Unsupported fields return `request_fields_unsupported`.

`call` takes protocol names, such as `search_entities`, rather than CLI command strings. Destructive operations require `confirm=True`. For local daemon health, use `client.call("daemon.status")`. Use the CLI to stop or restart the daemon.

## Results and retries

Each method returns an `Outcome`. A `Success` has `ok=True` and a `value` dictionary. A `Failure` has `ok=False` and an `error` with `code`, `message`, `category`, `details`, `recommended_next_action`, and `retry_posture`.

If `retry_posture` is `"unknown"`, the host may have applied the write before the connection failed. Check the graph before retrying. For `record`, reuse the original `idempotency_key` and identical arguments.

The host compares the generated mutation. If it changes under the same key, the response has `ok=True`, `accepted=False`, and `status="rejected"`. Use a new key for a different write.

Changing only `details` on a `service_note` can return `status="duplicate"`. The note does not store `details`, even with a new key. Put the text you want to retrieve in `summary`.

## Moving from the Python engine

Replace `await create_engine(...)` with `PotpieClient(...)`. The daemon owns the stores. Replace `await engine.search(SearchRequest(query=q))` with `client.search(q)` and `result.value.items` with `result.value["items"]` on success.

Threads can share a client. There is nothing to close. In an async function, use `await asyncio.to_thread(client.search, q)` to avoid blocking the event loop.
