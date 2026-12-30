# potpie-sdk

Python client for the [Potpie](https://potpie.ai) context graph. It has no dependencies. It calls the local Potpie daemon, or a managed host.

## Install

1. For local use, [install Potpie](https://docs.potpie.ai/products/potpie/installation/) and run `potpie setup`. Skip this step for a managed host.
2. In a Python 3.10 or later environment, install the client from the repository root:

   ```bash
   python -m pip install ./sdk/python
   ```

`python -m pip install potpie-sdk` is pending publication on PyPI. The client starts the local daemon when needed if `potpie` is on `PATH`. See the [Python SDK reference](https://docs.potpie.ai/products/potpie/reference/python-sdk/) for connection options and examples.

## Read and write context

```python
from potpie_sdk import PotpieClient

client = PotpieClient(pot="default")

written = client.record(
    "decision",
    "Retry webhooks three times",
    details={"rationale": "The provider drops one in a hundred"},
)
if not written.ok:
    raise RuntimeError(written.error.message)
if not written.value["accepted"]:
    raise RuntimeError(written.value["detail"])
found = client.search("webhooks", include=["decisions"])

if found.ok:
    for item in found.value["items"]:
        print(item)
else:
    print(found.error.code, found.error.message)
```

`pot` is a name or an ID. With `repository="https://github.com/acme/shop"` instead, the client uses the pot of that repository, and fails with `repository_not_registered` if there is none. Without both, it uses the active pot.

`resolve`, `search`, `record` and `status` have methods. `call` runs any other operation by its name in the wire protocol, such as `client.call("graph_slice", {...})`. An operation that deletes or replaces data also needs `confirm=True`.

To call a managed host, name its address and your key:

```python
client = PotpieClient(url="https://potpie.example.com", token=key, pot="shop")
```

## Handle a failure

Every call returns an outcome and does not raise for a failed operation. `ok` says which one it is: `value` has the result, and `error` has `code`, `message`, `details`, `recommended_next_action` and `retry_posture`.

If the connection breaks after a write was sent, `error.retry_posture` is `"unknown"`: the change may have happened. The client never sends it again by itself. Look for the change first, or pass your own `idempotency_key` to `record` and repeat the call with the same key.

## Use it with asyncio

Calls block. In a coroutine, run them in a thread. Threads can share one client:

```python
found = await asyncio.to_thread(client.search, "webhook retries")
```

## Replace `create_engine`

`potpie-context-engine` ran the engine inside your process, and you composed its stores. The daemon now owns the stores, so a client replaces the whole composition:

```python
# Before
from potpie_context_engine import ContextIdentity, create_engine
from potpie_context_engine.requests import SearchRequest

created = await create_engine(
    context=ContextIdentity(...), config=config, dependencies=dependencies
)
engine = created.value
outcome = await engine.search(SearchRequest(query="webhook retries"))
items = outcome.value.items

# After
from potpie_sdk import PotpieClient

client = PotpieClient(pot="shop")
outcome = client.search("webhook retries")
items = outcome.value["items"]
```

- `ok`, `value` and `error` stay. A `value` is a dictionary with the same field names.
- A request object becomes keyword arguments with the same names.
- There is nothing to close.

The published versions of `potpie-context-engine` stay on PyPI. Its data is not shared with the daemon. To move a home of Potpie 2.1 or earlier, run `potpie setup`.
