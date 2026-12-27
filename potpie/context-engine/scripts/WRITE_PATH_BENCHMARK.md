# Write path benchmark

`bench_write_path.py` measures FalkorDB writes through
`backend.mutation.apply_async`: many pots, concurrent writers, and graphs that
grow. It reports throughput, latency, failures, client CPU and memory, and
FalkorDB CPU and memory. Use it before and after any change to the FalkorDB
writer, journal, or indexes.

## Run it

Start a disposable FalkorDB server. The benchmark deletes only the keys it
creates, but it reads server-wide memory and CPU, so nothing else should use
the server during a run.

```bash
docker run -d --name falkor-bench -p 127.0.0.1:56379:6379 falkordb/falkordb:v4.16.0
uv run python potpie/context-engine/scripts/bench_write_path.py \
  --pots 100 --writers 16 --writes 600
```

| Flag | Meaning |
| --- | --- |
| `--pots`, `--writers`, `--processes`, `--writes` | Pots, concurrent writers in total, client processes, writes in total |
| `--entities`, `--claims` | Facts per write (default 10 and 10) |
| `--preload N` | Entities written to each pot before the measured window |
| `--no-journal` | Leave the mutation journal off |
| `--embedder hash` | Embed claims with a deterministic embedder, to exercise the vector write |
| `--text-tokens` | Prototype: give each pot the exact-text token index before the measured window |
| `--records` | Each claim names a pull request in its fact, a URL and its source ref, so it has tokens to index |
| `--engine-src DIR` | Benchmark another checkout's `src` directory against the same server |
| `--profile FILE` | Write cProfile stats of one writer |
| `--json FILE` | Append the result as one JSON line |

To compare two revisions, check the other one out with `git worktree add` and
pass its `potpie/context-engine/src` as `--engine-src`.

## What one graph per pot changed

Measured on FalkorDB v4.16.0 with its image defaults, 4 cores shared with the
clients, 20 facts per write, journal on unless noted. "Before" is commit
`3bab146e`, which kept every pot in one graph.

| Scenario | Before | After |
| --- | --- | --- |
| 1 writer, 100 pots | 30.5 writes/s, p50 31 ms | 67.0 writes/s, p50 13 ms |
| 4 writers | 14.9 writes/s | 90.0 writes/s |
| 16 writers | 4.5 writes/s, 555 of 600 landed | 91.0 writes/s, 600 of 600 |
| 64 writers | 1.4 writes/s, 199 of 600 landed | 87.3 writes/s, 600 of 600 |
| 16 writers, journal off | 8.4 writes/s | 131.3 writes/s |
| 4 processes, 64 writers, 2,000 writes | 532 landed, 4.2 writes/s | 2,000 landed, 189.6 writes/s |
| 8 writers on one pot | 5.1 writes/s | 60.8 writes/s |
| Pot preloaded with 20,000 entities | p50 191 ms, 176 ms server CPU | p50 15 ms, 6 ms server CPU |
| 200 facts per write | p50 269 ms | p50 87 ms |
| 3,000 writes, 20 pots | 2,056 landed in 120 s, 86 KB per write | 3,000 landed in 45 s, 48 KB per write |

Before, every writer watched one Redis key, so any write made every other
in-flight write retry, and several lookups scanned all pots. After, a write
watches, scans, and indexes only its own pot.

## Memory per pot

A graph has a fixed cost that the shared graph paid once. Server memory per
pot, 50 pots, journal on:

| Writes per pot | Shared graph | Graph per pot | Graph per pot, tuned server |
| ---: | ---: | ---: | ---: |
| 1 | 138 KB | 1,380 KB | 942 KB |
| 10 | 910 KB | 1,772 KB | 1,267 KB |
| 20 | 1,762 KB | 2,287 KB | 1,636 KB |
| 50 | 4,303 KB | 3,783 KB | 2,772 KB |
| 100 | 8,559 KB | 5,792 KB | 4,636 KB |

A pot with fewer than about 30 writes uses more memory than before, and a pot
with more uses less, because each write adds 40 KB instead of 85 KB. Receipts
are stored compressed, which is most of that difference.

A pot gets its claim vector index only once it holds 20,000 claims
(`VECTOR_INDEX_MIN_FACTS`). The table has no embedder; with one, a pot after
its first write used 1,858 KB while every pot had a vector index, and uses
1,412 KB now.

Of the 1,380 KB a pot costs after its first write, about 450 KB is its three
indexes, 320 KB is FalkorDB's cached query plans, 320 KB is matrix
pre-allocation, and 120 KB is the start of FalkorDB's query log. 1,000 pots
with one write each used 1.36 GB, and the server answered queries again 3
seconds after a restart from its append-only file.

## Server settings

"Tuned server" above is the first two rows. The engine applies the query log
setting itself on the embedded FalkorDBLite server; on a server you run, set
them yourself.

| Setting | Default | Suggested | Effect |
| --- | --- | --- | --- |
| `NODE_CREATION_BUFFER` | 16384 | 128 | 320 KB less per pot. Load-time only. No throughput change at 20,000 entities per pot. |
| `MAX_INFO_QUERIES` and `CMD_INFO` | 1000, yes | 0, no | Stops the per-graph `telemetry{<graph>}` stream of recent queries and their parameters, up to 870 KB per pot. v4.16 obeys the first, v6.2 the second. |
| `MAX_QUEUED_QUERIES` | 25 in the Docker image | 1000 | At 25, 0 to 8 of 2,000 writes from 4 processes were refused after retries, varying by run. At 1,000, none. |

The settings in the last two rows can be changed on a running server with
`GRAPH.CONFIG SET`.
