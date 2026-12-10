# Read-path benchmark

These scripts time the context engine's reads against a FalkorDB server.
The reads are claim queries, ranked search, `resolve`, inspection, and analytics.
The scripts call the engine's own backend and services, so a run measures the code in your checkout.

## Start FalkorDB

Run a FalkorDB server without persistence on port 56379:

```sh
docker run -d --name fdb416 -p 127.0.0.1:56379:6379 --entrypoint redis-server \
	falkordb/falkordb:v4.16.0 --loadmodule /var/lib/falkordb/bin/falkordb.so \
	--appendonly no --save "" --protected-mode no
```

Every script takes `--url` when your server listens elsewhere.

## Load a dataset

Run every command from `potpie/context-engine`.

```sh
uv run python scripts/read_path_bench/seed.py --size 100k --graph pp
```

`--size` is `tiny`, `100k`, or `1m`.
`dataset.py` defines the pots of each size.
The `100k` size has one pot of 30,000 facts, 10 pots of 3,000, and 100 pots of 400.
The `1m` size has one pot of 200,000 facts, 10 of 30,000, 50 of 3,000, and 875 of 400.

The engine keeps each pot in its own graph, named `<graph>:<pot_id>`, and `seed.py` loads the data that way.
`--layout shared` loads every pot into one graph instead, as the engine stored pots before.
Use it to time an older revision; see [Time an older revision](#time-an-older-revision).

The `1m` size needs about 3 GB of memory before indexes.
A vector index over all of it adds about as much again.
Load one layout at a time on a machine with less than 16 GB.

## Time the reads

```sh
uv run python scripts/read_path_bench/bench.py --size 100k --graph pp \
	--all-pots --label patched --out patched-100k.json
```

`bench.py` runs each operation on the first pot of each size.
For each operation it reports the median and 95th percentile latency, the round trips, the rows and bytes FalkorDB returned, the embedder calls, and the peak Python allocation.
The report ends with FalkorDB's memory and the peak resident memory of the benchmark process.

| Flag | Effect |
|---|---|
| `--all-pots` | Opens every pot for writing first, so each graph has the engine's indexes before memory is read. Without it only the measured pots are opened. |
| `--provision` | Runs `backend.provision()` first, as `potpie setup` does. An older revision creates the shared graph's vector index here. |
| `--pots 200000,30000` | Limits the run to pots of these sizes. |
| `--only <text>` | Runs the operations whose name contains the text. |
| `--skip '<name>@<facts>'` | Leaves out one operation on pots of at least that many facts. Use the flag for reads that exhaust memory on an unpatched checkout. |
| `--budget`, `--max-runs` | Seconds and repetitions spent on each operation. |

## Time an older revision

A revision from before the graph per pot reads every pot from one graph.
Seed that layout, then point `PYTHONPATH` at the revision's `src` directory:

```sh
uv run python scripts/read_path_bench/seed.py --size 100k --layout shared --graph bench
git worktree add ../../../potpie-old <revision>
PYTHONPATH=../../../potpie-old/potpie/context-engine/src \
	uv run python scripts/read_path_bench/bench.py --size 100k --layout shared \
	--graph bench --provision --label old --out old-100k.json
```

`bench.py` stops when `--layout` does not match the engine it imported.
The current engine would otherwise copy each pot out of the shared graph on first use, and the run would time the copy.

## Read the query plans

`profile_plans.py` runs `GRAPH.PROFILE` on the queries behind the reads and prints each plan with its row counts:

```sh
uv run python scripts/read_path_bench/profile_plans.py --graph pp --pot 30000 --only "claims by"
```

## Measure what a write costs readers of another pot

`contention.py` times a read of one pot from two threads.
The script first times the read alone.
The script then times the read while a second process loads a new pot.

```sh
uv run python scripts/read_path_bench/contention.py --graph pp
```

FalkorDB holds one lock per graph.
With a graph per pot, a write to one pot leaves the readers of other pots alone.
With every pot in one graph, a write to any pot blocked the readers of every pot.
