"""Benchmark document import, the resource index, and embedding compute.

Reproducible: the corpus is generated from a seed, so two runs over the same
arguments index the same bytes and issue the same queries. Run it against any
checkout by putting that checkout's ``src`` first on ``PYTHONPATH``; it only
uses names both the old and the new code export.

    python benchmark_resource_pipeline.py scale --docs 10000 --out 10k.json
    python benchmark_resource_pipeline.py scale --docs 100000 --path index --out 100k.json
    python benchmark_resource_pipeline.py lifecycle --out lifecycle.json
    python benchmark_resource_pipeline.py embed --out embed.json

``scale`` imports a corpus spread over pots with Zipf sizes, drains the
embedding backlog, then measures search by pot size, under concurrent callers,
and while a second import and its drain are running.

The drain is time-boxed by ``--drain-seconds``. What it leaves is filled by
``fill_directly``, which writes the rows the drain would have written without
its bookkeeping queries, so the search phases always run on a complete index
even when a drain is too slow to finish. The report says how much was filled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from potpie_context_engine.adapters.outbound.intelligence.local_embedder import (
    HashingEmbedder,
    SentenceTransformerEmbedder,
)
from potpie_context_engine.adapters.outbound.resources.index import (
    QdrantHybridResourceIndex,
    ResourceIndexDrain,
)
from potpie_context_engine.adapters.outbound.resources.local_resource_store import (
    LocalResourceStore,
)
from potpie_context_engine.application.services.resource_facade import ResourceFacade
from potpie_context_engine.core.ports.resource_store import (
    Chunk,
    ChunkRef,
    DocumentManifest,
    SectionManifest,
    format_resource_id,
)

VOCAB_SIZE = 30_000
_SYLLABLES = [
    c + v for c in "bcdfghjklmnprstvwz" for v in ("a", "e", "i", "o", "u", "ai", "or")
]


# --- corpus -----------------------------------------------------------------


class Corpus:
    """Deterministic documents: Zipf words, Zipf pot sizes."""

    def __init__(
        self,
        *,
        docs: int,
        pots: int,
        sections: int = 2,
        chunks_per_section: int = 1,
        chunk_chars: int = 1800,
        seed: int = 7,
    ) -> None:
        self.docs, self.pots, self.seed = docs, pots, seed
        self.sections, self.chunks_per_section = sections, chunks_per_section
        self.chunk_chars = chunk_chars
        rng = np.random.default_rng(seed)
        words: dict[str, None] = {}
        while len(words) < VOCAB_SIZE:
            parts = rng.integers(0, len(_SYLLABLES), size=int(rng.integers(1, 5)))
            words["".join(_SYLLABLES[i] for i in parts)] = None
        self.vocab = np.array(list(words))
        weights = 1.0 / np.arange(1, VOCAB_SIZE + 1) ** 1.05
        self._cum = np.cumsum(weights / weights.sum())
        pot_weights = 1.0 / np.arange(1, pots + 1)
        assignment = np.searchsorted(
            np.cumsum(pot_weights / pot_weights.sum()), rng.random(docs)
        )
        self.pot_of = np.minimum(assignment, pots - 1)
        self.pot_sizes = np.bincount(self.pot_of, minlength=pots)

    def pot_id(self, pot: int) -> str:
        return f"pot-{pot:04d}"

    def words(self, rng: np.random.Generator, count: int) -> np.ndarray:
        return self.vocab[np.searchsorted(self._cum, rng.random(count))]

    def _text(self, rng: np.random.Generator, chars: int) -> str:
        return " ".join(self.words(rng, chars // 5 + 8))[:chars].rstrip()

    def document(self, index: int, *, edit: int = 0) -> dict[str, Any]:
        """One document. ``edit`` > 0 rewrites the last section's text."""
        sections = []
        for s in range(self.sections):
            variant = edit if s == self.sections - 1 else 0
            rng = np.random.default_rng([self.seed, index, s, variant])
            chunks = [
                self._text(rng, self.chunk_chars)
                for _ in range(self.chunks_per_section)
            ]
            sections.append(
                {
                    "slug": f"section-{s}",
                    "title": self._text(rng, 40),
                    "summary": self._text(rng, 240),
                    "chunks": chunks,
                    "hash": hashlib.sha1("\0".join(chunks).encode()).hexdigest(),
                }
            )
        return {
            "pot": self.pot_id(int(self.pot_of[index])),
            "slug": f"doc-{index:07d}",
            "sections": sections,
        }

    def files(self, doc: dict[str, Any]) -> dict[str, str]:
        meta = {
            "source_kind": "markdown",
            "sections": [
                {
                    "slug": s["slug"],
                    "title": s["title"],
                    "summary": s["summary"],
                    "ordinal": i,
                    "content_hash": s["hash"],
                    "chunks": [
                        {"seq": q, "label": f"part {q}"}
                        for q in range(len(s["chunks"]))
                    ],
                }
                for i, s in enumerate(doc["sections"])
            ],
        }
        files = {"meta.json": json.dumps(meta)}
        for s in doc["sections"]:
            for q, text in enumerate(s["chunks"]):
                files[f"{s['slug']}/{q:04d}.txt"] = text
        return files

    def index_args(self, doc: dict[str, Any]) -> dict[str, Any]:
        sections, chunks = [], []
        for i, s in enumerate(doc["sections"]):
            refs = []
            for q, text in enumerate(s["chunks"]):
                refs.append(ChunkRef(seq=q, label=f"part {q}"))
                chunks.append(
                    Chunk(
                        resource_id=format_resource_id(
                            doc["slug"], s["slug"], q, revision=1
                        ),
                        doc=doc["slug"],
                        section=s["slug"],
                        seq=q,
                        text=text,
                        chars=len(text),
                        revision=1,
                    )
                )
            sections.append(
                SectionManifest(
                    slug=s["slug"],
                    title=s["title"],
                    summary=s["summary"],
                    ordinal=i,
                    content_hash=s["hash"],
                    chunks=tuple(refs),
                )
            )
        manifest = DocumentManifest(
            pot_id=doc["pot"],
            doc=doc["slug"],
            revision=1,
            source_ref=None,
            source_kind="markdown",
            sections=tuple(sections),
        )
        return {"pot_id": doc["pot"], "manifest": manifest, "chunks": tuple(chunks)}

    def queries(self, pot: int, count: int, *, upto: int) -> list[str]:
        """Questions answered by documents of ``pot`` among the first ``upto``."""
        members = np.flatnonzero(self.pot_of[:upto] == pot)
        rng = np.random.default_rng([self.seed, 99, pot])
        out = []
        for _ in range(count):
            doc = self.document(int(rng.choice(members)))
            body = doc["sections"][int(rng.integers(self.sections))]["chunks"][0]
            tokens = body.split()
            start = int(rng.integers(0, max(1, len(tokens) - 12)))
            picked = sorted(rng.choice(12, size=4, replace=False))
            out.append("how does " + " ".join(tokens[start + i] for i in picked))
        return out


# --- embedders --------------------------------------------------------------


class BowEmbedder:
    """Fast stand-in for a 384-d sentence encoder: random projection of words.

    Its vectors have the size and density of MiniLM's, so storage and search
    cost what they would with the real model, while embedding itself is cheap
    enough to fill a 100k-document index. Embed time is reported separately.
    """

    name = "bench-bow-384"
    dimensions = 384
    calibrated = False

    def __init__(self) -> None:
        self._table: dict[str, np.ndarray] = {}
        self.seconds = 0.0
        self.texts = 0

    def _vector(self, token: str) -> np.ndarray:
        vector = self._table.get(token)
        if vector is None:
            seed = int.from_bytes(
                hashlib.blake2b(token.encode(), digest_size=8).digest()
            )
            vector = np.random.default_rng(seed).standard_normal(384, dtype=np.float32)
            self._table[token] = vector
        return vector

    def _embed(self, text: str) -> np.ndarray:
        total = np.zeros(384, dtype=np.float32)
        for token in text.lower().split():
            total += self._vector(token)
        norm = float(np.linalg.norm(total))
        return total / norm if norm else total

    def embed(self, text: str) -> tuple[float, ...]:
        return tuple(self._embed(text).tolist())

    def embed_many(self, texts: Sequence[str]) -> list[Any]:
        started = time.perf_counter()
        out = [tuple(self._embed(text).tolist()) for text in texts]
        self.seconds += time.perf_counter() - started
        self.texts += len(texts)
        return out


class TimedEmbedder:
    """Wrap a real embedder to separate model time from index overhead."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.seconds = 0.0
        self.texts = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def embed(self, text: str) -> Any:
        return self._inner.embed(text)

    def embed_many(self, texts: Sequence[str]) -> Any:
        started = time.perf_counter()
        out = self._inner.embed_many(texts)
        self.seconds += time.perf_counter() - started
        self.texts += len(texts)
        return out


def build_embedder(kind: str) -> Any:
    if kind == "bow":
        return BowEmbedder()
    if kind == "hashing":
        return TimedEmbedder(HashingEmbedder())
    if kind == "minilm":
        return TimedEmbedder(SentenceTransformerEmbedder())
    if kind == "minilm-torch":
        return TimedEmbedder(SentenceTransformerEmbedder(runtime="torch"))
    raise SystemExit(f"unknown embedder {kind!r}")


# --- measurement helpers ----------------------------------------------------


def rss_mb() -> float:
    with open("/proc/self/statm") as handle:
        return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


def rss_split_mb() -> dict[str, float]:
    """Resident memory by kind: ``anon`` is heap, ``file`` is mapped index files."""
    fields = {}
    with open("/proc/self/status") as handle:
        for line in handle:
            name, _, value = line.partition(":")
            if name in ("RssAnon", "RssFile", "RssShmem"):
                fields[name[3:].lower()] = round(int(value.split()[0]) / 1024, 1)
    return fields


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def tree_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 2**20


def percentiles(samples: Sequence[float]) -> dict[str, float]:
    if not samples:
        return {"n": 0}
    ordered = sorted(samples)
    pick = lambda q: ordered[min(len(ordered) - 1, int(q * len(ordered)))]  # noqa: E731
    return {
        "n": len(ordered),
        "p50_ms": round(pick(0.50) * 1000, 2),
        "p95_ms": round(pick(0.95) * 1000, 2),
        "max_ms": round(ordered[-1] * 1000, 2),
        "mean_ms": round(statistics.fmean(ordered) * 1000, 2),
    }


def note(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def drain_all(index: Any, *, seconds: float) -> dict[str, Any]:
    """Drain until empty or the time box ends; report the rate either way."""
    started = time.perf_counter()
    embedded = processed = passes = 0
    remaining = index.pending_count()
    first = remaining
    while remaining and time.perf_counter() - started < seconds:
        report = index.drain(budget=256)
        passes += 1
        embedded += report.embedded
        processed += report.processed
        remaining = report.remaining
        if not report.embedded and not report.processed:
            break
    elapsed = time.perf_counter() - started
    return {
        "pending_at_start": first,
        "embedded": embedded,
        "remaining": remaining,
        "finished": remaining == 0,
        "seconds": round(elapsed, 2),
        "windows_per_s": round(embedded / elapsed, 1) if elapsed else 0.0,
    }


def fill_directly(index: Any, embedder: Any) -> dict[str, Any]:
    """Finish the backlog with the drain's end state and none of its scans."""
    import uuid

    from potpie_context_engine.adapters.outbound.resources.index import qdrant_sync

    index._vector_error(refresh=True)
    conn, collection, client = index._connect(), index.collection, index._client()
    started = time.perf_counter()
    filled = last = 0
    while True:
        rows = conn.execute(
            "SELECT w.id,w.kind,w.start,w.length,w.text,w.pot_id,w.doc,c.text AS body "
            "FROM windows w JOIN chunks c ON c.id=w.chunk_id "
            "WHERE w.embedding IS NULL AND w.id>? ORDER BY w.id LIMIT 512",
            (last,),
        ).fetchall()
        if not rows:
            break
        last = rows[-1]["id"]
        texts = [
            r["text"]
            if r["kind"] == "section"
            else r["body"][r["start"] : r["start"] + r["length"]]
            for r in rows
        ]
        vectors = embedder.embed_many(texts)
        ids = [str(uuid.uuid4()) for _ in rows]
        blobs = [qdrant_sync.pack_vector(v) for v in vectors]
        with index._lock:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "INSERT OR IGNORE INTO qdrant_collections(collection,destination) "
                "VALUES(?,?)",
                (collection, index.destination),
            )
            conn.executemany(
                "UPDATE windows SET embedding=?,embedder=?,dimensions=? WHERE id=?",
                [
                    (b, embedder.name, embedder.dimensions, r["id"])
                    for b, r in zip(blobs, rows)
                ],
            )
            conn.executemany(
                "INSERT INTO qdrant_points(window_id,collection,point_id,pot_id,"
                "embedding,synced) VALUES(?,?,?,?,?,1)",
                [
                    (r["id"], collection, i, r["pot_id"], b)
                    for r, i, b in zip(rows, ids, blobs)
                ],
            )
            client.upsert(
                collection,
                [
                    {
                        "id": i,
                        "vector": list(v),
                        "payload": {
                            "namespace": index._namespace,
                            "pot_id": r["pot_id"],
                            "doc": r["doc"],
                        },
                    }
                    for r, i, v in zip(rows, ids, vectors)
                ],
            )
            conn.commit()
        filled += len(rows)
    client.optimize()
    return {"windows": filled, "seconds": round(time.perf_counter() - started, 1)}


def timed_searches(index: Any, pot: str, queries: Sequence[str], limit: int) -> dict:
    samples, hits, modes = [], 0, set()
    for query in queries:
        started = time.perf_counter()
        result = index.search(pot_id=pot, query=query, limit=limit)
        samples.append(time.perf_counter() - started)
        hits += len(result.hits)
        modes.add(result.match_mode)
    return {**percentiles(samples), "hits": hits, "modes": sorted(modes)}


def concurrent_searches(
    index: Any, workload: Sequence[tuple[str, str]], *, threads: int, seconds: float
) -> dict[str, Any]:
    stop = time.perf_counter() + seconds
    samples: list[float] = []
    failures: list[str] = []
    lock = threading.Lock()

    def worker(offset: int) -> None:
        mine, position = [], offset
        while time.perf_counter() < stop:
            pot, query = workload[position % len(workload)]
            position += threads
            started = time.perf_counter()
            try:
                index.search(pot_id=pot, query=query, limit=24)
            except Exception as exc:  # noqa: BLE001 - a failed search is a result
                with lock:
                    failures.append(type(exc).__name__)
                continue
            mine.append(time.perf_counter() - started)
        with lock:
            samples.extend(mine)

    started = time.perf_counter()
    pool = [threading.Thread(target=worker, args=(i,)) for i in range(threads)]
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()
    elapsed = time.perf_counter() - started
    return {
        "threads": threads,
        "qps": round(len(samples) / elapsed, 1),
        "failed": len(failures),
        "failure_kinds": sorted(set(failures)),
        **percentiles(samples),
    }


# --- scale ------------------------------------------------------------------


def import_documents(
    corpus: Corpus,
    indexes: Iterator[int],
    *,
    facade: ResourceFacade | None,
    index: Any,
    seconds: float = float("inf"),
) -> dict[str, Any]:
    started = time.perf_counter()
    count = windows = 0
    for i in indexes:
        doc = corpus.document(i)
        if facade is not None:
            result = facade.import_dir(
                pot_id=doc["pot"],
                slug=doc["slug"],
                files=corpus.files(doc),
                allow_degraded=True,
            )
            windows += result.index.windows if result.index else 0
        else:
            windows += index.index_document(**corpus.index_args(doc)).windows
        count += 1
        if time.perf_counter() - started > seconds:
            break
    elapsed = time.perf_counter() - started
    return {
        "docs": count,
        "windows": windows,
        "seconds": round(elapsed, 2),
        "docs_per_s": round(count / elapsed, 1),
    }


def scale(args: argparse.Namespace) -> dict[str, Any]:
    home = Path(tempfile.mkdtemp(prefix="potpie-bench-", dir=args.workdir))
    corpus = Corpus(docs=args.docs + args.mixed_docs, pots=args.pots, seed=args.seed)
    embedder = build_embedder(args.embedder)
    index = QdrantHybridResourceIndex(home=home, embedder=embedder)
    store = LocalResourceStore(home=home)
    facade = ResourceFacade(store=store, index=index) if args.path == "facade" else None
    out: dict[str, Any] = {
        "args": vars(args),
        "source": str(
            Path(sys.modules[QdrantHybridResourceIndex.__module__].__file__).parents[6]
        ),
        "rss_start_mb": round(rss_mb(), 1),
    }
    try:
        note(f"import {args.docs} docs via {args.path}")
        out["import"] = import_documents(
            corpus, iter(range(args.docs)), facade=facade, index=index
        )
        note(f"import: {out['import']}")
        out["drain"] = drain_all(index, seconds=args.drain_seconds)
        out["drain"]["embed_seconds"] = round(embedder.seconds, 2)
        overhead = out["drain"]["seconds"] - embedder.seconds
        out["drain"]["index_overhead_windows_per_s"] = (
            round(out["drain"]["embedded"] / overhead, 1) if overhead > 0 else None
        )
        note(f"drain: {out['drain']}")
        if not out["drain"]["finished"]:
            out["filled_directly"] = fill_directly(index, embedder)
            note(f"filled directly: {out['filled_directly']}")
        out["index_mb"] = round(tree_mb(home / "index"), 1)
        out["store_mb"] = (
            round(tree_mb(home / "resources"), 1)
            if (home / "resources").exists()
            else 0
        )
        out["rss_after_fill_mb"] = round(rss_mb(), 1)
        out["rss_after_fill_split_mb"] = rss_split_mb()

        order = np.argsort(-corpus.pot_sizes)
        classes = {
            "largest": int(order[0]),
            "median": int(order[len(order) // 2]),
            "small": int(order[int(len(order) * 0.9)]),
        }
        out["pots"] = {
            name: {"pot": corpus.pot_id(pot), "docs": int(corpus.pot_sizes[pot])}
            for name, pot in classes.items()
        }
        queries = {
            name: corpus.queries(pot, args.queries, upto=args.docs)
            for name, pot in classes.items()
        }
        index.search(pot_id=corpus.pot_id(classes["small"]), query="warm up", limit=24)
        out["search"] = {}
        for limit in (24, 64):
            for name, pot in classes.items():
                key = f"{name}_limit{limit}"
                out["search"][key] = timed_searches(
                    index, corpus.pot_id(pot), queries[name], limit
                )
                note(f"search {key}: {out['search'][key]}")
        workload = [
            (corpus.pot_id(pot), query)
            for name, pot in classes.items()
            for query in queries[name]
        ]
        np.random.default_rng(args.seed).shuffle(workload)
        out["concurrency"] = [
            concurrent_searches(
                index, workload, threads=n, seconds=args.concurrency_seconds
            )
            for n in (1, 8)
        ]
        note(f"concurrency: {out['concurrency']}")

        note("mixed: 8 searchers during an import with the drain running")
        drain = ResourceIndexDrain(index=index)
        if facade is not None:
            facade.drain = drain
        drain.start()
        mixed: dict[str, Any] = {}

        def importer() -> None:
            mixed["import"] = import_documents(
                corpus,
                iter(range(args.docs, args.docs + args.mixed_docs)),
                facade=facade,
                index=index,
                seconds=args.mixed_seconds,
            )
            drain.signal()

        writer = threading.Thread(target=importer)
        embedded_before = embedder.texts
        writer.start()
        mixed["search"] = concurrent_searches(
            index, workload, threads=8, seconds=args.mixed_seconds
        )
        writer.join()
        mixed["windows_embedded_meanwhile"] = embedder.texts - embedded_before
        drain.stop(timeout=30)
        out["mixed"] = mixed
        note(f"mixed: {mixed}")
        out["rss_end_mb"] = round(rss_mb(), 1)
        out["rss_end_split_mb"] = rss_split_mb()
        out["rss_peak_mb"] = round(peak_rss_mb(), 1)
    finally:
        index.close()
        if not args.keep:
            shutil.rmtree(home, ignore_errors=True)
    return out


# --- lifecycle --------------------------------------------------------------


def lifecycle(args: argparse.Namespace) -> dict[str, Any]:
    """Re-import cost, revision history cost, and a failing embedder."""
    home = Path(tempfile.mkdtemp(prefix="potpie-bench-", dir=args.workdir))
    corpus = Corpus(docs=args.docs, pots=4, sections=4, seed=args.seed)
    embedder = build_embedder("bow")
    index = QdrantHybridResourceIndex(home=home, embedder=embedder)
    facade = ResourceFacade(store=LocalResourceStore(home=home), index=index)
    out: dict[str, Any] = {"args": vars(args)}

    def run(edit: int) -> dict[str, Any]:
        before = embedder.texts
        started = time.perf_counter()
        for i in range(args.docs):
            doc = corpus.document(i, edit=edit)
            facade.import_dir(
                pot_id=doc["pot"],
                slug=doc["slug"],
                files=corpus.files(doc),
                allow_degraded=True,
            )
        imported = time.perf_counter() - started
        report = drain_all(index, seconds=600)
        return {
            "import_seconds": round(imported, 2),
            "docs_per_s": round(args.docs / imported, 1),
            "windows_embedded": embedder.texts - before,
            "drain_seconds": report["seconds"],
        }

    try:
        out["first_import"] = run(0)
        out["identical_reimport"] = run(0)
        out["one_section_of_four_edited"] = run(1)
        note(f"reimport: {out}")

        doc = corpus.document(0)
        times = []
        for revision in range(1, args.revisions + 1):
            edited = corpus.document(0, edit=revision + 1)
            started = time.perf_counter()
            facade.import_dir(
                pot_id=doc["pot"],
                slug="history",
                files=corpus.files(edited),
                allow_degraded=True,
            )
            times.append(time.perf_counter() - started)
        marks = [m for m in (1, 10, 25, 50, 100, 200) if m <= len(times)]
        out["revisions"] = {
            "count": len(times),
            "total_seconds": round(sum(times), 2),
            "ms_at_revision": {m: round(times[m - 1] * 1000, 1) for m in marks},
        }
        note(f"revisions: {out['revisions']}")

        class Failing:
            name, dimensions, calibrated = embedder.name, 384, False
            calls = 0

            def embed(self, text: str) -> Any:
                Failing.calls += 1
                raise RuntimeError("model unavailable")

            def embed_many(self, texts: Sequence[str]) -> Any:
                Failing.calls += 1
                raise RuntimeError("model unavailable")

        index.close()
        broken = QdrantHybridResourceIndex(home=home, embedder=Failing())
        for i in range(args.docs):
            broken.index_document(
                **corpus.index_args(corpus.document(i, edit=7)),
            )
        drain = ResourceIndexDrain(index=broken)
        cpu = time.process_time()
        drain.start()
        time.sleep(args.failing_seconds)
        drain.stop(timeout=10)
        out["failing_embedder"] = {
            "seconds": args.failing_seconds,
            "embed_calls": Failing.calls,
            "cpu_seconds": round(time.process_time() - cpu, 2),
        }
        note(f"failing embedder: {out['failing_embedder']}")
        broken.close()
    finally:
        index.close()
        shutil.rmtree(home, ignore_errors=True)
    return out


# --- embed ------------------------------------------------------------------


def embed(args: argparse.Namespace) -> dict[str, Any]:
    corpus = Corpus(docs=1, pots=1, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    texts = [" ".join(corpus.words(rng, 150))[:800] for _ in range(args.texts)]
    out: dict[str, Any] = {"args": vars(args), "cpus": os.cpu_count()}
    for kind in args.embedders:
        embedder = build_embedder(kind)
        embedder.embed(texts[0])
        base = rss_mb()
        started = time.perf_counter()
        for start in range(0, len(texts), 64):
            embedder.embed_many(texts[start : start + 64])
        elapsed = time.perf_counter() - started
        singles = []
        for text in texts[:50]:
            started = time.perf_counter()
            embedder.embed(text[:60])
            singles.append(time.perf_counter() - started)
        out[kind] = {
            "texts_per_s": round(len(texts) / elapsed, 1),
            "query_embed": percentiles(singles),
            "rss_mb": round(rss_mb(), 1),
            "rss_growth_mb": round(rss_mb() - base, 1),
        }
        note(f"{kind}: {out[kind]}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--out", type=Path)
        p.add_argument("--seed", type=int, default=7)
        p.add_argument("--workdir", type=Path, default=None)

    p = sub.add_parser("scale")
    common(p)
    p.add_argument("--docs", type=int, default=10_000)
    p.add_argument("--pots", type=int, default=200)
    p.add_argument("--path", choices=("facade", "index"), default="facade")
    p.add_argument("--embedder", default="bow")
    p.add_argument("--queries", type=int, default=40)
    p.add_argument("--drain-seconds", type=float, default=900)
    p.add_argument("--concurrency-seconds", type=float, default=15)
    p.add_argument("--mixed-seconds", type=float, default=20)
    p.add_argument("--mixed-docs", type=int, default=2_000)
    p.add_argument("--keep", action="store_true")
    p.set_defaults(run=scale)

    p = sub.add_parser("lifecycle")
    common(p)
    p.add_argument("--docs", type=int, default=200)
    p.add_argument("--revisions", type=int, default=100)
    p.add_argument("--failing-seconds", type=float, default=3)
    p.set_defaults(run=lifecycle)

    p = sub.add_parser("embed")
    common(p)
    p.add_argument("--texts", type=int, default=512)
    p.add_argument("--embedders", nargs="+", default=["hashing"])
    p.set_defaults(run=embed)

    args = parser.parse_args()
    if args.workdir:
        args.workdir.mkdir(parents=True, exist_ok=True)
    result = args.run(args)
    result["args"] = {k: str(v) for k, v in result["args"].items() if k != "run"}
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
