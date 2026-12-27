"""Deterministic dataset for the read-path benchmark.

Nodes and edges carry the property shape the engine's FalkorDB write path
stores (dumped from a pot written through ``backend.mutation.apply``), so the
reply size and decode cost of a read match a real pot. Embeddings are 384
dimensions: one unit vector per topic plus Gaussian noise, renormalised.
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

DIM = 384
TOPICS = 64
NOISE = 0.02
EMBEDDING_MODEL = "bench-topic-384"

#: redis-py gives up on a reply after 5 seconds by default. A load or a memory
#: reading that queues behind another write to the same graph can wait longer.
SOCKET_TIMEOUT_S = 3600

#: (facts per pot, number of pots) for each named size.
SIZES: dict[str, tuple[tuple[int, int], ...]] = {
    "tiny": ((3_000, 1), (400, 5)),
    "100k": ((30_000, 1), (3_000, 10), (400, 100)),
    "1m": (
        (200_000, 1),
        (30_000, 10),
        (3_000, 50),
        (400, 875),
    ),
}

#: (predicate, share, subject kind, object kind, subgraph). Shares sum to 1.
FAMILIES: tuple[tuple[str, float, str, str, str], ...] = (
    ("MENTIONS", 0.10, "activity", "service", "timeline"),
    ("TOUCHED", 0.10, "activity", "code", "timeline"),
    ("PERFORMED", 0.05, "person", "activity", "timeline"),
    ("AUTHORED", 0.05, "person", "activity", "timeline"),
    ("DEPENDS_ON", 0.07, "service", "service", "infra_topology"),
    ("USES", 0.05, "service", "datastore", "infra_topology"),
    ("DEPLOYED_TO", 0.03, "service", "environment", "infra_topology"),
    ("DEFINED_IN", 0.03, "service", "repo", "infra_topology"),
    ("CONFIGURES", 0.02, "code", "service", "infra_topology"),
    ("DECIDED", 0.06, "decision", "service", "decisions"),
    ("AFFECTS", 0.04, "decision", "code", "decisions"),
    ("OWNED_BY", 0.03, "service", "team", "ownership"),
    ("MEMBER_OF", 0.02, "person", "team", "ownership"),
    ("DOCUMENTS", 0.08, "section", "service", "knowledge"),
    ("SECTION_OF", 0.07, "section", "document", "knowledge"),
    ("RESOLVED", 0.03, "fix", "bug", "debugging"),
    ("REPRODUCES", 0.02, "activity", "bug", "debugging"),
    ("VERIFIED", 0.02, "activity", "fix", "debugging"),
    ("ATTEMPTED_FIX_FAILED", 0.01, "fix", "bug", "debugging"),
    ("POLICY_APPLIES_TO", 0.02, "policy", "repo", "coding_preferences"),
    ("PROVIDES", 0.03, "service", "feature", "features"),
    ("IMPLEMENTED_IN", 0.02, "feature", "code", "features"),
    ("RELATED_TO", 0.05, "code", "code", "generic"),
)

#: kind -> (label, key prefix, entities per fact in the pot, minimum count).
KINDS: dict[str, tuple[str, str, float, int]] = {
    "activity": ("Activity", "activity:github:acme/app:pr:", 0.12, 8),
    "service": ("Service", "service:", 0.004, 4),
    "code": ("CodeAsset", "code:acme/app:src/", 0.10, 8),
    "person": ("Person", "person:", 0.004, 4),
    "datastore": ("DataStore", "datastore:", 0.001, 2),
    "environment": ("Environment", "environment:", 0.0002, 3),
    "repo": ("Repository", "repo:acme/", 0.0005, 2),
    "decision": ("Decision", "decision:", 0.04, 4),
    "team": ("Team", "team:", 0.0005, 2),
    "section": ("DocumentSection", "docsection:", 0.06, 4),
    "document": ("Document", "document:", 0.004, 2),
    "fix": ("Fix", "fix:", 0.02, 4),
    "bug": ("BugPattern", "bug:", 0.015, 4),
    "policy": ("Policy", "policy:", 0.01, 3),
    "feature": ("Feature", "feature:", 0.01, 3),
}


@dataclass(frozen=True, slots=True)
class Pot:
    pot_id: str
    facts: int


def pots(size: str) -> list[Pot]:
    out: list[Pot] = []
    for facts, count in SIZES[size]:
        for index in range(count):
            out.append(Pot(f"pot-{facts}-{index:04d}", facts))
    return out


def _uuid(*parts: object) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, ":".join(str(p) for p in parts)))


def _seed(*parts: object) -> int:
    digest = hashlib.blake2b(
        ":".join(str(p) for p in parts).encode(), digest_size=8
    ).digest()
    return int.from_bytes(digest, "little")


_TOPIC_VECTORS: np.ndarray | None = None


def topic_vectors() -> np.ndarray:
    global _TOPIC_VECTORS
    if _TOPIC_VECTORS is None:
        rng = np.random.default_rng(7)
        vectors = rng.standard_normal((TOPICS, DIM)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        _TOPIC_VECTORS = vectors
    return _TOPIC_VECTORS


def topic_of(text: str) -> int:
    for token in text.split():
        if token.startswith("topic_"):
            return int(token[6:].rstrip(".,")) % TOPICS
    return _seed(text) % TOPICS


class TopicEmbedder:
    """Maps a text to its topic vector and counts calls.

    A stand-in for the query embedder: the benchmark measures the graph read
    path, and the number of ``embed`` calls a read makes is reported next to
    its latency.
    """

    dimensions = DIM
    model_name = EMBEDDING_MODEL

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, text: str) -> tuple[float, ...]:
        self.calls += 1
        return tuple(float(x) for x in topic_vectors()[topic_of(text)])

    def embed_many(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        return [self.embed(text) for text in texts]


def entity_counts(facts: int) -> dict[str, int]:
    return {
        kind: max(minimum, int(facts * share))
        for kind, (_, _, share, minimum) in KINDS.items()
    }


def entity_key(kind: str, index: int) -> str:
    return f"{KINDS[kind][1]}{index}"


def entities(pot: Pot) -> Iterator[tuple[str, str, dict]]:
    """``(label, entity_key, properties)`` for every entity of ``pot``."""
    stamp = "2026-06-01T00:00:00+00:00"
    for kind, count in entity_counts(pot.facts).items():
        label = KINDS[kind][0]
        for index in range(count):
            key = entity_key(kind, index)
            record = _uuid(pot.pot_id, key)
            yield (
                label,
                key,
                {
                    "group_id": pot.pot_id,
                    "entity_key": key,
                    "created_at": 1796907183492,
                    "record_id": record,
                    "uuid": record,
                    "prov_pot_id": pot.pot_id,
                    "prov_source_event_id": f"ev-{index % 500}",
                    "prov_mutation_id": f"m-{index % 500}",
                    "prov_graph_updated_at": stamp,
                    "prov_valid_from": stamp,
                    "provenance_source_event": f"ev-{index % 500}",
                    "name": f"{kind} {index}",
                    "summary": f"{label} {index} of {pot.pot_id}, bench entity",
                    "description": f"{label} {index} of {pot.pot_id}, bench entity",
                },
            )


def _family_for(position: int) -> tuple[str, float, str, str, str]:
    # Low-discrepancy pick so every family appears in every pot in proportion.
    point = (position * 0.6180339887498949) % 1.0
    total = 0.0
    for family in FAMILIES:
        total += family[1]
        if point < total:
            return family
    return FAMILIES[-1]


def edges(pot: Pot, *, start: int = 0, stop: int | None = None) -> Iterator[dict]:
    """One dict per fact: endpoints, properties and embedding inputs."""
    counts = entity_counts(pot.facts)
    for position in range(start, pot.facts if stop is None else stop):
        predicate, _, subject_kind, object_kind, subgraph = _family_for(position)
        seed = _seed(pot.pot_id, position)
        subject = entity_key(subject_kind, seed % counts[subject_kind])
        target = entity_key(object_kind, (seed >> 20) % counts[object_kind])
        topic = (seed >> 40) % TOPICS
        day = 1 + (seed >> 8) % 330
        valid_at = (
            f"2026-{1 + (day - 1) // 30:02d}-{1 + (day - 1) % 28:02d}"
            f"T{seed % 24:02d}:00:00+00:00"
        )
        record = _uuid(pot.pot_id, "claim", position)
        fact = (
            f"{subject} {predicate.lower().replace('_', ' ')} {target} "
            f"about topic_{topic} in change {position}"
        )
        props = {
            "uuid": record,
            "created_at": valid_at,
            "claim_key": f"claim:{predicate.lower()}:{position}",
            "subgraph": subgraph,
            "truth": "source_observation",
            "source_ref": f"github:acme/app:pr:{position % 5000}",
            "environment": ("prod", "staging", None)[seed % 3],
            "valid_at": valid_at,
            "valid_from": valid_at,
            "description": fact,
            "fact": fact,
            "observed_at": valid_at,
            "source_system": ("github", "linear", "agent")[seed % 3],
            "source_identity_stable": True,
            "embedding_model": EMBEDDING_MODEL,
            "embedding_dim": DIM,
            "group_id": pot.pot_id,
            "name": predicate,
            "subject_key": subject,
            "object_key": target,
            "record_id": record,
            "source_refs": [f"github:acme/app:pr:{position % 5000}"],
            "evidence": [],
            "evidence_strength": "deterministic",
            "mutation_id": f"m-{position % 500}",
            "provenance_source_event": f"ev-{position % 500}",
            "last_mutation_id": f"m-{position % 500}",
        }
        if seed % 100 < 15 and predicate in ("DECIDED", "DEPENDS_ON", "OWNED_BY"):
            props["invalid_at"] = "2026-11-30T00:00:00+00:00"
        yield {
            "subject": subject,
            "object": target,
            "topic": topic,
            "seed": seed,
            "props": {k: v for k, v in props.items() if v is not None},
        }


def embeddings(rows: Sequence[dict]) -> np.ndarray:
    """Topic vector plus noise for each row, unit length."""
    base = topic_vectors()[[row["topic"] for row in rows]]
    out = np.empty_like(base)
    for index, row in enumerate(rows):
        rng = np.random.default_rng(row["seed"])
        out[index] = base[index] + rng.standard_normal(DIM).astype(np.float32) * NOISE
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out
