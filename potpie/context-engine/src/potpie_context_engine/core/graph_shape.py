"""The shape of a pot's graph: what it holds per type and source, and what is empty.

``graph stats shape`` uses this so an ingesting agent can see which ontology
entity types, predicates, subgraphs, and sources have nothing in them, which
the four totals of ``graph status`` cannot show. It is a pure function over
rows the shared claim scan already read, so it works on every backend and
agrees with the other ``graph stats`` reports on the same scan.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from potpie_context_engine.core.definition import GraphDefinition
from potpie_context_engine.core.ontology import BASE_GRAPH_LABELS, SYSTEM_EDGE_TYPES
from potpie_context_engine.core.ports.claim_query import ClaimRow
from potpie_context_engine.core.semantic_mutation_lowering import (
    claim_subgraph_names,
)

#: Stands in for a missing label, subgraph, or source system in the counts.
UNLABELED = "(none)"


def shape_report(
    rows: Sequence[ClaimRow],
    *,
    labels: Mapping[str, tuple[str, ...]],
    definition: GraphDefinition,
    entity_keys: Iterable[str] = (),
    expected_source_systems: Iterable[str] = (),
    cohort: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Count entities, claims, and label→predicate→label triples in ``rows``.

    ``labels`` maps entity keys to their stored labels, as
    ``claim_query.entity_labels`` returns them. ``entity_keys`` adds entities
    that no row cites; pass it only when ``rows`` cover the whole pot, or the
    report counts entities outside the cohort. ``expected_source_systems``
    names sources that should have written claims, such as those registered
    to the pot, so the ones that wrote nothing are listed as empty.

    ``cohort``, when given, is the set of entities the report is about: the
    entity totals and label counts cover only it, while claim and matrix
    counts still use both ends of each row, so an incident claim does not pull
    its other endpoint into the entity counts.

    A source's ``latest_observed_at`` is its newest ``observed_at``. Writers
    stamp it with the write time unless the claim supplies its own, so it is
    the latest observation, not necessarily the latest write; rows without
    one fall back to ``valid_at``.
    """
    cited = {key for row in rows for key in (row.subject_key, row.object_key)}
    if cohort is not None:
        entities = set(cohort)
        cited &= entities
    else:
        entities = cited | set(entity_keys)

    def entity_labels(key: str) -> tuple[str, ...]:
        found = tuple(
            dict.fromkeys(
                label
                for label in labels.get(key, ())
                if label and label not in BASE_GRAPH_LABELS
            )
        )
        return found or (UNLABELED,)

    by_label: Counter[str] = Counter()
    for key in entities:
        by_label.update(entity_labels(key))

    by_predicate: Counter[str] = Counter()
    by_subgraph: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    latest_observed_at: dict[str, datetime] = {}
    matrix: Counter[tuple[str, str, str]] = Counter()
    for row in rows:
        source = row.source_system or UNLABELED
        by_predicate[row.predicate] += 1
        by_subgraph[row.subgraph or UNLABELED] += 1
        by_source[source] += 1
        stamp = _utc(row.observed_at or row.valid_at)
        if stamp is not None and (
            source not in latest_observed_at or stamp > latest_observed_at[source]
        ):
            latest_observed_at[source] = stamp
        for subject_label in entity_labels(row.subject_key):
            for object_label in entity_labels(row.object_key):
                matrix[(subject_label, row.predicate, object_label)] += 1

    ontology_labels = set(definition.entity_types)
    ontology_predicates = set(definition.edge_types)
    subgraphs = set(claim_subgraph_names()) | set(
        definition.predicate_subgraphs.values()
    )
    expected_sources = {name for name in expected_source_systems if name}

    return {
        "entities": {
            "total": len(entities),
            "without_claims": len(entities - cited),
            "by_label": _ranked(by_label),
        },
        "claims": {
            "total": len(rows),
            "by_predicate": _ranked(by_predicate),
            "by_subgraph": _ranked(by_subgraph),
        },
        "sources": [
            {
                "source_system": source,
                "claims": count,
                "latest_observed_at": (
                    latest_observed_at[source].isoformat()
                    if source in latest_observed_at
                    else None
                ),
            }
            for source, count in _ranked(by_source).items()
        ],
        "matrix": [
            {
                "subject_label": subject_label,
                "predicate": predicate,
                "object_label": object_label,
                "claims": count,
            }
            for (subject_label, predicate, object_label), count in sorted(
                matrix.items(), key=lambda item: (-item[1], item[0])
            )
        ],
        "empty": {
            "labels": sorted(ontology_labels - set(by_label)),
            "predicates": sorted(ontology_predicates - set(by_predicate)),
            "subgraphs": sorted(subgraphs - set(by_subgraph)),
            "source_systems": sorted(expected_sources - set(by_source)),
        },
        "off_ontology": {
            "labels": sorted(set(by_label) - ontology_labels - {UNLABELED}),
            "predicates": sorted(
                set(by_predicate) - ontology_predicates - SYSTEM_EDGE_TYPES
            ),
        },
    }


def _ranked(counts: Counter[str]) -> dict[str, int]:
    """Largest first, then by name, so the output is stable."""
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def _utc(stamp: datetime | None) -> datetime | None:
    # Rows can mix naive and aware datetimes from older writers; naive is UTC.
    if stamp is None or stamp.tzinfo is not None:
        return stamp
    return stamp.replace(tzinfo=timezone.utc)


__all__ = ["UNLABELED", "shape_report"]
