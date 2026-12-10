"""Normalize assertion inputs and freeze physical lifecycle choices."""

from __future__ import annotations

from datetime import datetime
from dataclasses import replace
import hashlib
import uuid

from .claim_codec import _as_utc, iso, row_from_record, normalize_claim_times
from .claim_corrections import (
    SupersessionBinding,
    prepare_claim_closures,
    bind_supersession_references,
)
from .claim_lifecycle import (
    ClaimLifecycleConflict,
    apply_claim_to_rows,
    resolve_claim_assertion,
    validate_incarnation_history,
    claim_scope,
)
from .definition import GraphDefinition
from .graph_mutations import EdgeUpsert, ProvenanceRef
from .ports.claim_query import ClaimQueryFilter, ClaimQueryPort, ClaimRow
from .reconciliation import MutationBatch


def assertion_row(
    edge: EdgeUpsert,
    *,
    pot_id: str,
    record_id: str,
    anchor: datetime,
    source_system: str | None = None,
    source_ref: str | None = None,
    stable_source: bool = False,
) -> ClaimRow:
    """Normalize once before policy; generated provenance never implies stability."""
    try:
        props = normalize_claim_times(edge.properties)
    except ValueError as exc:
        raise ClaimLifecycleConflict(str(exc)) from exc
    props.setdefault(
        "source_identity_stable",
        bool(stable_source or props.get("source_ref") and props.get("source_system")),
    )
    props.setdefault("source_system", source_system or "agent")
    props.setdefault("source_ref", source_ref)
    props.setdefault(
        "fact", f"{edge.from_entity_key} {edge.edge_type} {edge.to_entity_key}"
    )
    props.setdefault("valid_at", props.get("valid_from") or iso(anchor))
    props.setdefault("observed_at", iso(anchor))
    props.update(
        group_id=pot_id,
        name=edge.edge_type,
        subject_key=edge.from_entity_key,
        object_key=edge.to_entity_key,
        record_id=record_id,
    )
    row = row_from_record({"props": props})
    from dataclasses import replace

    return replace(
        row,
        **{
            name: (
                _as_utc(getattr(row, name)) if getattr(row, name) is not None else None
            )
            for name in ("valid_at", "invalid_at", "valid_until", "observed_at")
        },
    )


def prepare_claim_assertions(
    batch: MutationBatch,
    *,
    pot_id: str,
    mutation_id: str,
    anchor: datetime,
    query: ClaimQueryPort,
    definition: GraphDefinition,
) -> None:
    """Freeze candidates within the caller's revision-checked read bracket."""
    if not (batch.edge_upserts or batch.edge_deletes or batch.invalidations):
        return
    reader = _ScopedClaimReader(query, pot_id)
    rows = reader.candidates(batch)
    # Closures validate the complete history of each selected candidate.
    rows += reader.histories({(row.subject_key, row.predicate) for row in rows})
    bindings: list[SupersessionBinding] = []
    rows = prepare_claim_closures(
        batch,
        rows,
        anchor=anchor,
        bindings=bindings,
        singleton_predicates=definition.singleton_predicates,
    )
    # Closures can add system assertions; read their histories too, keeping
    # the post-closure rows already staged.
    rows += reader.histories(
        {(edge.from_entity_key, edge.edge_type) for edge in batch.edge_upserts}
    )
    prepare_assertions_from_rows(
        batch,
        rows,
        pot_id=pot_id,
        mutation_id=mutation_id,
        anchor=anchor,
        definition=definition,
        bindings=bindings,
    )


class _ScopedClaimReader:
    """Read only the claims a batch names, each record at most once.

    Every read is a superset of the rows its step needs, so preparation over
    these rows matches preparation over the whole pot.
    """

    def __init__(self, query: ClaimQueryPort, pot_id: str) -> None:
        self._query, self._pot_id = query, pot_id
        self._seen: set[str | None] = set()
        self._scopes: set[tuple[str | None, str | None]] = set()

    def _find(self, *, whole_pot: bool = False, **axes) -> list[ClaimRow]:
        # An empty axis means "unrestricted" to the port, so an empty selection
        # reads nothing unless the whole pot was asked for.
        if not whole_pot and not any(axes.values()):
            return []
        rows = self._query.find_claims(
            ClaimQueryFilter(
                pot_id=self._pot_id,
                include_invalidated=True,
                include_retired=True,
                **axes,
            )
        )
        # Rows without an identity are never merged; preparation rejects them.
        fresh = [
            row for row in rows if not row.record_id or row.record_id not in self._seen
        ]
        self._seen.update(row.record_id for row in fresh if row.record_id)
        return fresh

    def histories(self, scopes) -> list[ClaimRow]:
        """Every incarnation for each (subject, predicate), read by predicate."""
        by_predicate: dict[str, set[str]] = {}
        for subject, predicate in set(scopes) - self._scopes:
            if subject and predicate:
                by_predicate.setdefault(predicate, set()).add(subject)
        self._scopes.update(scopes)
        rows: list[ClaimRow] = []
        for predicate, subjects in sorted(by_predicate.items()):
            rows += self._find(
                predicate_in=(predicate,), subject_key_in=tuple(sorted(subjects))
            )
        return rows

    def candidates(self, batch: MutationBatch) -> list[ClaimRow]:
        from .graph_mutations import EdgeDelete

        identities: set[str] = set()
        for edge in batch.edge_upserts:
            if edge.resolution is not None:
                identities.add(edge.resolution.record_id)
                identities.update(edge.resolution.superseded_record_ids)
            if edge.metadata_review_record_id is not None:
                identities.add(edge.metadata_review_record_id)
        rows = self.histories(
            {(edge.from_entity_key, edge.edge_type) for edge in batch.edge_upserts}
        )
        for op in (*batch.edge_deletes, *batch.invalidations):
            if op.closures is not None:
                identities.update(c.target.record_id for c in op.closures)
            elif isinstance(op, EdgeDelete):
                rows += self._find(
                    predicate_in=(op.edge_type,),
                    subject_key_in=(op.from_entity_key,),
                    object_key_in=(op.to_entity_key,),
                )
            elif op.target_claim_record_ids is not None:
                identities.update(op.target_claim_record_ids)
            elif op.target_claim_keys is not None:
                rows += self._find(claim_key_in=tuple(op.target_claim_keys))
            elif op.target_edge is not None:
                predicate, subject, target = op.target_edge
                rows += self._find(
                    predicate_in=(predicate,),
                    subject_key_in=(subject,),
                    object_key_in=(target,),
                )
            elif op.target_entity_key is not None:
                rows += self._find(subject_key_in=(op.target_entity_key,))
                rows += self._find(object_key_in=(op.target_entity_key,))
            else:
                # An unscoped correction selects across the pot.
                rows += self._find(whole_pot=True)
        rows += self._find(record_id_in=tuple(sorted(identities)))
        return rows


def stable_source_ref(
    *, predicate: str, from_key: str, to_key: str, provenance: ProvenanceRef
) -> str:
    """Preserve the historical raw-source identity encoding."""
    if provenance.source_ref:
        return provenance.source_ref
    digest = hashlib.sha256(
        "\0".join((provenance.source_event_id, predicate, from_key, to_key)).encode()
    ).hexdigest()
    return f"event:{provenance.source_event_id}:{digest[:12]}"


def prepare_assertions_from_rows(
    batch: MutationBatch,
    rows: list[ClaimRow],
    *,
    pot_id: str,
    mutation_id: str,
    anchor: datetime,
    definition: GraphDefinition,
    bindings: list[SupersessionBinding],
    provenance: ProvenanceRef | None = None,
) -> list[ClaimRow]:
    """Freeze raw assertions or validate prepared ones over post-closure history."""
    for index, edge in enumerate(batch.edge_upserts):
        props = dict(edge.properties)
        source_ref = None
        if provenance is not None:
            props.setdefault(
                "valid_at",
                props.get("valid_from")
                or provenance.event_occurred_at
                or provenance.valid_from
                or anchor,
            )
            props.setdefault("observed_at", provenance.event_received_at or anchor)
            if provenance.confidence is not None:
                props.setdefault("confidence", provenance.confidence)
            source_ref = stable_source_ref(
                predicate=edge.edge_type,
                from_key=edge.from_entity_key,
                to_key=edge.to_entity_key,
                provenance=provenance,
            )
        try:
            props = normalize_claim_times(props)
        except ValueError as exc:
            raise ClaimLifecycleConflict(str(exc)) from exc
        incoming = assertion_row(
            replace(edge, properties=props),
            pot_id=pot_id,
            anchor=anchor,
            record_id=(
                edge.resolution.record_id
                if edge.resolution
                else str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"potpie:claim:{pot_id}:{mutation_id}:{index}",
                    )
                )
            ),
            source_system=provenance.source_system if provenance else None,
            source_ref=source_ref,
            stable_source=bool(
                provenance and provenance.source_system and provenance.source_ref
            ),
        )
        row, resolution = resolve_claim_assertion(
            replace(incoming, mutation_id=mutation_id),
            rows,
            singleton=edge.edge_type in definition.singleton_predicates,
            anchor=anchor,
            resolution=edge.resolution,
            metadata_record_id=edge.metadata_review_record_id,
        )
        edge.resolution = resolution
        edge.properties = {
            **props,
            "valid_at": iso(incoming.valid_at),
            "observed_at": iso(incoming.observed_at),
            "source_system": incoming.source_system,
            "source_ref": incoming.source_ref,
            "source_identity_stable": incoming.properties["source_identity_stable"],
        }
        rows = apply_claim_to_rows(rows, row, resolution)
    bind_supersession_references(bindings)
    identities = {edge.resolution.record_id for edge in batch.edge_upserts}
    identities.update(
        identity
        for edge in batch.edge_upserts
        for identity in edge.resolution.superseded_record_ids
    )
    identities.update(
        c.target.record_id
        for op in (*batch.edge_deletes, *batch.invalidations)
        for c in (op.closures or ())
    )
    scopes = {claim_scope(row) for row in rows if row.record_id in identities}
    validate_incarnation_history(
        (row for row in rows if claim_scope(row) in scopes and not row.retired),
        singleton_predicates=definition.singleton_predicates,
    )
    return rows
