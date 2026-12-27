"""Scoped claim histories for the native correction/assertion planner.

Claims are fetched by an indexed attribute (subject, physical identity or
claim key) and matched against the batch's selectors here, so a write reads
the claims of the subjects it touches instead of every claim in the pot.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from potpie_context_engine.core.claim_codec import row_from_record
from potpie_context_engine.core.claim_corrections import (
    SupersessionBinding,
    prepare_claim_closures,
)
from potpie_context_engine.core.claim_lifecycle import ClaimLifecycleConflict
from potpie_context_engine.core.graph_mutations import EdgeDelete
from potpie_context_engine.core.mutation_execution import MutationPersistenceError


def prepare_native_claims(
    graph, pipe, plan, *, pot_id, mutation_id, provenance, definition
):
    """Resolve a private batch over one WATCH-protected scoped read set."""
    from potpie_context_engine.core.claim_preparation import (
        prepare_assertions_from_rows,
    )

    claims = _PotClaims(graph, pipe, pot_id)
    props = claims.candidates(_Selection.of(plan))
    props.update(claims.histories(_scopes(props)))
    rows = [row_from_record({"props": value}) for value in props.values()]
    bindings: list[SupersessionBinding] = []
    rows = prepare_claim_closures(
        plan,
        rows,
        anchor=provenance.graph_updated_at,
        effective_at=provenance.event_occurred_at or provenance.valid_from,
        bindings=bindings,
        singleton_predicates=definition.singleton_predicates,
    )
    # Raw closure planning can add ordinary system assertions. Read their
    # histories too, retaining the already staged closure intervals.
    scopes = {(edge.from_entity_key, edge.edge_type) for edge in plan.edge_upserts}
    extra = claims.histories(scopes - _scopes(props))
    rows.extend(
        row_from_record({"props": value})
        for key, value in extra.items()
        if key not in props
    )
    props.update(extra)
    rows = prepare_assertions_from_rows(
        plan,
        rows,
        pot_id=pot_id,
        mutation_id=mutation_id,
        anchor=provenance.graph_updated_at,
        definition=definition,
        bindings=bindings,
        provenance=provenance,
    )
    return props, rows


def candidate_requests(plan, pot_id):
    """The reads :func:`prepare_native_claims` starts with for ``plan``."""
    return _Selection.of(plan).requests(pot_id)


def _scopes(props):
    return {(value.get("subject_key"), value.get("name")) for value in props.values()}


def _identity(props):
    """``coalesce(r.record_id, r.uuid)``."""
    record_id = props.get("record_id")
    return record_id if record_id is not None else props.get("uuid")


def _strings(values):
    return sorted({value for value in values if isinstance(value, str)})


@dataclass(frozen=True)
class _Target:
    """One invalidation's selector; a claim must satisfy every axis it sets."""

    edge: tuple[str, str, str] | None = None
    entity: str | None = None
    claim_keys: frozenset[str] | None = None
    record_ids: frozenset[str] | None = None

    def matches(self, props) -> bool:
        subject, target = props.get("subject_key"), props.get("object_key")
        if self.edge is not None and (props.get("name"), subject, target) != self.edge:
            return False
        if self.entity is not None and self.entity not in (subject, target):
            return False
        if (
            self.claim_keys is not None
            and props.get("claim_key") not in self.claim_keys
        ):
            return False
        return self.record_ids is None or _identity(props) in self.record_ids


@dataclass
class _Selection:
    """Which stored claims a batch reads as candidates."""

    #: ``(subject, predicate)`` histories.
    scopes: set[tuple[str, str]] = field(default_factory=set)
    #: Physical identities the batch names.
    identities: set[str] = field(default_factory=set)
    #: Invalidations an indexed read serves; matched here.
    targets: list[_Target] = field(default_factory=list)
    #: Selectors no index serves, such as "every claim touching this entity".
    scans: list[str] = field(default_factory=list)
    scan_params: dict = field(default_factory=dict)

    @classmethod
    def of(cls, plan) -> _Selection:
        selection = cls()
        for edge in plan.edge_upserts:
            selection.scopes.add((edge.from_entity_key, edge.edge_type))
            if edge.resolution:
                selection.identities.add(edge.resolution.record_id)
                selection.identities.update(edge.resolution.superseded_record_ids)
            if edge.metadata_review_record_id:
                selection.identities.add(edge.metadata_review_record_id)
        for index, op in enumerate((*plan.edge_deletes, *plan.invalidations)):
            if op.closures is not None:
                selection.identities.update(
                    closure.target.record_id for closure in op.closures
                )
            elif isinstance(op, EdgeDelete):
                selection.scopes.add((op.from_entity_key, op.edge_type))
            else:
                selection._add_invalidation(index, op)
        return selection

    def _add_invalidation(self, index, op) -> None:
        target = _Target(
            edge=tuple(op.target_edge) if op.target_edge is not None else None,
            entity=op.target_entity_key,
            claim_keys=frozenset(op.target_claim_keys)
            if op.target_claim_keys is not None
            else None,
            record_ids=frozenset(op.target_claim_record_ids)
            if op.target_claim_record_ids is not None
            else None,
        )
        if target == _Target():
            return
        if (target.edge, target.claim_keys, target.record_ids) != (None, None, None):
            self.targets.append(target)
            return
        # Claims in either direction of one entity: the object side has no
        # index, so this one selector scans the pot's claims.
        self.scan_params[f"ie{index}"] = target.entity
        self.scans.append(f"(r.subject_key=$ie{index} OR r.object_key=$ie{index})")

    def lookups(self):
        """The subjects, identities and claim keys an indexed read fetches by."""
        subjects = {subject for subject, _ in self.scopes}
        identities, claim_keys = set(self.identities), set()
        for target in self.targets:
            # One indexed axis fetches the target's claims; the rest filter.
            if target.edge is not None:
                subjects.add(target.edge[1])
            elif target.claim_keys is not None:
                claim_keys.update(target.claim_keys)
            else:
                identities.update(target.record_ids or ())
        return subjects, identities, claim_keys

    def requests(self, pot_id):
        subjects, identities, claim_keys = self.lookups()
        return [
            _indexed_request(
                pot_id, subjects=subjects, identities=identities, claim_keys=claim_keys
            ),
            self.scan_request(pot_id),
        ]

    def scan_request(self, pot_id):
        if not self.scans:
            return None
        return (
            "MATCH ()-[r:RELATES_TO {group_id:$pot}]->() WHERE "
            + " OR ".join(self.scans)
            + " RETURN collect([id(r),properties(r)]) AS rows",
            {"pot": pot_id, **self.scan_params},
        )

    def matches(self, props) -> bool:
        return (
            (props.get("subject_key"), props.get("name")) in self.scopes
            or _identity(props) in self.identities
            or any(target.matches(props) for target in self.targets)
        )


def _indexed_request(pot_id, *, subjects=(), identities=(), claim_keys=()):
    """Claims by subject, physical identity or claim key, each by range index."""
    branches, params = [], {"pot": pot_id}
    for name, values, attributes in (
        ("subjects", subjects, ("subject_key",)),
        ("identities", identities, ("record_id", "uuid")),
        ("claim_keys", claim_keys, ("claim_key",)),
    ):
        values = _strings(values)
        if values:
            params[name] = values
            # One branch per attribute: FalkorDB 6 scans every claim when a
            # filter ORs two attributes. A claim found twice is kept once.
            branches.extend(
                "MATCH ()-[r:RELATES_TO {group_id:$pot}]->() "
                f"WHERE r.{attribute} IN ${name} "
                # Collected, so read_whole can tell a whole reply.
                "RETURN collect([id(r),properties(r)]) AS rows"
                for attribute in attributes
            )
    if not branches:
        return None
    return " UNION ALL ".join(branches), params


class _PotClaims:
    """Claims of one pot read inside a write's bracket, kept by edge."""

    def __init__(self, graph, pipe, pot_id) -> None:
        self._graph, self._pipe, self._pot_id = graph, pipe, pot_id
        self._rows: dict[int, dict] = {}
        #: Subjects whose every claim has been read.
        self._subjects: set[str] = set()

    def _read(self, request) -> dict[int, dict]:
        if request is None:
            return {}
        from .falkordb_journal import read_whole

        # A subject's claims are read whole or not at all: a history cut short
        # would let a write miss the claim it closes.
        return dict(read_whole(self._graph, self._pipe, *request))

    def _load(self, *, subjects=(), identities=(), claim_keys=()) -> None:
        subjects = set(_strings(subjects)) - self._subjects
        self._rows.update(
            self._read(
                _indexed_request(
                    self._pot_id,
                    subjects=subjects,
                    identities=identities,
                    claim_keys=claim_keys,
                )
            )
        )
        self._subjects |= subjects

    def candidates(self, selection: _Selection) -> dict[str, dict]:
        subjects, identities, claim_keys = selection.lookups()
        self._load(subjects=subjects, identities=identities, claim_keys=claim_keys)
        found = {
            locator: props
            for locator, props in self._rows.items()
            if selection.matches(props)
        }
        found.update(self._read(selection.scan_request(self._pot_id)))
        return _by_identity(found.values())

    def histories(self, scopes) -> dict[str, dict]:
        """Every stored claim of each ``(subject, predicate)`` scope."""
        scopes = {
            scope for scope in scopes if all(isinstance(part, str) for part in scope)
        }
        self._load(subjects={subject for subject, _ in scopes})
        return _by_identity(
            props
            for props in self._rows.values()
            if (props.get("subject_key"), props.get("name")) in scopes
        )


def _by_identity(records) -> dict[str, dict]:
    props = {}
    for value in records:
        identity = _identity(value)
        if not isinstance(identity, str) or not identity:
            raise MutationPersistenceError(
                "migration required: touched legacy claim has no valid persistent record identity"
            )
        if identity in props:
            raise ClaimLifecycleConflict("ambiguous native claim record identity")
        props[identity] = value
    return props
