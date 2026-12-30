"""``ResourceFacade`` — the store, the graph, and the index joined into one write.

It is an application service of the engine, so a local runtime and a shared
server compose it the same way, without depending on any product-layer
lifecycle code.
"""

from __future__ import annotations


import logging
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

from potpie_context_engine.core.ports.claim_query import (
    ClaimQueryFilter,
    ClaimQueryPort,
)
from potpie_context_engine.core.ports.graph.snapshot import (
    GraphSnapshotPort,
    SnapshotManifest,
)
from potpie_context_engine.core.ports.graph_service import GraphService
from potpie_context_engine.core.ports.resource_index import (
    DEFAULT_DRAIN_BUDGET,
    RESOURCE_INDEX_UNAVAILABLE,
    DrainReport,
    IndexReport,
    ResourceIndexError,
    ResourceIndexPort,
    ResourceIndexStatus,
)
from potpie_context_engine.core.ports.resource_store import (
    RESOURCE_NOT_FOUND,
    Chunk,
    DocumentManifest,
    ImportFiles,
    PreparedResourceImport,
    ResourceBatchResult,
    ResourceStoreError,
    ResourceStorePort,
    ResourceStoreStatus,
    SectionManifest,
    document_fingerprint,
    format_resource_id,
    import_source,
    parse_resource_id,
    read_import_files,
)
from potpie_context_engine.core.resource_projection import project_chunk
from potpie_context_engine.core.resource_to_semantic import (
    RESOURCE_SUBGRAPH,
    SCOPE_PREDICATE,
    SECTION_PREDICATE,
    DependentClaim,
    ResourceDeleteResult,
    ResourceImportResult,
    document_key,
    section_key,
)
from potpie_context_engine.core.semantic_mutations import (
    SemanticMutationResult,
)

from .resource_journal import journal_resource_workflow, reject_journal_admin


def _protocols_enabled(graph: Any) -> bool:
    """Whether the composed graph definition carries the protocol extension.

    Protocol source protection belongs to that opt-in extension: without it
    there are no protocol claims to protect, so a facade composed without a
    protocol-bearing graph never runs those checks.
    """
    from potpie_context_engine.core.definition import GraphDefinition
    from potpie_context_engine.core.journal_inverse import protocols_enabled_for

    definition = getattr(graph, "definition", None)
    return isinstance(definition, GraphDefinition) and protocols_enabled_for(definition)


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ResourceFacade:
    """Holds the resource store behind the host, and joins it to the graph.

    Two jobs beyond passthrough. :meth:`import_dir` writes both halves of a
    document — bytes to the store, structure to the graph — because they are one
    user action and splitting them across two daemon calls would let the process
    die between them. :meth:`get` resolves ``--with-neighbors`` here for the same
    reason: a section's chunk list is needed to name the chunks either side of
    the ones asked for, and doing that CLI-side would cost a second round trip.
    Everything else is the port verbatim.

    ``claims`` is read-only and exists for two jobs the write alone cannot do:
    finding what *else* points at a section before it is removed, and reading a
    write back to see whether it actually landed.

    ``index`` is the third destination an import writes to. It is derived state
    over the same bytes, so it is rebuilt rather than repaired and a failure to
    write it never fails the import: losing search over a document is bad,
    losing the document is worse.
    """

    store: ResourceStorePort
    graph: GraphService | None = None
    claims: ClaimQueryPort | None = None
    index: ResourceIndexPort | None = None
    drain: Any = None
    """The background drain, when one is running, so writes can nudge it."""
    snapshot: GraphSnapshotPort | None = None
    journal: Any = None

    @classmethod
    def from_runtime(
        cls,
        runtime: Any,
        *,
        store: ResourceStorePort,
        index: ResourceIndexPort | None = None,
        drain: Any = None,
    ) -> ResourceFacade:
        """Compose the facade over an already-built ``GraphRuntime``.

        The graph service, claim query, snapshot port and journal all come from
        the runtime, so an embedding host never patches them onto the facade
        afterwards. ``store`` and ``index`` must be the instances given to
        ``build_graph_runtime(resource_store=..., resource_index=...)``: the
        read trunk answers the ``resources`` family from that index, and one
        instance is what makes an import visible to the very next search.
        ``drain`` is the host's ``ResourceIndexDrain`` (or ``None``), which the
        facade only signals; starting and stopping it stays with the host.
        """
        backend = runtime.backend
        return cls(
            store=store,
            graph=runtime.graph,
            claims=backend.claim_query,
            index=index,
            drain=drain,
            snapshot=backend.snapshot,
            journal=getattr(backend, "journal", None),
        )

    def export_snapshot(self, *, pot_id: str) -> dict[str, Any]:
        """Export graph and document revisions as one portable bundle."""
        from .snapshot_archive import export_archive

        return export_archive(self, pot_id=pot_id)

    def import_snapshot(
        self, *, pot_id: str, payload: dict[str, Any], mutation_id: str | None = None
    ) -> SnapshotManifest:
        """Restore validated graph data and its original document text."""
        reject_journal_admin(self, pot_id, "resource snapshot import")
        from .snapshot_archive import import_archive

        return import_archive(
            self, pot_id=pot_id, payload=payload, mutation_id=mutation_id
        )

    def import_dir(
        self,
        *,
        pot_id: str,
        slug: str,
        source_dir: Path | None = None,
        files: ImportFiles | None = None,
        source_ref: str | None = None,
        source_kind: str | None = None,
        allow_degraded: bool = False,
    ) -> ResourceImportResult:
        """Store the bytes, put the structure in the graph, index the text.

        Bytes first, deliberately: there is no transaction across the stores,
        and a failed graph write leaves orphan files the next import
        overwrites, whereas the reverse order would leave live claims citing
        chunks that do not exist. The index is written right after the bytes,
        before the graph: it is the only one of the three that can be
        recomputed from the others, so a failure there never fails the import.
        """
        # Materialize validated input before arming a durable journal guard.
        # The prepared write owns its text, so a source cannot change between
        # validation and publication.
        prepare = getattr(self.store, "prepare_import", None)
        if callable(prepare):
            prepared = prepare(
                pot_id=pot_id,
                slug=slug,
                source_dir=source_dir,
                files=files,
                source_ref=source_ref,
                source_kind=source_kind,
                allow_degraded=allow_degraded,
            )
        else:
            chunk_texts = None
            if _protocols_enabled(self.graph) and self.claims is not None:
                # Capture files for stores that publish through import_dir.
                # Materialize a private copy so path aliases are resolved once.
                from potpie_context_engine.adapters.outbound.resources import (
                    read_source_document,
                )

                if source_dir is not None and files is None:
                    files, source_dir = read_import_files(source_dir), None
                with import_source(source_dir, files) as captured:
                    chunk_texts = read_source_document(
                        captured, allow_degraded=allow_degraded
                    ).texts
                    files = read_import_files(captured)
                source_dir = None
            prepared = PreparedResourceImport(
                chunk_texts,
                partial(
                    self.store.import_dir,
                    pot_id=pot_id,
                    slug=slug,
                    source_dir=source_dir,
                    files=files,
                    source_ref=source_ref,
                    source_kind=source_kind,
                    allow_degraded=allow_degraded,
                ),
            )
        return self._publish_import(pot_id=pot_id, slug=slug, prepared=prepared)

    @journal_resource_workflow
    def _publish_import(
        self,
        *,
        pot_id: str,
        slug: str,
        prepared: PreparedResourceImport,
    ) -> ResourceImportResult:
        from .protocol_resources import protect_protocol_source

        if _protocols_enabled(self.graph):
            protect_protocol_source(
                self.store,
                self.claims,
                pot_id=pot_id,
                slug=slug,
                incoming_chunks=prepared.chunk_texts,
            )
        manifest = prepared()
        index_report = self._index_document(pot_id=pot_id, manifest=manifest)
        review_claims, review_errors = (), ()
        if self.graph is None:
            return ResourceImportResult(
                manifest=manifest,
                index=index_report,
                review_required_claim_keys=review_claims,
                review_marker_errors=review_errors,
            )
        from .resource_graph_mutations import import_graph

        mutation = import_graph(self, manifest)
        review_claims = (
            mutation.review_required_claim_keys
            if mutation.ok and mutation.status == "applied"
            else ()
        )
        if mutation.ok and mutation.status == "applied":
            manifest = self._clear_graph_review(manifest)
        elif manifest.pending_review_refs:
            review_errors = (
                mutation.detail or "resource graph review and cleanup did not commit",
            )
        return ResourceImportResult(
            manifest=manifest,
            graph=mutation,
            missing_claim_keys=self._unreadable_claims(
                pot_id=pot_id, mutation=mutation
            ),
            # After the write, not before: this import's own retractions can
            # take the last scope edge with them when a linked section leaves.
            scope_claim_count=self._scope_claim_count(pot_id=pot_id, manifest=manifest),
            index=index_report,
            review_required_claim_keys=review_claims,
            review_marker_errors=review_errors,
        )

    def _clear_graph_review(self, manifest: DocumentManifest) -> DocumentManifest:
        if not manifest.pending_review_refs:
            return manifest
        cleared = self.store.clear_pending_review(
            pot_id=manifest.pot_id,
            slug=manifest.doc,
            expected_revision=manifest.revision,
            expected_refs=manifest.pending_review_refs,
        )
        return replace(
            manifest,
            pending_review_refs=cleared.pending_review_refs,
            pending_review_sections=cleared.pending_review_sections,
            pending_review_reason=cleared.pending_review_reason,
        )

    def _current_manifest(self, *, pot_id: str, slug: str) -> DocumentManifest | None:
        try:
            return self.store.current_manifest(pot_id=pot_id, slug=slug)
        except ResourceStoreError as exc:
            if exc.code == RESOURCE_NOT_FOUND:
                return None
            raise

    def _current_version(
        self, *, pot_id: str, slug: str
    ) -> tuple[DocumentManifest, str | None] | None:
        """The current manifest and its stored content fingerprint, if any."""
        version = getattr(self.store, "current_version", None)
        try:
            if callable(version):
                return version(pot_id=pot_id, slug=slug)
            return self.store.current_manifest(pot_id=pot_id, slug=slug), None
        except ResourceStoreError as exc:
            if exc.code == RESOURCE_NOT_FOUND:
                return None
            raise

    def _index_document(
        self, *, pot_id: str, manifest: DocumentManifest
    ) -> IndexReport | None:
        """Feed one document's chunks to the index, or report why not.

        Reads the chunks back out of the store rather than keeping the import's
        own copy: the store is the source of truth, and indexing what was
        *stored* is the only version of this that cannot drift from what
        ``resource get`` will later return.

        Never raises. An index failure is reported through the result and the
        CLI turns it into a warning, because the bytes and the structure are
        already durable and the fix — ``resource index rebuild`` — needs no
        information this call has."""
        if self.index is None:
            return None
        try:
            resource_ids = tuple(
                format_resource_id(
                    manifest.doc,
                    section.slug,
                    ref.seq,
                    revision=manifest.revision,
                )
                for section in manifest.sections
                for ref in section.chunks
            )
            report = self._write_index_document(
                pot_id=pot_id,
                manifest=manifest,
                chunks=self.store.get_many(pot_id=pot_id, resource_ids=resource_ids),
            )
        except Exception as exc:  # noqa: BLE001 - see the docstring
            logger.warning("resource index write failed for %s: %s", manifest.doc, exc)
            return IndexReport(
                doc=manifest.doc,
                profile=_index_profile(self.index),
                detail=f"indexing failed, so this document is not searchable: {exc}",
            )
        if self.drain is not None and report.pending_embeddings:
            # A signal, not a handoff: the pending rows are already durable, so
            # the worst a lost wake-up costs is one idle interval.
            self.drain.signal()
        return report

    def _write_index_document(
        self,
        *,
        pot_id: str,
        manifest: DocumentManifest,
        chunks: tuple[Chunk, ...],
        rebuild: bool = False,
    ) -> IndexReport:
        assert self.index is not None
        projected = tuple(project_chunk(chunk) for chunk in chunks)
        sync = getattr(self.index, "sync_document", None)
        if callable(sync):
            # The store's digest of exactly these chunks, as it recorded it.
            fingerprint = document_fingerprint(
                manifest, {(chunk.section, chunk.seq): chunk.text for chunk in chunks}
            )

            def current_revision() -> int | None:
                # Other text under the same revision is another version, so a
                # delayed write of this one must not replace its projection.
                current = self._current_version(pot_id=pot_id, slug=manifest.doc)
                if current is None or current[1] not in (None, fingerprint):
                    return None
                return current[0].revision

            return sync(
                pot_id=pot_id,
                manifest=manifest,
                chunks=projected,
                current_revision=current_revision,
                rebuild=rebuild,
                fingerprint=fingerprint,
            )
        index = self.index.index_document
        if not rebuild:
            index = getattr(self.index, "ensure_document", index)
        return index(pot_id=pot_id, manifest=manifest, chunks=projected)

    def _scope_claim_count(
        self, *, pot_id: str, manifest: DocumentManifest
    ) -> int | None:
        """How many live ``DOCUMENTS`` claims this document is reachable by.

        Both the document key and every section key, because the skills teach
        section-level links as the precise option — counting only the document
        would go on telling an agent to link a document whose every section is
        already linked, which is how the nudge became noise.

        ``None`` when no claim query is wired: the caller must say "unknown",
        never "unlinked".
        """
        if self.claims is None:
            return None
        subjects = (
            document_key(manifest.doc),
            *(section_key(manifest.doc, row.slug) for row in manifest.sections),
        )
        rows = self.claims.find_claims(
            ClaimQueryFilter(
                pot_id=pot_id,
                predicate_in=(SCOPE_PREDICATE,),
                subject_key_in=subjects,
            )
        )
        return len(rows)

    def _unreadable_claims(
        self, *, pot_id: str, mutation: SemanticMutationResult
    ) -> tuple[str, ...]:
        """Which of the claims this write reported are invisible to a read.

        ``status == "applied"`` counts *submitted* operations, not created rows,
        so a write that lands on an existing tombstone reports success and stays
        unreadable. Import is the one command where that is silent by design —
        the bytes are on disk either way — so it reads its own write back the
        way ``graph commit --verify`` does. One extra query per import, on a
        command that already did file I/O.
        """
        if self.claims is None or not mutation.ok or not mutation.claim_keys:
            return ()
        keys = tuple(mutation.claim_keys)
        live = {
            row.claim_key
            for row in self.claims.find_claims(
                ClaimQueryFilter(pot_id=pot_id, claim_key_in=keys)
            )
            if row.claim_key
        }
        return tuple(key for key in keys if key not in live)

    def get(
        self,
        *,
        pot_id: str,
        resource_ids: tuple[str, ...],
        with_neighbors: bool = False,
    ) -> tuple[Chunk, ...] | ResourceBatchResult:
        """One host read keeps successful roots and reports every failed id.

        Native stores read under a document lock with cached manifests. Older
        stores keep their existing all-success path; only failed reads use the
        compatibility per-root collector, entirely inside this host call.
        """
        from potpie_context_engine.core.ports.resource_store import (
            RESOURCE_BATCH_TOO_LARGE,
            RESOURCE_GET_MAX_IDS,
            RESOURCE_READ_BUDGET_EXCEEDED,
        )
        from potpie_context_engine.core.resource_reads import read_batch

        if len(resource_ids) > RESOURCE_GET_MAX_IDS:
            raise ResourceStoreError(
                RESOURCE_BATCH_TOO_LARGE,
                f"Resource batches support at most {RESOURCE_GET_MAX_IDS} ids; received {len(resource_ids)}. No chunks were read.",
                recommended_next_action=f"Split the original ids into batches of at most {RESOURCE_GET_MAX_IDS}.",
            )
        native = getattr(self.store, "get_batch", None)
        if callable(native):
            result = native(
                pot_id=pot_id, resource_ids=resource_ids, with_neighbors=with_neighbors
            )
        else:
            try:
                ids = (
                    self._with_neighbors(pot_id=pot_id, resource_ids=resource_ids)
                    if with_neighbors
                    else resource_ids
                )
                return tuple(
                    project_chunk(chunk)
                    for chunk in self.store.get_many(pot_id=pot_id, resource_ids=ids)
                )
            except ResourceStoreError:
                remaining_calls = 64

                def bounded_call(call, **kwargs):
                    nonlocal remaining_calls
                    if remaining_calls == 0:
                        raise ResourceStoreError(
                            RESOURCE_READ_BUDGET_EXCEEDED,
                            "This id was not fully read: the legacy store's 64-call recovery budget was reached. Follow up only unresolved ids in a smaller batch.",
                        )
                    remaining_calls -= 1
                    return call(**kwargs)

                result = read_batch(
                    resource_ids,
                    pot_id=pot_id,
                    read=lambda value: bounded_call(
                        self.store.get, pot_id=pot_id, resource_id=value
                    ),
                    sections=lambda chunk: bounded_call(
                        self.store.list,
                        pot_id=pot_id,
                        slug=chunk.doc,
                        revision=chunk.revision,
                    ),
                    with_neighbors=with_neighbors,
                )
        safe_result = replace(
            result, chunks=tuple(project_chunk(chunk) for chunk in result.chunks)
        )
        return safe_result.chunks if safe_result.status == "success" else safe_result

    def list(
        self, *, pot_id: str, slug: str, section: str | None = None
    ) -> tuple[SectionManifest, ...]:
        return self.store.list(pot_id=pot_id, slug=slug, section=section)

    def current_manifest(self, *, pot_id: str, slug: str) -> DocumentManifest:
        return self.store.current_manifest(pot_id=pot_id, slug=slug)

    @journal_resource_workflow
    def delete(self, *, pot_id: str, slug: str) -> ResourceDeleteResult:
        """Remove one document's bytes and retract every claim about it.

        Graph first, then bytes: a failed store delete leaves retracted claims
        (search misses; ``get`` still works until a retry), whereas bytes-first
        would leave search landing on chunk ids that no longer resolve.

        Returns both halves rather than a bare boolean so the caller can report
        what the *graph* did instead of inferring it from the store.
        """
        try:
            manifest = self.store.current_manifest(pot_id=pot_id, slug=slug)
        except ResourceStoreError as exc:
            if getattr(exc, "code", None) == RESOURCE_NOT_FOUND:
                return ResourceDeleteResult(removed=False)
            raise
        from .protocol_resources import protect_protocol_source

        if _protocols_enabled(self.graph):
            protect_protocol_source(self.store, self.claims, pot_id=pot_id, slug=slug)
        evidence_refs = tuple(
            ref
            for section in manifest.sections
            for chunk in section.chunks
            for ref in (
                format_resource_id(slug, section.slug, chunk.seq),
                format_resource_id(
                    slug,
                    section.slug,
                    chunk.seq,
                    revision=manifest.revision,
                ),
            )
        )
        reason = f"document {slug!r} was explicitly deleted"
        manifest = self.store.set_pending_review(
            pot_id=pot_id,
            slug=slug,
            refs=evidence_refs,
            sections=tuple(section.slug for section in manifest.sections),
            reason=reason,
            expected_revision=manifest.revision,
        )
        graph_result = None
        review_claims, review_errors = (), ()
        if self.graph is not None:
            from .resource_graph_mutations import delete_graph

            graph_result = delete_graph(self, manifest)
            if not graph_result.ok or graph_result.status != "applied":
                return ResourceDeleteResult(
                    removed=False,
                    graph=graph_result,
                    review_marker_errors=(
                        graph_result.detail
                        or "resource graph review and cleanup did not commit",
                    ),
                )
            review_claims = graph_result.review_required_claim_keys
            cleared = self._clear_graph_review(manifest)
            if cleared.pending_review_refs:
                return ResourceDeleteResult(
                    removed=False,
                    graph=graph_result,
                    review_required_claim_keys=review_claims,
                    review_marker_errors=(
                        "document changed while graph review was committed; retry deletion",
                    ),
                )
        # Before the bytes go: a chunk id that still ranks in search but no
        # longer resolves is the one failure mode a caller cannot diagnose,
        # and dropping index rows for a document that then survives a failed
        # store delete only costs a rebuild.
        self._drop_from_index(pot_id=pot_id, slug=slug)
        return ResourceDeleteResult(
            removed=self.store.delete(
                pot_id=pot_id, slug=slug, expected_revision=manifest.revision
            ),
            graph=graph_result,
            review_required_claim_keys=review_claims,
            review_marker_errors=review_errors,
        )

    def _drop_from_index(self, *, pot_id: str, slug: str) -> None:
        if self.index is None:
            return
        try:
            self.index.drop_document(pot_id=pot_id, slug=slug)
        except Exception as exc:  # noqa: BLE001 - a delete must still delete
            logger.warning("resource index drop failed for %s: %s", slug, exc)

    def _dependent_claims(
        self, *, pot_id: str, section_keys: tuple[str, ...]
    ) -> tuple[DependentClaim, ...]:
        """Every live claim that references a section about to disappear.

        Both directions, because a dangling reference is a defect whichever end
        the section sits on: a ``DOCUMENTS`` claim *from* the section hands out
        chunk ids that no longer resolve, and a claim citing the section *as*
        evidence points at the same dead chunks. ``SECTION_OF`` is excluded —
        the request already retracts those, and emitting them twice would put
        two ops for one claim in a single plan.

        Graph preparation requires a claim query and preserves every physical
        dependency, including same-triple claims in different source scopes.
        """
        if self.claims is None or not section_keys:
            return ()
        rows = [
            *self.claims.find_claims(
                ClaimQueryFilter(pot_id=pot_id, subject_key_in=section_keys)
            ),
            *self.claims.find_claims(
                ClaimQueryFilter(pot_id=pot_id, object_key_in=section_keys)
            ),
        ]
        found: dict[str, DependentClaim] = {}
        for row in rows:
            if row.predicate == SECTION_PREDICATE:
                continue
            if not row.record_id or not row.claim_key:
                raise ResourceStoreError(
                    "migration_required",
                    "resource dependency lacks claim/incarnation identity",
                )
            identity = row.record_id
            found.setdefault(
                identity,
                DependentClaim(
                    predicate=row.predicate,
                    subject_key=row.subject_key,
                    object_key=row.object_key,
                    # Retract in the subgraph the claim was written into, not
                    # the resource store's own.
                    subgraph=row.subgraph or RESOURCE_SUBGRAPH,
                    claim_key=row.claim_key,
                    record_id=row.record_id,
                    environment=row.environment,
                    source_system=row.source_system,
                    source_ref=row.source_ref,
                ),
            )
        return tuple(found.values())

    def purge_pot(self, pot_id: str) -> bool:
        reject_journal_admin(self, pot_id, "resource purge")
        if self.index is not None:
            try:
                self.index.purge_pot(pot_id)
            except Exception as exc:  # noqa: BLE001 - a purge must still purge
                logger.warning("resource index purge failed for %s: %s", pot_id, exc)
        return self.store.purge_pot(pot_id)

    def status(self, *, pot_id: str | None = None) -> ResourceStoreStatus:
        return self.store.status(pot_id=pot_id)

    # --- index ---------------------------------------------------------------
    # The three verbs behind ``potpie resource index``. They live on the facade
    # rather than exposing the port directly because two of them need the
    # *store* as well: a rebuild re-derives from the bytes, which only the
    # facade holds both halves of.

    def index_status(self, *, pot_id: str | None = None) -> ResourceIndexStatus:
        """Profile, capabilities, counts, and outstanding embeddings.

        Never raises, like every other diagnostic on this facade: a host with
        no index configured answers ``ready=False`` with the reason, because
        "the index is off" is the single most useful thing this command can say
        and an exception is the least useful way to say it."""
        if self.index is None:
            return ResourceIndexStatus(
                profile="none",
                ready=False,
                detail="no resource index is wired on this host",
            )
        status = self.index.status(pot_id=pot_id)
        if not pot_id:
            return status
        stale, unchecked = self._stale_documents(pot_id=pot_id)
        notes = []
        if stale:
            notes.append(
                f"{len(stale)} indexed document(s) were deleted or changed in the "
                "store since indexing; search skips them until the index is rebuilt"
            )
        if unchecked is None:
            notes.append("indexed documents could not be checked against the store")
        elif unchecked:
            notes.append(
                f"{unchecked} indexed document(s) could not be checked against the store"
            )
        if not notes:
            return status
        return replace(
            status,
            detail="; ".join(part for part in (*notes, status.detail) if part),
        )

    def _stale_documents(self, *, pot_id: str) -> tuple[tuple[str, ...], int | None]:
        """Indexed documents whose stored version is gone or different.

        An index write or drop can fail after the store already changed, and
        only logs. This is where that drift becomes visible. Returns the stale
        documents and how many could not be checked, or ``None`` when the
        index could not list its documents: neither may fail the diagnostic,
        and one unreadable document must not hide the others.
        """
        versions = getattr(self.index, "document_versions", None)
        if not callable(versions):
            return (), 0
        try:
            indexed = sorted(versions(pot_id=pot_id).items())
        except Exception as exc:  # noqa: BLE001 - see the docstring
            logger.warning("resource index drift check failed for %s: %s", pot_id, exc)
            return (), None
        stale = []
        unchecked = 0
        for doc, version in indexed:
            try:
                found = self._current_version(pot_id=pot_id, slug=doc)
            except Exception as exc:  # noqa: BLE001 - see the docstring
                logger.warning("resource index drift check failed for %s: %s", doc, exc)
                unchecked += 1
                continue
            current, fingerprint = found if found is not None else (None, None)
            if current is None or current.revision != version[0]:
                stale.append(doc)
            elif fingerprint is not None and version[1] is not None:
                if fingerprint != version[1]:
                    stale.append(doc)
            else:
                # Indexed or stored before fingerprints existed: compare text.
                try:
                    if not self._same_indexed_text(pot_id=pot_id, manifest=current):
                        stale.append(doc)
                except Exception as exc:  # noqa: BLE001 - see the docstring
                    logger.warning(
                        "resource index drift check failed for %s: %s", doc, exc
                    )
                    unchecked += 1
        return tuple(stale), unchecked

    def _same_indexed_text(self, *, pot_id: str, manifest: DocumentManifest) -> bool:
        """Whether the index holds exactly this stored revision's chunk text."""
        assert self.index is not None
        texts = getattr(self.index, "document_texts", None)
        if not callable(texts):
            raise ResourceIndexError(
                RESOURCE_INDEX_UNAVAILABLE, "this index cannot list its chunk text"
            )
        resource_ids = tuple(
            format_resource_id(
                manifest.doc, section.slug, ref.seq, revision=manifest.revision
            )
            for section in manifest.sections
            for ref in section.chunks
        )
        stored = {
            chunk.resource_id: project_chunk(chunk).text
            for chunk in self.store.get_many(pot_id=pot_id, resource_ids=resource_ids)
        }
        return texts(pot_id=pot_id, doc=manifest.doc) == stored

    def index_build(
        self,
        *,
        pot_id: str | None = None,
        budget: int = DEFAULT_DRAIN_BUDGET,
        wait: bool = False,
    ) -> DrainReport:
        """Drain pending embeddings now, in the caller's thread.

        The same work the background loop does, run synchronously so a script
        can depend on it having finished. ``wait`` keeps draining until nothing
        is pending rather than stopping at one budget — the difference between
        "make progress" and "be done", which is what a CI step or a post-deploy
        hook actually needs."""
        if self.index is None:
            return DrainReport(profile="none", detail="no resource index is wired")
        report = self.index.drain(pot_id=pot_id, budget=budget)
        while wait and report.remaining and (report.embedded or report.processed):
            # Cached vector publication, deletion and terminal skips also drain
            # the backlog. Stop only when no operation made progress, so service
            # failures return their report instead of hanging the command.
            report = self.index.drain(pot_id=pot_id, budget=budget)
        return report

    def index_rebuild(
        self, *, pot_id: str, doc: str | None = None
    ) -> tuple[IndexReport, ...]:
        """Replace the index from the files, which are the truth.

        The whole recovery story for a derived store: there is no migration and
        no repair, so anything wrong with the index — a drifted posting, a
        profile switch, a half-written import — is fixed by computing it again.
        Scoped to one document when ``doc`` is given, because re-embedding a
        whole corpus to fix one document is a cost nobody should have to pay.
        """
        if self.index is None:
            return ()
        slugs = (doc,) if doc else self._indexable_documents(pot_id=pot_id)
        reports: list[IndexReport] = []
        # Rebuilding re-derives what the store holds, and must also remove what
        # it no longer holds: a document whose index drop failed on delete
        # would otherwise stay searchable through every rebuild. A listing
        # that fails comes back empty, so absence is confirmed per document.
        stored = getattr(self.store, "documents", None)
        indexed = getattr(self.index, "documents", None)
        if callable(stored) and callable(indexed):
            present = set(stored(pot_id=pot_id))
            # An index that cannot open lists no documents, which must not
            # read as "nothing to remove". Fail like an index write would.
            status = self.index.status(pot_id=pot_id)
            if not status.ready:
                raise ResourceIndexError(
                    RESOURCE_INDEX_UNAVAILABLE,
                    "The resource index is unavailable, so the rebuild cannot run.",
                    detail=status.detail,
                    recommended_next_action=(
                        "Fix the index location, then run the rebuild again."
                    ),
                )
            held = indexed(pot_id=pot_id)
            for slug in (doc,) if doc else held:
                if slug in present or not self._store_lacks(pot_id=pot_id, slug=slug):
                    present.add(slug)
                    continue
                if slug not in held:
                    continue
                drop = getattr(self.index, "drop_absent_document", None)
                if callable(drop) and not drop(
                    pot_id=pot_id,
                    slug=slug,
                    absent=lambda slug=slug: self._store_lacks(
                        pot_id=pot_id, slug=slug
                    ),
                ):
                    # Re-imported while this rebuild ran: index it below.
                    present.add(slug)
                    slugs = (*slugs, slug) if slug not in slugs else slugs
                    continue
                if not callable(drop):
                    self.index.drop_document(pot_id=pot_id, slug=slug)
                reports.append(
                    IndexReport(
                        doc=slug,
                        profile=_index_profile(self.index),
                        detail="removed from the index: the store no longer holds it",
                    )
                )
            slugs = tuple(slug for slug in slugs if slug in present)
        for slug in slugs:
            manifest = self._current_manifest(
                pot_id=pot_id, slug=slug
            ) or DocumentManifest(
                pot_id=pot_id,
                doc=slug,
                # The store's ``list`` returns sections, not the document's
                # revision or provenance. Those live on stored chunks, so the
                # revision is taken from the chunks below rather than guessed.
                revision=0,
                source_ref=None,
                source_kind=None,
                sections=self.store.list(pot_id=pot_id, slug=slug),
            )
            chunks = self.store.get_many(
                pot_id=pot_id,
                resource_ids=tuple(
                    format_resource_id(
                        slug,
                        section.slug,
                        ref.seq,
                        revision=manifest.revision or None,
                    )
                    for section in manifest.sections
                    for ref in section.chunks
                ),
            )
            if chunks:
                manifest = replace(
                    manifest,
                    revision=chunks[0].revision,
                    source_ref=chunks[0].source_ref,
                )
            reports.append(
                self._write_index_document(
                    pot_id=pot_id,
                    manifest=manifest,
                    chunks=chunks,
                    rebuild=True,
                )
            )
        if self.drain is not None and any(r.pending_embeddings for r in reports):
            self.drain.signal()
        return tuple(reports)

    def _store_lacks(self, *, pot_id: str, slug: str) -> bool:
        """Whether the store confirms it holds no such document."""
        try:
            return self._current_manifest(pot_id=pot_id, slug=slug) is None
        except Exception:  # noqa: BLE001 - unconfirmed absence keeps the entry
            return False

    def _indexable_documents(self, *, pot_id: str) -> tuple[str, ...]:
        """Every document a rebuild should cover, from the store where possible.

        The store is asked first because it is the source of truth: a document
        whose bytes exist but which the index never saw is exactly what a
        rebuild is for, and asking the index would skip it. Falling back to the
        index's own list keeps the command useful against a store that cannot
        enumerate."""
        lister = getattr(self.store, "documents", None)
        if callable(lister):
            return tuple(lister(pot_id=pot_id))
        index_lister = getattr(self.index, "documents", None)
        if callable(index_lister):
            return tuple(index_lister(pot_id=pot_id))
        return ()

    def _with_neighbors(
        self, *, pot_id: str, resource_ids: tuple[str, ...]
    ) -> tuple[str, ...]:
        expanded: list[str] = []
        seen: set[str] = set()
        sequences: dict[tuple[str, str, int | None], tuple[int, ...]] = {}
        for resource_id in resource_ids:
            resource = parse_resource_id(resource_id)
            key = (resource.doc, resource.section, resource.revision)
            if key not in sequences:
                sections = self.store.list(
                    pot_id=pot_id,
                    slug=resource.doc,
                    section=resource.section,
                    revision=resource.revision,
                )
                sequences[key] = tuple(
                    sorted(ref.seq for row in sections for ref in row.chunks)
                )
            seqs = sequences[key]
            if resource.seq not in seqs:
                # Let the store raise the not-found the caller expects, rather
                # than inventing one from a listing.
                neighborhood = (resource.seq,)
            else:
                position = seqs.index(resource.seq)
                neighborhood = seqs[max(position - 1, 0) : position + 2]
            for seq in neighborhood:
                candidate = format_resource_id(
                    resource.doc,
                    resource.section,
                    seq,
                    revision=resource.revision,
                )
                if candidate not in seen:
                    seen.add(candidate)
                    expanded.append(candidate)
        return tuple(expanded)


def _index_profile(index: ResourceIndexPort | None) -> str:
    """The profile name for a report built when the index itself misbehaved."""
    try:
        return index.capabilities().profile if index is not None else "none"
    except Exception:  # noqa: BLE001 - naming the profile must not raise here
        return "unknown"


__all__ = ["ResourceFacade"]
