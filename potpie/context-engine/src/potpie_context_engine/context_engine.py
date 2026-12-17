"""Public, context-bound asynchronous Context Engine façade."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Literal, Protocol, TypeVar

from potpie_context_engine.outcomes import (
    DependencyError,
    EngineLifecycleError,
    Failure,
    Outcome,
    Success,
)
from potpie_context_engine.results import (
    ApplyPreviewResult,
    CatalogResult,
    CommitResult,
    CommitShowResult,
    CommitStatusResult,
    CommitsResult,
    DataPlaneStatusResult,
    DescribeResult,
    DisableRollbackResult,
    ExportSnapshotResult,
    GraphPathResult,
    GraphSliceResult,
    HistoryResult,
    ImportSnapshotResult,
    InboxAddResult,
    InboxClaimResult,
    InboxCloseResult,
    InboxListResult,
    InboxMarkAppliedResult,
    InboxMarkRejectedResult,
    InboxShowResult,
    InspectResult,
    JournalStatusResult,
    MutateResult,
    NeighborhoodResult,
    NudgeResult,
    ProcessingStatusResult,
    ProposeResult,
    QualityResult,
    ReadResult,
    StatsResult,
    RebuildCommitsResult,
    RecordResult,
    RepairResult,
    ResetContextResult,
    ResolveResult,
    ResourceGetResult,
    ResourceImportResult,
    ResourceIndexBuildResult,
    ResourceIndexRebuildResult,
    ResourceIndexStatusResult,
    ResourceListResult,
    ResourceRmResult,
    ResourceStatusResult,
    RevertPreviewResult,
    RollbackPreviewResult,
    SearchEntitiesResult,
    SearchResult,
    SubmitArtifactResult,
    SubmitEventResult,
    VerifyCommitResult,
)
from potpie_context_engine.requests import (
    ApplyPreviewRequest,
    CatalogRequest,
    CommitRequest,
    CommitShowRequest,
    CommitStatusRequest,
    CommitsRequest,
    DataPlaneStatusRequest,
    DescribeRequest,
    DisableRollbackRequest,
    EngineRequest,
    ExportSnapshotRequest,
    GraphPathRequest,
    GraphSliceRequest,
    HistoryRequest,
    ImportSnapshotRequest,
    InboxAddRequest,
    InboxClaimRequest,
    InboxCloseRequest,
    InboxListRequest,
    InboxMarkAppliedRequest,
    InboxMarkRejectedRequest,
    InboxShowRequest,
    InspectRequest,
    JournalStatusRequest,
    MutateRequest,
    NeighborhoodRequest,
    NudgeRequest,
    ProcessingStatusRequest,
    ProposeRequest,
    QualityRequest,
    ReadRequest,
    StatsRequest,
    RebuildCommitsRequest,
    RecordRequest,
    RepairRequest,
    ResetContextRequest,
    ResolveRequest,
    ResourceGetRequest,
    ResourceImportRequest,
    ResourceIndexBuildRequest,
    ResourceIndexRebuildRequest,
    ResourceIndexStatusRequest,
    ResourceListRequest,
    ResourceRmRequest,
    ResourceStatusRequest,
    RevertPreviewRequest,
    RollbackPreviewRequest,
    SearchEntitiesRequest,
    SearchRequest,
    SubmitArtifactRequest,
    SubmitEventRequest,
    VerifyCommitRequest,
)


@dataclass(frozen=True, slots=True)
class ContextIdentity:
    """Opaque logical isolation identity permanently bound to one engine."""

    value: str

    def __post_init__(self) -> None:
        if not self.value.strip():
            raise ValueError("context identity must not be empty")


@dataclass(frozen=True, slots=True)
class EngineConfig:
    """Explicit engine-owned configuration supplied by a compatible host."""

    data_dir: str | None = None
    values: Mapping[str, object] = field(default_factory=dict)


ResourceOwnership = Literal["borrowed", "transferred"]


@dataclass(frozen=True, slots=True)
class EngineResource:
    """Explicit lifecycle declaration for one resource-bearing dependency."""

    name: str
    ownership: ResourceOwnership
    close: Callable[[], Awaitable[None]] | None = None

    def __post_init__(self) -> None:
        if self.ownership == "transferred" and self.close is None:
            raise ValueError("transferred engine resources require an async close hook")


class ContextOperations(Protocol):
    async def resolve(
        self, context: ContextIdentity, request: ResolveRequest
    ) -> ResolveResult | Outcome[ResolveResult]: ...

    async def search(
        self, context: ContextIdentity, request: SearchRequest
    ) -> SearchResult | Outcome[SearchResult]: ...

    async def record(
        self, context: ContextIdentity, request: RecordRequest
    ) -> RecordResult | Outcome[RecordResult]: ...

    async def data_plane_status(
        self, context: ContextIdentity, request: DataPlaneStatusRequest
    ) -> DataPlaneStatusResult | Outcome[DataPlaneStatusResult]: ...


class GraphOperations(Protocol):
    async def catalog(
        self, context: ContextIdentity, request: CatalogRequest
    ) -> CatalogResult | Outcome[CatalogResult]: ...

    async def describe(
        self, context: ContextIdentity, request: DescribeRequest
    ) -> DescribeResult | Outcome[DescribeResult]: ...

    async def read(
        self, context: ContextIdentity, request: ReadRequest
    ) -> ReadResult | Outcome[ReadResult]: ...

    async def search_entities(
        self, context: ContextIdentity, request: SearchEntitiesRequest
    ) -> SearchEntitiesResult | Outcome[SearchEntitiesResult]: ...

    async def mutate(
        self, context: ContextIdentity, request: MutateRequest
    ) -> MutateResult | Outcome[MutateResult]: ...

    async def neighborhood(
        self, context: ContextIdentity, request: NeighborhoodRequest
    ) -> NeighborhoodResult | Outcome[NeighborhoodResult]: ...

    async def inspect(
        self, context: ContextIdentity, request: InspectRequest
    ) -> InspectResult | Outcome[InspectResult]: ...

    async def slice(
        self, context: ContextIdentity, request: GraphSliceRequest
    ) -> GraphSliceResult | Outcome[GraphSliceResult]: ...

    async def path(
        self, context: ContextIdentity, request: GraphPathRequest
    ) -> GraphPathResult | Outcome[GraphPathResult]: ...

    async def export_snapshot(
        self, context: ContextIdentity, request: ExportSnapshotRequest
    ) -> ExportSnapshotResult | Outcome[ExportSnapshotResult]: ...

    async def import_snapshot(
        self, context: ContextIdentity, request: ImportSnapshotRequest
    ) -> ImportSnapshotResult | Outcome[ImportSnapshotResult]: ...

    async def repair(
        self, context: ContextIdentity, request: RepairRequest
    ) -> RepairResult | Outcome[RepairResult]: ...

    async def reset_context(
        self, context: ContextIdentity, request: ResetContextRequest
    ) -> ResetContextResult | Outcome[ResetContextResult]: ...


class WorkbenchOperations(Protocol):
    async def propose(
        self, context: ContextIdentity, request: ProposeRequest
    ) -> ProposeResult | Outcome[ProposeResult]: ...

    async def commit(
        self, context: ContextIdentity, request: CommitRequest
    ) -> CommitResult | Outcome[CommitResult]: ...

    async def history(
        self, context: ContextIdentity, request: HistoryRequest
    ) -> HistoryResult | Outcome[HistoryResult]: ...

    async def quality(
        self, context: ContextIdentity, request: QualityRequest
    ) -> QualityResult | Outcome[QualityResult]: ...

    async def stats(
        self, context: ContextIdentity, request: StatsRequest
    ) -> StatsResult | Outcome[StatsResult]: ...

    async def inbox_add(
        self, context: ContextIdentity, request: InboxAddRequest
    ) -> InboxAddResult | Outcome[InboxAddResult]: ...

    async def inbox_list(
        self, context: ContextIdentity, request: InboxListRequest
    ) -> InboxListResult | Outcome[InboxListResult]: ...

    async def inbox_show(
        self, context: ContextIdentity, request: InboxShowRequest
    ) -> InboxShowResult | Outcome[InboxShowResult]: ...

    async def inbox_claim(
        self, context: ContextIdentity, request: InboxClaimRequest
    ) -> InboxClaimResult | Outcome[InboxClaimResult]: ...

    async def inbox_mark_applied(
        self, context: ContextIdentity, request: InboxMarkAppliedRequest
    ) -> InboxMarkAppliedResult | Outcome[InboxMarkAppliedResult]: ...

    async def inbox_mark_rejected(
        self, context: ContextIdentity, request: InboxMarkRejectedRequest
    ) -> InboxMarkRejectedResult | Outcome[InboxMarkRejectedResult]: ...

    async def inbox_close(
        self, context: ContextIdentity, request: InboxCloseRequest
    ) -> InboxCloseResult | Outcome[InboxCloseResult]: ...

    async def commit_status(
        self, context: ContextIdentity, request: CommitStatusRequest
    ) -> CommitStatusResult | Outcome[CommitStatusResult]: ...

    async def verify_commit(
        self, context: ContextIdentity, request: VerifyCommitRequest
    ) -> VerifyCommitResult | Outcome[VerifyCommitResult]: ...

    async def journal_status(
        self, context: ContextIdentity, request: JournalStatusRequest
    ) -> JournalStatusResult | Outcome[JournalStatusResult]: ...

    async def commits(
        self, context: ContextIdentity, request: CommitsRequest
    ) -> CommitsResult | Outcome[CommitsResult]: ...

    async def commit_show(
        self, context: ContextIdentity, request: CommitShowRequest
    ) -> CommitShowResult | Outcome[CommitShowResult]: ...

    async def revert_preview(
        self, context: ContextIdentity, request: RevertPreviewRequest
    ) -> RevertPreviewResult | Outcome[RevertPreviewResult]: ...

    async def rollback_preview(
        self, context: ContextIdentity, request: RollbackPreviewRequest
    ) -> RollbackPreviewResult | Outcome[RollbackPreviewResult]: ...

    async def apply_preview(
        self, context: ContextIdentity, request: ApplyPreviewRequest
    ) -> ApplyPreviewResult | Outcome[ApplyPreviewResult]: ...

    async def disable_rollback(
        self, context: ContextIdentity, request: DisableRollbackRequest
    ) -> DisableRollbackResult | Outcome[DisableRollbackResult]: ...

    async def rebuild_commits(
        self, context: ContextIdentity, request: RebuildCommitsRequest
    ) -> RebuildCommitsResult | Outcome[RebuildCommitsResult]: ...


class IngestionOperations(Protocol):
    async def submit_event(
        self, context: ContextIdentity, request: SubmitEventRequest
    ) -> SubmitEventResult | Outcome[SubmitEventResult]: ...

    async def submit_artifact(
        self, context: ContextIdentity, request: SubmitArtifactRequest
    ) -> SubmitArtifactResult | Outcome[SubmitArtifactResult]: ...

    async def processing_status(
        self, context: ContextIdentity, request: ProcessingStatusRequest
    ) -> ProcessingStatusResult | Outcome[ProcessingStatusResult]: ...


class NudgeOperations(Protocol):
    async def nudge(
        self, context: ContextIdentity, request: NudgeRequest
    ) -> NudgeResult | Outcome[NudgeResult]: ...


class ResourceOperations(Protocol):
    """Document payloads (chunk text the graph points at) and their index."""

    async def resource_import(
        self, context: ContextIdentity, request: ResourceImportRequest
    ) -> ResourceImportResult | Outcome[ResourceImportResult]: ...

    async def resource_get(
        self, context: ContextIdentity, request: ResourceGetRequest
    ) -> ResourceGetResult | Outcome[ResourceGetResult]: ...

    async def resource_list(
        self, context: ContextIdentity, request: ResourceListRequest
    ) -> ResourceListResult | Outcome[ResourceListResult]: ...

    async def resource_rm(
        self, context: ContextIdentity, request: ResourceRmRequest
    ) -> ResourceRmResult | Outcome[ResourceRmResult]: ...

    async def resource_status(
        self, context: ContextIdentity, request: ResourceStatusRequest
    ) -> ResourceStatusResult | Outcome[ResourceStatusResult]: ...

    async def resource_index_status(
        self, context: ContextIdentity, request: ResourceIndexStatusRequest
    ) -> ResourceIndexStatusResult | Outcome[ResourceIndexStatusResult]: ...

    async def resource_index_build(
        self, context: ContextIdentity, request: ResourceIndexBuildRequest
    ) -> ResourceIndexBuildResult | Outcome[ResourceIndexBuildResult]: ...

    async def resource_index_rebuild(
        self, context: ContextIdentity, request: ResourceIndexRebuildRequest
    ) -> ResourceIndexRebuildResult | Outcome[ResourceIndexRebuildResult]: ...


@dataclass(frozen=True, slots=True)
class EngineDependencies:
    """Focused engine-owned operation groups and resource ownership metadata.

    ``documents`` is optional: an engine composed without a document resource
    store answers every ``resource_*`` operation with a typed ``not_implemented``
    dependency failure instead of failing construction. ``resources`` is the
    lifecycle list of resource-bearing dependencies, unrelated to documents.
    """

    context: ContextOperations
    graph: GraphOperations
    workbench: WorkbenchOperations
    ingestion: IngestionOperations
    nudge: NudgeOperations
    resources: tuple[EngineResource, ...] = ()
    documents: ResourceOperations | None = None


RequestT = TypeVar("RequestT", bound=EngineRequest)
ResultT = TypeVar("ResultT")
Operation = Callable[[ContextIdentity, RequestT], Awaitable[ResultT | Outcome[ResultT]]]


class ContextEngine:
    """Finite asynchronous façade bound to one immutable context identity."""

    def __init__(
        self,
        *,
        context: ContextIdentity,
        config: EngineConfig,
        dependencies: EngineDependencies,
    ) -> None:
        self._context = context
        self._config = config
        self._dependencies = dependencies
        self._closed = False
        self._close_lock = asyncio.Lock()
        self._lifecycle = asyncio.Condition()
        self._active_operations = 0
        self._pending_close_resources = tuple(
            resource
            for resource in reversed(dependencies.resources)
            if resource.ownership == "transferred" and resource.close is not None
        )

    @property
    def context(self) -> ContextIdentity:
        return self._context

    @property
    def config(self) -> EngineConfig:
        return self._config

    @property
    def is_closed(self) -> bool:
        return self._closed

    async def __aenter__(self) -> ContextEngine:
        if self._closed:
            raise RuntimeError("a closed ContextEngine cannot be re-entered")
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    async def close(self) -> Outcome[None]:
        async with self._close_lock:
            if self._closed and not self._pending_close_resources:
                return Success(None)
            async with self._lifecycle:
                self._closed = True
                await self._lifecycle.wait_for(lambda: self._active_operations == 0)
            failures: list[dict[str, str]] = []
            pending: list[EngineResource] = []
            for resource in self._pending_close_resources:
                try:
                    assert resource.close is not None
                    await resource.close()
                except Exception as exc:  # cleanup must continue for later resources
                    pending.append(resource)
                    failures.append(
                        {"resource": resource.name, "error_type": type(exc).__name__}
                    )
            self._pending_close_resources = tuple(pending)
            if failures:
                return Failure(
                    EngineLifecycleError(
                        code="engine_close_failed",
                        message="one or more engine-owned resources failed to close",
                        details={"failures": tuple(failures)},
                        recommended_next_action="inspect resource cleanup logs",
                        retry_posture="safe",
                    )
                )
            return Success(None)

    async def _invoke(
        self,
        operation: str,
        handler: Operation[RequestT, ResultT],
        request: RequestT,
    ) -> Outcome[ResultT]:
        async with self._lifecycle:
            if self._closed:
                return Failure(
                    EngineLifecycleError(
                        code="engine_closed",
                        message="the ContextEngine is closed",
                    )
                )
            self._active_operations += 1
        try:
            try:
                result = await handler(self._context, request)
            except Exception as exc:
                return Failure(
                    DependencyError(
                        code="engine_dependency_failed",
                        message="a Context Engine dependency failed",
                        details={
                            "operation": operation,
                            "error_type": type(exc).__name__,
                        },
                        recommended_next_action="inspect dependency and runtime logs",
                        retry_posture="unknown",
                    )
                )
            if isinstance(result, (Success, Failure)):
                return result
            return Success(result)
        finally:
            async with self._lifecycle:
                self._active_operations -= 1
                self._lifecycle.notify_all()

    async def resolve(self, request: ResolveRequest) -> Outcome[ResolveResult]:
        return await self._invoke(
            "resolve", self._dependencies.context.resolve, request
        )

    async def search(self, request: SearchRequest) -> Outcome[SearchResult]:
        return await self._invoke("search", self._dependencies.context.search, request)

    async def record(self, request: RecordRequest) -> Outcome[RecordResult]:
        return await self._invoke("record", self._dependencies.context.record, request)

    async def data_plane_status(
        self, request: DataPlaneStatusRequest
    ) -> Outcome[DataPlaneStatusResult]:
        return await self._invoke(
            "data_plane_status", self._dependencies.context.data_plane_status, request
        )

    async def catalog(self, request: CatalogRequest) -> Outcome[CatalogResult]:
        return await self._invoke("catalog", self._dependencies.graph.catalog, request)

    async def describe(self, request: DescribeRequest) -> Outcome[DescribeResult]:
        return await self._invoke(
            "describe", self._dependencies.graph.describe, request
        )

    async def read(self, request: ReadRequest) -> Outcome[ReadResult]:
        return await self._invoke("read", self._dependencies.graph.read, request)

    async def search_entities(
        self, request: SearchEntitiesRequest
    ) -> Outcome[SearchEntitiesResult]:
        return await self._invoke(
            "search_entities", self._dependencies.graph.search_entities, request
        )

    async def mutate(self, request: MutateRequest) -> Outcome[MutateResult]:
        return await self._invoke("mutate", self._dependencies.graph.mutate, request)

    async def neighborhood(
        self, request: NeighborhoodRequest
    ) -> Outcome[NeighborhoodResult]:
        return await self._invoke(
            "neighborhood", self._dependencies.graph.neighborhood, request
        )

    async def inspect(self, request: InspectRequest) -> Outcome[InspectResult]:
        return await self._invoke("inspect", self._dependencies.graph.inspect, request)

    async def slice(self, request: GraphSliceRequest) -> Outcome[GraphSliceResult]:
        """The pot's whole graph, as the ``graph_slice`` operation."""

        handler = getattr(self._dependencies.graph, "slice", None)
        if handler is None:
            return await self._invoke(
                "graph_slice", _not_composed("graph_slice"), request
            )
        return await self._invoke("graph_slice", handler, request)

    async def path(self, request: GraphPathRequest) -> Outcome[GraphPathResult]:
        """A shortest path between two entities, as the ``graph_path`` operation."""

        handler = getattr(self._dependencies.graph, "path", None)
        if handler is None:
            return await self._invoke(
                "graph_path", _not_composed("graph_path"), request
            )
        return await self._invoke("graph_path", handler, request)

    async def export_snapshot(
        self, request: ExportSnapshotRequest
    ) -> Outcome[ExportSnapshotResult]:
        return await self._invoke(
            "export_snapshot", self._dependencies.graph.export_snapshot, request
        )

    async def import_snapshot(
        self, request: ImportSnapshotRequest
    ) -> Outcome[ImportSnapshotResult]:
        return await self._invoke(
            "import_snapshot", self._dependencies.graph.import_snapshot, request
        )

    async def repair(self, request: RepairRequest) -> Outcome[RepairResult]:
        return await self._invoke("repair", self._dependencies.graph.repair, request)

    async def reset_context(
        self, request: ResetContextRequest
    ) -> Outcome[ResetContextResult]:
        return await self._invoke(
            "reset_context", self._dependencies.graph.reset_context, request
        )

    async def propose(self, request: ProposeRequest) -> Outcome[ProposeResult]:
        return await self._invoke(
            "propose", self._dependencies.workbench.propose, request
        )

    async def commit(self, request: CommitRequest) -> Outcome[CommitResult]:
        return await self._invoke(
            "commit", self._dependencies.workbench.commit, request
        )

    async def history(self, request: HistoryRequest) -> Outcome[HistoryResult]:
        return await self._invoke(
            "history", self._dependencies.workbench.history, request
        )

    async def quality(self, request: QualityRequest) -> Outcome[QualityResult]:
        return await self._invoke(
            "quality", self._dependencies.workbench.quality, request
        )

    async def stats(self, request: StatsRequest) -> Outcome[StatsResult]:
        return await self._invoke("stats", self._dependencies.workbench.stats, request)

    async def inbox_add(self, request: InboxAddRequest) -> Outcome[InboxAddResult]:
        return await self._invoke(
            "inbox_add", self._dependencies.workbench.inbox_add, request
        )

    async def inbox_list(self, request: InboxListRequest) -> Outcome[InboxListResult]:
        return await self._invoke(
            "inbox_list", self._dependencies.workbench.inbox_list, request
        )

    async def inbox_show(self, request: InboxShowRequest) -> Outcome[InboxShowResult]:
        return await self._invoke(
            "inbox_show", self._dependencies.workbench.inbox_show, request
        )

    async def inbox_claim(
        self, request: InboxClaimRequest
    ) -> Outcome[InboxClaimResult]:
        return await self._invoke(
            "inbox_claim", self._dependencies.workbench.inbox_claim, request
        )

    async def inbox_mark_applied(
        self, request: InboxMarkAppliedRequest
    ) -> Outcome[InboxMarkAppliedResult]:
        return await self._invoke(
            "inbox_mark_applied",
            self._dependencies.workbench.inbox_mark_applied,
            request,
        )

    async def inbox_mark_rejected(
        self, request: InboxMarkRejectedRequest
    ) -> Outcome[InboxMarkRejectedResult]:
        return await self._invoke(
            "inbox_mark_rejected",
            self._dependencies.workbench.inbox_mark_rejected,
            request,
        )

    async def inbox_close(
        self, request: InboxCloseRequest
    ) -> Outcome[InboxCloseResult]:
        return await self._invoke(
            "inbox_close", self._dependencies.workbench.inbox_close, request
        )

    async def commit_status(
        self, request: CommitStatusRequest
    ) -> Outcome[CommitStatusResult]:
        return await self._invoke(
            "commit_status", self._dependencies.workbench.commit_status, request
        )

    async def verify_commit(
        self, request: VerifyCommitRequest
    ) -> Outcome[VerifyCommitResult]:
        return await self._invoke(
            "verify_commit", self._dependencies.workbench.verify_commit, request
        )

    async def journal_status(
        self, request: JournalStatusRequest
    ) -> Outcome[JournalStatusResult]:
        return await self._invoke(
            "journal_status", self._dependencies.workbench.journal_status, request
        )

    async def commits(self, request: CommitsRequest) -> Outcome[CommitsResult]:
        return await self._invoke(
            "commits", self._dependencies.workbench.commits, request
        )

    async def commit_show(
        self, request: CommitShowRequest
    ) -> Outcome[CommitShowResult]:
        return await self._invoke(
            "commit_show", self._dependencies.workbench.commit_show, request
        )

    async def revert_preview(
        self, request: RevertPreviewRequest
    ) -> Outcome[RevertPreviewResult]:
        return await self._invoke(
            "revert_preview", self._dependencies.workbench.revert_preview, request
        )

    async def rollback_preview(
        self, request: RollbackPreviewRequest
    ) -> Outcome[RollbackPreviewResult]:
        return await self._invoke(
            "rollback_preview", self._dependencies.workbench.rollback_preview, request
        )

    async def apply_preview(
        self, request: ApplyPreviewRequest
    ) -> Outcome[ApplyPreviewResult]:
        return await self._invoke(
            "apply_preview", self._dependencies.workbench.apply_preview, request
        )

    async def disable_rollback(
        self, request: DisableRollbackRequest
    ) -> Outcome[DisableRollbackResult]:
        return await self._invoke(
            "disable_rollback", self._dependencies.workbench.disable_rollback, request
        )

    async def rebuild_commits(
        self, request: RebuildCommitsRequest
    ) -> Outcome[RebuildCommitsResult]:
        return await self._invoke(
            "rebuild_commits", self._dependencies.workbench.rebuild_commits, request
        )

    async def submit_event(
        self, request: SubmitEventRequest
    ) -> Outcome[SubmitEventResult]:
        return await self._invoke(
            "submit_event", self._dependencies.ingestion.submit_event, request
        )

    async def submit_artifact(
        self, request: SubmitArtifactRequest
    ) -> Outcome[SubmitArtifactResult]:
        return await self._invoke(
            "submit_artifact", self._dependencies.ingestion.submit_artifact, request
        )

    async def processing_status(
        self, request: ProcessingStatusRequest
    ) -> Outcome[ProcessingStatusResult]:
        return await self._invoke(
            "processing_status",
            self._dependencies.ingestion.processing_status,
            request,
        )

    async def nudge(self, request: NudgeRequest) -> Outcome[NudgeResult]:
        return await self._invoke("nudge", self._dependencies.nudge.nudge, request)

    async def resource_import(
        self, request: ResourceImportRequest
    ) -> Outcome[ResourceImportResult]:
        return await self._invoke_documents("resource_import", request)

    async def resource_get(
        self, request: ResourceGetRequest
    ) -> Outcome[ResourceGetResult]:
        return await self._invoke_documents("resource_get", request)

    async def resource_list(
        self, request: ResourceListRequest
    ) -> Outcome[ResourceListResult]:
        return await self._invoke_documents("resource_list", request)

    async def resource_rm(
        self, request: ResourceRmRequest
    ) -> Outcome[ResourceRmResult]:
        return await self._invoke_documents("resource_rm", request)

    async def resource_status(
        self, request: ResourceStatusRequest
    ) -> Outcome[ResourceStatusResult]:
        return await self._invoke_documents("resource_status", request)

    async def resource_index_status(
        self, request: ResourceIndexStatusRequest
    ) -> Outcome[ResourceIndexStatusResult]:
        return await self._invoke_documents("resource_index_status", request)

    async def resource_index_build(
        self, request: ResourceIndexBuildRequest
    ) -> Outcome[ResourceIndexBuildResult]:
        return await self._invoke_documents("resource_index_build", request)

    async def resource_index_rebuild(
        self, request: ResourceIndexRebuildRequest
    ) -> Outcome[ResourceIndexRebuildResult]:
        return await self._invoke_documents("resource_index_rebuild", request)

    async def _invoke_documents(self, operation: str, request: RequestT) -> Outcome:
        documents = self._dependencies.documents

        async def uncomposed(
            context: ContextIdentity, request: RequestT
        ) -> Outcome[object]:
            del context, request
            return Failure(
                DependencyError(
                    code="not_implemented",
                    message="this engine was composed without a document resource store",
                    details={"operation": operation},
                    recommended_next_action=(
                        "compose the engine with a ResourceOperations dependency"
                    ),
                    retry_posture="safe",
                )
            )

        handler = getattr(documents, operation) if documents is not None else uncomposed
        return await self._invoke(operation, handler, request)


def _not_composed(operation: str) -> Operation:
    """A handler for an operation the composed dependency does not provide."""

    async def refuse(context: ContextIdentity, request: object) -> Outcome[object]:
        del context, request
        return Failure(
            DependencyError(
                code="not_implemented",
                message=f"this engine's graph dependency does not serve {operation}",
                details={"operation": operation},
                recommended_next_action="compose the engine with a graph dependency "
                "that implements it",
                retry_posture="safe",
            )
        )

    return refuse


async def create_engine(
    *,
    context: ContextIdentity,
    config: EngineConfig,
    dependencies: EngineDependencies,
) -> Outcome[ContextEngine]:
    """Validate explicit composition and create one context-bound engine."""

    missing = tuple(
        name
        for name in ("context", "graph", "workbench", "ingestion", "nudge")
        if getattr(dependencies, name) is None
    )
    if missing:
        return Failure(
            EngineLifecycleError(
                code="engine_dependencies_missing",
                message="required Context Engine dependencies are missing",
                details={"dependencies": missing},
            )
        )
    return Success(
        ContextEngine(context=context, config=config, dependencies=dependencies)
    )


__all__ = [
    "ContextEngine",
    "ContextIdentity",
    "ContextOperations",
    "EngineConfig",
    "EngineDependencies",
    "EngineResource",
    "GraphOperations",
    "IngestionOperations",
    "NudgeOperations",
    "ResourceOperations",
    "ResourceOwnership",
    "WorkbenchOperations",
    "create_engine",
]
