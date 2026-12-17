"""Named local and daemon Context Engine clients."""

from __future__ import annotations

import contextlib
import logging
import re
import traceback
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Protocol, TypeAlias, cast
from uuid import uuid4

from potpie.runtime.commit_access import authorization_scope
from potpie.runtime.coordinator import OperationCoordinator
from potpie.runtime.extensions import HostExtension
from potpie.runtime.host_operations import (
    HOST_OPERATION_CATALOG,
    HostOperation,
    HostOperationHandler,
)
from potpie.runtime.operations import (
    ENGINE_OPERATION_CATALOG,
    DaemonControlOperation,
    EngineOperation,
    SafetyClass,
    effective_operation_spec,
    operation_capabilities,
    operation_catalog_fingerprint,
)
from potpie.runtime.protocol import (
    CONTROL_TICKET_OPERATIONS,
    PROTOCOL_MAX_VERSION,
    PROTOCOL_MIN_VERSION,
    PROTOCOL_VERSION,
    DaemonInternalError,
    DaemonStatusPayload,
    DaemonStatusRequest,
    DaemonStatusResult,
    EngineOperationRequest,
    FailureResponse,
    HandshakePayload,
    HandshakeRequest,
    HandshakeResult,
    HostOperationRequest,
    ProtocolError,
    ProtocolRequest,
    ProtocolResponse,
    ProtocolTransportError,
    RuntimeBoundaryError,
    ShutdownPayload,
    ShutdownRequest,
    ShutdownResult,
    SuccessResponse,
    TransportFailure,
    REQUEST_TOO_LARGE,
    response_validation_error,
)
from potpie.runtime.resource_manager import (
    AcquisitionRequest,
    AuthorizationScope,
    ContextResourceManager,
    ContextSelector,
    DestructiveIntent,
)
from potpie_context_engine import (
    ContextEngine,
    ContextIdentity,
    Failure,
    Outcome,
    Success,
)
from potpie_context_engine.domain.error_redaction import redact_secrets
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


_CONTROL_CHARS = re.compile("[\x00-\x1f\x7f-\x9f\u2028\u2029]")


class RedactedTracebacks(logging.Filter):
    """Mask credentials in a record's message and traceback.

    Driver and HTTP client exceptions can carry tokens and credentialed URLs.
    The traceback moves into the message, redacted with its stack frames
    intact, so plain and JSON log output both show it without the secrets.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            # Arguments such as a request id come from callers; escaping their
            # control characters keeps one record on one log line. Redact
            # first: an escaped tab would hide `Authorization\t: Bearer ...`.
            record.args = tuple(
                _CONTROL_CHARS.sub(lambda m: repr(m.group())[1:-1], redact_secrets(arg))
                if isinstance(arg, str)
                else arg
                for arg in record.args
            )
        text = record.getMessage()
        if record.exc_info:
            text += "\n" + "".join(traceback.format_exception(*record.exc_info))
        record.msg, record.args = redact_secrets(text.rstrip()), ()
        record.exc_info, record.exc_text = None, None
        return True


logger = logging.getLogger(__name__)
logger.addFilter(RedactedTracebacks())

_SERVING: ContextVar[tuple[str, str] | None] = ContextVar(
    "potpie_serving_request", default=None
)


@contextlib.contextmanager
def serving(operation: str, request_id: str) -> Iterator[None]:
    """Name the request being served, so failures logged below can cite it."""

    token = _SERVING.set((operation, request_id))
    try:
        yield
    finally:
        _SERVING.reset(token)


def serving_request() -> tuple[str, str] | None:
    """The operation and request id being served, when a dispatcher set them."""

    return _SERVING.get()


ClientOutcome: TypeAlias = Success[object] | Failure[RuntimeBoundaryError]
RequestIdFactory: TypeAlias = Callable[[], str]


class ContextFreeOperationHandler(Protocol):
    """Execute typed operations that do not require context selection or a lease."""

    async def handle(
        self, operation: EngineOperation, request: EngineRequest
    ) -> ClientOutcome: ...


@dataclass(frozen=True, slots=True)
class DestructiveConfirmation:
    """One-call confirmation from which a bound client builds exact intent."""

    confirmed: bool


class DaemonTransport(Protocol):
    async def send(self, request: ProtocolRequest) -> ProtocolResponse: ...


class EngineClient(ABC):
    """Named client methods for the public ContextEngine operation catalog."""

    @abstractmethod
    async def _dispatch(
        self,
        operation: EngineOperation,
        request: EngineRequest,
        confirmation: DestructiveConfirmation | None = None,
    ) -> ClientOutcome: ...

    async def resolve(self, request: ResolveRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.RESOLVE, request)

    async def search(self, request: SearchRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.SEARCH, request)

    async def record(self, request: RecordRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.RECORD, request)

    async def data_plane_status(self, request: DataPlaneStatusRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.DATA_PLANE_STATUS, request)

    async def catalog(self, request: CatalogRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.CATALOG, request)

    async def describe(self, request: DescribeRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.DESCRIBE, request)

    async def read(self, request: ReadRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.READ, request)

    async def search_entities(self, request: SearchEntitiesRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.SEARCH_ENTITIES, request)

    async def mutate(self, request: MutateRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.MUTATE, request)

    async def neighborhood(self, request: NeighborhoodRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.NEIGHBORHOOD, request)

    async def inspect(self, request: InspectRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.INSPECT, request)

    async def graph_slice(self, request: GraphSliceRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.GRAPH_SLICE, request)

    async def graph_path(self, request: GraphPathRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.GRAPH_PATH, request)

    async def export_snapshot(self, request: ExportSnapshotRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.EXPORT_SNAPSHOT, request)

    async def import_snapshot(
        self,
        request: ImportSnapshotRequest,
        *,
        confirmation: DestructiveConfirmation | None = None,
    ) -> ClientOutcome:
        return await self._dispatch(
            EngineOperation.IMPORT_SNAPSHOT, request, confirmation
        )

    async def repair(
        self,
        request: RepairRequest,
        *,
        confirmation: DestructiveConfirmation | None = None,
    ) -> ClientOutcome:
        return await self._dispatch(EngineOperation.REPAIR, request, confirmation)

    async def reset_context(
        self,
        request: ResetContextRequest,
        *,
        confirmation: DestructiveConfirmation | None = None,
    ) -> ClientOutcome:
        return await self._dispatch(
            EngineOperation.RESET_CONTEXT, request, confirmation
        )

    async def propose(self, request: ProposeRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.PROPOSE, request)

    async def commit(self, request: CommitRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.COMMIT, request)

    async def history(self, request: HistoryRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.HISTORY, request)

    async def quality(self, request: QualityRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.QUALITY, request)

    async def stats(self, request: StatsRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.STATS, request)

    async def inbox_add(self, request: InboxAddRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.INBOX_ADD, request)

    async def inbox_list(self, request: InboxListRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.INBOX_LIST, request)

    async def inbox_show(self, request: InboxShowRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.INBOX_SHOW, request)

    async def inbox_claim(self, request: InboxClaimRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.INBOX_CLAIM, request)

    async def inbox_mark_applied(
        self, request: InboxMarkAppliedRequest
    ) -> ClientOutcome:
        return await self._dispatch(EngineOperation.INBOX_MARK_APPLIED, request)

    async def inbox_mark_rejected(
        self, request: InboxMarkRejectedRequest
    ) -> ClientOutcome:
        return await self._dispatch(EngineOperation.INBOX_MARK_REJECTED, request)

    async def inbox_close(self, request: InboxCloseRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.INBOX_CLOSE, request)

    async def submit_event(self, request: SubmitEventRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.SUBMIT_EVENT, request)

    async def submit_artifact(self, request: SubmitArtifactRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.SUBMIT_ARTIFACT, request)

    async def processing_status(
        self, request: ProcessingStatusRequest
    ) -> ClientOutcome:
        return await self._dispatch(EngineOperation.PROCESSING_STATUS, request)

    async def nudge(self, request: NudgeRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.NUDGE, request)

    async def resource_import(self, request: ResourceImportRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.RESOURCE_IMPORT, request)

    async def resource_get(self, request: ResourceGetRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.RESOURCE_GET, request)

    async def resource_list(self, request: ResourceListRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.RESOURCE_LIST, request)

    async def resource_rm(
        self,
        request: ResourceRmRequest,
        *,
        confirmation: DestructiveConfirmation | None = None,
    ) -> ClientOutcome:
        return await self._dispatch(EngineOperation.RESOURCE_RM, request, confirmation)

    async def resource_status(self, request: ResourceStatusRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.RESOURCE_STATUS, request)

    async def resource_index_status(
        self, request: ResourceIndexStatusRequest
    ) -> ClientOutcome:
        return await self._dispatch(EngineOperation.RESOURCE_INDEX_STATUS, request)

    async def resource_index_build(
        self, request: ResourceIndexBuildRequest
    ) -> ClientOutcome:
        return await self._dispatch(EngineOperation.RESOURCE_INDEX_BUILD, request)

    async def resource_index_rebuild(
        self, request: ResourceIndexRebuildRequest
    ) -> ClientOutcome:
        return await self._dispatch(EngineOperation.RESOURCE_INDEX_REBUILD, request)

    async def commit_status(self, request: CommitStatusRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.COMMIT_STATUS, request)

    async def verify_commit(self, request: VerifyCommitRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.VERIFY_COMMIT, request)

    async def journal_status(self, request: JournalStatusRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.JOURNAL_STATUS, request)

    async def commits(self, request: CommitsRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.COMMITS, request)

    async def commit_show(self, request: CommitShowRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.COMMIT_SHOW, request)

    async def revert_preview(self, request: RevertPreviewRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.REVERT_PREVIEW, request)

    async def rollback_preview(self, request: RollbackPreviewRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.ROLLBACK_PREVIEW, request)

    async def apply_preview(
        self,
        request: ApplyPreviewRequest,
        *,
        confirmation: DestructiveConfirmation | None = None,
    ) -> ClientOutcome:
        return await self._dispatch(
            EngineOperation.APPLY_PREVIEW, request, confirmation
        )

    async def disable_rollback(self, request: DisableRollbackRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.DISABLE_ROLLBACK, request)

    async def rebuild_commits(self, request: RebuildCommitsRequest) -> ClientOutcome:
        return await self._dispatch(EngineOperation.REBUILD_COMMITS, request)


async def _invoke_engine(
    engine: ContextEngine, operation: EngineOperation, request: EngineRequest
) -> Outcome[object]:
    """Dispatch a typed request to its engine operation."""

    match operation:
        case EngineOperation.RESOLVE:
            return await engine.resolve(cast(ResolveRequest, request))
        case EngineOperation.SEARCH:
            return await engine.search(cast(SearchRequest, request))
        case EngineOperation.RECORD:
            return await engine.record(cast(RecordRequest, request))
        case EngineOperation.DATA_PLANE_STATUS:
            return await engine.data_plane_status(cast(DataPlaneStatusRequest, request))
        case EngineOperation.CATALOG:
            return await engine.catalog(cast(CatalogRequest, request))
        case EngineOperation.DESCRIBE:
            return await engine.describe(cast(DescribeRequest, request))
        case EngineOperation.READ:
            return await engine.read(cast(ReadRequest, request))
        case EngineOperation.SEARCH_ENTITIES:
            return await engine.search_entities(cast(SearchEntitiesRequest, request))
        case EngineOperation.MUTATE:
            return await engine.mutate(cast(MutateRequest, request))
        case EngineOperation.NEIGHBORHOOD:
            return await engine.neighborhood(cast(NeighborhoodRequest, request))
        case EngineOperation.INSPECT:
            return await engine.inspect(cast(InspectRequest, request))
        case EngineOperation.GRAPH_SLICE:
            return await engine.slice(cast(GraphSliceRequest, request))
        case EngineOperation.GRAPH_PATH:
            return await engine.path(cast(GraphPathRequest, request))
        case EngineOperation.EXPORT_SNAPSHOT:
            return await engine.export_snapshot(cast(ExportSnapshotRequest, request))
        case EngineOperation.IMPORT_SNAPSHOT:
            return await engine.import_snapshot(cast(ImportSnapshotRequest, request))
        case EngineOperation.REPAIR:
            return await engine.repair(cast(RepairRequest, request))
        case EngineOperation.RESET_CONTEXT:
            return await engine.reset_context(cast(ResetContextRequest, request))
        case EngineOperation.PROPOSE:
            return await engine.propose(cast(ProposeRequest, request))
        case EngineOperation.COMMIT:
            return await engine.commit(cast(CommitRequest, request))
        case EngineOperation.HISTORY:
            return await engine.history(cast(HistoryRequest, request))
        case EngineOperation.QUALITY:
            return await engine.quality(cast(QualityRequest, request))
        case EngineOperation.STATS:
            return await engine.stats(cast(StatsRequest, request))
        case EngineOperation.INBOX_ADD:
            return await engine.inbox_add(cast(InboxAddRequest, request))
        case EngineOperation.INBOX_LIST:
            return await engine.inbox_list(cast(InboxListRequest, request))
        case EngineOperation.INBOX_SHOW:
            return await engine.inbox_show(cast(InboxShowRequest, request))
        case EngineOperation.INBOX_CLAIM:
            return await engine.inbox_claim(cast(InboxClaimRequest, request))
        case EngineOperation.INBOX_MARK_APPLIED:
            return await engine.inbox_mark_applied(
                cast(InboxMarkAppliedRequest, request)
            )
        case EngineOperation.INBOX_MARK_REJECTED:
            return await engine.inbox_mark_rejected(
                cast(InboxMarkRejectedRequest, request)
            )
        case EngineOperation.INBOX_CLOSE:
            return await engine.inbox_close(cast(InboxCloseRequest, request))
        case EngineOperation.SUBMIT_EVENT:
            return await engine.submit_event(cast(SubmitEventRequest, request))
        case EngineOperation.SUBMIT_ARTIFACT:
            return await engine.submit_artifact(cast(SubmitArtifactRequest, request))
        case EngineOperation.PROCESSING_STATUS:
            return await engine.processing_status(
                cast(ProcessingStatusRequest, request)
            )
        case EngineOperation.NUDGE:
            return await engine.nudge(cast(NudgeRequest, request))
        case EngineOperation.RESOURCE_IMPORT:
            return await engine.resource_import(cast(ResourceImportRequest, request))
        case EngineOperation.RESOURCE_GET:
            return await engine.resource_get(cast(ResourceGetRequest, request))
        case EngineOperation.RESOURCE_LIST:
            return await engine.resource_list(cast(ResourceListRequest, request))
        case EngineOperation.RESOURCE_RM:
            return await engine.resource_rm(cast(ResourceRmRequest, request))
        case EngineOperation.RESOURCE_STATUS:
            return await engine.resource_status(cast(ResourceStatusRequest, request))
        case EngineOperation.RESOURCE_INDEX_STATUS:
            return await engine.resource_index_status(
                cast(ResourceIndexStatusRequest, request)
            )
        case EngineOperation.RESOURCE_INDEX_BUILD:
            return await engine.resource_index_build(
                cast(ResourceIndexBuildRequest, request)
            )
        case EngineOperation.RESOURCE_INDEX_REBUILD:
            return await engine.resource_index_rebuild(
                cast(ResourceIndexRebuildRequest, request)
            )
        case EngineOperation.COMMIT_STATUS:
            return await engine.commit_status(cast(CommitStatusRequest, request))
        case EngineOperation.VERIFY_COMMIT:
            return await engine.verify_commit(cast(VerifyCommitRequest, request))
        case EngineOperation.JOURNAL_STATUS:
            return await engine.journal_status(cast(JournalStatusRequest, request))
        case EngineOperation.COMMITS:
            return await engine.commits(cast(CommitsRequest, request))
        case EngineOperation.COMMIT_SHOW:
            return await engine.commit_show(cast(CommitShowRequest, request))
        case EngineOperation.REVERT_PREVIEW:
            return await engine.revert_preview(cast(RevertPreviewRequest, request))
        case EngineOperation.ROLLBACK_PREVIEW:
            return await engine.rollback_preview(cast(RollbackPreviewRequest, request))
        case EngineOperation.APPLY_PREVIEW:
            return await engine.apply_preview(cast(ApplyPreviewRequest, request))
        case EngineOperation.DISABLE_ROLLBACK:
            return await engine.disable_rollback(cast(DisableRollbackRequest, request))
        case EngineOperation.REBUILD_COMMITS:
            return await engine.rebuild_commits(cast(RebuildCommitsRequest, request))
    raise RuntimeError(f"engine operation {operation!r} has no local handler")


class TypedOperationHandler:
    """Shared transport-neutral handler for every typed operation family.

    Engine operations acquire a lease from the Resource Manager and run on the
    leased engine under the operation coordinator. Host (``host.*``) and
    extension (``ext.*``) operations reach the embedding host's handler: one
    that requires a context is authenticated, resolved and authorized by the
    same Resource Manager first; one that does not is authenticated only.
    Every handler call runs with its authorization scope bound, which is where
    commit access and the acting principal come from.
    """

    def __init__(
        self,
        resource_manager: ContextResourceManager,
        *,
        coordinator: OperationCoordinator,
        context_free_handler: ContextFreeOperationHandler | None = None,
    ) -> None:
        self._resource_manager = resource_manager
        self._coordinator = coordinator
        self._context_free_handler = context_free_handler

    @property
    def resource_manager(self) -> ContextResourceManager:
        return self._resource_manager

    async def handle(
        self,
        request: EngineOperationRequest | HostOperationRequest,
        *,
        authentication: object,
        host_handler: HostOperationHandler | None = None,
        extension: HostExtension | None = None,
    ) -> ClientOutcome:
        if isinstance(request, HostOperationRequest):
            return await self._handle_host(
                request,
                authentication=authentication,
                host_handler=host_handler,
                extension=extension,
            )
        spec = effective_operation_spec(
            ENGINE_OPERATION_CATALOG[request.operation], request.payload
        )
        if not spec.context_required:
            if self._context_free_handler is None:
                return Failure(
                    DaemonInternalError(
                        code="context_free_handler_unavailable",
                        message="the context-free operation handler is unavailable",
                        details={"request_id": request.request_id},
                        recommended_next_action="restart the selected runtime",
                    )
                )
            try:
                with serving(request.operation.value, request.request_id):
                    return await self._context_free_handler.handle(
                        request.operation, request.payload
                    )
            except Exception:
                return _handler_failed(request)
        try:
            acquisition = await self._resource_manager.acquire(
                AcquisitionRequest(
                    request_id=request.request_id,
                    selector=request.selector,
                    operation=request.operation.value,
                    authentication=authentication,
                    destructive=spec.destructive,
                    destructive_intent=request.destructive_intent,
                )
            )
        except Exception:
            return _acquisition_failed(request)
        if isinstance(acquisition, Failure):
            return acquisition
        lease = acquisition.value
        try:
            try:
                async with self._coordinator.coordinate(
                    spec=spec,
                    context=lease.context,
                    request=request.payload,
                ):
                    # Commit access and the acting principal derive from the
                    # scope this request was authorized under.
                    with (
                        authorization_scope(lease.scope),
                        serving(request.operation.value, request.request_id),
                    ):
                        return await _invoke_engine(
                            lease.engine, request.operation, request.payload
                        )
            except Exception:
                return _handler_failed(request)
        finally:
            await lease.release()

    async def _handle_host(
        self,
        request: HostOperationRequest,
        *,
        authentication: object,
        host_handler: HostOperationHandler | None,
        extension: HostExtension | None,
    ) -> ClientOutcome:
        operation = str(request.operation)
        if request.is_extension:
            if extension is None or extension.name != operation:
                return _not_served(request)
            spec = extension.spec
        else:
            if host_handler is None:
                return _not_served(request)
            spec = HOST_OPERATION_CATALOG[HostOperation(operation)]

        scope: AuthorizationScope | None = None
        context: ContextIdentity | None = None
        try:
            if spec.context_required:
                authorized = await self._resource_manager.authorize(
                    AcquisitionRequest(
                        request_id=request.request_id,
                        selector=request.selector,
                        operation=operation,
                        authentication=authentication,
                        destructive=spec.destructive,
                        destructive_intent=request.destructive_intent,
                    )
                )
                if isinstance(authorized, Failure):
                    return authorized
                actor = authorized.value.actor
                context = authorized.value.context
                scope = authorized.value.scope
            else:
                authenticated = await self._resource_manager.authenticate(
                    authentication
                )
                if isinstance(authenticated, Failure):
                    return authenticated
                actor = authenticated.value
        except Exception:
            return _acquisition_failed(request)

        try:
            with contextlib.ExitStack() as stack:
                if scope is not None:
                    stack.enter_context(authorization_scope(scope))
                if extension is not None:
                    result = await extension.handle(
                        request.payload, actor=actor, context=context
                    )
                else:
                    assert host_handler is not None
                    result = await host_handler.handle(
                        HostOperation(operation),
                        request.payload,
                        actor=actor,
                        context=context,
                    )
        except Exception:
            return _handler_failed(request)
        if isinstance(result, (Success, Failure)):
            return result
        return Success(result)


#: The former name, kept for callers that only route engine operations.
TypedEngineOperationHandler = TypedOperationHandler


def _handler_failed(
    request: EngineOperationRequest | HostOperationRequest,
) -> Failure[DaemonInternalError]:
    """Called from an ``except`` block: logs the active exception."""

    logger.exception(
        "operation %s failed (request %s)", request.operation, request.request_id
    )
    return Failure(
        DaemonInternalError(
            code="operation_handler_failed",
            message="the typed operation handler failed",
            details={"request_id": request.request_id},
            recommended_next_action="retry or inspect runtime logs",
        )
    )


def _acquisition_failed(
    request: EngineOperationRequest | HostOperationRequest,
) -> Failure[DaemonInternalError]:
    """Called from an ``except`` block: logs the active exception."""

    logger.exception(
        "operation %s could not acquire its context (request %s)",
        request.operation,
        request.request_id,
    )
    return Failure(
        DaemonInternalError(
            code="operation_acquisition_failed",
            message="the typed operation could not acquire its context",
            details={"request_id": request.request_id},
            recommended_next_action="retry or inspect runtime logs",
        )
    )


def _not_served(request: HostOperationRequest) -> Failure[ProtocolError]:
    return Failure(
        ProtocolError(
            code="operation_unknown",
            message="the requested operation is not registered",
            details={"operation": str(request.operation)},
        )
    )


class LocalEngineClient(EngineClient):
    """Invoke explicit handlers through one ContextResourceManager policy."""

    def __init__(
        self,
        *,
        selector: ContextSelector,
        authentication: object,
        resource_manager: ContextResourceManager,
        coordinator: OperationCoordinator,
        context_free_handler: ContextFreeOperationHandler | None = None,
        request_id_factory: RequestIdFactory | None = None,
    ) -> None:
        self._selector = selector
        self._authentication = authentication
        self._handler = TypedOperationHandler(
            resource_manager,
            coordinator=coordinator,
            context_free_handler=context_free_handler,
        )
        self._request_id_factory = request_id_factory or (lambda: str(uuid4()))

    async def _dispatch(
        self,
        operation: EngineOperation,
        request: EngineRequest,
        confirmation: DestructiveConfirmation | None = None,
    ) -> ClientOutcome:
        envelope_or_error = _build_operation_request(
            selector=self._selector,
            operation=operation,
            payload=request,
            confirmation=confirmation,
            request_id=self._request_id_factory(),
            compatibility_ticket=None,
        )
        if isinstance(envelope_or_error, Failure):
            return envelope_or_error
        return await self._handler.handle(
            envelope_or_error.value,
            authentication=self._authentication,
        )


class DaemonEngineClient(EngineClient):
    """Send typed Context Engine operations through one negotiated daemon protocol."""

    def __init__(
        self,
        *,
        selector: ContextSelector,
        transport: DaemonTransport,
        expected_instance_id: str | None,
        request_id_factory: RequestIdFactory | None = None,
    ) -> None:
        self._selector = selector
        self._transport = transport
        self._expected_instance_id = expected_instance_id
        self._request_id_factory = request_id_factory or (lambda: str(uuid4()))
        self._handshake_result: HandshakeResult | None = None

    @property
    def handshake_result(self) -> HandshakeResult | None:
        return self._handshake_result

    async def handshake(
        self,
    ) -> Success[HandshakeResult] | Failure[RuntimeBoundaryError]:
        request = HandshakeRequest(
            protocol_version=PROTOCOL_VERSION,
            request_id=self._request_id_factory(),
            payload=HandshakePayload(
                client_protocol_min=PROTOCOL_MIN_VERSION,
                client_protocol_max=PROTOCOL_MAX_VERSION,
                expected_instance_id=self._expected_instance_id,
                client_operation_catalog_fingerprint=(operation_catalog_fingerprint()),
            ),
        )
        response_or_error = await self._send(request, safety=None)
        if isinstance(response_or_error, Failure):
            return response_or_error
        response = response_or_error.value
        if isinstance(response, FailureResponse):
            return response.outcome
        result = response.outcome.value
        if not isinstance(result, HandshakeResult):
            return Failure(
                ProtocolError(
                    code="handshake_result_malformed",
                    message="daemon handshake returned an invalid result",
                )
            )
        validation_error = self._validate_handshake(result)
        if validation_error is not None:
            return Failure(validation_error)
        self._handshake_result = result
        return Success(result)

    async def _dispatch(
        self,
        operation: EngineOperation,
        request: EngineRequest,
        confirmation: DestructiveConfirmation | None = None,
    ) -> ClientOutcome:
        if self._handshake_result is None:
            return Failure(
                ProtocolError(
                    code="handshake_required",
                    message="a compatible daemon handshake is required",
                    recommended_next_action="perform an authenticated handshake",
                    retry_posture="safe",
                )
            )
        envelope_or_error = _build_operation_request(
            selector=self._selector,
            operation=operation,
            payload=request,
            confirmation=confirmation,
            request_id=self._request_id_factory(),
            compatibility_ticket=self._handshake_result.compatibility_ticket,
        )
        if isinstance(envelope_or_error, Failure):
            return envelope_or_error
        envelope = envelope_or_error.value
        response_or_error = await self._send(
            envelope,
            safety=effective_operation_spec(
                ENGINE_OPERATION_CATALOG[operation], request
            ).safety,
        )
        if isinstance(response_or_error, Failure):
            return response_or_error
        response = response_or_error.value
        return response.outcome

    async def _send(
        self,
        request: ProtocolRequest,
        *,
        safety: SafetyClass | None,
    ) -> Success[ProtocolResponse] | Failure[RuntimeBoundaryError]:
        return await _send_protocol_request(
            transport=self._transport,
            request=request,
            safety=safety,
        )

    def _validate_handshake(self, result: HandshakeResult) -> ProtocolError | None:
        return _validate_handshake_result(
            result,
            expected_instance_id=self._expected_instance_id,
        )


#: Operation catalogs of released daemons that speak an earlier protocol
#: version, keyed by that version. Such a daemon refuses every request at this
#: client's version, and it issues a ticket only to a client presenting its own
#: catalog, so status and shutdown reach it only by presenting that catalog at
#: its version. The ticket serves nothing but status and shutdown, whose wire
#: shape protocol 3 kept. Protocol 2 is potpie 2.0.1, which pins its engine.
#: Its catalog digest covers type schemas that Python renders differently by
#: minor version, so it has one value per Python it supports.
_LEGACY_CONTROL_CATALOGS: dict[int, tuple[str, ...]] = {
    2: (
        # Python 3.12 and 3.13
        "7265390c883e2004a1615a7cdc39e1f1dc2895feff0ac5f7d04570d0884c2a50",
        # Python 3.14
        "3bdf041b79b8f62765fa344a1409d1d508f8d7bf14c686aa541e6c06186c99db",
    ),
}


class DaemonControlClient:
    """Finite typed client for live daemon handshake and shutdown control.

    :meth:`handshake` establishes full compatibility, which is what readiness
    means for this client. A daemon whose operation catalog differs still
    answers with a ticket scoped to daemon control; the client keeps it, so
    :meth:`status` and :meth:`shutdown` reach a daemon from another build
    while every context operation stays refused. A released daemon on an
    earlier protocol version is reached the same way, at its own version.
    """

    def __init__(
        self,
        *,
        transport: DaemonTransport,
        expected_instance_id: str | None,
        request_id_factory: RequestIdFactory | None = None,
    ) -> None:
        self._transport = transport
        self._expected_instance_id = expected_instance_id
        self._request_id_factory = request_id_factory or (lambda: str(uuid4()))
        self._handshake_result: HandshakeResult | None = None
        self._control_result: HandshakeResult | None = None
        self._control_protocol_version = PROTOCOL_VERSION

    @property
    def handshake_result(self) -> HandshakeResult | None:
        """The fully compatible handshake, if one succeeded."""
        return self._handshake_result

    @property
    def control_result(self) -> HandshakeResult | None:
        """The handshake whose ticket reaches status and shutdown, if any."""
        return self._handshake_result or self._control_result

    @property
    def catalog_compatible(self) -> bool | None:
        """Whether the daemon serves this client's operation catalog.

        ``None`` until a handshake has been answered.
        """
        if self._handshake_result is not None:
            return True
        if self._control_result is not None:
            return False
        return None

    async def handshake(
        self,
    ) -> Success[HandshakeResult] | Failure[RuntimeBoundaryError]:
        exchanged = await self._exchange_handshake()
        if isinstance(exchanged, Failure):
            return exchanged
        result = exchanged.value
        validation_error = _validate_handshake_result(
            result,
            expected_instance_id=self._expected_instance_id,
        )
        if validation_error is not None:
            if (
                _validate_control_handshake_result(
                    result, expected_instance_id=self._expected_instance_id
                )
                is None
            ):
                self._control_result = result
            return Failure(validation_error)
        self._handshake_result = result
        return Success(result)

    async def control_handshake(
        self,
    ) -> Success[HandshakeResult] | Failure[RuntimeBoundaryError]:
        """A handshake good enough for status and shutdown, reusing one held."""

        held = self.control_result
        if held is not None:
            return Success(held)
        exchanged = await self._exchange_handshake()
        if (
            isinstance(exchanged, Failure)
            and exchanged.error.code == "protocol_version_incompatible"
        ):
            exchanged = await self._exchange_legacy_control_handshake(exchanged)
        if isinstance(exchanged, Failure):
            return exchanged
        result = exchanged.value
        validation_error = _validate_control_handshake_result(
            result,
            expected_instance_id=self._expected_instance_id,
            protocol_version=self._control_protocol_version,
        )
        if validation_error is not None:
            return Failure(validation_error)
        if (
            _validate_handshake_result(
                result, expected_instance_id=self._expected_instance_id
            )
            is None
        ):
            self._handshake_result = result
        else:
            self._control_result = result
        return Success(result)

    async def _exchange_legacy_control_handshake(
        self, refusal: Failure[RuntimeBoundaryError]
    ) -> Success[HandshakeResult] | Failure[RuntimeBoundaryError]:
        """Handshake at a released daemon's earlier protocol, for control only."""

        details = refusal.error.details or {}
        version = details.get("supported_max")
        for fingerprint in _LEGACY_CONTROL_CATALOGS.get(version, ()):
            exchanged = await self._exchange_handshake(
                protocol_version=version, catalog_fingerprint=fingerprint
            )
            if isinstance(exchanged, Success):
                self._control_protocol_version = version
                return exchanged
        return refusal

    async def _exchange_handshake(
        self,
        *,
        protocol_version: int = PROTOCOL_VERSION,
        catalog_fingerprint: str | None = None,
    ) -> Success[HandshakeResult] | Failure[RuntimeBoundaryError]:
        request = HandshakeRequest(
            protocol_version=protocol_version,
            request_id=self._request_id_factory(),
            payload=HandshakePayload(
                client_protocol_min=min(protocol_version, PROTOCOL_MIN_VERSION),
                client_protocol_max=PROTOCOL_MAX_VERSION,
                expected_instance_id=self._expected_instance_id,
                client_operation_catalog_fingerprint=(
                    catalog_fingerprint or operation_catalog_fingerprint()
                ),
            ),
        )
        response_or_error = await _send_protocol_request(
            transport=self._transport,
            request=request,
            safety=None,
        )
        if isinstance(response_or_error, Failure):
            return response_or_error
        response = response_or_error.value
        if isinstance(response, FailureResponse):
            return response.outcome
        result = response.outcome.value
        if not isinstance(result, HandshakeResult):
            return Failure(
                ProtocolError(
                    code="handshake_result_malformed",
                    message="daemon handshake returned an invalid result",
                )
            )
        return Success(result)

    async def shutdown(
        self, *, reason: str = "client_requested"
    ) -> Success[ShutdownResult] | Failure[RuntimeBoundaryError]:
        handshake = self.control_result
        if handshake is None:
            return Failure(
                ProtocolError(
                    code="handshake_required",
                    message="a compatible daemon handshake is required",
                    recommended_next_action="perform an authenticated handshake",
                    retry_posture="safe",
                )
            )
        request = ShutdownRequest(
            protocol_version=self._control_protocol_version,
            request_id=self._request_id_factory(),
            payload=ShutdownPayload(reason=reason),
            compatibility_ticket=handshake.compatibility_ticket,
        )
        response_or_error = await _send_protocol_request(
            transport=self._transport,
            request=request,
            safety=SafetyClass.DAEMON_LIFECYCLE_CONTROL,
        )
        if isinstance(response_or_error, Failure):
            return response_or_error
        response = response_or_error.value
        if isinstance(response, FailureResponse):
            return response.outcome
        result = response.outcome.value
        if not isinstance(result, ShutdownResult):
            return Failure(
                ProtocolError(
                    code="shutdown_result_malformed",
                    message="daemon shutdown returned an invalid result",
                )
            )
        return Success(result)

    async def status(
        self,
    ) -> Success[DaemonStatusResult] | Failure[RuntimeBoundaryError]:
        handshake = self.control_result
        if handshake is None:
            return Failure(
                ProtocolError(
                    code="handshake_required",
                    message="a compatible daemon handshake is required",
                    recommended_next_action="perform an authenticated handshake",
                    retry_posture="safe",
                )
            )
        request = DaemonStatusRequest(
            protocol_version=self._control_protocol_version,
            request_id=self._request_id_factory(),
            payload=DaemonStatusPayload(),
            compatibility_ticket=handshake.compatibility_ticket,
        )
        response_or_error = await _send_protocol_request(
            transport=self._transport,
            request=request,
            safety=SafetyClass.DAEMON_LIFECYCLE_CONTROL,
        )
        if isinstance(response_or_error, Failure):
            return response_or_error
        response = response_or_error.value
        if isinstance(response, FailureResponse):
            return response.outcome
        result = response.outcome.value
        if not isinstance(result, DaemonStatusResult):
            return Failure(
                ProtocolError(
                    code="daemon_status_result_malformed",
                    message="daemon status returned an invalid result",
                )
            )
        return Success(result)


def _build_operation_request(
    *,
    selector: ContextSelector,
    operation: EngineOperation,
    payload: EngineRequest,
    confirmation: DestructiveConfirmation | None,
    request_id: str,
    compatibility_ticket: str | None,
) -> Success[EngineOperationRequest] | Failure[ProtocolError]:
    spec = ENGINE_OPERATION_CATALOG[operation]
    if type(payload) is not spec.request_type:
        return Failure(
            ProtocolError(
                code="operation_payload_mismatch",
                message="operation payload does not match the operation catalog",
                details={
                    "operation": operation.value,
                    "expected_payload": spec.request_type.__name__,
                    "received_payload": type(payload).__name__,
                },
            )
        )
    spec = effective_operation_spec(spec, payload)
    if confirmation is not None and not spec.destructive:
        return Failure(
            ProtocolError(
                code="destructive_confirmation_unexpected",
                message="destructive confirmation is not valid for this operation",
                details={"operation": operation.value},
            )
        )
    intent = None
    if confirmation is not None:
        intent = DestructiveIntent(
            confirmed=confirmation.confirmed,
            operation=operation.value,
            selector=selector,
            request_id=request_id,
        )
    return Success(
        EngineOperationRequest(
            protocol_version=PROTOCOL_VERSION,
            request_id=request_id,
            operation=operation,
            selector=selector,
            payload=payload,
            destructive_intent=intent,
            compatibility_ticket=compatibility_ticket,
        )
    )


def _outcome_may_be_unknown(safety: SafetyClass | None, *, dispatched: bool) -> bool:
    return dispatched and safety in {
        SafetyClass.EXCLUSIVE_CONTEXT_MUTATION,
        SafetyClass.EXCLUSIVE_RESOURCE_MUTATION,
        SafetyClass.DAEMON_LIFECYCLE_CONTROL,
    }


async def _send_protocol_request(
    *,
    transport: DaemonTransport,
    request: ProtocolRequest,
    safety: SafetyClass | None,
) -> Success[ProtocolResponse] | Failure[RuntimeBoundaryError]:
    try:
        response = await transport.send(request)
    except TransportFailure as exc:
        if exc.code == REQUEST_TOO_LARGE and not exc.dispatched:
            return Failure(
                ProtocolTransportError(
                    code=exc.code,
                    message="The encoded resource import exceeds the HTTP request limit.",
                    details={"dispatched": False, "outcome_unknown": False},
                    recommended_next_action="Split the source into smaller documents and retry.",
                    retry_posture="safe",
                )
            )
        outcome_unknown = _outcome_may_be_unknown(safety, dispatched=exc.dispatched)
        return Failure(
            ProtocolTransportError(
                code=exc.code,
                message="the daemon transport failed",
                details={
                    "dispatched": exc.dispatched,
                    "outcome_unknown": outcome_unknown,
                },
                recommended_next_action=(
                    "inspect operation state before retrying"
                    if outcome_unknown
                    else "retry after daemon readiness is restored"
                ),
                retry_posture="unknown" if outcome_unknown else "safe",
            )
        )
    except Exception:
        logger.exception("daemon transport failed for request %s", request.request_id)
        outcome_unknown = _outcome_may_be_unknown(safety, dispatched=True)
        return Failure(
            ProtocolTransportError(
                code="transport_defect",
                message="the daemon transport failed unexpectedly",
                details={
                    "dispatched": "unknown",
                    "outcome_unknown": outcome_unknown,
                },
                recommended_next_action=(
                    "inspect operation state and daemon client logs before retrying"
                    if outcome_unknown
                    else "inspect daemon client logs"
                ),
                retry_posture="unknown" if outcome_unknown else "safe",
            )
        )
    if not isinstance(response, (SuccessResponse, FailureResponse)):
        return Failure(
            ProtocolError(
                code="response_envelope_malformed",
                message="daemon returned an invalid response envelope",
            )
        )
    validation_error = response_validation_error(request, response)
    if validation_error is not None:
        return Failure(validation_error)
    return Success(response)


def _validate_handshake_result(
    result: HandshakeResult,
    *,
    expected_instance_id: str | None,
) -> ProtocolError | None:
    """Full compatibility: readiness for every operation in this catalog."""

    identity_error = _validate_handshake_identity(
        result, expected_instance_id=expected_instance_id
    )
    if identity_error is not None:
        return identity_error
    if result.operation_catalog_fingerprint != operation_catalog_fingerprint():
        return ProtocolError(
            code="operation_catalog_mismatch",
            message="daemon and client operation catalogs do not match",
            recommended_next_action="restart with a compatible Potpie version",
        )
    if not result.compatibility_ticket:
        return ProtocolError(
            code="compatibility_ticket_missing",
            message="daemon handshake did not return a compatibility ticket",
            recommended_next_action="restart with a compatible Potpie version",
        )
    missing = sorted(set(operation_capabilities()) - set(result.capabilities))
    if missing:
        return ProtocolError(
            code="daemon_capability_missing",
            message="daemon does not support the required operation catalog",
            details={"missing_capabilities": tuple(missing)},
            recommended_next_action="install compatible Potpie versions",
        )
    return None


def _validate_control_handshake_result(
    result: HandshakeResult,
    *,
    expected_instance_id: str | None,
    protocol_version: int = PROTOCOL_VERSION,
) -> ProtocolError | None:
    """Enough for daemon status and shutdown, whatever the catalog.

    Those operations' wire semantics follow the protocol version, so a daemon
    whose catalog differs still answers them under a control-scoped ticket.
    """

    identity_error = _validate_handshake_identity(
        result,
        expected_instance_id=expected_instance_id,
        protocol_version=protocol_version,
    )
    if identity_error is not None:
        return identity_error
    if not result.compatibility_ticket:
        return ProtocolError(
            code="compatibility_ticket_missing",
            message="daemon handshake did not return a compatibility ticket",
            recommended_next_action="restart with a compatible Potpie version",
        )
    required = {DaemonControlOperation.HANDSHAKE.value} | {
        operation.value for operation in CONTROL_TICKET_OPERATIONS
    }
    missing = sorted(required - set(result.capabilities))
    if missing:
        return ProtocolError(
            code="daemon_capability_missing",
            message="daemon does not support daemon status and shutdown",
            details={"missing_capabilities": tuple(missing)},
            recommended_next_action="install compatible Potpie versions",
        )
    return None


def _validate_handshake_identity(
    result: HandshakeResult,
    *,
    expected_instance_id: str | None,
    protocol_version: int = PROTOCOL_VERSION,
) -> ProtocolError | None:
    if expected_instance_id is not None and result.instance_id != expected_instance_id:
        return ProtocolError(
            code="daemon_instance_mismatch",
            message="daemon instance identity does not match discovery",
            recommended_next_action="refresh discovery and reconnect",
        )
    if not result.ready:
        return ProtocolError(
            code="daemon_not_ready",
            message="daemon handshake did not report ready state",
            details={"lifecycle_state": result.lifecycle_state},
            recommended_next_action="wait for daemon readiness",
            retry_posture="safe",
        )
    if not result.protocol_min <= protocol_version <= result.protocol_max:
        return ProtocolError(
            code="protocol_version_incompatible",
            message="daemon and client protocol versions are incompatible",
            details={
                "client_version": protocol_version,
                "daemon_min": result.protocol_min,
                "daemon_max": result.protocol_max,
            },
            recommended_next_action="install compatible Potpie versions",
        )
    return None


__all__ = [
    "ClientOutcome",
    "DaemonControlClient",
    "DaemonEngineClient",
    "DaemonTransport",
    "DestructiveConfirmation",
    "EngineClient",
    "LocalEngineClient",
    "RequestIdFactory",
    "TypedEngineOperationHandler",
    "TypedOperationHandler",
]
