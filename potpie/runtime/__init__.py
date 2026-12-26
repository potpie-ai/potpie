"""Potpie-owned runtime composition and resource-management boundaries.

Every name below loads from its module on first use. Importing this package
runs none of them, so a caller that needs one submodule, such as
``potpie.runtime.protocol``, does not pay for the operation catalog, the
protocol codec, or the resource manager.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from potpie.runtime.clients import (
        ClientOutcome,
        DaemonControlClient,
        DaemonEngineClient,
        DaemonTransport,
        DestructiveConfirmation,
        EngineClient,
        LocalEngineClient,
        TypedEngineOperationHandler,
        TypedOperationHandler,
    )
    from potpie.runtime.codec import (
        decode_request,
        decode_response,
        encode_request,
        encode_response,
    )
    from potpie.runtime.coordinator import (
        ConflictKey,
        OperationCoordinator,
    )
    from potpie.runtime.operations import (
        DAEMON_CONTROL_SAFETY,
        ENGINE_OPERATION_CATALOG,
        DaemonControlOperation,
        EngineOperation,
        OperationSpec,
        SafetyClass,
        operation_capabilities,
        operation_catalog_fingerprint,
    )
    from potpie.runtime.protocol import (
        PROTOCOL_MAX_VERSION,
        PROTOCOL_MIN_VERSION,
        PROTOCOL_VERSION,
        DaemonBuild,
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
    )
    from potpie.runtime.resource_manager import (
        AcquisitionRequest,
        AuthenticatedActor,
        AuthenticationError,
        AuthorizationError,
        AuthorizationScope,
        AuthorizedContextLease,
        CompositionFingerprint,
        ContextResourceManager,
        ContextSelector,
        DestructiveIntent,
        HostResource,
        LeaseOwnership,
        ResourceComposition,
        ResourceLifecycleError,
        SelectionError,
    )

#: Public name -> the module that defines it.
_EXPORTS: dict[str, str] = {
    "ClientOutcome": "potpie.runtime.clients",
    "DaemonControlClient": "potpie.runtime.clients",
    "DaemonEngineClient": "potpie.runtime.clients",
    "DaemonTransport": "potpie.runtime.clients",
    "DestructiveConfirmation": "potpie.runtime.clients",
    "EngineClient": "potpie.runtime.clients",
    "LocalEngineClient": "potpie.runtime.clients",
    "TypedEngineOperationHandler": "potpie.runtime.clients",
    "TypedOperationHandler": "potpie.runtime.clients",
    "decode_request": "potpie.runtime.codec",
    "decode_response": "potpie.runtime.codec",
    "encode_request": "potpie.runtime.codec",
    "encode_response": "potpie.runtime.codec",
    "ConflictKey": "potpie.runtime.coordinator",
    "OperationCoordinator": "potpie.runtime.coordinator",
    "DAEMON_CONTROL_SAFETY": "potpie.runtime.operations",
    "ENGINE_OPERATION_CATALOG": "potpie.runtime.operations",
    "DaemonControlOperation": "potpie.runtime.operations",
    "EngineOperation": "potpie.runtime.operations",
    "OperationSpec": "potpie.runtime.operations",
    "SafetyClass": "potpie.runtime.operations",
    "operation_capabilities": "potpie.runtime.operations",
    "operation_catalog_fingerprint": "potpie.runtime.operations",
    "PROTOCOL_MAX_VERSION": "potpie.runtime.protocol",
    "PROTOCOL_MIN_VERSION": "potpie.runtime.protocol",
    "PROTOCOL_VERSION": "potpie.runtime.protocol",
    "DaemonBuild": "potpie.runtime.protocol",
    "DaemonInternalError": "potpie.runtime.protocol",
    "DaemonStatusPayload": "potpie.runtime.protocol",
    "DaemonStatusRequest": "potpie.runtime.protocol",
    "DaemonStatusResult": "potpie.runtime.protocol",
    "EngineOperationRequest": "potpie.runtime.protocol",
    "FailureResponse": "potpie.runtime.protocol",
    "HandshakePayload": "potpie.runtime.protocol",
    "HandshakeRequest": "potpie.runtime.protocol",
    "HandshakeResult": "potpie.runtime.protocol",
    "HostOperationRequest": "potpie.runtime.protocol",
    "ProtocolError": "potpie.runtime.protocol",
    "ProtocolRequest": "potpie.runtime.protocol",
    "ProtocolResponse": "potpie.runtime.protocol",
    "ProtocolTransportError": "potpie.runtime.protocol",
    "RuntimeBoundaryError": "potpie.runtime.protocol",
    "ShutdownPayload": "potpie.runtime.protocol",
    "ShutdownRequest": "potpie.runtime.protocol",
    "ShutdownResult": "potpie.runtime.protocol",
    "SuccessResponse": "potpie.runtime.protocol",
    "TransportFailure": "potpie.runtime.protocol",
    "AcquisitionRequest": "potpie.runtime.resource_manager",
    "AuthenticatedActor": "potpie.runtime.resource_manager",
    "AuthenticationError": "potpie.runtime.resource_manager",
    "AuthorizationError": "potpie.runtime.resource_manager",
    "AuthorizationScope": "potpie.runtime.resource_manager",
    "AuthorizedContextLease": "potpie.runtime.resource_manager",
    "CompositionFingerprint": "potpie.runtime.resource_manager",
    "ContextResourceManager": "potpie.runtime.resource_manager",
    "ContextSelector": "potpie.runtime.resource_manager",
    "DestructiveIntent": "potpie.runtime.resource_manager",
    "HostResource": "potpie.runtime.resource_manager",
    "LeaseOwnership": "potpie.runtime.resource_manager",
    "ResourceComposition": "potpie.runtime.resource_manager",
    "ResourceLifecycleError": "potpie.runtime.resource_manager",
    "SelectionError": "potpie.runtime.resource_manager",
}


def __getattr__(name: str) -> object:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})


__all__ = [
    "DAEMON_CONTROL_SAFETY",
    "ENGINE_OPERATION_CATALOG",
    "PROTOCOL_MAX_VERSION",
    "PROTOCOL_MIN_VERSION",
    "PROTOCOL_VERSION",
    "AcquisitionRequest",
    "AuthenticatedActor",
    "AuthenticationError",
    "AuthorizationError",
    "AuthorizationScope",
    "AuthorizedContextLease",
    "CompositionFingerprint",
    "ConflictKey",
    "ClientOutcome",
    "DaemonControlOperation",
    "DaemonControlClient",
    "DaemonBuild",
    "DaemonEngineClient",
    "DaemonInternalError",
    "DaemonStatusPayload",
    "DaemonStatusRequest",
    "DaemonStatusResult",
    "DaemonTransport",
    "DestructiveConfirmation",
    "ContextResourceManager",
    "ContextSelector",
    "DestructiveIntent",
    "EngineClient",
    "EngineOperation",
    "EngineOperationRequest",
    "FailureResponse",
    "HandshakePayload",
    "HandshakeRequest",
    "HandshakeResult",
    "HostOperationRequest",
    "HostResource",
    "LeaseOwnership",
    "LocalEngineClient",
    "OperationSpec",
    "OperationCoordinator",
    "ProtocolError",
    "ProtocolRequest",
    "ProtocolResponse",
    "ProtocolTransportError",
    "ResourceComposition",
    "ResourceLifecycleError",
    "RuntimeBoundaryError",
    "SafetyClass",
    "SelectionError",
    "ShutdownPayload",
    "ShutdownRequest",
    "ShutdownResult",
    "SuccessResponse",
    "TransportFailure",
    "TypedEngineOperationHandler",
    "TypedOperationHandler",
    "decode_request",
    "decode_response",
    "encode_request",
    "encode_response",
    "operation_capabilities",
    "operation_catalog_fingerprint",
]
