"""The operations and types of protocol 3.

``sdk/python/generate.py`` writes this file from ``potpie schema``. Do not edit it.
"""

# ruff: noqa: E501
# fmt: off

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, TypedDict

from potpie_sdk._outcome import Outcome

# These change nothing, so a caller can safely repeat them (PRO-14).
READS = frozenset(
    {
        "catalog",
        "commit_show",
        "commit_status",
        "commits",
        "data_plane_status",
        "describe",
        "graph_slice",
        "history",
        "host.grant_list",
        "host.pot_list",
        "host.pot_status",
        "host.source_list",
        "host.whoami",
        "inbox_list",
        "inbox_show",
        "inspect",
        "journal_status",
        "neighborhood",
        "processing_status",
        "quality",
        "read",
        "resolve",
        "resource_get",
        "resource_index_status",
        "resource_list",
        "resource_status",
        "search",
        "search_entities",
        "verify_commit",
    }
)


class _Actor(TypedDict):
    user_id: str
    surface: Literal["cli", "mcp", "http", "webhook", "system"]


class Actor(_Actor, total=False):
    client_name: str | None
    auth_method: Literal["api_key", "session", "webhook_signature", "system"]


class _AgentEnvelope(TypedDict):
    pot_id: str
    intent: str
    items: list[EvidenceItem]
    coverage: list[CoverageReport]


class AgentEnvelope(_AgentEnvelope, total=False):
    unsupported_includes: list[UnsupportedInclude]
    overall_confidence: str
    as_of: str | None
    metadata: dict[str, Any]


class _Chunk(TypedDict):
    resource_id: str
    doc: str
    section: str
    seq: int
    text: str
    chars: int
    revision: int


class Chunk(_Chunk, total=False):
    source_ref: str | None
    page: int | None
    offset: int | None


class _ChunkRef(TypedDict):
    seq: int
    label: str


class ChunkRef(_ChunkRef, total=False):
    page: int | None
    offset: int | None


class ClaimClosureResolution(TypedDict):
    target: ClaimTarget
    before: ClaimInterval
    after: ClaimInterval


class ClaimInterval(TypedDict):
    valid_at: str | None
    invalid_at: str | None
    valid_until: str | None


class ClaimTarget(TypedDict):
    claim_key: str | None
    record_id: str


class _CoverageReport(TypedDict):
    include: str
    status: str


class CoverageReport(_CoverageReport, total=False):
    candidate_pool: int
    graph_view: str | None
    best_relevance: float | None


class _DataPlaneStatus(TypedDict):
    pot_id: str
    backend_profile: str
    backend_ready: bool


class DataPlaneStatus(_DataPlaneStatus, total=False):
    reader_backed_includes: list[str]
    counts: dict[str, int]
    freshness: dict[str, Any]
    quality: dict[str, Any]
    match_mode: str
    detail: str | None


class DescribeResult(TypedDict, total=False):
    document: dict[str, Any]


class _DocumentManifest(TypedDict):
    pot_id: str
    doc: str
    revision: int
    source_ref: str | None
    source_kind: str | None


class DocumentManifest(_DocumentManifest, total=False):
    sections: list[SectionManifest]
    sections_added: list[str]
    sections_kept: list[str]
    sections_removed: list[str]
    warnings: list[str]
    pending_review_refs: list[str]
    pending_review_sections: list[str]
    pending_review_reason: str | None


class _DrainReport(TypedDict):
    profile: str


class DrainReport(_DrainReport, total=False):
    embedded: int
    remaining: int
    batches: int
    elapsed_ms: int
    detail: str | None
    processed: int


class _EventReceipt(TypedDict):
    event_id: str
    status: Literal["queued", "processing", "done", "error"]


class EventReceipt(_EventReceipt, total=False):
    terminal_event: IngestionEvent | None
    error: str | None
    duplicate: bool
    job_id: str | None
    mutation_id: str | None
    reconciliation: Any | None
    extras: dict[str, Any] | None


class _EvidenceItem(TypedDict):
    include: str
    candidate_key: str
    score: float
    payload: dict[str, Any]
    coverage_status: str


class EvidenceItem(_EvidenceItem, total=False):
    breakdown: dict[str, float]


class _ExecutionMetadata(TypedDict):
    pot_id: str
    applied_at: str
    version_before: int
    version_after: int
    batch_fingerprint: str


class ExecutionMetadata(_ExecutionMetadata, total=False):
    request_fingerprint: str | None
    affected_claim_record_ids: list[str]
    schema_version: int
    fingerprint_version: int


class _ExportSnapshotResult(TypedDict):
    pot_id: str
    location: str


class ExportSnapshotResult(_ExportSnapshotResult, total=False):
    format_version: str
    entity_count: int
    claim_count: int
    metadata: dict[str, Any]
    payload: dict[str, Any] | None


class GrantListResult(TypedDict, total=False):
    grants: list[PotGrantInfo]


class GrantRevokeResult(TypedDict, total=False):
    pot_id: str
    actor_id: str
    revoked: bool


class _GraphCatalogResult(TypedDict):
    graph_contract_version: str
    ontology_version: str
    commands: list[str]
    truth_classes: list[str]
    mutation_operations: list[str]
    review_required_operations: list[str]
    deferred_operations: list[str]
    views: list[dict[str, Any]]
    entity_types: list[dict[str, Any]]
    predicates: list[dict[str, Any]]


class GraphCatalogResult(_GraphCatalogResult, total=False):
    match_mode: str
    source_authorities: list[str]
    extensions: dict[str, str]


class _GraphEdge(TypedDict):
    predicate: str
    from_key: str
    to_key: str


class GraphEdge(_GraphEdge, total=False):
    properties: dict[str, Any]


class _GraphEntityCandidate(TypedDict):
    key: str
    labels: list[str]


class GraphEntityCandidate(_GraphEntityCandidate, total=False):
    name: str | None
    summary: str | None
    description: str | None
    score: float
    supporting_claims: list[dict[str, Any]]


class _GraphEntitySearchResult(TypedDict):
    entities: list[GraphEntityCandidate]
    match_mode: str
    graph_contract_version: str
    ontology_version: str


class GraphEntitySearchResult(_GraphEntitySearchResult, total=False):
    subgraph_versions: dict[str, int]
    match_status: str
    more_results_available: bool
    matching_repositories: list[str]


class _GraphHistoryEntry(TypedDict):
    kind: str
    id: str


class GraphHistoryEntry(_GraphHistoryEntry, total=False):
    status: str | None
    occurred_at: str | None
    plan_id: str | None
    mutation_id: str | None
    claim_key: str | None
    entity_keys: list[str]
    subgraph: str | None
    truth: str | None
    source_refs: list[str]
    evidence: list[dict[str, Any]]
    summary: str | None
    detail: str | None
    payload: dict[str, Any]


class _GraphHistoryResult(TypedDict):
    ok: bool
    pot_id: str
    filters: dict[str, Any]


class GraphHistoryResult(_GraphHistoryResult, total=False):
    entries: list[GraphHistoryEntry]
    warnings: list[str]
    unsupported: list[dict[str, Any]]
    detail: str | None
    recommended_next_action: str | None
    subgraph_versions: dict[str, int]
    next_until: str | None
    next_until_plan_id: str | None
    graph_contract_version: str
    ontology_version: str


class _GraphInboxItem(TypedDict):
    item_id: str
    pot_id: str
    status: str
    summary: str


class GraphInboxItem(_GraphInboxItem, total=False):
    details: str | None
    evidence: list[str]
    source_refs: list[str]
    suspected_subgraphs: list[str]
    created_by: dict[str, Any]
    created_at: str
    claimed_by: str | None
    claimed_at: str | None
    claim_expires_at: str | None
    closed_by: str | None
    closed_at: str | None
    linked_plan_id: str | None
    linked_mutation_id: str | None
    rejection_reason: str | None


class _GraphInboxResult(TypedDict):
    ok: bool
    pot_id: str
    action: str


class GraphInboxResult(_GraphInboxResult, total=False):
    item: GraphInboxItem | None
    items: list[GraphInboxItem]
    filters: dict[str, Any]
    warnings: list[str]
    detail: str | None
    recommended_next_action: str | None
    graph_contract_version: str
    ontology_version: str


class _GraphIngestionVerificationResult(TypedDict):
    ok: bool
    status: str
    plan_id: str
    pot_id: str


class GraphIngestionVerificationResult(_GraphIngestionVerificationResult, total=False):
    claim_keys: list[str]
    readback_claim_keys: list[str]
    missing_claim_keys: list[str]
    readback_count: int
    content_readback: dict[str, Any]
    quality_status: str | None
    quality_counts: dict[str, int]
    quality_delta: dict[str, int]
    quality_regressions: dict[str, dict[str, int]]
    checked_reports: list[str]
    warnings: list[str]
    unsupported: list[dict[str, Any]]
    detail: str | None
    recommended_next_action: str | None
    subgraph_versions: dict[str, int]
    state: str
    outcome: str
    checked_revision: int | None
    verified_at: str | None


class GraphJournalResult(TypedDict, total=False):
    document: dict[str, Any]


class _GraphMutationApproval(TypedDict):
    approved_by: str
    approved_at: str


class GraphMutationApproval(_GraphMutationApproval, total=False):
    reason: str | None


class _GraphMutationCommitResult(TypedDict):
    ok: bool
    plan_id: str
    status: str
    risk: str
    pot_id: str


class GraphMutationCommitResult(_GraphMutationCommitResult, total=False):
    mutation_id: str | None
    applied_at: str | None
    expected_subgraph_versions: dict[str, int]
    current_subgraph_versions: dict[str, int]
    new_subgraph_versions: dict[str, int]
    diff: GraphMutationDiff
    claim_keys: list[str]
    approval: GraphMutationApproval | None
    verification: GraphIngestionVerificationResult | None
    detail: str | None
    recommended_next_action: str | None
    graph_contract_version: str
    ontology_version: str
    execution: ExecutionMetadata | None
    verification_state: str


class GraphMutationDiff(TypedDict, total=False):
    entity_upserts: int
    edge_upserts: int
    edge_deletes: int
    invalidations: int
    claim_keys: list[str]
    retracted_claim_keys: list[str]
    claim_closures: list[ClaimClosureResolution]


class _GraphMutationProposal(TypedDict):
    ok: bool
    plan_id: str
    status: str
    risk: str
    pot_id: str
    auto_applicable: bool
    expires_at: str
    expected_subgraph_versions: dict[str, int]
    current_subgraph_versions: dict[str, int]
    diff: GraphMutationDiff


class GraphMutationProposal(_GraphMutationProposal, total=False):
    warnings: list[str]
    issues: list[dict[str, Any]]
    rejected_operations: list[dict[str, Any]]
    review_required_operations: list[dict[str, Any]]
    claim_keys: list[str]
    recommended_next_action: str | None
    detail: str | None
    graph_contract_version: str
    ontology_version: str
    approval: GraphMutationApproval | None


class _GraphNode(TypedDict):
    key: str


class GraphNode(_GraphNode, total=False):
    labels: list[str]
    properties: dict[str, Any]


class _GraphNudgeResult(TypedDict):
    ok: bool
    silent: bool
    event: str
    pot_id: str


class GraphNudgeResult(_GraphNudgeResult, total=False):
    inject_context: str | None
    instruction: str | None
    injected_keys: list[str]
    views_read: list[str]
    detail: str | None
    graph_contract_version: str
    ontology_version: str


class _GraphQualityFinding(TypedDict):
    finding_id: str
    kind: str
    severity: str
    summary: str


class GraphQualityFinding(_GraphQualityFinding, total=False):
    entity_keys: list[str]
    claim_keys: list[str]
    predicates: list[str]
    subgraph: str | None
    source_refs: list[str]
    evidence: list[dict[str, Any]]
    detail: str | None
    suggested_action: dict[str, Any]
    payload: dict[str, Any]


class _GraphQualityResult(TypedDict):
    ok: bool
    pot_id: str
    report: str
    status: str


class GraphQualityResult(_GraphQualityResult, total=False):
    findings: list[GraphQualityFinding]
    metrics: dict[str, Any]
    filters: dict[str, Any]
    warnings: list[str]
    unsupported: list[dict[str, Any]]
    detail: str | None
    recommended_next_action: str | None
    subgraph_versions: dict[str, int]
    graph_contract_version: str
    ontology_version: str


class _GraphReadResult(TypedDict):
    view: str
    subgraph: str


class GraphReadResult(_GraphReadResult, total=False):
    ok: bool
    status: str | None
    message: str | None
    items: list[dict[str, Any]]
    coverage: list[dict[str, Any]]
    freshness: dict[str, Any]
    quality: dict[str, Any]
    source_refs: list[str]
    match_mode: str
    backed: bool
    read_shape: str
    inline_relations: list[str]
    inline_relation_count: int
    graph_contract_version: str
    ontology_version: str
    subgraph_versions: dict[str, int]
    unsupported: list[dict[str, Any]]
    warnings: list[str]
    as_of: str | None
    detail: str
    relations: str
    effective_request: dict[str, Any]
    fallback_context: dict[str, Any]
    output_budget: dict[str, Any]


class _GraphSlice(TypedDict):
    pot_id: str


class GraphSlice(_GraphSlice, total=False):
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    truncated: bool


class _IndexReport(TypedDict):
    doc: str
    profile: str


class IndexReport(_IndexReport, total=False):
    sections: int
    chunks: int
    windows: int
    pending_embeddings: int
    removed_chunks: int
    detail: str | None


class _IngestionEvent(TypedDict):
    event_id: str
    pot_id: str
    ingestion_kind: str
    source_channel: str
    source_system: str
    event_type: str
    action: str
    source_id: str
    dedup_key: str | None
    status: Literal["queued", "processing", "done", "error"]
    stage: Literal["accepted", "planning", "planned", "executing", "completed", "failed"] | None
    submitted_at: str
    started_at: str | None
    completed_at: str | None
    error: str | None
    payload: dict[str, Any]


class IngestionEvent(_IngestionEvent, total=False):
    metadata: dict[str, Any]
    step_total: int
    step_done: int
    step_error: int
    provider: str
    provider_host: str
    repo_name: str
    source_event_id: str | None
    job_id: str | None
    correlation_id: str | None
    idempotency_key: str | None
    occurred_at: str | None
    raw_status: str | None
    actor: Actor | None


class _PotAggregateStatus(TypedDict):
    active_pot: PotInfo | None


class PotAggregateStatus(_PotAggregateStatus, total=False):
    pot_count: int
    sources: list[SourceInfo]
    backend_ready: bool
    detail: str | None
    metadata: dict[str, Any]


class PotCounts(TypedDict, total=False):
    source_count: int | None
    counts: dict[str, int]


class PotGrantInfo(TypedDict, total=False):
    pot_id: str
    actor_id: str
    role: str


class _PotInfo(TypedDict):
    pot_id: str
    name: str


class PotInfo(_PotInfo, total=False):
    active: bool
    archived: bool
    created_at: str | None
    created: bool | None


class PotListResult(TypedDict, total=False):
    pots: list[PotInfo]
    active_pot_id: str | None
    repo_default_pot_id: str | None
    status: dict[str, PotCounts]


class _RecordReceipt(TypedDict):
    pot_id: str
    record_type: str
    accepted: bool


class RecordReceipt(_RecordReceipt, total=False):
    record_id: str | None
    status: str
    mutations_applied: int
    detail: str | None
    metadata: dict[str, Any]


class _RepairFinding(TypedDict):
    target: str
    count: int


class RepairFinding(_RepairFinding, total=False):
    samples: list[str]
    detail: str
    recommended_next_action: str | None


class _RepairReport(TypedDict):
    pot_id: str
    targets: list[str]


class RepairReport(_RepairReport, total=False):
    repaired: dict[str, int]
    detail: str | None
    findings: list[RepairFinding]
    ok: bool
    status: str


class RepoDefaultClearResult(TypedDict, total=False):
    repo: str
    cleared: bool


class RepoDefaultResult(TypedDict, total=False):
    repo: str
    pot_id: str | None


class _ResetContextResult(TypedDict):
    context_id: str
    reset: bool


class ResetContextResult(_ResetContextResult, total=False):
    resources_purged: bool | None
    mutation_id: str | None
    execution: ExecutionMetadata | None
    resources_status: str
    detail: str | None


class ResourceBatchResult(TypedDict):
    chunks: list[Chunk]
    outcomes: list[ResourceReadOutcome]
    status: str


class _ResourceDeleteResult(TypedDict):
    removed: bool


class ResourceDeleteResult(_ResourceDeleteResult, total=False):
    graph: SemanticMutationResult | None
    review_required_claim_keys: list[str]
    review_marker_errors: list[str]


class _ResourceImportResult(TypedDict):
    manifest: DocumentManifest


class ResourceImportResult(_ResourceImportResult, total=False):
    graph: SemanticMutationResult | None
    missing_claim_keys: list[str]
    scope_claim_count: int | None
    index: IndexReport | None
    review_required_claim_keys: list[str]
    review_marker_errors: list[str]


class ResourceIndexRebuildResult(TypedDict, total=False):
    reports: list[IndexReport]


class _ResourceIndexStatus(TypedDict):
    profile: str
    ready: bool


class ResourceIndexStatus(_ResourceIndexStatus, total=False):
    capabilities: list[str]
    match_mode: str
    documents: int
    chunks: int
    windows: int
    pending_embeddings: int
    embedder: str | None
    dimensions: int | None
    location: str | None
    replica: str | None
    shared_store: bool
    detail: str | None


class _ResourceListResult(TypedDict):
    doc: str


class ResourceListResult(_ResourceListResult, total=False):
    sections: list[SectionManifest]


class _ResourceReadOutcome(TypedDict):
    resource_id: str
    status: str


class ResourceReadOutcome(_ResourceReadOutcome, total=False):
    chunk_ids: list[str]
    errors: list[dict[str, Any]]


class _ResourceStoreStatus(TypedDict):
    kind: str
    ready: bool


class ResourceStoreStatus(_ResourceStoreStatus, total=False):
    location: str | None
    documents: int | None
    detail: str | None


class _SectionManifest(TypedDict):
    slug: str
    title: str
    summary: str
    ordinal: int
    content_hash: str


class SectionManifest(_SectionManifest, total=False):
    chunks: list[ChunkRef]
    summary_pending: bool
    revision: int | None


class _SemanticMutationResult(TypedDict):
    ok: bool
    status: str
    risk: str
    pot_id: str


class SemanticMutationResult(_SemanticMutationResult, total=False):
    auto_committed: bool
    would_apply: bool | None
    mutation_id: str | None
    operations_accepted: int
    operations_applied: int
    mutations_applied: dict[str, int]
    preview: dict[str, int] | None
    claim_keys: list[str]
    subgraphs: list[str]
    warnings: list[str]
    issues: list[SemanticMutationValidationIssue]
    detail: str | None
    graph_contract_version: str
    ontology_version: str
    plan_id: str | None
    review_required_claim_keys: list[str]


class _SemanticMutationValidationIssue(TypedDict):
    code: str
    message: str


class SemanticMutationValidationIssue(_SemanticMutationValidationIssue, total=False):
    severity: str
    op_index: int | None


class _SnapshotManifest(TypedDict):
    pot_id: str
    location: str


class SnapshotManifest(_SnapshotManifest, total=False):
    format_version: str
    entity_count: int
    claim_count: int
    metadata: dict[str, Any]


class _SourceInfo(TypedDict):
    source_id: str
    kind: str
    name: str


class SourceInfo(_SourceInfo, total=False):
    location: str | None
    last_sync_at: str | None
    sync_mode: str | None
    status: str


class SourceListResult(TypedDict, total=False):
    sources: list[SourceInfo]


class SourceRemoveResult(TypedDict, total=False):
    removed: str


class UnsupportedInclude(TypedDict):
    name: str
    reason: str


class WhoamiResult(TypedDict, total=False):
    subject: str
    mode: str
    detail: str | None


def _given(fields: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in fields.items() if value is not None}


class Operations:
    """One method for each operation.

    A field that is ``None`` is not sent, so the host uses its default. An older
    host may lack an operation, and then refuses it by name.
    """

    def call(
        self,
        operation: str,
        payload: Mapping[str, Any] | None = None,
        *,
        confirm: bool = False,
    ) -> Outcome[Any]:
        raise NotImplementedError

    def apply_preview(
        self,
        *,
        preview_id: str | None = None,
        confirm: bool = False,
    ) -> Outcome[GraphJournalResult]:
        """Runs ``apply_preview``. It deletes or replaces data, so it needs ``confirm=True``."""
        return self.call("apply_preview", _given({
            "preview_id": preview_id,
        }), confirm=confirm)

    def catalog(
        self,
        *,
        task: str | None = None,
        subgraph: str | None = None,
    ) -> Outcome[GraphCatalogResult]:
        """Runs ``catalog``."""
        return self.call("catalog", _given({
            "task": task,
            "subgraph": subgraph,
        }))

    def commit(
        self,
        *,
        plan_id: str | None = None,
        approved_by: str | None = None,
        verify: bool | None = None,
        defer_verification: bool | None = None,
        recover_stale: bool | None = None,
    ) -> Outcome[GraphMutationCommitResult]:
        """Runs ``commit``."""
        return self.call("commit", _given({
            "plan_id": plan_id,
            "approved_by": approved_by,
            "verify": verify,
            "defer_verification": defer_verification,
            "recover_stale": recover_stale,
        }))

    def commit_show(
        self,
        *,
        commit_id: str | None = None,
        offset: int | None = None,
        limit: int | None = None,
    ) -> Outcome[GraphJournalResult]:
        """Runs ``commit_show``."""
        return self.call("commit_show", _given({
            "commit_id": commit_id,
            "offset": offset,
            "limit": limit,
        }))

    def commit_status(
        self,
        *,
        plan_id: str | None = None,
    ) -> Outcome[GraphMutationCommitResult]:
        """Runs ``commit_status``."""
        return self.call("commit_status", _given({
            "plan_id": plan_id,
        }))

    def commits(
        self,
        *,
        cursor: str | None = None,
        limit: int | None = None,
        actor: str | None = None,
        origin: str | None = None,
        logical_key: str | None = None,
    ) -> Outcome[GraphJournalResult]:
        """Runs ``commits``."""
        return self.call("commits", _given({
            "cursor": cursor,
            "limit": limit,
            "actor": actor,
            "origin": origin,
            "logical_key": logical_key,
        }))

    def data_plane_status(
        self,
    ) -> Outcome[DataPlaneStatus]:
        """Runs ``data_plane_status``."""
        return self.call("data_plane_status", _given({}))

    def describe(
        self,
        *,
        subgraph: str | None = None,
        view: str | None = None,
        include_examples: bool | None = None,
    ) -> Outcome[DescribeResult]:
        """Runs ``describe``."""
        return self.call("describe", _given({
            "subgraph": subgraph,
            "view": view,
            "include_examples": include_examples,
        }))

    def disable_rollback(
        self,
    ) -> Outcome[GraphJournalResult]:
        """Runs ``disable_rollback``."""
        return self.call("disable_rollback", _given({}))

    def export_snapshot(
        self,
        *,
        destination: str | None = None,
        version: int | None = None,
        include_resources: bool | None = None,
    ) -> Outcome[ExportSnapshotResult]:
        """Runs ``export_snapshot``."""
        return self.call("export_snapshot", _given({
            "destination": destination,
            "version": version,
            "include_resources": include_resources,
        }))

    def graph_slice(
        self,
        *,
        include_invalidated: bool | None = None,
        limit: int | None = None,
    ) -> Outcome[GraphSlice]:
        """Runs ``graph_slice``."""
        return self.call("graph_slice", _given({
            "include_invalidated": include_invalidated,
            "limit": limit,
        }))

    def history(
        self,
        *,
        entity_key: str | None = None,
        claim_key: str | None = None,
        subgraph: str | None = None,
        plan_id: str | None = None,
        mutation_id: str | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: int | None = None,
        include_claims: bool | None = None,
        until_plan_id: str | None = None,
    ) -> Outcome[GraphHistoryResult]:
        """Runs ``history``."""
        return self.call("history", _given({
            "entity_key": entity_key,
            "claim_key": claim_key,
            "subgraph": subgraph,
            "plan_id": plan_id,
            "mutation_id": mutation_id,
            "since": since,
            "until": until,
            "limit": limit,
            "include_claims": include_claims,
            "until_plan_id": until_plan_id,
        }))

    def host_grant_list(
        self,
    ) -> Outcome[GrantListResult]:
        """Runs ``host.grant_list``."""
        return self.call("host.grant_list", _given({}))

    def host_grant_revoke(
        self,
        *,
        actor_id: str | None = None,
    ) -> Outcome[GrantRevokeResult]:
        """Runs ``host.grant_revoke``."""
        return self.call("host.grant_revoke", _given({
            "actor_id": actor_id,
        }))

    def host_grant_set(
        self,
        *,
        actor_id: str | None = None,
        role: str | None = None,
    ) -> Outcome[PotGrantInfo]:
        """Runs ``host.grant_set``."""
        return self.call("host.grant_set", _given({
            "actor_id": actor_id,
            "role": role,
        }))

    def host_pot_create(
        self,
        *,
        name: str | None = None,
        repo: str | None = None,
        use: bool | None = None,
    ) -> Outcome[PotInfo]:
        """Runs ``host.pot_create``."""
        return self.call("host.pot_create", _given({
            "name": name,
            "repo": repo,
            "use": use,
        }))

    def host_pot_list(
        self,
        *,
        repo: str | None = None,
        include_archived: bool | None = None,
        include_status: bool | None = None,
    ) -> Outcome[PotListResult]:
        """Runs ``host.pot_list``."""
        return self.call("host.pot_list", _given({
            "repo": repo,
            "include_archived": include_archived,
            "include_status": include_status,
        }))

    def host_pot_status(
        self,
    ) -> Outcome[PotAggregateStatus]:
        """Runs ``host.pot_status``."""
        return self.call("host.pot_status", _given({}))

    def host_pot_use(
        self,
    ) -> Outcome[PotInfo]:
        """Runs ``host.pot_use``."""
        return self.call("host.pot_use", _given({}))

    def host_repo_default_clear(
        self,
        *,
        repo: str | None = None,
    ) -> Outcome[RepoDefaultClearResult]:
        """Runs ``host.repo_default_clear``."""
        return self.call("host.repo_default_clear", _given({
            "repo": repo,
        }))

    def host_repo_default_set(
        self,
        *,
        repo: str | None = None,
    ) -> Outcome[RepoDefaultResult]:
        """Runs ``host.repo_default_set``."""
        return self.call("host.repo_default_set", _given({
            "repo": repo,
        }))

    def host_source_add(
        self,
        *,
        kind: str | None = None,
        location: str | None = None,
        name: str | None = None,
    ) -> Outcome[SourceInfo]:
        """Runs ``host.source_add``."""
        return self.call("host.source_add", _given({
            "kind": kind,
            "location": location,
            "name": name,
        }))

    def host_source_list(
        self,
    ) -> Outcome[SourceListResult]:
        """Runs ``host.source_list``."""
        return self.call("host.source_list", _given({}))

    def host_source_remove(
        self,
        *,
        source_id: str | None = None,
    ) -> Outcome[SourceRemoveResult]:
        """Runs ``host.source_remove``."""
        return self.call("host.source_remove", _given({
            "source_id": source_id,
        }))

    def host_whoami(
        self,
    ) -> Outcome[WhoamiResult]:
        """Runs ``host.whoami``."""
        return self.call("host.whoami", _given({}))

    def import_snapshot(
        self,
        *,
        source: str | None = None,
        version: int | None = None,
        payload: dict[str, Any] | None = None,
        mutation_id: str | None = None,
        confirm: bool = False,
    ) -> Outcome[SnapshotManifest]:
        """Runs ``import_snapshot``. It deletes or replaces data, so it needs ``confirm=True``."""
        return self.call("import_snapshot", _given({
            "source": source,
            "version": version,
            "payload": payload,
            "mutation_id": mutation_id,
        }), confirm=confirm)

    def inbox_add(
        self,
        *,
        summary: str | None = None,
        details: str | None = None,
        evidence: list[str] | None = None,
        source_refs: list[str] | None = None,
        suspected_subgraphs: list[str] | None = None,
        created_by: dict[str, Any] | None = None,
    ) -> Outcome[GraphInboxResult]:
        """Runs ``inbox_add``."""
        return self.call("inbox_add", _given({
            "summary": summary,
            "details": details,
            "evidence": evidence,
            "source_refs": source_refs,
            "suspected_subgraphs": suspected_subgraphs,
            "created_by": created_by,
        }))

    def inbox_claim(
        self,
        *,
        item_id: str | None = None,
        claimed_by: str | None = None,
    ) -> Outcome[GraphInboxResult]:
        """Runs ``inbox_claim``."""
        return self.call("inbox_claim", _given({
            "item_id": item_id,
            "claimed_by": claimed_by,
        }))

    def inbox_close(
        self,
        *,
        item_id: str | None = None,
        closed_by: str | None = None,
        linked_plan_id: str | None = None,
        linked_mutation_id: str | None = None,
        rejection_reason: str | None = None,
    ) -> Outcome[GraphInboxResult]:
        """Runs ``inbox_close``."""
        return self.call("inbox_close", _given({
            "item_id": item_id,
            "closed_by": closed_by,
            "linked_plan_id": linked_plan_id,
            "linked_mutation_id": linked_mutation_id,
            "rejection_reason": rejection_reason,
        }))

    def inbox_list(
        self,
        *,
        status: list[str] | None = None,
        claimed_by: str | None = None,
        suspected_subgraph: str | None = None,
        source_ref: str | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: int | None = None,
    ) -> Outcome[GraphInboxResult]:
        """Runs ``inbox_list``."""
        return self.call("inbox_list", _given({
            "status": status,
            "claimed_by": claimed_by,
            "suspected_subgraph": suspected_subgraph,
            "source_ref": source_ref,
            "since": since,
            "until": until,
            "limit": limit,
        }))

    def inbox_mark_applied(
        self,
        *,
        item_id: str | None = None,
        closed_by: str | None = None,
        linked_plan_id: str | None = None,
        linked_mutation_id: str | None = None,
    ) -> Outcome[GraphInboxResult]:
        """Runs ``inbox_mark_applied``."""
        return self.call("inbox_mark_applied", _given({
            "item_id": item_id,
            "closed_by": closed_by,
            "linked_plan_id": linked_plan_id,
            "linked_mutation_id": linked_mutation_id,
        }))

    def inbox_mark_rejected(
        self,
        *,
        item_id: str | None = None,
        closed_by: str | None = None,
        rejection_reason: str | None = None,
    ) -> Outcome[GraphInboxResult]:
        """Runs ``inbox_mark_rejected``."""
        return self.call("inbox_mark_rejected", _given({
            "item_id": item_id,
            "closed_by": closed_by,
            "rejection_reason": rejection_reason,
        }))

    def inbox_show(
        self,
        *,
        item_id: str | None = None,
    ) -> Outcome[GraphInboxResult]:
        """Runs ``inbox_show``."""
        return self.call("inbox_show", _given({
            "item_id": item_id,
        }))

    def inspect(
        self,
        *,
        entity_key: str | None = None,
        depth: int | None = None,
        direction: str | None = None,
        predicates: list[str] | None = None,
        limit: int | None = None,
    ) -> Outcome[GraphSlice]:
        """Runs ``inspect``."""
        return self.call("inspect", _given({
            "entity_key": entity_key,
            "depth": depth,
            "direction": direction,
            "predicates": predicates,
            "limit": limit,
        }))

    def journal_status(
        self,
    ) -> Outcome[GraphJournalResult]:
        """Runs ``journal_status``."""
        return self.call("journal_status", _given({}))

    def mutate(
        self,
        *,
        mutation: dict[str, Any] | None = None,
    ) -> Outcome[SemanticMutationResult]:
        """Runs ``mutate``."""
        return self.call("mutate", _given({
            "mutation": mutation,
        }))

    def neighborhood(
        self,
        *,
        entity_key: str | None = None,
        depth: int | None = None,
        direction: str | None = None,
        predicates: list[str] | None = None,
        limit: int | None = None,
    ) -> Outcome[GraphSlice]:
        """Runs ``neighborhood``."""
        return self.call("neighborhood", _given({
            "entity_key": entity_key,
            "depth": depth,
            "direction": direction,
            "predicates": predicates,
            "limit": limit,
        }))

    def nudge(
        self,
        *,
        event: str | None = None,
        session_id: str | None = None,
        scope: dict[str, Any] | None = None,
        path: str | None = None,
        query: str | None = None,
        limit: int | None = None,
    ) -> Outcome[GraphNudgeResult]:
        """Runs ``nudge``."""
        return self.call("nudge", _given({
            "event": event,
            "session_id": session_id,
            "scope": scope,
            "path": path,
            "query": query,
            "limit": limit,
        }))

    def processing_status(
        self,
        *,
        event_id: str | None = None,
    ) -> Outcome[IngestionEvent]:
        """Runs ``processing_status``."""
        return self.call("processing_status", _given({
            "event_id": event_id,
        }))

    def propose(
        self,
        *,
        mutation: dict[str, Any] | None = None,
        ttl_seconds: int | None = None,
        approved_by: str | None = None,
    ) -> Outcome[GraphMutationProposal]:
        """Runs ``propose``."""
        return self.call("propose", _given({
            "mutation": mutation,
            "ttl_seconds": ttl_seconds,
            "approved_by": approved_by,
        }))

    def quality(
        self,
        *,
        report: str | None = None,
        subgraph: str | None = None,
        limit: int | None = None,
        confidence_threshold: float | None = None,
    ) -> Outcome[GraphQualityResult]:
        """Runs ``quality``."""
        return self.call("quality", _given({
            "report": report,
            "subgraph": subgraph,
            "limit": limit,
            "confidence_threshold": confidence_threshold,
        }))

    def read(
        self,
        *,
        subgraph: str | None = None,
        view: str | None = None,
        query: str | None = None,
        scope: dict[str, Any] | None = None,
        limit: int | None = None,
        as_of: str | None = None,
        since: str | None = None,
        until: str | None = None,
        include_invalidated: bool | None = None,
        freshness_preference: str | None = None,
        depth: int | None = None,
        direction: str | None = None,
        environment: str | None = None,
        source_refs: list[str] | None = None,
        detail: str | None = None,
        relations: str | None = None,
        query_threshold: float | None = None,
    ) -> Outcome[GraphReadResult]:
        """Runs ``read``."""
        return self.call("read", _given({
            "subgraph": subgraph,
            "view": view,
            "query": query,
            "scope": scope,
            "limit": limit,
            "as_of": as_of,
            "since": since,
            "until": until,
            "include_invalidated": include_invalidated,
            "freshness_preference": freshness_preference,
            "depth": depth,
            "direction": direction,
            "environment": environment,
            "source_refs": source_refs,
            "detail": detail,
            "relations": relations,
            "query_threshold": query_threshold,
        }))

    def rebuild_commits(
        self,
    ) -> Outcome[GraphJournalResult]:
        """Runs ``rebuild_commits``."""
        return self.call("rebuild_commits", _given({}))

    def record(
        self,
        record_type: str,
        summary: str,
        *,
        details: dict[str, Any] | None = None,
        scope: dict[str, Any] | None = None,
        source_refs: list[str] | None = None,
        idempotency_key: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Outcome[RecordReceipt]:
        """Runs ``record``."""
        return self.call("record", _given({
            "record_type": record_type,
            "summary": summary,
            "details": details,
            "scope": scope,
            "source_refs": source_refs,
            "idempotency_key": idempotency_key,
            "metadata": metadata,
        }))

    def repair(
        self,
        *,
        targets: list[str] | None = None,
        confirm: bool = False,
    ) -> Outcome[RepairReport]:
        """Runs ``repair``. It deletes or replaces data, so it needs ``confirm=True``."""
        return self.call("repair", _given({
            "targets": targets,
        }), confirm=confirm)

    def reset_context(
        self,
        *,
        mutation_id: str | None = None,
        confirm: bool = False,
    ) -> Outcome[ResetContextResult]:
        """Runs ``reset_context``. It deletes or replaces data, so it needs ``confirm=True``."""
        return self.call("reset_context", _given({
            "mutation_id": mutation_id,
        }), confirm=confirm)

    def resolve(
        self,
        task: str | None,
        *,
        intent: str | None = None,
        include: list[str] | None = None,
        exclude: list[str] | None = None,
        scope: dict[str, Any] | None = None,
        mode: str | None = None,
        source_policy: str | None = None,
        max_items: int | None = None,
        as_of: str | None = None,
        since: str | None = None,
        until: str | None = None,
        include_invalidated: bool | None = None,
        freshness_preference: str | None = None,
        metadata: dict[str, Any] | None = None,
        code: bool | None = None,
        code_roots: list[str] | None = None,
    ) -> Outcome[AgentEnvelope]:
        """Runs ``resolve``."""
        return self.call("resolve", _given({
            "task": task,
            "intent": intent,
            "include": include,
            "exclude": exclude,
            "scope": scope,
            "mode": mode,
            "source_policy": source_policy,
            "max_items": max_items,
            "as_of": as_of,
            "since": since,
            "until": until,
            "include_invalidated": include_invalidated,
            "freshness_preference": freshness_preference,
            "metadata": metadata,
            "code": code,
            "code_roots": code_roots,
        }))

    def resource_get(
        self,
        *,
        resource_ids: list[str] | None = None,
        with_neighbors: bool | None = None,
    ) -> Outcome[ResourceBatchResult]:
        """Runs ``resource_get``."""
        return self.call("resource_get", _given({
            "resource_ids": resource_ids,
            "with_neighbors": with_neighbors,
        }))

    def resource_import(
        self,
        *,
        doc: str | None = None,
        files: dict[str, str] | None = None,
        source_ref: str | None = None,
        source_kind: str | None = None,
        allow_degraded: bool | None = None,
    ) -> Outcome[ResourceImportResult]:
        """Runs ``resource_import``."""
        return self.call("resource_import", _given({
            "doc": doc,
            "files": files,
            "source_ref": source_ref,
            "source_kind": source_kind,
            "allow_degraded": allow_degraded,
        }))

    def resource_index_build(
        self,
        *,
        doc: str | None = None,
        wait: bool | None = None,
    ) -> Outcome[DrainReport]:
        """Runs ``resource_index_build``."""
        return self.call("resource_index_build", _given({
            "doc": doc,
            "wait": wait,
        }))

    def resource_index_rebuild(
        self,
        *,
        doc: str | None = None,
    ) -> Outcome[ResourceIndexRebuildResult]:
        """Runs ``resource_index_rebuild``."""
        return self.call("resource_index_rebuild", _given({
            "doc": doc,
        }))

    def resource_index_status(
        self,
    ) -> Outcome[ResourceIndexStatus]:
        """Runs ``resource_index_status``."""
        return self.call("resource_index_status", _given({}))

    def resource_list(
        self,
        *,
        doc: str | None = None,
        section: str | None = None,
    ) -> Outcome[ResourceListResult]:
        """Runs ``resource_list``."""
        return self.call("resource_list", _given({
            "doc": doc,
            "section": section,
        }))

    def resource_rm(
        self,
        *,
        doc: str | None = None,
        confirm: bool = False,
    ) -> Outcome[ResourceDeleteResult]:
        """Runs ``resource_rm``. It deletes or replaces data, so it needs ``confirm=True``."""
        return self.call("resource_rm", _given({
            "doc": doc,
        }), confirm=confirm)

    def resource_status(
        self,
    ) -> Outcome[ResourceStoreStatus]:
        """Runs ``resource_status``."""
        return self.call("resource_status", _given({}))

    def revert_preview(
        self,
        *,
        commit_id: str | None = None,
        expected_head: str | None = None,
    ) -> Outcome[GraphJournalResult]:
        """Runs ``revert_preview``."""
        return self.call("revert_preview", _given({
            "commit_id": commit_id,
            "expected_head": expected_head,
        }))

    def rollback_preview(
        self,
        *,
        target_commit_id: str | None = None,
        expected_head: str | None = None,
    ) -> Outcome[GraphJournalResult]:
        """Runs ``rollback_preview``."""
        return self.call("rollback_preview", _given({
            "target_commit_id": target_commit_id,
            "expected_head": expected_head,
        }))

    def search(
        self,
        query: str,
        *,
        include: list[str] | None = None,
        scope: dict[str, Any] | None = None,
        mode: str | None = None,
        source_policy: str | None = None,
        max_items: int | None = None,
        intent: str | None = None,
        metadata: dict[str, Any] | None = None,
        profile: bool | None = None,
        profile_plan: int | None = None,
        code: bool | None = None,
        code_roots: list[str] | None = None,
    ) -> Outcome[AgentEnvelope]:
        """Runs ``search``."""
        return self.call("search", _given({
            "query": query,
            "include": include,
            "scope": scope,
            "mode": mode,
            "source_policy": source_policy,
            "max_items": max_items,
            "intent": intent,
            "metadata": metadata,
            "profile": profile,
            "profile_plan": profile_plan,
            "code": code,
            "code_roots": code_roots,
        }))

    def search_entities(
        self,
        *,
        query: str | None = None,
        type: str | None = None,
        predicate: str | None = None,
        subgraph: str | None = None,
        scope: dict[str, Any] | None = None,
        truth: str | None = None,
        source_system: str | None = None,
        source_family: str | None = None,
        since: str | None = None,
        until: str | None = None,
        environment: str | None = None,
        external_id: str | None = None,
        source_refs: list[str] | None = None,
        limit: int | None = None,
        supporting_claims: int | None = None,
    ) -> Outcome[GraphEntitySearchResult]:
        """Runs ``search_entities``."""
        return self.call("search_entities", _given({
            "query": query,
            "type": type,
            "predicate": predicate,
            "subgraph": subgraph,
            "scope": scope,
            "truth": truth,
            "source_system": source_system,
            "source_family": source_family,
            "since": since,
            "until": until,
            "environment": environment,
            "external_id": external_id,
            "source_refs": source_refs,
            "limit": limit,
            "supporting_claims": supporting_claims,
        }))

    def submit_artifact(
        self,
        *,
        source_system: str | None = None,
        artifact_type: str | None = None,
        artifact_id: str | None = None,
        artifact: dict[str, Any] | None = None,
        source_ref: str | None = None,
        source_channel: str | None = None,
        metadata: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        provider: str | None = None,
        provider_host: str | None = None,
        repo_name: str | None = None,
        occurred_at: str | None = None,
        actor: Actor | None = None,
        wait: bool | None = None,
        timeout_seconds: float | None = None,
    ) -> Outcome[EventReceipt]:
        """Runs ``submit_artifact``."""
        return self.call("submit_artifact", _given({
            "source_system": source_system,
            "artifact_type": artifact_type,
            "artifact_id": artifact_id,
            "artifact": artifact,
            "source_ref": source_ref,
            "source_channel": source_channel,
            "metadata": metadata,
            "idempotency_key": idempotency_key,
            "provider": provider,
            "provider_host": provider_host,
            "repo_name": repo_name,
            "occurred_at": occurred_at,
            "actor": actor,
            "wait": wait,
            "timeout_seconds": timeout_seconds,
        }))

    def submit_event(
        self,
        *,
        source_system: str | None = None,
        event_type: str | None = None,
        action: str | None = None,
        source_id: str | None = None,
        payload: dict[str, Any] | None = None,
        ingestion_kind: str | None = None,
        source_channel: str | None = None,
        metadata: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        dedup_key: str | None = None,
        event_id: str | None = None,
        provider: str | None = None,
        provider_host: str | None = None,
        repo_name: str | None = None,
        source_event_id: str | None = None,
        artifact_refs: list[str] | None = None,
        occurred_at: str | None = None,
        actor: Actor | None = None,
        wait: bool | None = None,
        timeout_seconds: float | None = None,
    ) -> Outcome[EventReceipt]:
        """Runs ``submit_event``."""
        return self.call("submit_event", _given({
            "source_system": source_system,
            "event_type": event_type,
            "action": action,
            "source_id": source_id,
            "payload": payload,
            "ingestion_kind": ingestion_kind,
            "source_channel": source_channel,
            "metadata": metadata,
            "idempotency_key": idempotency_key,
            "dedup_key": dedup_key,
            "event_id": event_id,
            "provider": provider,
            "provider_host": provider_host,
            "repo_name": repo_name,
            "source_event_id": source_event_id,
            "artifact_refs": artifact_refs,
            "occurred_at": occurred_at,
            "actor": actor,
            "wait": wait,
            "timeout_seconds": timeout_seconds,
        }))

    def verify_commit(
        self,
        *,
        plan_id: str | None = None,
    ) -> Outcome[GraphIngestionVerificationResult]:
        """Runs ``verify_commit``."""
        return self.call("verify_commit", _given({
            "plan_id": plan_id,
        }))
