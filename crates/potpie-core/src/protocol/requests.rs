//! The request payload of every catalog operation.
//!
//! The `messages!` block names the Python class of each type because the
//! published schema carries that name.

use std::collections::BTreeMap;

use crate::protocol::results::Actor;
use crate::protocol::timestamp::Timestamp;
use crate::protocol::wire::{defaults, empty, messages, JsonMap, NonBlank};

messages! {
    "potpie.runtime.host_operations" {
        GrantListRequest {}

        GrantRevokeRequest {
            actor_id: String = empty();
        }

        GrantSetRequest {
            actor_id: String = empty();
            role: String = "writer".into();
        }

        PotCreateRequest {
            name: String = empty();
            repo: Option<String> = None;
            r#use: bool = false;
        }

        PotListRequest {
            repo: Option<String> = None;
            include_archived: bool = false;
            include_status: bool = false;
        }

        PotStatusRequest {}

        PotUseRequest {}

        RepoDefaultClearRequest {
            repo: String = empty();
        }

        RepoDefaultSetRequest {
            repo: String = empty();
        }

        SourceAddRequest {
            kind: String = empty();
            location: String = empty();
            name: Option<String> = None;
        }

        SourceListRequest {}

        SourceRemoveRequest {
            source_id: String = empty();
        }

        WhoamiRequest {}
    }

    "potpie_context_engine.requests" {
        ApplyPreviewRequest {
            preview_id: String = empty();
        }

        CatalogRequest {
            task: Option<String> = None;
            subgraph: Option<String> = None;
        }

        CommitRequest {
            plan_id: String = empty();
            approved_by: Option<String> = None;
            verify: bool = false;
            defer_verification: bool = false;
            recover_stale: bool = true;
        }

        CommitShowRequest {
            commit_id: String = empty();
            offset: i64 = 0;
            limit: i64 = 100;
        }

        CommitStatusRequest {
            plan_id: String = empty();
        }

        CommitsRequest {
            cursor: Option<String> = None;
            limit: i64 = 50;
            actor: Option<String> = None;
            origin: Option<String> = None;
            logical_key: Option<String> = None;
        }

        DataPlaneStatusRequest {}

        DescribeRequest {
            subgraph: String = empty();
            view: Option<String> = None;
            include_examples: bool = false;
        }

        DisableRollbackRequest {}

        ExportSnapshotRequest {
            destination: String = empty();
            version: i64 = 1;
            include_resources: bool = true;
        }

        GraphSliceRequest {
            include_invalidated: bool = false;
            limit: Option<i64> = None;
        }

        HistoryRequest {
            entity_key: Option<String> = None;
            claim_key: Option<String> = None;
            subgraph: Option<String> = None;
            plan_id: Option<String> = None;
            mutation_id: Option<String> = None;
            since: Option<Timestamp> = None;
            until: Option<Timestamp> = None;
            limit: i64 = 50;
            include_claims: bool = true;
            until_plan_id: Option<String> = None;
        }

        ImportSnapshotRequest {
            source: String = empty();
            version: i64 = 1;
            payload: JsonMap = empty();
            mutation_id: Option<NonBlank> = None;
        }

        InboxAddRequest {
            summary: String = empty();
            details: Option<String> = None;
            evidence: Vec<String> = empty();
            source_refs: Vec<String> = empty();
            suspected_subgraphs: Vec<String> = empty();
            created_by: JsonMap = empty();
        }

        InboxClaimRequest {
            item_id: String = empty();
            claimed_by: Option<String> = None;
        }

        InboxCloseRequest {
            item_id: String = empty();
            closed_by: Option<String> = None;
            linked_plan_id: Option<String> = None;
            linked_mutation_id: Option<String> = None;
            rejection_reason: Option<String> = None;
        }

        InboxListRequest {
            status: Vec<String> = empty();
            claimed_by: Option<String> = None;
            suspected_subgraph: Option<String> = None;
            source_ref: Option<String> = None;
            since: Option<Timestamp> = None;
            until: Option<Timestamp> = None;
            limit: i64 = 50;
        }

        InboxMarkAppliedRequest {
            item_id: String = empty();
            closed_by: Option<String> = None;
            linked_plan_id: Option<String> = None;
            linked_mutation_id: Option<String> = None;
        }

        InboxMarkRejectedRequest {
            item_id: String = empty();
            closed_by: Option<String> = None;
            rejection_reason: Option<String> = None;
        }

        InboxShowRequest {
            item_id: String = empty();
        }

        InspectRequest {
            entity_key: String = empty();
            depth: i64 = 2;
            direction: String = "both".into();
            predicates: Vec<String> = empty();
            limit: i64 = 50;
        }

        JournalStatusRequest {}

        MutateRequest {
            mutation: JsonMap = empty();
        }

        NeighborhoodRequest {
            entity_key: String = empty();
            depth: i64 = 2;
            direction: String = "both".into();
            predicates: Vec<String> = empty();
            limit: i64 = 50;
        }

        NudgeRequest {
            event: String = empty();
            session_id: String = empty();
            scope: JsonMap = empty();
            path: Option<String> = None;
            query: Option<String> = None;
            limit: i64 = 5;
        }

        ProcessingStatusRequest {
            event_id: String = empty();
        }

        ProposeRequest {
            mutation: JsonMap = empty();
            ttl_seconds: Option<i64> = None;
            approved_by: Option<String> = None;
        }

        QualityRequest {
            report: String = "summary".into();
            subgraph: Option<String> = None;
            limit: i64 = 50;
            confidence_threshold: f64 = 0.5;
        }

        ReadRequest {
            subgraph: String = empty();
            view: String = empty();
            query: Option<String> = None;
            scope: JsonMap = empty();
            limit: i64 = 12;
            as_of: Option<Timestamp> = None;
            since: Option<Timestamp> = None;
            until: Option<Timestamp> = None;
            include_invalidated: bool = false;
            freshness_preference: String = "balanced".into();
            depth: Option<i64> = None;
            direction: Option<String> = None;
            environment: Option<String> = None;
            source_refs: Vec<String> = empty();
            detail: String = "compact".into();
            relations: String = "summary".into();
            query_threshold: Option<f64> = None;
        }

        RebuildCommitsRequest {}

        /// A note to translate into a semantic mutation in the selected pot.
        /// The decoder accepts missing strings, but the engine rejects blank types and summaries.
        RecordRequest {
            /// Name from [`crate::ontology::RecordType`], such as `service_note`.
            record_type: String = empty();
            /// What a later search should find.
            summary: String = empty();
            /// Type-specific fields. Some note types use only the summary as content.
            details: JsonMap = empty();
            /// What the note describes, such as a service or repository.
            scope: JsonMap = empty();
            /// Supporting references. Individual entries must be nonblank.
            source_refs: Vec<String> = empty();
            /// Reuse for retries of the same write. Otherwise the engine derives an ID.
            idempotency_key: Option<String> = None;
            /// Attribution fields include `surface`, `harness`, and `user`.
            metadata: JsonMap = empty();
        }

        RepairRequest {
            targets: Vec<String> = empty();
        }

        ResetContextRequest {
            mutation_id: Option<String> = None;
        }

        /// Collect context for a task. The intent selects default families when `include` is empty.
        ResolveRequest {
            task: Option<String> = None;
            intent: Option<String> = None;
            include: Vec<String> = empty();
            exclude: Vec<String> = empty();
            scope: JsonMap = empty();
            mode: String = "fast".into();
            source_policy: String = "references_only".into();
            max_items: i64 = 12;
            as_of: Option<Timestamp> = None;
            since: Option<Timestamp> = None;
            until: Option<Timestamp> = None;
            include_invalidated: bool = false;
            freshness_preference: String = "balanced".into();
            metadata: JsonMap = empty();
            code: Option<bool> = None;
            code_roots: Vec<String> = empty();
        }

        ResourceGetRequest {
            resource_ids: Vec<String> = empty();
            with_neighbors: bool = false;
        }

        ResourceImportRequest {
            doc: String = empty();
            files: BTreeMap<String, String> = empty();
            source_ref: Option<String> = None;
            source_kind: Option<String> = None;
            allow_degraded: bool = false;
        }

        ResourceIndexBuildRequest {
            doc: Option<String> = None;
            wait: bool = false;
        }

        ResourceIndexRebuildRequest {
            doc: Option<String> = None;
        }

        ResourceIndexStatusRequest {}

        ResourceListRequest {
            doc: String = empty();
            section: Option<String> = None;
        }

        ResourceRmRequest {
            doc: String = empty();
        }

        ResourceStatusRequest {}

        RevertPreviewRequest {
            commit_id: String = empty();
            expected_head: String = empty();
        }

        RollbackPreviewRequest {
            target_commit_id: String = empty();
            expected_head: String = empty();
        }

        SearchEntitiesRequest {
            query: String = empty();
            r#type: Option<String> = None;
            predicate: Option<String> = None;
            subgraph: Option<String> = None;
            scope: JsonMap = empty();
            truth: Option<String> = None;
            source_system: Option<String> = None;
            source_family: Option<String> = None;
            since: Option<Timestamp> = None;
            until: Option<Timestamp> = None;
            environment: Option<String> = None;
            external_id: Option<String> = None;
            source_refs: Vec<String> = empty();
            limit: i64 = 10;
            supporting_claims: i64 = 0;
        }

        /// Retrieve ranked evidence for a query within the caller's visible sources.
        SearchRequest {
            query: String = empty();
            include: Vec<String> = empty();
            scope: JsonMap = empty();
            mode: String = "fast".into();
            source_policy: String = "references_only".into();
            max_items: i64 = 12;
            intent: Option<String> = None;
            metadata: JsonMap = empty();
            profile: bool = false;
            profile_plan: Option<i64> = None;
            code: Option<bool> = None;
            code_roots: Vec<String> = empty();
        }

        SubmitArtifactRequest {
            source_system: String = empty();
            artifact_type: String = empty();
            artifact_id: String = empty();
            artifact: JsonMap = empty();
            source_ref: Option<String> = None;
            source_channel: String = "engine".into();
            metadata: JsonMap = empty();
            idempotency_key: Option<String> = None;
            provider: Option<String> = None;
            provider_host: Option<String> = None;
            repo_name: Option<String> = None;
            occurred_at: Option<Timestamp> = None;
            actor: Option<Actor> = None;
            wait: bool = false;
            timeout_seconds: Option<f64> = None;
        }

        SubmitEventRequest {
            source_system: String = empty();
            event_type: String = empty();
            action: String = empty();
            source_id: String = empty();
            payload: JsonMap = empty();
            ingestion_kind: String = "agent_reconciliation".into();
            source_channel: String = "engine".into();
            metadata: JsonMap = empty();
            idempotency_key: Option<String> = None;
            dedup_key: Option<String> = None;
            event_id: Option<String> = None;
            provider: Option<String> = None;
            provider_host: Option<String> = None;
            repo_name: Option<String> = None;
            source_event_id: Option<String> = None;
            artifact_refs: Vec<String> = empty();
            occurred_at: Option<Timestamp> = None;
            actor: Option<Actor> = None;
            wait: bool = false;
            timeout_seconds: Option<f64> = None;
        }

        VerifyCommitRequest {
            plan_id: String = empty();
        }
    }
}

defaults! {
    ApplyPreviewRequest, CatalogRequest, CommitRequest, CommitShowRequest, CommitStatusRequest,
    CommitsRequest, DataPlaneStatusRequest, DescribeRequest, DisableRollbackRequest,
    ExportSnapshotRequest, GrantListRequest, GrantRevokeRequest, GrantSetRequest,
    GraphSliceRequest, HistoryRequest, ImportSnapshotRequest, InboxAddRequest,
    InboxClaimRequest, InboxCloseRequest, InboxListRequest, InboxMarkAppliedRequest,
    InboxMarkRejectedRequest, InboxShowRequest, InspectRequest, JournalStatusRequest,
    MutateRequest, NeighborhoodRequest, NudgeRequest, PotCreateRequest, PotListRequest,
    PotStatusRequest, PotUseRequest, ProcessingStatusRequest, ProposeRequest, QualityRequest,
    ReadRequest, RebuildCommitsRequest, RecordRequest, RepairRequest, RepoDefaultClearRequest,
    RepoDefaultSetRequest, ResetContextRequest, ResolveRequest, ResourceGetRequest,
    ResourceImportRequest, ResourceIndexBuildRequest, ResourceIndexRebuildRequest,
    ResourceIndexStatusRequest, ResourceListRequest, ResourceRmRequest, ResourceStatusRequest,
    RevertPreviewRequest, RollbackPreviewRequest, SearchEntitiesRequest, SearchRequest,
    SourceAddRequest, SourceListRequest, SourceRemoveRequest, SubmitArtifactRequest,
    SubmitEventRequest, VerifyCommitRequest, WhoamiRequest,
}
