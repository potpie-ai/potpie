//! The result of every catalog operation, and the messages inside them.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::protocol::timestamp::Timestamp;
use crate::protocol::wire::{defaults, empty, literals, messages, JsonMap};

literals! {
    Surface { Cli = "cli", Mcp = "mcp", Http = "http", Webhook = "webhook", System = "system" }
    AuthMethod { ApiKey = "api_key", Session = "session", WebhookSignature = "webhook_signature", System = "system" }
    EventStatus { Queued = "queued", Processing = "processing", Done = "done", Error = "error" }
    EventStage { Accepted = "accepted", Planning = "planning", Planned = "planned", Executing = "executing", Completed = "completed", Failed = "failed" }
}

messages! {
    "potpie.pots.contracts" {
        PotAggregateStatus {
            active_pot: Option<PotInfo>;
            pot_count: i64 = 0;
            sources: Vec<SourceInfo> = empty();
            backend_ready: bool = false;
            detail: Option<String> = None;
            metadata: JsonMap = empty();
        }

        PotInfo {
            pot_id: String;
            name: String;
            active: bool = false;
            archived: bool = false;
            created_at: Option<Timestamp> = None;
            created: Option<bool> = None;
        }

        SourceInfo {
            source_id: String;
            kind: String;
            name: String;
            location: Option<String> = None;
            last_sync_at: Option<Timestamp> = None;
            sync_mode: Option<String> = None;
            status: String = "unknown".into();
        }
    }

    "potpie.runtime.host_operations" {
        GrantListResult {
            grants: Vec<PotGrantInfo> = empty();
        }

        GrantRevokeResult {
            pot_id: String = empty();
            actor_id: String = empty();
            revoked: bool = false;
        }

        PotCounts {
            source_count: Option<i64> = None;
            counts: BTreeMap<String, i64> = empty();
        }

        PotGrantInfo {
            pot_id: String = empty();
            actor_id: String = empty();
            role: String = empty();
        }

        PotListResult {
            pots: Vec<PotInfo> = empty();
            active_pot_id: Option<String> = None;
            repo_default_pot_id: Option<String> = None;
            status: BTreeMap<String, PotCounts> = empty();
        }

        RepoDefaultClearResult {
            repo: String = empty();
            cleared: bool = false;
        }

        RepoDefaultResult {
            repo: String = empty();
            pot_id: Option<String> = None;
        }

        SourceListResult {
            sources: Vec<SourceInfo> = empty();
        }

        SourceRemoveResult {
            removed: String = empty();
        }

        WhoamiResult {
            subject: String = empty();
            mode: String = empty();
            detail: Option<String> = None;
        }
    }

    "potpie_context_engine.core.actor" {
        Actor {
            user_id: String;
            surface: Surface;
            client_name: Option<String> = None;
            auth_method: AuthMethod = AuthMethod::ApiKey;
        }
    }

    "potpie_context_engine.core.agent_envelope" {
        /// Ranked evidence and coverage returned by search and resolve.
        AgentEnvelope {
            pot_id: String;
            intent: String;
            items: Vec<EvidenceItem>;
            coverage: Vec<CoverageReport>;
            unsupported_includes: Vec<UnsupportedInclude> = empty();
            overall_confidence: String = "unknown".into();
            as_of: Option<Timestamp> = None;
            metadata: JsonMap = empty();
        }

        CoverageReport {
            include: String;
            status: String;
            candidate_pool: i64 = 0;
            graph_view: Option<String> = None;
            best_relevance: Option<f64> = None;
        }

        EvidenceItem {
            include: String;
            candidate_key: String;
            score: f64;
            payload: JsonMap;
            coverage_status: String;
            breakdown: BTreeMap<String, f64> = empty();
        }

        UnsupportedInclude {
            name: String;
            reason: String;
        }
    }

    "potpie_context_engine.core.claim_corrections" {
        ClaimClosureResolution {
            target: ClaimTarget;
            before: ClaimInterval;
            after: ClaimInterval;
        }

        ClaimInterval {
            valid_at: Option<Timestamp>;
            invalid_at: Option<Timestamp>;
            valid_until: Option<Timestamp>;
        }

        ClaimTarget {
            claim_key: Option<String>;
            record_id: String;
        }
    }

    "potpie_context_engine.core.graph_history" {
        GraphHistoryEntry {
            kind: String;
            id: String;
            status: Option<String> = None;
            occurred_at: Option<Timestamp> = None;
            plan_id: Option<String> = None;
            mutation_id: Option<String> = None;
            claim_key: Option<String> = None;
            entity_keys: Vec<String> = empty();
            subgraph: Option<String> = None;
            truth: Option<String> = None;
            source_refs: Vec<String> = empty();
            evidence: Vec<JsonMap> = empty();
            summary: Option<String> = None;
            detail: Option<String> = None;
            payload: JsonMap = empty();
        }

        GraphHistoryResult {
            ok: bool;
            pot_id: String;
            filters: JsonMap;
            entries: Vec<GraphHistoryEntry> = empty();
            warnings: Vec<String> = empty();
            unsupported: Vec<JsonMap> = empty();
            detail: Option<String> = None;
            recommended_next_action: Option<String> = None;
            subgraph_versions: BTreeMap<String, i64> = empty();
            next_until: Option<Timestamp> = None;
            next_until_plan_id: Option<String> = None;
            graph_contract_version: String = "v2".into();
            ontology_version: String = "2026-06-graph".into();
        }
    }

    "potpie_context_engine.core.graph_inbox" {
        GraphInboxItem {
            item_id: String;
            pot_id: String;
            status: String;
            summary: String;
            details: Option<String> = None;
            evidence: Vec<String> = empty();
            source_refs: Vec<String> = empty();
            suspected_subgraphs: Vec<String> = empty();
            created_by: JsonMap = empty();
            created_at: Timestamp = Timestamp::now() => "potpie_context_engine.core.graph_inbox.GraphInboxItem.<lambda>";
            claimed_by: Option<String> = None;
            claimed_at: Option<Timestamp> = None;
            claim_expires_at: Option<Timestamp> = None;
            closed_by: Option<String> = None;
            closed_at: Option<Timestamp> = None;
            linked_plan_id: Option<String> = None;
            linked_mutation_id: Option<String> = None;
            rejection_reason: Option<String> = None;
        }

        GraphInboxResult {
            ok: bool;
            pot_id: String;
            action: String;
            item: Option<GraphInboxItem> = None;
            items: Vec<GraphInboxItem> = empty();
            filters: JsonMap = empty();
            warnings: Vec<String> = empty();
            detail: Option<String> = None;
            recommended_next_action: Option<String> = None;
            graph_contract_version: String = "v2".into();
            ontology_version: String = "2026-06-graph".into();
        }
    }

    "potpie_context_engine.core.graph_plans" {
        /// Readback of a graph write. A failed check does not undo the commit.
        GraphIngestionVerificationResult {
            ok: bool;
            status: String;
            plan_id: String;
            pot_id: String;
            claim_keys: Vec<String> = empty();
            readback_claim_keys: Vec<String> = empty();
            /// Expected claims absent from the readback.
            missing_claim_keys: Vec<String> = empty();
            readback_count: i64 = 0;
            /// Completed checks report the outcome and the keys that differ under `differing`.
            content_readback: JsonMap = empty();
            quality_status: Option<String> = None;
            quality_counts: BTreeMap<String, i64> = empty();
            quality_delta: BTreeMap<String, i64> = empty();
            quality_regressions: BTreeMap<String, BTreeMap<String, i64>> = empty();
            checked_reports: Vec<String> = empty();
            warnings: Vec<String> = empty();
            unsupported: Vec<JsonMap> = empty();
            detail: Option<String> = None;
            recommended_next_action: Option<String> = None;
            subgraph_versions: BTreeMap<String, i64> = empty();
            state: String = "deferred".into();
            outcome: String = "inconclusive".into();
            checked_revision: Option<i64> = None;
            verified_at: Option<Timestamp> = None;
        }

        GraphMutationApproval {
            approved_by: String;
            approved_at: Timestamp;
            reason: Option<String> = None;
        }

        /// Decision on a plan and any subsequent check of its effects.
        GraphMutationCommitResult {
            ok: bool;
            plan_id: String;
            status: String;
            risk: String;
            pot_id: String;
            mutation_id: Option<String> = None;
            applied_at: Option<Timestamp> = None;
            expected_subgraph_versions: BTreeMap<String, i64> = empty();
            current_subgraph_versions: BTreeMap<String, i64> = empty();
            new_subgraph_versions: BTreeMap<String, i64> = empty();
            diff: GraphMutationDiff = GraphMutationDiff::default();
            claim_keys: Vec<String> = empty();
            approval: Option<GraphMutationApproval> = None;
            verification: Option<GraphIngestionVerificationResult> = None;
            detail: Option<String> = None;
            recommended_next_action: Option<String> = None;
            graph_contract_version: String = "v1.5".into();
            ontology_version: String = "2026-06-graph".into();
            execution: Option<ExecutionMetadata> = None;
            verification_state: String = "not_requested".into();
        }

        GraphMutationDiff {
            entity_upserts: i64 = 0;
            edge_upserts: i64 = 0;
            edge_deletes: i64 = 0;
            invalidations: i64 = 0;
            claim_keys: Vec<String> = empty();
            retracted_claim_keys: Vec<String> = empty();
            claim_closures: Vec<ClaimClosureResolution> = empty();
        }

        GraphMutationProposal {
            ok: bool;
            plan_id: String;
            status: String;
            risk: String;
            pot_id: String;
            auto_applicable: bool;
            expires_at: Timestamp;
            expected_subgraph_versions: BTreeMap<String, i64>;
            current_subgraph_versions: BTreeMap<String, i64>;
            diff: GraphMutationDiff;
            warnings: Vec<String> = empty();
            issues: Vec<JsonMap> = empty();
            rejected_operations: Vec<JsonMap> = empty();
            review_required_operations: Vec<JsonMap> = empty();
            claim_keys: Vec<String> = empty();
            recommended_next_action: Option<String> = None;
            detail: Option<String> = None;
            graph_contract_version: String = "v1.5".into();
            ontology_version: String = "2026-06-graph".into();
            approval: Option<GraphMutationApproval> = None;
        }
    }

    "potpie_context_engine.core.graph_quality" {
        GraphQualityFinding {
            finding_id: String;
            kind: String;
            severity: String;
            summary: String;
            entity_keys: Vec<String> = empty();
            claim_keys: Vec<String> = empty();
            predicates: Vec<String> = empty();
            subgraph: Option<String> = None;
            source_refs: Vec<String> = empty();
            evidence: Vec<JsonMap> = empty();
            detail: Option<String> = None;
            suggested_action: JsonMap = empty();
            payload: JsonMap = empty();
        }

        GraphQualityResult {
            ok: bool;
            pot_id: String;
            report: String;
            status: String;
            findings: Vec<GraphQualityFinding> = empty();
            metrics: JsonMap = empty();
            filters: JsonMap = empty();
            warnings: Vec<String> = empty();
            unsupported: Vec<JsonMap> = empty();
            detail: Option<String> = None;
            recommended_next_action: Option<String> = None;
            subgraph_versions: BTreeMap<String, i64> = empty();
            graph_contract_version: String = "v2".into();
            ontology_version: String = "2026-06-graph".into();
        }
    }

    "potpie_context_engine.core.mutation_execution" {
        ExecutionMetadata {
            pot_id: String;
            applied_at: Timestamp;
            version_before: i64;
            version_after: i64;
            batch_fingerprint: String;
            request_fingerprint: Option<String> = None;
            affected_claim_record_ids: Vec<String> = empty();
            schema_version: i64 = 2;
            fingerprint_version: i64 = 1;
        }
    }

    "potpie_context_engine.core.ports.agent_context" {
        /// Application decision for a note, distinct from transport success.
        RecordReceipt {
            pot_id: String;
            record_type: String;
            /// True for a new write or a recognized duplicate.
            accepted: bool;
            /// Identity the engine used to recognize a retry.
            record_id: Option<String> = None;
            /// `recorded`, `duplicate`, or `rejected`.
            status: String = "recorded".into();
            /// Number of operations newly applied. A duplicate reports zero.
            mutations_applied: i64 = 0;
            /// Reason for refusal, when available.
            detail: Option<String> = None;
            /// Write context including plan ID, mutation ID, and affected claim keys.
            metadata: JsonMap = empty();
        }
    }

    "potpie_context_engine.core.ports.graph.analytics" {
        RepairFinding {
            target: String;
            count: i64;
            samples: Vec<String> = empty();
            detail: String = empty();
            recommended_next_action: Option<String> = None;
        }

        RepairReport {
            pot_id: String;
            targets: Vec<String>;
            repaired: BTreeMap<String, i64> = empty();
            detail: Option<String> = None;
            findings: Vec<RepairFinding> = empty();
            ok: bool = true;
            status: String = "completed".into();
        }
    }

    "potpie_context_engine.core.ports.graph.inspection" {
        GraphEdge {
            predicate: String;
            from_key: String;
            to_key: String;
            properties: JsonMap = empty();
        }

        GraphNode {
            key: String;
            labels: Vec<String> = empty();
            properties: JsonMap = empty();
        }

        GraphSlice {
            pot_id: String;
            nodes: Vec<GraphNode> = empty();
            edges: Vec<GraphEdge> = empty();
            truncated: bool = false;
        }
    }

    "potpie_context_engine.core.ports.graph.snapshot" {
        SnapshotManifest {
            pot_id: String;
            location: String;
            format_version: String = "2".into();
            entity_count: i64 = 0;
            claim_count: i64 = 0;
            metadata: JsonMap = empty();
        }
    }

    "potpie_context_engine.core.ports.graph_service" {
        DataPlaneStatus {
            pot_id: String;
            backend_profile: String;
            backend_ready: bool;
            reader_backed_includes: Vec<String> = empty();
            counts: BTreeMap<String, i64> = empty();
            freshness: JsonMap = empty();
            quality: JsonMap = empty();
            match_mode: String = "lexical".into();
            detail: Option<String> = None;
        }

        GraphCatalogResult {
            graph_contract_version: String;
            ontology_version: String;
            commands: Vec<String>;
            truth_classes: Vec<String>;
            mutation_operations: Vec<String>;
            review_required_operations: Vec<String>;
            deferred_operations: Vec<String>;
            views: Vec<JsonMap>;
            entity_types: Vec<JsonMap>;
            predicates: Vec<JsonMap>;
            match_mode: String = "lexical".into();
            source_authorities: Vec<String> = empty();
            extensions: BTreeMap<String, String> = empty();
        }

        GraphEntityCandidate {
            key: String;
            labels: Vec<String>;
            name: Option<String> = None;
            summary: Option<String> = None;
            description: Option<String> = None;
            score: f64 = 0.0;
            supporting_claims: Vec<JsonMap> = empty();
        }

        GraphEntitySearchResult {
            entities: Vec<GraphEntityCandidate>;
            match_mode: String;
            graph_contract_version: String;
            ontology_version: String;
            subgraph_versions: BTreeMap<String, i64> = empty();
            match_status: String = "possible_matches".into();
            more_results_available: bool = false;
            matching_repositories: Vec<String> = empty();
        }

        GraphReadResult {
            view: String;
            subgraph: String;
            ok: bool = true;
            status: Option<String> = None;
            message: Option<String> = None;
            items: Vec<JsonMap> = empty();
            coverage: Vec<JsonMap> = empty();
            freshness: JsonMap = empty();
            quality: JsonMap = empty();
            source_refs: Vec<String> = empty();
            match_mode: String = "lexical".into();
            backed: bool = true;
            read_shape: String = "flat_claims".into();
            inline_relations: Vec<String> = empty();
            inline_relation_count: i64 = 0;
            graph_contract_version: String = empty();
            ontology_version: String = empty();
            subgraph_versions: BTreeMap<String, i64> = empty();
            unsupported: Vec<JsonMap> = empty();
            warnings: Vec<String> = empty();
            as_of: Option<Timestamp> = None;
            detail: String = "compact".into();
            relations: String = "summary".into();
            effective_request: JsonMap = empty();
            fallback_context: JsonMap = empty();
            output_budget: JsonMap = empty();
        }
    }

    "potpie_context_engine.core.ports.resource_index" {
        DrainReport {
            profile: String;
            embedded: i64 = 0;
            remaining: i64 = 0;
            batches: i64 = 0;
            elapsed_ms: i64 = 0;
            detail: Option<String> = None;
            processed: i64 = 0;
        }

        IndexReport {
            doc: String;
            profile: String;
            sections: i64 = 0;
            chunks: i64 = 0;
            windows: i64 = 0;
            pending_embeddings: i64 = 0;
            removed_chunks: i64 = 0;
            detail: Option<String> = None;
        }

        ResourceIndexStatus {
            profile: String;
            ready: bool;
            capabilities: Vec<String> = empty();
            match_mode: String = "disabled".into();
            documents: i64 = 0;
            chunks: i64 = 0;
            windows: i64 = 0;
            pending_embeddings: i64 = 0;
            embedder: Option<String> = None;
            dimensions: Option<i64> = None;
            location: Option<String> = None;
            replica: Option<String> = None;
            shared_store: bool = false;
            detail: Option<String> = None;
        }
    }

    "potpie_context_engine.core.ports.resource_store" {
        Chunk {
            resource_id: String;
            doc: String;
            section: String;
            seq: i64;
            text: String;
            chars: i64;
            revision: i64;
            source_ref: Option<String> = None;
            page: Option<i64> = None;
            offset: Option<i64> = None;
        }

        ChunkRef {
            seq: i64;
            label: String;
            page: Option<i64> = None;
            offset: Option<i64> = None;
        }

        DocumentManifest {
            pot_id: String;
            doc: String;
            revision: i64;
            source_ref: Option<String>;
            source_kind: Option<String>;
            sections: Vec<SectionManifest> = empty();
            sections_added: Vec<String> = empty();
            sections_kept: Vec<String> = empty();
            sections_removed: Vec<String> = empty();
            warnings: Vec<String> = empty();
            pending_review_refs: Vec<String> = empty();
            pending_review_sections: Vec<String> = empty();
            pending_review_reason: Option<String> = None;
        }

        ResourceBatchResult {
            chunks: Vec<Chunk>;
            outcomes: Vec<ResourceReadOutcome>;
            status: String;
        }

        ResourceReadOutcome {
            resource_id: String;
            status: String;
            chunk_ids: Vec<String> = empty();
            errors: Vec<JsonMap> = empty();
        }

        ResourceStoreStatus {
            kind: String;
            ready: bool;
            location: Option<String> = None;
            documents: Option<i64> = None;
            detail: Option<String> = None;
        }

        SectionManifest {
            slug: String;
            title: String;
            summary: String;
            ordinal: i64;
            content_hash: String;
            chunks: Vec<ChunkRef> = empty();
            summary_pending: bool = false;
            revision: Option<i64> = None;
        }
    }

    "potpie_context_engine.core.resource_to_semantic" {
        ResourceDeleteResult {
            removed: bool;
            graph: Option<SemanticMutationResult> = None;
            review_required_claim_keys: Vec<String> = empty();
            review_marker_errors: Vec<String> = empty();
        }

        ResourceImportResult {
            manifest: DocumentManifest;
            graph: Option<SemanticMutationResult> = None;
            missing_claim_keys: Vec<String> = empty();
            scope_claim_count: Option<i64> = None;
            index: Option<IndexReport> = None;
            review_required_claim_keys: Vec<String> = empty();
            review_marker_errors: Vec<String> = empty();
        }
    }

    "potpie_context_engine.core.semantic_mutations" {
        SemanticMutationResult {
            ok: bool;
            status: String;
            risk: String;
            pot_id: String;
            auto_committed: bool = false;
            would_apply: Option<bool> = None;
            mutation_id: Option<String> = None;
            operations_accepted: i64 = 0;
            operations_applied: i64 = 0;
            mutations_applied: BTreeMap<String, i64> = empty();
            preview: Option<BTreeMap<String, i64>> = None;
            claim_keys: Vec<String> = empty();
            subgraphs: Vec<String> = empty();
            warnings: Vec<String> = empty();
            issues: Vec<SemanticMutationValidationIssue> = empty();
            detail: Option<String> = None;
            graph_contract_version: String = "v1.5".into();
            ontology_version: String = "2026-06-graph".into();
            plan_id: Option<String> = None;
            review_required_claim_keys: Vec<String> = empty();
        }

        SemanticMutationValidationIssue {
            code: String;
            message: String;
            severity: String = "error".into();
            op_index: Option<i64> = None;
        }
    }

    "potpie_context_engine.domain.ingestion_event_models" {
        EventReceipt {
            event_id: String;
            status: EventStatus;
            terminal_event: Option<IngestionEvent> = None;
            error: Option<String> = None;
            duplicate: bool = false;
            job_id: Option<String> = None;
            mutation_id: Option<String> = None;
            reconciliation: Option<Value> = None;
            extras: Option<JsonMap> = None;
        }

        IngestionEvent {
            event_id: String;
            pot_id: String;
            ingestion_kind: String;
            source_channel: String;
            source_system: String;
            event_type: String;
            action: String;
            source_id: String;
            dedup_key: Option<String>;
            status: EventStatus;
            stage: Option<EventStage>;
            submitted_at: Timestamp;
            started_at: Option<Timestamp>;
            completed_at: Option<Timestamp>;
            error: Option<String>;
            payload: JsonMap;
            metadata: JsonMap = empty();
            step_total: i64 = 0;
            step_done: i64 = 0;
            step_error: i64 = 0;
            provider: String = "github".into();
            provider_host: String = "github.com".into();
            repo_name: String = empty();
            source_event_id: Option<String> = None;
            job_id: Option<String> = None;
            correlation_id: Option<String> = None;
            idempotency_key: Option<String> = None;
            occurred_at: Option<Timestamp> = None;
            raw_status: Option<String> = None;
            actor: Option<Actor> = None;
        }
    }

    "potpie_context_engine.domain.nudge" {
        GraphNudgeResult {
            ok: bool;
            silent: bool;
            event: String;
            pot_id: String;
            inject_context: Option<String> = None;
            instruction: Option<String> = None;
            injected_keys: Vec<String> = empty();
            views_read: Vec<String> = empty();
            detail: Option<String> = None;
            graph_contract_version: String = "v1.5".into();
            ontology_version: String = "2026-06-graph".into();
        }
    }

    "potpie_context_engine.results" {
        DescribeResult {
            document: JsonMap = empty();
        }

        ExportSnapshotResult {
            pot_id: String;
            location: String;
            format_version: String = "2".into();
            entity_count: i64 = 0;
            claim_count: i64 = 0;
            metadata: JsonMap = empty();
            payload: Option<JsonMap> = None;
        }

        GraphJournalResult {
            document: JsonMap = empty();
        }

        ResetContextResult {
            context_id: String;
            reset: bool;
            resources_purged: Option<bool> = None;
            mutation_id: Option<String> = None;
            execution: Option<ExecutionMetadata> = None;
            resources_status: String = "not_configured".into();
            detail: Option<String> = None;
        }

        ResourceIndexRebuildResult {
            reports: Vec<IndexReport> = empty();
        }

        ResourceListResult {
            doc: String;
            sections: Vec<SectionManifest> = empty();
        }
    }
}

defaults! {
    GraphMutationDiff,
}
