# Potpie Public & Internal Interface Specifications (Phase 0)

This specification freezes the public people-facing surfaces (C1–C6) and the internal Rust storage trait boundary (`potpie-store-api`) before implementation begins.

## 1. CLI Contract (`potpie`, `potpie-daemon`)

### Global Options & Exit Codes

- Global flags: `--json`, `--verbose` / `-v`, `--host local|managed`, `--version`.
- Exit codes (unchanged from `potpie/cli/commands/_common.py`):
  - `0` (`EXIT_OK`): success
  - `1` (`EXIT_VALIDATION`): validation, usage, or cancellation error
  - `2` (`EXIT_UNAVAILABLE`): daemon, backend, or host unavailable
  - `3` (`EXIT_DEGRADED`): partial/degraded answer
  - `4` (`EXIT_AUTH`): authentication or authorization failure
- Structured JSON error shape when `--json` is set:
  ```json
  {
    "ok": false,
    "error": {
      "code": "string",
      "message": "string",
      "detail": "optional string or object",
      "recommended_next_action": "optional string"
    }
  }
  ```

### Supported Command Groups

- Agent door: `resolve`, `search`, `record`, `status`
- Bootstrap & config: `setup`, `doctor`, `whoami`, `use`, `config list|get|set|unset|explain`
- Graph workbench: `graph catalog|describe|read|search-entities|neighborhood|propose|commit|bulk apply|history|quality|inbox|export|import|repair|nudge|status|commits|commit-show|revert|rollback|apply-preview|journal-status|disable-rollback|rebuild-commits`
- Timeline: `timeline recent`
- Resources & code: `resource discover|parse|import|get|list|rm|index status|build|rebuild`, `code outline|symbols|search`
- Control plane: `pot`, `source`, `host`, `daemon`, `backend` (implemented profiles only), `skills`, `ledger`, `ui`, `telemetry`
- Auth: `login`, `logout`, `auth`, `github`, `gitlab`, `linear`, `jira`, `confluence`, `gitbucket`
- Pruned per C1: unimplemented `cloud` placeholder group and stub backend profiles (`postgres`, `chroma`, `hosted`).

## 2. Wire Protocol & Local HTTP Surfaces

### Typed Operation Endpoint (`POST /v1/operations`)

- Transport: local private Unix domain socket (`<home>/daemon.sock`, `0600`) or loopback TCP on Windows; HTTPS for managed hosts.
- Auth: `Authorization: Bearer <token>` (256-bit per-boot local secret in `<home>/daemon.credential`).
- Payload limit: `DEFAULT_MAX_REQUEST_BYTES = 64 MiB`; oversized payloads return `request_too_large`.
- Handshake: `daemon.handshake` exchanges `protocol_min..=protocol_max`, `instance_id`, `lifecycle_state`, `operation_catalog_fingerprint`, and `compatibility_ticket` (control-scoped when fingerprints differ, allowing `daemon.status` and `daemon.shutdown`).
- Evolution rules (matching `potpie/runtime/codec.py` and `tests/contracts/operation_schema_baseline.json`):
  - Requests omit default-valued fields recursively.
  - Servers reject unknown request fields with `request_fields_unsupported` naming each dotted path and reject unknown operations with `operation_unknown`.
  - Clients decode responses leniently (unknown fields ignored, missing fields take defaults).
  - Server-only journal/restore types (`CommitReceipt`, `JournalRecord`, `RecordChange`, `RestorePlan`, `RestoreRecord`, `RollbackPreview`, `RollbackRequest`) MUST NOT implement `serde::Deserialize` on wire request types.

### Local Explorer UI API (`/ui/api/*`)

- Routes preserved verbatim from `potpie/daemon/http/ui/router.py`:
  `GET /ui/api/pots`, `POST /ui/api/handoff`, `GET /ui/api/catalog`, `GET /ui/api/status`, `GET /ui/api/search`, `GET /ui/api/graph`, `GET /ui/api/neighborhood`, `GET /ui/api/read`, `POST /ui/api/telemetry/session`, and commit/preview routes under `/ui/api/commits/*`.
- Protected at the router level by `require_ui_credential` + `require_same_origin`. Serves prebuilt Vite static assets from `potpie/daemon/http/ui/frontend/dist/`.

## 3. Home Directory & On-Disk Compatibility (`$CONTEXT_ENGINE_HOME` / `~/.potpie`)

- Preserved JSON files (atomic temp-file + `fsync` + rename, `0600` on sensitive files, fail-closed on unreadable/corrupt JSON):
  - `config.json` (17 typed settings in `SETTINGS`, 5-layer precedence `request > pot > env > global > default`)
  - `cli_hosts.json` (active origin `local|managed`, managed endpoint + token + insecure opt-in, `.corrupt` quarantine on `host clear`)
  - `discovery.json` (`schema_version: 1`), `daemon.credential`, `daemon.pid`, `daemon.runtime.lock`
  - `skill_manifest_<agent>_<scope>.json`
  - `format.json` (home data format version + backup metadata)
- Portable snapshot format: **Snapshot v2** (`format_version: "2"`, deterministic sorted entities and claims with physical `record_id` incarnation identities).

## 4. Python SDK & PyPI Packaging (`potpie-py`)

- Built with `maturin` and `pyo3/abi3-py312` (one wheel per OS/arch for Python 3.12, 3.13, 3.14+).
- Wheel bundles native `potpie` and `potpie-daemon` executables plus the compiled PyO3 module unifying `potpie_context_engine` and `potpie_parsing`.
- Every Rust call releases the Python GIL (`py.allow_threads` / async runtime bridge).
- Public Python surface:
  - `potpie_context_engine`: `ContextEngine`, `ContextIdentity`, `EngineConfig`, `Outcome` (`Success` / `Failure`), `DomainError`, `DependencyError`, `EngineLifecycleError`, `DEFAULT_GRAPH_DEFINITION`, `create_engine`.
  - `potpie_context_engine.api`: frozen request/result DTOs, `AgentContextService`, `GraphWorkbenchService`, `DefaultGraphService`, `ResourceFacade`, `RankingService`, ontology catalog helpers.
  - `potpie.runtime.hosting`: `OperationEndpoint`, `OperationCoordinator`, `ContextResourceManager`, plus Python callback hooks for managed-host `RequestAuthenticator`, `ActorPotCatalog`, `OperationAuthorizer`, `HostOperationHandler`, and `HostExtension`.
  - `potpie_parsing`: unchanged native parsing API + Python `Parser` plugin registry.

## 5. Internal Rust Storage Trait Contract (`potpie-store-api`)

All storage implementations (`potpie-store-memory`, `potpie-store-lmdb`, `potpie-store-sqlite`, `potpie-store-redb`, `potpie-store-falkordb`) implement these narrow traits and MUST pass the shared conformance test suite in `potpie-store-api`.

### Core Write Door & Receipt Types

```rust
pub enum WriteDisposition {
    /// This call's transaction actually wrote the batch and bumped revision.
    Applied,
    /// An existing durable receipt matched (pot_id, mutation_id, batch_fingerprint);
    /// no graph write occurred and revision was unchanged.
    Replayed,
}

pub struct AppliedMutation {
    pub disposition: WriteDisposition,
    pub revision: Revision,
    pub result: MutationResult,
}

pub trait GraphMutationDoor: Send + Sync {
    fn current_version(&self, pot_id: &PotId) -> Result<Revision, StoreError>;

    fn lookup_execution(
        &self,
        pot_id: &PotId,
        mutation_id: &MutationId,
        batch_fingerprint: &Fingerprint,
    ) -> Result<MutationExecutionLookup, StoreError>;

    /// Atomic boundary governed by GraphWrite.tla:
    /// 1. Check receipt for (pot_id, mutation_id).
    ///    - Same fingerprint => return AppliedMutation { disposition: Replayed, .. }
    ///    - Different fingerprint => Err(StoreError::MutationExecutionReuse)
    /// 2. Check current_version == expected_version.
    ///    - Mismatch => Err(StoreError::VersionConflict { expected, actual })
    /// 3. Apply entities + exact frozen claim closures + new incarnations,
    ///    increment revision by 1 (if batch has work), persist durable receipt,
    ///    and publish journal entry in ONE atomic transaction.
    fn compare_and_apply(
        &self,
        pot_id: &PotId,
        expected_version: Revision,
        prepared: &PreparedMutation,
        provenance: Option<&ProvenanceContext>,
    ) -> Result<AppliedMutation, StoreError>;

    /// Refuses if an active journal capture / resource guard exists.
    /// Otherwise checks receipt first, wipes live entities and claims,
    /// increments revision by 1, and preserves all prior receipts.
    fn reset_pot(
        &self,
        pot_id: &PotId,
        mutation_id: Option<&MutationId>,
    ) -> Result<AppliedMutation, StoreError>;
}
```

### Query, Inspection, Analytics, Snapshot & Journal Traits

```rust
pub trait ClaimQuery: Send + Sync {
    fn find_claims(&self, filter: &ClaimQueryFilter) -> Result<Vec<ClaimRow>, StoreError>;
    fn entity_labels(&self, pot_id: &PotId, keys: &[EntityKey]) -> Result<BTreeMap<EntityKey, Vec<EntityLabel>>, StoreError>;
    fn entity_properties_many(&self, pot_id: &PotId, keys: &[EntityKey]) -> Result<BTreeMap<EntityKey, BTreeMap<String, serde_json::Value>>, StoreError>;
}

pub trait GraphInspection: Send + Sync {
    fn neighborhood(&self, pot_id: &PotId, walk: &Walk) -> Result<GraphSlice, StoreError>;
    fn overview(&self, pot_id: &PotId, view: &Overview) -> Result<GraphSlice, StoreError>;
    fn slice(&self, filter: &ClaimQueryFilter) -> Result<GraphSlice, StoreError>;
    fn path(&self, pot_id: &PotId, from: &EntityKey, to: &EntityKey, max_depth: u8) -> Result<Option<GraphSlice>, StoreError>;
}

pub trait GraphAnalytics: Send + Sync {
    fn counts(&self, pot_id: &PotId) -> Result<GraphCounts, StoreError>;
    fn freshness(&self, pot_id: &PotId) -> Result<GraphFreshness, StoreError>;
    /// Sums up the claims of a pot where they are stored.
    fn claim_summary(&self, pot_id: &PotId) -> Result<ClaimSummary, StoreError>;
}

pub trait GraphSnapshot: Send + Sync {
    fn export_snapshot(&self, pot_id: &PotId) -> Result<SnapshotV2, StoreError>;
    fn import_snapshot(&self, pot_id: &PotId, snapshot: &SnapshotV2, expected_version: Revision) -> Result<AppliedMutation, StoreError>;
}

pub trait GraphJournal: Send + Sync {
    fn journal_status(&self, pot_id: &PotId) -> Result<JournalState, StoreError>;
    fn list_commits(&self, pot_id: &PotId, limit: usize) -> Result<Vec<CommitSummary>, StoreError>;
    fn get_commit(&self, pot_id: &PotId, commit_id: &str) -> Result<Option<CommitDetail>, StoreError>;
    fn create_restore_preview(&self, pot_id: &PotId, target_commit_id: &str, mode: RestoreMode) -> Result<StoredRollbackPreview, StoreError>;
    fn apply_restore_preview(&self, pot_id: &PotId, preview_id: &str) -> Result<AppliedMutation, StoreError>;
}
```

### Plan, Inbox, Resource, Vector & Embedder Traits

```rust
pub enum ReserveOutcome {
    /// Caller's plan became the new owner of (pot_id, idempotency_key).
    Reserved(PlanRecord),
    /// An existing owner matched request_fingerprint and was returned.
    ExistingOwner(PlanRecord),
}

pub trait PlanStore: Send + Sync {
    fn get(&self, pot_id: &PotId, plan_id: &PlanId) -> Result<Option<PlanRecord>, StoreError>;
    fn list(&self, pot_id: &PotId) -> Result<Vec<PlanRecord>, StoreError>;
    fn save(&self, record: &PlanRecord) -> Result<(), StoreError>;
    fn compare_and_set(&self, expected: &PlanRecord, replacement: &PlanRecord) -> Result<bool, StoreError>;
    fn get_reservation(&self, pot_id: &PotId, idempotency_key: &str) -> Result<Option<PlanRecord>, StoreError>;
    /// Atomic reservation governed by IdempotencyKeyV2.tla.
    /// When `retire_failed_owner` is true, an existing owner with the same
    /// request_fingerprint whose status is `Conflict` or `Expired` (and never landed)
    /// is atomically demoted (`reserves = false`) as the new record becomes owner.
    fn reserve_idempotency(
        &self,
        record: &PlanRecord,
        idempotency_key: &str,
        request_fingerprint: &Fingerprint,
        retire_failed_owner: bool,
    ) -> Result<ReserveOutcome, StoreError>;
}

pub trait InboxStore: Send + Sync {
    fn add_inbox_item(&self, item: &InboxItem) -> Result<(), StoreError>;
    fn get_inbox_item(&self, pot_id: &PotId, item_id: &str) -> Result<Option<InboxItem>, StoreError>;
    fn list_inbox_items(&self, pot_id: &PotId, filter: &InboxFilter, limit: usize) -> Result<Vec<InboxItem>, StoreError>;
    /// Claims or closes an item by INB-1 to INB-4, in one transaction.
    fn change_inbox_item(&self, pot_id: &PotId, item_id: &str, change: &InboxChange) -> Result<Option<(InboxItem, Option<InboxRefusal>)>, StoreError>;
}

pub trait VectorIndex: Send + Sync {
    fn upsert(&self, pot_id: &PotId, id: u32, vector: &[f32]) -> Result<(), StoreError>;
    fn remove(&self, pot_id: &PotId, id: u32) -> Result<(), StoreError>;
    /// Pre-filtered top-k similarity search over candidate internal IDs.
    fn search_filtered(&self, pot_id: &PotId, query: &[f32], candidates: &roaring::RoaringBitmap, k: usize) -> Result<Vec<(u32, f32)>, StoreError>;
}

pub trait Embedder: Send + Sync {
    fn dimensions(&self) -> usize;
    fn embed(&self, text: &str) -> Result<Vec<f32>, StoreError>;
    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, StoreError>;
}
```
