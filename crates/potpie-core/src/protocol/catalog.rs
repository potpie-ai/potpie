//! The operation catalog, its schema document, and the typed payload and
//! result of each operation.

use std::borrow::Cow;

use serde::{Serialize, Serializer};
use serde_json::{json, Value};

use crate::protocol::error::ErrorCategory;
use crate::protocol::wire::{SchemaTypes, WireType};
use crate::protocol::{requests, results, PROTOCOL_VERSION};

/// The layout version of [`schema_document`], not of the protocol.
const SCHEMA_FORMAT: u32 = 1;

/// What an operation may touch, which decides what it locks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Safety {
    /// Share read access to the pot.
    ContextRead,
    /// Take exclusive access to change the pot.
    ContextMutation,
    /// Take exclusive access to a resource.
    ResourceMutation,
    /// Read the pot while holding exclusive access to a resource.
    ContextReadResourceWrite,
}

impl Safety {
    /// Returns the schema spelling of the lock policy.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ContextRead => "shared_context_read",
            Self::ContextMutation => "exclusive_context_mutation",
            Self::ResourceMutation => "exclusive_resource_mutation",
            Self::ContextReadResourceWrite => "shared_context_read_exclusive_resource_write",
        }
    }
}

/// The resource an operation locks besides its pot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LockedResource {
    /// Resource namespace for the lock key.
    pub kind: &'static str,
    /// The request field that identifies it.
    pub field: &'static str,
}

/// Admission and validation rules for one catalog entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OperationSpec {
    /// Access needed to execute the operation.
    pub safety: Safety,
    /// Whether it runs only with a matching [`crate::protocol::DestructiveIntent`].
    pub destructive: bool,
    /// Whether it runs in one selected pot.
    pub context_required: bool,
    /// Additional lock to acquire, if any.
    pub resource: Option<LockedResource>,
}

#[derive(Clone, Copy)]
enum Flag {
    Destructive,
    Contextless,
}

macro_rules! operations {
    ($(
        $name:ident = $wire:literal : $request:ident => $result:ident,
        $safety:ident $([$($flag:ident),*])? $(on $kind:literal by $field:literal)?;
    )*) => {
        /// An engine or host operation in the frozen catalog.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[cfg_attr(kani, derive(kani::Arbitrary))]
        #[repr(u8)]
        pub enum Operation { $(
            #[doc = concat!("`", $wire, "` accepts [`requests::", stringify!($request), "`] and returns [`results::", stringify!($result), "`].")]
            $name
        ),* }

        impl Operation {
            /// Every operation in catalog order.
            pub const ALL: &'static [Self] = &[$(Self::$name),*];

            /// Returns the operation name sent on the wire.
            pub const fn as_str(self) -> &'static str {
                match self { $(Self::$name => $wire),* }
            }

            /// Looks up an exact wire name.
            pub fn from_name(name: &str) -> Option<Self> {
                match name { $($wire => Some(Self::$name),)* _ => None }
            }

            /// Returns admission rules for this operation.
            pub const fn spec(self) -> OperationSpec {
                match self {$(
                    Self::$name => {
                        const FLAGS: &[Flag] = &[$($(Flag::$flag),*)?];
                        #[allow(unused_mut, unused_assignments)]
                        const RESOURCE: Option<LockedResource> = {
                            let mut resource = None;
                            $(resource = Some(LockedResource { kind: $kind, field: $field });)?
                            resource
                        };
                        OperationSpec {
                            safety: Safety::$safety,
                            destructive: has(FLAGS, Flag::Destructive),
                            context_required: !has(FLAGS, Flag::Contextless),
                            resource: RESOURCE,
                        }
                    }
                )*}
            }

            fn schemas(self, types: &mut SchemaTypes) -> (Value, Value) {
                match self {$(
                    Self::$name => (
                        requests::$request::schema(types),
                        results::$result::schema(types),
                    ),
                )*}
            }
        }

        /// The typed request payload of one operation.
        // It is built once per request and then matched, so a box per payload
        // would cost an allocation and save no copy that matters.
        #[allow(clippy::large_enum_variant)]
        #[derive(Debug, Clone, PartialEq)]
        pub enum Payload { $(
            #[doc = concat!("Arguments for `", $wire, "`.")]
            $name(requests::$request)
        ),* }

        impl Payload {
            /// Identifies the operation that accepts this request.
            pub const fn operation(&self) -> Operation {
                match self { $(Self::$name(_) => Operation::$name),* }
            }

            pub(crate) fn decode(
                operation: Operation,
                raw: &str,
            ) -> Result<Self, crate::protocol::decode::PayloadError> {
                match operation {$(
                    Operation::$name => crate::protocol::decode::strict(raw).map(Self::$name),
                )*}
            }
        }

        /// Writes the compact form, without the fields that equal their default.
        impl Serialize for Payload {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                match self { $(Self::$name(payload) => payload.serialize_compact(serializer)),* }
            }
        }

        /// The typed result of one operation.
        #[allow(clippy::large_enum_variant)]
        #[derive(Debug, Clone, PartialEq)]
        pub enum OperationResult { $(
            #[doc = concat!("Successful reply to `", $wire, "`.")]
            $name(results::$result)
        ),* }

        impl OperationResult {
            /// Identifies the operation that produced this result.
            pub const fn operation(&self) -> Operation {
                match self { $(Self::$name(_) => Operation::$name),* }
            }

            pub(crate) fn decode(operation: Operation, raw: &str) -> serde_json::Result<Self> {
                match operation {$(
                    Operation::$name => serde_json::from_str(raw).map(Self::$name),
                )*}
            }
        }

        impl Serialize for OperationResult {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                match self { $(Self::$name(result) => result.serialize(serializer)),* }
            }
        }
    };
}

const fn has(flags: &[Flag], wanted: Flag) -> bool {
    let mut index = 0;
    while index < flags.len() {
        if flags[index] as u8 == wanted as u8 {
            return true;
        }
        index += 1;
    }
    false
}

operations! {
    ApplyPreview = "apply_preview": ApplyPreviewRequest => GraphJournalResult, ContextMutation [Destructive];
    Catalog = "catalog": CatalogRequest => GraphCatalogResult, ContextRead;
    Commit = "commit": CommitRequest => GraphMutationCommitResult, ContextMutation;
    CommitShow = "commit_show": CommitShowRequest => GraphJournalResult, ContextRead;
    CommitStatus = "commit_status": CommitStatusRequest => GraphMutationCommitResult, ContextRead;
    Commits = "commits": CommitsRequest => GraphJournalResult, ContextRead;
    DataPlaneStatus = "data_plane_status": DataPlaneStatusRequest => DataPlaneStatus, ContextRead;
    Describe = "describe": DescribeRequest => DescribeResult, ContextRead [Contextless];
    DisableRollback = "disable_rollback": DisableRollbackRequest => GraphJournalResult, ContextMutation;
    ExportSnapshot = "export_snapshot": ExportSnapshotRequest => ExportSnapshotResult, ContextReadResourceWrite on "snapshot_destination" by "destination";
    GraphSlice = "graph_slice": GraphSliceRequest => GraphSlice, ContextRead;
    History = "history": HistoryRequest => GraphHistoryResult, ContextRead;
    ImportSnapshot = "import_snapshot": ImportSnapshotRequest => SnapshotManifest, ContextMutation [Destructive];
    InboxAdd = "inbox_add": InboxAddRequest => GraphInboxResult, ContextMutation;
    InboxClaim = "inbox_claim": InboxClaimRequest => GraphInboxResult, ContextMutation;
    InboxClose = "inbox_close": InboxCloseRequest => GraphInboxResult, ContextMutation;
    InboxList = "inbox_list": InboxListRequest => GraphInboxResult, ContextRead;
    InboxMarkApplied = "inbox_mark_applied": InboxMarkAppliedRequest => GraphInboxResult, ContextMutation;
    InboxMarkRejected = "inbox_mark_rejected": InboxMarkRejectedRequest => GraphInboxResult, ContextMutation;
    InboxShow = "inbox_show": InboxShowRequest => GraphInboxResult, ContextRead;
    Inspect = "inspect": InspectRequest => GraphSlice, ContextRead;
    JournalStatus = "journal_status": JournalStatusRequest => GraphJournalResult, ContextRead;
    Mutate = "mutate": MutateRequest => SemanticMutationResult, ContextMutation;
    Neighborhood = "neighborhood": NeighborhoodRequest => GraphSlice, ContextRead;
    Nudge = "nudge": NudgeRequest => GraphNudgeResult, ContextMutation;
    ProcessingStatus = "processing_status": ProcessingStatusRequest => IngestionEvent, ContextRead;
    Propose = "propose": ProposeRequest => GraphMutationProposal, ContextMutation;
    Quality = "quality": QualityRequest => GraphQualityResult, ContextRead;
    Read = "read": ReadRequest => GraphReadResult, ContextRead;
    RebuildCommits = "rebuild_commits": RebuildCommitsRequest => GraphJournalResult, ContextMutation;
    Record = "record": RecordRequest => RecordReceipt, ContextMutation;
    Repair = "repair": RepairRequest => RepairReport, ContextMutation [Destructive];
    ResetContext = "reset_context": ResetContextRequest => ResetContextResult, ContextMutation [Destructive];
    Resolve = "resolve": ResolveRequest => AgentEnvelope, ContextRead;
    ResourceGet = "resource_get": ResourceGetRequest => ResourceBatchResult, ContextRead;
    ResourceImport = "resource_import": ResourceImportRequest => ResourceImportResult, ContextMutation;
    ResourceIndexBuild = "resource_index_build": ResourceIndexBuildRequest => DrainReport, ContextReadResourceWrite on "resource_index" by "doc";
    ResourceIndexRebuild = "resource_index_rebuild": ResourceIndexRebuildRequest => ResourceIndexRebuildResult, ContextReadResourceWrite on "resource_index" by "doc";
    ResourceIndexStatus = "resource_index_status": ResourceIndexStatusRequest => ResourceIndexStatus, ContextRead;
    ResourceList = "resource_list": ResourceListRequest => ResourceListResult, ContextRead;
    ResourceRm = "resource_rm": ResourceRmRequest => ResourceDeleteResult, ContextMutation [Destructive];
    ResourceStatus = "resource_status": ResourceStatusRequest => ResourceStoreStatus, ContextRead;
    RevertPreview = "revert_preview": RevertPreviewRequest => GraphJournalResult, ContextMutation;
    RollbackPreview = "rollback_preview": RollbackPreviewRequest => GraphJournalResult, ContextMutation;
    Search = "search": SearchRequest => AgentEnvelope, ContextRead;
    SearchEntities = "search_entities": SearchEntitiesRequest => GraphEntitySearchResult, ContextRead;
    SubmitArtifact = "submit_artifact": SubmitArtifactRequest => EventReceipt, ContextMutation;
    SubmitEvent = "submit_event": SubmitEventRequest => EventReceipt, ContextMutation;
    VerifyCommit = "verify_commit": VerifyCommitRequest => GraphIngestionVerificationResult, ContextRead;
    HostGrantList = "host.grant_list": GrantListRequest => GrantListResult, ContextRead;
    HostGrantRevoke = "host.grant_revoke": GrantRevokeRequest => GrantRevokeResult, ResourceMutation on "pot_grant" by "actor_id";
    HostGrantSet = "host.grant_set": GrantSetRequest => PotGrantInfo, ResourceMutation on "pot_grant" by "actor_id";
    HostPotCreate = "host.pot_create": PotCreateRequest => PotInfo, ResourceMutation [Contextless] on "pot_name" by "name";
    HostPotList = "host.pot_list": PotListRequest => PotListResult, ContextRead [Contextless];
    HostPotStatus = "host.pot_status": PotStatusRequest => PotAggregateStatus, ContextRead;
    HostPotUse = "host.pot_use": PotUseRequest => PotInfo, ResourceMutation on "actor_pointer" by "selector";
    HostRepoDefaultClear = "host.repo_default_clear": RepoDefaultClearRequest => RepoDefaultClearResult, ResourceMutation [Contextless] on "repo_binding" by "repo";
    HostRepoDefaultSet = "host.repo_default_set": RepoDefaultSetRequest => RepoDefaultResult, ResourceMutation on "repo_binding" by "repo";
    HostSourceAdd = "host.source_add": SourceAddRequest => SourceInfo, ContextMutation;
    HostSourceList = "host.source_list": SourceListRequest => SourceListResult, ContextRead;
    HostSourceRemove = "host.source_remove": SourceRemoveRequest => SourceRemoveResult, ContextMutation;
    HostWhoami = "host.whoami": WhoamiRequest => WhoamiResult, ContextRead [Contextless];
}

impl Operation {
    /// Returns whether the host handles this operation outside the engine.
    pub fn is_host(self) -> bool {
        self >= Self::HostGrantList
    }
}

/// The operations a host serves, as one bit each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(kani, derive(kani::Arbitrary))]
pub struct OperationSet(u64);

const _: () = assert!(Operation::ALL.len() <= 64);

impl OperationSet {
    /// No supported operations.
    pub const EMPTY: Self = Self(0);
    /// Operations implemented by the engine.
    pub const ENGINE: Self = Self((1 << Operation::HostGrantList as u8) - 1);
    /// Operations provided by the host.
    pub const HOST: Self = Self(((1 << Operation::ALL.len()) - 1) & !Self::ENGINE.0);

    /// Includes one more operation in the returned set.
    #[must_use]
    pub const fn with(self, operation: Operation) -> Self {
        Self(self.0 | 1 << operation as u8)
    }

    /// Combines two sets without duplicates.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Tests membership in this set.
    pub const fn contains(self, operation: Operation) -> bool {
        self.0 & (1 << operation as u8) != 0
    }

    /// Visits selected operations in catalog order.
    pub fn iter(self) -> impl Iterator<Item = Operation> {
        Operation::ALL
            .iter()
            .copied()
            .filter(move |operation| self.contains(*operation))
    }
}

/// The controls of a host process. They are not catalog operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(kani, derive(kani::Arbitrary))]
pub enum Control {
    /// Negotiate compatibility with one daemon boot.
    Handshake,
    /// Read the daemon's current state.
    Status,
    /// Request an orderly stop.
    Shutdown,
}

impl Control {
    /// Returns the control name used on the wire.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Handshake => "daemon.handshake",
            Self::Status => "daemon.status",
            Self::Shutdown => "daemon.shutdown",
        }
    }

    /// Looks up a control by wire name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "daemon.handshake" => Some(Self::Handshake),
            "daemon.status" => Some(Self::Status),
            "daemon.shutdown" => Some(Self::Shutdown),
            _ => None,
        }
    }
}

/// Whether `name` is `ext.<vendor>.<operation>` in lower case.
pub fn is_extension_name(name: &str) -> bool {
    fn identifier(part: &str) -> bool {
        part.starts_with(|first: char| first.is_ascii_lowercase())
            && part
                .bytes()
                .all(|byte| matches!(byte, b'a'..=b'z' | b'0'..=b'9' | b'_'))
    }
    name.strip_prefix("ext.")
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(vendor, operation)| identifier(vendor) && identifier(operation))
}

/// What one host serves. Anything else is `operation_unknown`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Served {
    /// Catalog operations accepted by this endpoint.
    pub operations: OperationSet,
    /// Extension names. The host that registers one owns its schema.
    pub extensions: Cow<'static, [Cow<'static, str>]>,
}

impl Served {
    /// Advertises catalog operations without any extensions.
    pub const fn catalog(operations: OperationSet) -> Self {
        Self {
            operations,
            extensions: Cow::Borrowed(&[]),
        }
    }
}

/// The wire contract of every operation, in the format of
/// `tests/contracts/operation_schema_baseline.json`.
pub fn schema_document() -> Value {
    let mut types = SchemaTypes::new();
    let mut operations = serde_json::Map::new();
    for &operation in Operation::ALL {
        let spec = operation.spec();
        let (request, result) = operation.schemas(&mut types);
        operations.insert(
            operation.as_str().to_owned(),
            json!({
                "family": if operation.is_host() { "host" } else { "engine" },
                "safety": spec.safety.as_str(),
                "destructive": spec.destructive,
                "context_required": spec.context_required,
                "resource_type": spec.resource.map(|resource| resource.kind),
                "resource_identity_fields":
                    spec.resource.map(|resource| resource.field).as_slice(),
                "request": request,
                "result": result,
            }),
        );
    }
    let mut categories: Vec<_> = ErrorCategory::ALL.iter().map(|one| one.as_str()).collect();
    categories.sort_unstable();
    json!({
        "format": SCHEMA_FORMAT,
        "protocol_version": PROTOCOL_VERSION,
        "error_categories": categories,
        "operations": operations,
        "types": types,
    })
}
