//! Canonical Potpie ontology catalog with compile-time coherence checks.
//!
//! Implements invariants `ONT-1` through `ONT-4` from
//! `spec/rust-port/core-invariants.md`, mirroring
//! `potpie_context_engine/core/ontology.py` and `graph_contract.py`.

use serde::{Deserialize, Serialize};

/// Version accepted on semantic mutation requests.
pub const GRAPH_CONTRACT_VERSION: &str = "v1.5";
/// Version of the entity and relationship definitions.
pub const ONTOLOGY_VERSION: &str = "2026-06-graph";

/// Rule for deriving an entity key from its input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdentityClass {
    /// Use an ID assigned by another system.
    ExternalId,
    /// Normalize a name to a slug.
    SlugAlias,
    /// Use a digest of the content.
    ContentHash,
}

/// Provenance category that determines evidence requirements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TruthClass {
    /// Fact established by an authoritative source.
    AuthoritativeFact,
    /// Observation from a named source.
    SourceObservation,
    /// Assertion made by an agent.
    AgentClaim,
    /// Choice recorded on behalf of a user.
    UserDecision,
    /// Rule or convention to follow.
    Preference,
    /// Occurrence at a point in time.
    TimelineEvent,
    /// Issue reported by a quality check.
    QualityFinding,
}

/// How directly the available material supports a claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceStrength {
    /// Possible explanation without direct support.
    Speculative,
    /// Conclusion drawn from other observations.
    Inferred,
    /// Explicit assertion.
    Stated,
    /// Assertion backed by an attestation.
    Attested,
    /// Result reproducible from the source.
    Deterministic,
}

impl EvidenceStrength {
    /// Evidence tiers supported by the ontology.
    pub const ALL: [EvidenceStrength; 5] = [
        EvidenceStrength::Speculative,
        EvidenceStrength::Inferred,
        EvidenceStrength::Stated,
        EvidenceStrength::Attested,
        EvidenceStrength::Deterministic,
    ];

    /// Returns the wire name of the tier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Deterministic => "deterministic",
            Self::Attested => "attested",
            Self::Stated => "stated",
            Self::Inferred => "inferred",
            Self::Speculative => "speculative",
        }
    }

    /// Returns the numeric strength used in ranking.
    pub const fn score(self) -> f64 {
        match self {
            Self::Deterministic => 1.00,
            Self::Attested => 0.80,
            Self::Stated => 0.60,
            Self::Inferred => 0.45,
            Self::Speculative => 0.20,
        }
    }

    /// Parses a known evidence tier.
    pub fn from_str_opt(value: &str) -> Option<Self> {
        match value {
            "deterministic" => Some(Self::Deterministic),
            "attested" => Some(Self::Attested),
            "stated" => Some(Self::Stated),
            "inferred" => Some(Self::Inferred),
            "speculative" => Some(Self::Speculative),
            _ => None,
        }
    }
}

impl TruthClass {
    /// Truth categories supported by this contract.
    pub const ALL: [TruthClass; 7] = [
        Self::AuthoritativeFact,
        Self::SourceObservation,
        Self::AgentClaim,
        Self::UserDecision,
        Self::Preference,
        Self::TimelineEvent,
        Self::QualityFinding,
    ];

    /// Returns the wire name of the category.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AuthoritativeFact => "authoritative_fact",
            Self::SourceObservation => "source_observation",
            Self::AgentClaim => "agent_claim",
            Self::UserDecision => "user_decision",
            Self::Preference => "preference",
            Self::TimelineEvent => "timeline_event",
            Self::QualityFinding => "quality_finding",
        }
    }

    /// ONT-4: deterministic total map from TruthClass to EvidenceStrength.
    pub const fn evidence_strength(self) -> EvidenceStrength {
        match self {
            Self::AuthoritativeFact | Self::SourceObservation => EvidenceStrength::Deterministic,
            Self::UserDecision | Self::Preference | Self::TimelineEvent => {
                EvidenceStrength::Attested
            }
            Self::AgentClaim => EvidenceStrength::Stated,
            Self::QualityFinding => EvidenceStrength::Inferred,
        }
    }

    /// MUT-2: objective external/code truth classes require strong evidence.
    pub const fn requires_strong_evidence(self) -> bool {
        matches!(self, Self::AuthoritativeFact | Self::SourceObservation)
    }

    /// Parses a known truth category.
    pub fn from_str_opt(value: &str) -> Option<Self> {
        match value {
            "authoritative_fact" => Some(Self::AuthoritativeFact),
            "source_observation" => Some(Self::SourceObservation),
            "agent_claim" => Some(Self::AgentClaim),
            "user_decision" => Some(Self::UserDecision),
            "preference" => Some(Self::Preference),
            "timeline_event" => Some(Self::TimelineEvent),
            "quality_finding" => Some(Self::QualityFinding),
            _ => None,
        }
    }
}

/// Origin used to decide if evidence meets a claim's requirements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceAuthority {
    /// Repository metadata such as a commit.
    RepositoryMetadata,
    /// Source code that defines the behavior.
    AuthoritativeCode,
    /// Records maintained by another system.
    ExternalSystem,
    /// Output of an automated build or test.
    CiRun,
    /// Statement supplied by a user.
    UserStatement,
    /// Observation reported by an agent.
    AgentObservation,
}

impl SourceAuthority {
    /// Checks whether this source qualifies as strong evidence.
    pub const fn is_strong(self) -> bool {
        matches!(
            self,
            Self::RepositoryMetadata
                | Self::AuthoritativeCode
                | Self::ExternalSystem
                | Self::CiRun
                | Self::UserStatement
        )
    }
}

/// Change a caller can request through the semantic API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticMutationOp {
    /// Create an entity or update its attributes.
    UpsertEntity,
    /// Assert a relation between two entities.
    LinkEntities,
    /// Record a fact with provenance.
    AssertClaim,
    /// Add an occurrence to the timeline.
    AppendEvent,
    /// Close a relationship at an effective time.
    EndRelationValidity,
    /// Withdraw a previous assertion.
    RetractClaim,
    /// Replace an assertion with another.
    SupersedeClaim,
    /// Consolidate two identities for the same entity.
    MergeDuplicateEntities,
    /// Change selected attributes of an entity.
    PatchEntity,
    /// Move an entity between named states.
    TransitionState,
}

/// Kind of graph entity and its key rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum EntityLabel {
    /// Source repository.
    Repository,
    /// Running application or service.
    Service,
    /// Deployment environment.
    Environment,
    /// Persistent storage system.
    DataStore,
    /// Group of machines or workloads.
    Cluster,
    /// Component another component needs.
    Dependency,
    /// Interface offered to consumers.
    APIContract,
    /// Component that connects two interfaces.
    Adapter,
    /// Named configuration setting.
    ConfigVariable,
    /// Destination for a deployment.
    DeploymentTarget,
    /// File or symbol in a codebase.
    CodeAsset,
    /// Product capability.
    Feature,
    /// Group responsible for work.
    Team,
    /// Individual contributor.
    Person,
    /// Event or unit of work.
    Activity,
    /// Time range for grouping events.
    Period,
    /// Convention to follow within a scope.
    Preference,
    /// Rule that applies within a scope.
    Policy,
    /// Recognizable set of failure symptoms.
    BugPattern,
    /// Remedy for a failure.
    Fix,
    /// Recorded choice and rationale.
    Decision,
    /// Imported document as a whole.
    Document,
    /// Addressable part of a document.
    DocumentSection,
    /// Statement about a subject.
    Observation,
    /// Problem found during a quality check.
    QualityIssue,
}

/// Identity and classification rules for one label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntityTypeSpec {
    /// Label described by these rules.
    pub label: EntityLabel,
    /// Canonical ontology name.
    pub name: &'static str,
    /// Prefix for keys of this label.
    pub key_prefix: &'static str,
    /// Input needed to mint a key.
    pub identity_class: IdentityClass,
    /// Whether this label can delimit a scope.
    pub is_scope: bool,
    /// Whether this label can fill an activity endpoint.
    pub is_activity: bool,
    /// Group used in the ontology catalog.
    pub category: &'static str,
}

impl EntityLabel {
    /// All supported labels.
    pub const ALL: [EntityLabel; 25] = [
        Self::Repository,
        Self::Service,
        Self::Environment,
        Self::DataStore,
        Self::Cluster,
        Self::Dependency,
        Self::APIContract,
        Self::Adapter,
        Self::ConfigVariable,
        Self::DeploymentTarget,
        Self::CodeAsset,
        Self::Feature,
        Self::Team,
        Self::Person,
        Self::Activity,
        Self::Period,
        Self::Preference,
        Self::Policy,
        Self::BugPattern,
        Self::Fix,
        Self::Decision,
        Self::Document,
        Self::DocumentSection,
        Self::Observation,
        Self::QualityIssue,
    ];

    /// Returns the rules for this label.
    pub const fn spec(self) -> EntityTypeSpec {
        match self {
            Self::Repository => EntityTypeSpec {
                label: self,
                name: "Repository",
                key_prefix: "repo",
                identity_class: IdentityClass::SlugAlias,
                is_scope: true,
                is_activity: false,
                category: "topology",
            },
            Self::Service => EntityTypeSpec {
                label: self,
                name: "Service",
                key_prefix: "service",
                identity_class: IdentityClass::SlugAlias,
                is_scope: true,
                is_activity: false,
                category: "topology",
            },
            Self::Environment => EntityTypeSpec {
                label: self,
                name: "Environment",
                key_prefix: "environment",
                identity_class: IdentityClass::SlugAlias,
                is_scope: true,
                is_activity: false,
                category: "topology",
            },
            Self::DataStore => EntityTypeSpec {
                label: self,
                name: "DataStore",
                key_prefix: "datastore",
                identity_class: IdentityClass::SlugAlias,
                is_scope: true,
                is_activity: false,
                category: "topology",
            },
            Self::Cluster => EntityTypeSpec {
                label: self,
                name: "Cluster",
                key_prefix: "cluster",
                identity_class: IdentityClass::SlugAlias,
                is_scope: true,
                is_activity: false,
                category: "topology",
            },
            Self::Dependency => EntityTypeSpec {
                label: self,
                name: "Dependency",
                key_prefix: "dependency",
                identity_class: IdentityClass::ExternalId,
                is_scope: false,
                is_activity: false,
                category: "topology",
            },
            Self::APIContract => EntityTypeSpec {
                label: self,
                name: "APIContract",
                key_prefix: "api_contract",
                identity_class: IdentityClass::ExternalId,
                is_scope: false,
                is_activity: false,
                category: "topology",
            },
            Self::Adapter => EntityTypeSpec {
                label: self,
                name: "Adapter",
                key_prefix: "adapter",
                identity_class: IdentityClass::SlugAlias,
                is_scope: false,
                is_activity: false,
                category: "topology",
            },
            Self::ConfigVariable => EntityTypeSpec {
                label: self,
                name: "ConfigVariable",
                key_prefix: "config",
                identity_class: IdentityClass::SlugAlias,
                is_scope: false,
                is_activity: false,
                category: "topology",
            },
            Self::DeploymentTarget => EntityTypeSpec {
                label: self,
                name: "DeploymentTarget",
                key_prefix: "deployment_target",
                identity_class: IdentityClass::SlugAlias,
                is_scope: true,
                is_activity: false,
                category: "topology",
            },
            Self::CodeAsset => EntityTypeSpec {
                label: self,
                name: "CodeAsset",
                key_prefix: "code",
                identity_class: IdentityClass::SlugAlias,
                is_scope: false,
                is_activity: false,
                category: "code",
            },
            Self::Feature => EntityTypeSpec {
                label: self,
                name: "Feature",
                key_prefix: "feature",
                identity_class: IdentityClass::SlugAlias,
                is_scope: false,
                is_activity: false,
                category: "product",
            },
            Self::Team => EntityTypeSpec {
                label: self,
                name: "Team",
                key_prefix: "team",
                identity_class: IdentityClass::SlugAlias,
                is_scope: false,
                is_activity: false,
                category: "people",
            },
            Self::Person => EntityTypeSpec {
                label: self,
                name: "Person",
                key_prefix: "person",
                identity_class: IdentityClass::SlugAlias,
                is_scope: false,
                is_activity: false,
                category: "people",
            },
            Self::Activity => EntityTypeSpec {
                label: self,
                name: "Activity",
                key_prefix: "activity",
                identity_class: IdentityClass::ExternalId,
                is_scope: false,
                is_activity: true,
                category: "timeline",
            },
            Self::Period => EntityTypeSpec {
                label: self,
                name: "Period",
                key_prefix: "period",
                identity_class: IdentityClass::SlugAlias,
                is_scope: false,
                is_activity: false,
                category: "timeline",
            },
            Self::Preference => EntityTypeSpec {
                label: self,
                name: "Preference",
                key_prefix: "preference",
                identity_class: IdentityClass::SlugAlias,
                is_scope: false,
                is_activity: false,
                category: "memory",
            },
            Self::Policy => EntityTypeSpec {
                label: self,
                name: "Policy",
                key_prefix: "policy",
                identity_class: IdentityClass::SlugAlias,
                is_scope: false,
                is_activity: false,
                category: "memory",
            },
            Self::BugPattern => EntityTypeSpec {
                label: self,
                name: "BugPattern",
                key_prefix: "bug_pattern",
                identity_class: IdentityClass::SlugAlias,
                is_scope: false,
                is_activity: false,
                category: "memory",
            },
            Self::Fix => EntityTypeSpec {
                label: self,
                name: "Fix",
                key_prefix: "fix",
                identity_class: IdentityClass::ContentHash,
                is_scope: false,
                is_activity: false,
                category: "memory",
            },
            Self::Decision => EntityTypeSpec {
                label: self,
                name: "Decision",
                key_prefix: "decision",
                identity_class: IdentityClass::ContentHash,
                is_scope: false,
                is_activity: false,
                category: "memory",
            },
            Self::Document => EntityTypeSpec {
                label: self,
                name: "Document",
                key_prefix: "document",
                identity_class: IdentityClass::SlugAlias,
                is_scope: false,
                is_activity: false,
                category: "evidence",
            },
            Self::DocumentSection => EntityTypeSpec {
                label: self,
                name: "DocumentSection",
                key_prefix: "docsection",
                identity_class: IdentityClass::SlugAlias,
                is_scope: false,
                is_activity: false,
                category: "evidence",
            },
            Self::Observation => EntityTypeSpec {
                label: self,
                name: "Observation",
                key_prefix: "observation",
                identity_class: IdentityClass::ContentHash,
                is_scope: false,
                is_activity: false,
                category: "evidence",
            },
            Self::QualityIssue => EntityTypeSpec {
                label: self,
                name: "QualityIssue",
                key_prefix: "quality",
                identity_class: IdentityClass::ContentHash,
                is_scope: false,
                is_activity: false,
                category: "hygiene",
            },
        }
    }

    /// Looks up the label for a key prefix.
    pub fn from_prefix(prefix: &str) -> Option<Self> {
        let mut i = 0;
        while i < Self::ALL.len() {
            let label = Self::ALL[i];
            if label.spec().key_prefix == prefix {
                return Some(label);
            }
            i += 1;
        }
        None
    }

    /// Looks up a canonical label name.
    pub fn from_name(name: &str) -> Option<Self> {
        let mut i = 0;
        while i < Self::ALL.len() {
            let label = Self::ALL[i];
            if label.spec().name == name {
                return Some(label);
            }
            i += 1;
        }
        None
    }
}

/// Constraint on one end of a relationship.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndpointPattern {
    /// Require the given label.
    Exact(EntityLabel),
    /// Accept labels marked as scopes.
    Scope,
    /// Accept labels marked as activities.
    Activity,
    /// Accept any label.
    Wildcard,
}

impl EndpointPattern {
    /// How the workbench contract writes the pattern.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Exact(label) => label.spec().name,
            Self::Scope => "@Scope",
            Self::Activity => "@Activity",
            Self::Wildcard => "*",
        }
    }

    /// Tests a label against this endpoint constraint.
    pub const fn matches(self, label: EntityLabel) -> bool {
        match self {
            Self::Exact(expected) => expected as u8 == label as u8,
            Self::Scope => label.spec().is_scope,
            Self::Activity => label.spec().is_activity,
            Self::Wildcard => true,
        }
    }
}

/// Directed relation from a subject to an object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum EdgeType {
    /// Locates the subject's definition.
    DefinedIn,
    /// Names a deployment destination.
    DeployedTo,
    /// Identifies a prerequisite.
    DependsOn,
    /// Identifies a component in use.
    Uses,
    /// Names an adapter used by the subject.
    UsesAdapter,
    /// Links a service or adapter to its configuration variable.
    Configures,
    /// Associates components deployed together.
    DeployedWith,
    /// Names a published interface.
    Exposes,
    /// Identifies a hosting environment.
    HostedOn,
    /// Names a capability supplied by the subject.
    Provides,
    /// Locates the implementation.
    ImplementedIn,
    /// Identifies the responsible party.
    OwnedBy,
    /// Associates a member with a group.
    MemberOf,
    /// Identifies something changed by an activity.
    Touched,
    /// Connects an actor to work performed.
    Performed,
    /// Connects an author to their work.
    Authored,
    /// Places an activity in a time range.
    InPeriod,
    /// References another entity.
    Mentions,
    /// Restricts a policy to a scope.
    PolicyAppliesTo,
    /// Links a bug pattern to the scope or code asset where it reproduces.
    Reproduces,
    /// Connects a remedy to the problem it resolved.
    Resolved,
    /// Records an unsuccessful remedy.
    AttemptedFixFailed,
    /// Links an activity, person, or team to the fix they verified.
    Verified,
    /// Links a decision to the scope where it applies.
    Decided,
    /// Identifies a subject affected by a change.
    Affects,
    /// Connects a section to its parent document.
    SectionOf,
    /// Names the subject of documentation.
    Documents,
    /// Connects entities without a more specific predicate.
    RelatedTo,
}

/// Validation rules for one directed relationship.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EdgeTypeSpec {
    /// Predicate described by these rules.
    pub edge_type: EdgeType,
    /// Canonical predicate spelling.
    pub name: &'static str,
    /// Permitted subject and object combinations.
    pub allowed_pairs: &'static [(EndpointPattern, EndpointPattern)],
    /// Whether callers can use this predicate directly.
    pub public: bool,
    /// Whether only one value can hold in a source scope at a time.
    pub singleton: bool,
    /// Group used in the relationship catalog.
    pub category: &'static str,
}

impl EdgeType {
    /// All supported predicates.
    pub const ALL: [EdgeType; 28] = [
        Self::DefinedIn,
        Self::DeployedTo,
        Self::DependsOn,
        Self::Uses,
        Self::UsesAdapter,
        Self::Configures,
        Self::DeployedWith,
        Self::Exposes,
        Self::HostedOn,
        Self::Provides,
        Self::ImplementedIn,
        Self::OwnedBy,
        Self::MemberOf,
        Self::Touched,
        Self::Performed,
        Self::Authored,
        Self::InPeriod,
        Self::Mentions,
        Self::PolicyAppliesTo,
        Self::Reproduces,
        Self::Resolved,
        Self::AttemptedFixFailed,
        Self::Verified,
        Self::Decided,
        Self::Affects,
        Self::SectionOf,
        Self::Documents,
        Self::RelatedTo,
    ];

    /// Returns the rules for this predicate.
    pub const fn spec(self) -> EdgeTypeSpec {
        use EndpointPattern as P;
        use EntityLabel as E;
        match self {
            Self::DefinedIn => EdgeTypeSpec {
                edge_type: self,
                name: "DEFINED_IN",
                allowed_pairs: &[(P::Exact(E::Service), P::Exact(E::Repository))],
                public: true,
                singleton: false,
                category: "topology",
            },
            Self::DeployedTo => EdgeTypeSpec {
                edge_type: self,
                name: "DEPLOYED_TO",
                allowed_pairs: &[(P::Exact(E::Service), P::Exact(E::Environment))],
                public: true,
                singleton: false,
                category: "topology",
            },
            Self::DependsOn => EdgeTypeSpec {
                edge_type: self,
                name: "DEPENDS_ON",
                allowed_pairs: &[(P::Exact(E::Service), P::Exact(E::Service))],
                public: true,
                singleton: false,
                category: "topology",
            },
            Self::Uses => EdgeTypeSpec {
                edge_type: self,
                name: "USES",
                allowed_pairs: &[
                    (P::Exact(E::Service), P::Exact(E::DataStore)),
                    (P::Exact(E::Service), P::Exact(E::Dependency)),
                ],
                public: true,
                singleton: false,
                category: "topology",
            },
            Self::UsesAdapter => EdgeTypeSpec {
                edge_type: self,
                name: "USES_ADAPTER",
                allowed_pairs: &[(P::Exact(E::Service), P::Exact(E::Adapter))],
                public: true,
                singleton: false,
                category: "topology",
            },
            Self::Configures => EdgeTypeSpec {
                edge_type: self,
                name: "CONFIGURES",
                allowed_pairs: &[
                    (P::Exact(E::Service), P::Exact(E::ConfigVariable)),
                    (P::Exact(E::Adapter), P::Exact(E::ConfigVariable)),
                ],
                public: true,
                singleton: false,
                category: "topology",
            },
            Self::DeployedWith => EdgeTypeSpec {
                edge_type: self,
                name: "DEPLOYED_WITH",
                allowed_pairs: &[(P::Exact(E::Service), P::Exact(E::DeploymentTarget))],
                public: true,
                singleton: false,
                category: "topology",
            },
            Self::Exposes => EdgeTypeSpec {
                edge_type: self,
                name: "EXPOSES",
                allowed_pairs: &[(P::Exact(E::Service), P::Exact(E::APIContract))],
                public: true,
                singleton: false,
                category: "topology",
            },
            Self::HostedOn => EdgeTypeSpec {
                edge_type: self,
                name: "HOSTED_ON",
                allowed_pairs: &[
                    (P::Exact(E::Environment), P::Exact(E::Cluster)),
                    (P::Exact(E::DeploymentTarget), P::Exact(E::Cluster)),
                ],
                public: true,
                singleton: false,
                category: "topology",
            },
            Self::Provides => EdgeTypeSpec {
                edge_type: self,
                name: "PROVIDES",
                allowed_pairs: &[
                    (P::Exact(E::Repository), P::Exact(E::Feature)),
                    (P::Exact(E::Service), P::Exact(E::Feature)),
                ],
                public: true,
                singleton: false,
                category: "topology",
            },
            Self::ImplementedIn => EdgeTypeSpec {
                edge_type: self,
                name: "IMPLEMENTED_IN",
                allowed_pairs: &[
                    (P::Exact(E::Feature), P::Exact(E::Repository)),
                    (P::Exact(E::Feature), P::Exact(E::Service)),
                    (P::Exact(E::Feature), P::Exact(E::CodeAsset)),
                ],
                public: true,
                singleton: false,
                category: "topology",
            },
            Self::OwnedBy => EdgeTypeSpec {
                edge_type: self,
                name: "OWNED_BY",
                allowed_pairs: &[
                    (P::Exact(E::Service), P::Exact(E::Team)),
                    (P::Exact(E::Service), P::Exact(E::Person)),
                    (P::Exact(E::Repository), P::Exact(E::Team)),
                    (P::Exact(E::Repository), P::Exact(E::Person)),
                ],
                public: true,
                singleton: true,
                category: "ownership",
            },
            Self::MemberOf => EdgeTypeSpec {
                edge_type: self,
                name: "MEMBER_OF",
                allowed_pairs: &[(P::Exact(E::Person), P::Exact(E::Team))],
                public: true,
                singleton: false,
                category: "people",
            },
            Self::Touched => EdgeTypeSpec {
                edge_type: self,
                name: "TOUCHED",
                allowed_pairs: &[
                    (P::Activity, P::Scope),
                    (P::Activity, P::Exact(E::CodeAsset)),
                ],
                public: true,
                singleton: false,
                category: "timeline",
            },
            Self::Performed => EdgeTypeSpec {
                edge_type: self,
                name: "PERFORMED",
                allowed_pairs: &[
                    (P::Exact(E::Person), P::Activity),
                    (P::Exact(E::Team), P::Activity),
                ],
                public: true,
                singleton: false,
                category: "timeline",
            },
            Self::Authored => EdgeTypeSpec {
                edge_type: self,
                name: "AUTHORED",
                allowed_pairs: &[
                    (P::Exact(E::Person), P::Activity),
                    (P::Exact(E::Team), P::Activity),
                ],
                public: true,
                singleton: false,
                category: "timeline",
            },
            Self::InPeriod => EdgeTypeSpec {
                edge_type: self,
                name: "IN_PERIOD",
                allowed_pairs: &[(P::Activity, P::Exact(E::Period))],
                public: true,
                singleton: false,
                category: "timeline",
            },
            Self::Mentions => EdgeTypeSpec {
                edge_type: self,
                name: "MENTIONS",
                allowed_pairs: &[(P::Activity, P::Wildcard)],
                public: true,
                singleton: false,
                category: "timeline",
            },
            Self::PolicyAppliesTo => EdgeTypeSpec {
                edge_type: self,
                name: "POLICY_APPLIES_TO",
                allowed_pairs: &[
                    (P::Exact(E::Preference), P::Scope),
                    (P::Exact(E::Preference), P::Exact(E::CodeAsset)),
                    (P::Exact(E::Policy), P::Scope),
                    (P::Exact(E::Policy), P::Exact(E::CodeAsset)),
                ],
                public: true,
                singleton: false,
                category: "memory",
            },
            Self::Reproduces => EdgeTypeSpec {
                edge_type: self,
                name: "REPRODUCES",
                allowed_pairs: &[
                    (P::Exact(E::BugPattern), P::Scope),
                    (P::Exact(E::BugPattern), P::Exact(E::CodeAsset)),
                ],
                public: true,
                singleton: false,
                category: "memory",
            },
            Self::Resolved => EdgeTypeSpec {
                edge_type: self,
                name: "RESOLVED",
                allowed_pairs: &[(P::Exact(E::Fix), P::Exact(E::BugPattern))],
                public: true,
                singleton: false,
                category: "memory",
            },
            Self::AttemptedFixFailed => EdgeTypeSpec {
                edge_type: self,
                name: "ATTEMPTED_FIX_FAILED",
                allowed_pairs: &[(P::Exact(E::Fix), P::Exact(E::BugPattern))],
                public: true,
                singleton: false,
                category: "memory",
            },
            Self::Verified => EdgeTypeSpec {
                edge_type: self,
                name: "VERIFIED",
                allowed_pairs: &[
                    (P::Activity, P::Exact(E::Fix)),
                    (P::Exact(E::Person), P::Exact(E::Fix)),
                    (P::Exact(E::Team), P::Exact(E::Fix)),
                ],
                public: true,
                singleton: false,
                category: "memory",
            },
            Self::Decided => EdgeTypeSpec {
                edge_type: self,
                name: "DECIDED",
                allowed_pairs: &[(P::Exact(E::Decision), P::Scope)],
                public: true,
                singleton: false,
                category: "memory",
            },
            Self::Affects => EdgeTypeSpec {
                edge_type: self,
                name: "AFFECTS",
                allowed_pairs: &[
                    (P::Exact(E::Decision), P::Scope),
                    (P::Exact(E::Decision), P::Exact(E::CodeAsset)),
                    (P::Exact(E::Decision), P::Wildcard),
                ],
                public: true,
                singleton: false,
                category: "memory",
            },
            Self::SectionOf => EdgeTypeSpec {
                edge_type: self,
                name: "SECTION_OF",
                allowed_pairs: &[(P::Exact(E::DocumentSection), P::Exact(E::Document))],
                public: true,
                singleton: true,
                category: "knowledge",
            },
            Self::Documents => EdgeTypeSpec {
                edge_type: self,
                name: "DOCUMENTS",
                allowed_pairs: &[
                    (P::Exact(E::Document), P::Wildcard),
                    (P::Exact(E::DocumentSection), P::Wildcard),
                ],
                public: true,
                singleton: false,
                category: "knowledge",
            },
            Self::RelatedTo => EdgeTypeSpec {
                edge_type: self,
                name: "RELATED_TO",
                allowed_pairs: &[(P::Wildcard, P::Wildcard)],
                public: false,
                singleton: false,
                category: "generic",
            },
        }
    }

    /// Checks both labels in subject to object order.
    pub const fn allows_endpoints(self, subject: EntityLabel, object: EntityLabel) -> bool {
        let pairs = self.spec().allowed_pairs;
        let mut i = 0;
        while i < pairs.len() {
            let (subj_pat, obj_pat) = pairs[i];
            if subj_pat.matches(subject) && obj_pat.matches(object) {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Looks up a canonical predicate name.
    pub fn from_name(name: &str) -> Option<Self> {
        let mut i = 0;
        while i < Self::ALL.len() {
            let edge = Self::ALL[i];
            if edge.spec().name == name {
                return Some(edge);
            }
            i += 1;
        }
        None
    }
}

/// Kind of note that expands into graph operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordType {
    /// A convention for future work.
    Preference,
    /// A rule for a scope.
    Policy,
    /// Symptoms to recognize in future failures.
    BugPattern,
    /// A remedy for a known problem.
    Fix,
    /// Evidence that a remedy worked.
    Verification,
    /// A choice and the reasons for it.
    Decision,
    /// Findings from examining a problem.
    Investigation,
    /// A clue that distinguishes a failure.
    DiagnosticSignal,
    /// Steps for completing a task.
    Workflow,
    /// Context about a product capability.
    FeatureNote,
    /// Context about a running service.
    ServiceNote,
    /// Operational instructions.
    RunbookNote,
    /// Context about a connection between systems.
    IntegrationNote,
    /// What happened during an incident.
    IncidentSummary,
    /// Pointer to supporting documentation.
    DocReference,
}

/// Mapping between a note and its graph representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordTypeSpec {
    /// Note described by this mapping.
    pub record_type: RecordType,
    /// Name accepted by the record interface.
    pub name: &'static str,
    /// Entity label that anchors the note.
    pub anchor_label: EntityLabel,
    /// Relationship emitted by the record operation.
    pub emits_predicate: Option<EdgeType>,
    /// Context family that retrieves the note.
    pub reader_include: Option<&'static str>,
}

impl RecordType {
    /// All supported note kinds.
    pub const ALL: [RecordType; 15] = [
        Self::Preference,
        Self::Policy,
        Self::BugPattern,
        Self::Fix,
        Self::Verification,
        Self::Decision,
        Self::Investigation,
        Self::DiagnosticSignal,
        Self::Workflow,
        Self::FeatureNote,
        Self::ServiceNote,
        Self::RunbookNote,
        Self::IntegrationNote,
        Self::IncidentSummary,
        Self::DocReference,
    ];

    /// Returns the mapping for this note kind.
    pub const fn spec(self) -> RecordTypeSpec {
        match self {
            Self::Preference => RecordTypeSpec {
                record_type: self,
                name: "preference",
                anchor_label: EntityLabel::Preference,
                emits_predicate: Some(EdgeType::PolicyAppliesTo),
                reader_include: Some("coding_preferences"),
            },
            Self::Policy => RecordTypeSpec {
                record_type: self,
                name: "policy",
                anchor_label: EntityLabel::Policy,
                emits_predicate: Some(EdgeType::PolicyAppliesTo),
                reader_include: Some("coding_preferences"),
            },
            Self::BugPattern => RecordTypeSpec {
                record_type: self,
                name: "bug_pattern",
                anchor_label: EntityLabel::BugPattern,
                emits_predicate: Some(EdgeType::Reproduces),
                reader_include: Some("prior_bugs"),
            },
            Self::Fix => RecordTypeSpec {
                record_type: self,
                name: "fix",
                anchor_label: EntityLabel::Fix,
                emits_predicate: Some(EdgeType::Resolved),
                reader_include: Some("prior_bugs"),
            },
            Self::Verification => RecordTypeSpec {
                record_type: self,
                name: "verification",
                anchor_label: EntityLabel::Activity,
                emits_predicate: Some(EdgeType::Verified),
                reader_include: Some("prior_bugs"),
            },
            Self::Decision => RecordTypeSpec {
                record_type: self,
                name: "decision",
                anchor_label: EntityLabel::Decision,
                emits_predicate: Some(EdgeType::Decided),
                reader_include: Some("decisions"),
            },
            Self::Investigation => RecordTypeSpec {
                record_type: self,
                name: "investigation",
                anchor_label: EntityLabel::Document,
                emits_predicate: None,
                reader_include: None,
            },
            Self::DiagnosticSignal => RecordTypeSpec {
                record_type: self,
                name: "diagnostic_signal",
                anchor_label: EntityLabel::Observation,
                emits_predicate: None,
                reader_include: None,
            },
            Self::Workflow => RecordTypeSpec {
                record_type: self,
                name: "workflow",
                anchor_label: EntityLabel::Document,
                emits_predicate: None,
                reader_include: None,
            },
            Self::FeatureNote => RecordTypeSpec {
                record_type: self,
                name: "feature_note",
                anchor_label: EntityLabel::Document,
                emits_predicate: None,
                reader_include: None,
            },
            Self::ServiceNote => RecordTypeSpec {
                record_type: self,
                name: "service_note",
                anchor_label: EntityLabel::Document,
                emits_predicate: None,
                reader_include: None,
            },
            Self::RunbookNote => RecordTypeSpec {
                record_type: self,
                name: "runbook_note",
                anchor_label: EntityLabel::Document,
                emits_predicate: None,
                reader_include: None,
            },
            Self::IntegrationNote => RecordTypeSpec {
                record_type: self,
                name: "integration_note",
                anchor_label: EntityLabel::Document,
                emits_predicate: None,
                reader_include: None,
            },
            Self::IncidentSummary => RecordTypeSpec {
                record_type: self,
                name: "incident_summary",
                anchor_label: EntityLabel::Document,
                emits_predicate: None,
                reader_include: None,
            },
            Self::DocReference => RecordTypeSpec {
                record_type: self,
                name: "doc_reference",
                anchor_label: EntityLabel::Document,
                emits_predicate: Some(EdgeType::Documents),
                reader_include: Some("docs"),
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Compile-time coherence checks (ONT-1, ONT-2, ONT-3, ONT-4)
// ---------------------------------------------------------------------------

const fn bytes_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

const fn is_valid_prefix_bytes(b: &[u8]) -> bool {
    if b.is_empty() {
        return false;
    }
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        let ok = c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_';
        if !ok {
            return false;
        }
        i += 1;
    }
    true
}

const _: () = {
    // ONT-1: Every EntityLabel has a unique valid lowercase/underscore prefix.
    let mut i = 0;
    while i < EntityLabel::ALL.len() {
        let p_i = EntityLabel::ALL[i].spec().key_prefix.as_bytes();
        assert!(is_valid_prefix_bytes(p_i), "ONT-1: invalid entity prefix");
        let mut j = i + 1;
        while j < EntityLabel::ALL.len() {
            let p_j = EntityLabel::ALL[j].spec().key_prefix.as_bytes();
            assert!(!bytes_eq(p_i, p_j), "ONT-1: duplicate entity prefix");
            j += 1;
        }
        i += 1;
    }

    // ONT-2: Every EdgeType has non-empty allowed_pairs and unique name.
    let mut e_i = 0;
    while e_i < EdgeType::ALL.len() {
        let spec_i = EdgeType::ALL[e_i].spec();
        assert!(
            !spec_i.allowed_pairs.is_empty(),
            "ONT-2: empty allowed_pairs"
        );
        let mut e_j = e_i + 1;
        while e_j < EdgeType::ALL.len() {
            assert!(
                !bytes_eq(
                    spec_i.name.as_bytes(),
                    EdgeType::ALL[e_j].spec().name.as_bytes()
                ),
                "ONT-2: duplicate edge name"
            );
            e_j += 1;
        }
        e_i += 1;
    }

    // ONT-3: Every RecordType that emits a predicate references a public EdgeType
    // whose allowed_pairs accept anchor_label as subject.
    let mut r_i = 0;
    while r_i < RecordType::ALL.len() {
        let rspec = RecordType::ALL[r_i].spec();
        if let Some(edge) = rspec.emits_predicate {
            let espec = edge.spec();
            assert!(espec.public, "ONT-3: record emits non-public edge");
            let mut matched = false;
            let mut p_idx = 0;
            while p_idx < espec.allowed_pairs.len() {
                if espec.allowed_pairs[p_idx].0.matches(rspec.anchor_label) {
                    matched = true;
                    break;
                }
                p_idx += 1;
            }
            assert!(
                matched,
                "ONT-3: record anchor not allowed as predicate subject"
            );
        }
        r_i += 1;
    }
};

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn prove_truth_to_strength_totality() {
        let idx: usize = kani::any();
        kani::assume(idx < TruthClass::ALL.len());
        let truth = TruthClass::ALL[idx];
        let strength = truth.evidence_strength();
        let score = strength.score();
        assert!(score > 0.0 && score <= 1.0);
        if truth.requires_strong_evidence() {
            assert!(strength == EvidenceStrength::Deterministic);
        }
    }

    #[kani::proof]
    #[kani::unwind(28)]
    fn prove_entity_prefix_roundtrip() {
        let idx: usize = kani::any();
        kani::assume(idx < EntityLabel::ALL.len());
        let label = EntityLabel::ALL[idx];
        let spec = label.spec();
        assert!(EntityLabel::from_prefix(spec.key_prefix) == Some(label));
        assert!(EntityLabel::from_name(spec.name) == Some(label));
    }
}
