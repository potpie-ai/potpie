//! The families that `search` and `resolve` read, and what an answer says
//! about each.
//!
//! Enforces `INC-1` to `INC-3` from `spec/rust-port/core-invariants.md`,
//! matching `core/agent_context_port.py` and `envelope_builder.py`.

use crate::ranking::CoverageStatus;

/// One family of context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Include {
    /// Source code in a checkout.
    Code,
    /// Rules and preferences for edits.
    CodingPreferences,
    /// Decisions that apply to the task.
    Decisions,
    /// Documentation context.
    Docs,
    /// Feature context.
    Features,
    /// Services and their deployment relationships.
    InfraTopology,
    /// Ownership information.
    Owners,
    /// Similar failures and fixes.
    PriorBugs,
    /// Graph facts without a predicate filter.
    RawGraph,
    /// Passages from imported documents.
    Resources,
    /// Recent events and changes.
    Timeline,
}

/// Where the items of a family come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reads {
    /// The claims with one of these predicates.
    Claims(&'static [&'static str]),
    /// Read claims regardless of predicate.
    AllClaims,
    /// The passages of stored documents.
    Documents,
    /// The source code of a checkout.
    Code,
}

pub fn is_knowledge(subgraph: &str) -> bool {
    subgraph.trim().eq_ignore_ascii_case("knowledge")
}

struct IncludeSpec {
    name: &'static str,
    reads: Reads,
    view: &'static str,
    /// Keeps a large family from crowding out the others.
    weight: f64,
}

impl Include {
    /// In the order of their names.
    pub const ALL: [Self; 11] = [
        Self::Code,
        Self::CodingPreferences,
        Self::Decisions,
        Self::Docs,
        Self::Features,
        Self::InfraTopology,
        Self::Owners,
        Self::PriorBugs,
        Self::RawGraph,
        Self::Resources,
        Self::Timeline,
    ];

    const fn spec(self) -> IncludeSpec {
        let (name, reads, view, weight) = match self {
            Self::Code => ("code", Reads::Code, "code_topology.code_matches", 1.0),
            Self::CodingPreferences => (
                "coding_preferences",
                Reads::Claims(&["POLICY_APPLIES_TO"]),
                "decisions.preferences_for_scope",
                1.0,
            ),
            Self::Decisions => (
                "decisions",
                Reads::Claims(&["DECIDED", "AFFECTS"]),
                "decisions.active_decisions",
                1.0,
            ),
            Self::Docs => (
                "docs",
                Reads::Claims(&["DOCUMENTS", "SECTION_OF"]),
                "knowledge.document_context",
                0.65,
            ),
            Self::Features => (
                "features",
                Reads::Claims(&["PROVIDES", "IMPLEMENTED_IN"]),
                "features.feature_context",
                1.0,
            ),
            Self::InfraTopology => (
                "infra_topology",
                Reads::Claims(&[
                    "DEFINED_IN",
                    "DEPLOYED_TO",
                    "DEPENDS_ON",
                    "USES",
                    "USES_ADAPTER",
                    "CONFIGURES",
                    "DEPLOYED_WITH",
                    "EXPOSES",
                    "HOSTED_ON",
                    "OWNED_BY",
                ]),
                "infra_topology.service_neighborhood",
                1.0,
            ),
            Self::Owners => (
                "owners",
                Reads::Claims(&["OWNED_BY", "MEMBER_OF"]),
                "code_topology.ownership_by_path",
                1.0,
            ),
            Self::PriorBugs => (
                "prior_bugs",
                Reads::Claims(&["RESOLVED", "ATTEMPTED_FIX_FAILED", "VERIFIED", "REPRODUCES"]),
                "debugging.prior_occurrences",
                1.0,
            ),
            Self::RawGraph => ("raw_graph", Reads::AllClaims, "admin.inspection_slice", 0.5),
            Self::Resources => (
                "resources",
                Reads::Documents,
                "knowledge.document_passages",
                0.6,
            ),
            Self::Timeline => (
                "timeline",
                Reads::Claims(&["MENTIONS", "TOUCHED", "PERFORMED", "AUTHORED"]),
                "recent_changes.timeline",
                1.0,
            ),
        };
        IncludeSpec {
            name,
            reads,
            view,
            weight,
        }
    }

    /// Returns the request spelling of this family.
    pub const fn as_str(self) -> &'static str {
        self.spec().name
    }

    /// Looks up a named context family.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|one| one.as_str() == name)
    }

    /// Identifies the records needed to populate this family.
    pub const fn reads(self) -> Reads {
        self.spec().reads
    }

    /// Only these families read graph claims about stored documents.
    pub const fn reads_knowledge(self) -> bool {
        matches!(self, Self::Docs | Self::RawGraph)
    }

    /// The workbench view that shows the same context.
    pub const fn view(self) -> &'static str {
        self.spec().view
    }

    /// What the scores of this family count for in a mixed answer (INC-3).
    pub const fn weight(self, intent: Intent) -> f64 {
        match (intent, self) {
            (Intent::Definition | Intent::Docs, Self::Docs) => 1.0,
            (Intent::Docs, Self::Resources) => 1.0,
            (Intent::Docs, _) => 0.8,
            (Intent::Definition, Self::Resources) => 0.95,
            (Intent::Definition, _) => 0.5,
            _ => self.spec().weight,
        }
    }

    /// What a request reads that names no family and no intent (RET-1). The last
    /// one stands for the claims that none of the others reads.
    pub const EVERYTHING: [Self; 10] = [
        Self::CodingPreferences,
        Self::Decisions,
        Self::Docs,
        Self::Features,
        Self::InfraTopology,
        Self::Owners,
        Self::PriorBugs,
        Self::Resources,
        Self::Timeline,
        Self::RawGraph,
    ];

    /// The families that a request reads, and the names that are none (INC-1).
    pub fn requested(
        intent: Intent,
        include: &[String],
        exclude: &[String],
    ) -> (Vec<Self>, Vec<String>) {
        let excluded = names(exclude);
        let named = names(include);
        if named.is_empty() {
            let mut families = match intent {
                Intent::Unknown => Self::EVERYTHING.to_vec(),
                intent => intent.default_includes().to_vec(),
            };
            families.retain(|one| !excluded.iter().any(|name| name == one.as_str()));
            return (families, Vec::new());
        }
        let mut families = Vec::new();
        let mut unknown = Vec::new();
        for name in named {
            match Self::from_name(&name) {
                Some(_) if excluded.contains(&name) => {}
                Some(one) => families.push(one),
                None => unknown.push(name),
            }
        }
        (families, unknown)
    }
}

/// Each name once, in lowercase, in the order given.
fn names(raw: &[String]) -> Vec<String> {
    let mut names = Vec::new();
    for name in raw {
        let name = name.trim().to_lowercase();
        if !name.is_empty() && !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

/// What the caller is about to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Intent {
    /// Diagnose a failure.
    Debugging,
    /// Look up a definition.
    Definition,
    /// Find documentation.
    Docs,
    /// Work on a feature.
    Feature,
    /// Learn an unfamiliar codebase.
    Onboarding,
    /// Operate a deployed system.
    Operations,
    /// Plan a change.
    Planning,
    /// Restructure existing code.
    Refactor,
    /// Evaluate a proposed change.
    Review,
    /// Assess security concerns.
    Security,
    /// Write or run tests.
    Test,
    /// Use the fallback when the intent is absent or unknown.
    Unknown,
}

impl Intent {
    /// Task intents including the fallback.
    pub const ALL: [Self; 12] = [
        Self::Debugging,
        Self::Definition,
        Self::Docs,
        Self::Feature,
        Self::Onboarding,
        Self::Operations,
        Self::Planning,
        Self::Refactor,
        Self::Review,
        Self::Security,
        Self::Test,
        Self::Unknown,
    ];

    /// Returns the request spelling of this intent.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Debugging => "debugging",
            Self::Definition => "definition",
            Self::Docs => "docs",
            Self::Feature => "feature",
            Self::Onboarding => "onboarding",
            Self::Operations => "operations",
            Self::Planning => "planning",
            Self::Refactor => "refactor",
            Self::Review => "review",
            Self::Security => "security",
            Self::Test => "test",
            Self::Unknown => "unknown",
        }
    }

    /// Any other name is `unknown`, which reads the most families.
    pub fn from_name(name: Option<&str>) -> Self {
        let name = name.unwrap_or_default().trim().to_lowercase();
        let mut all = Self::ALL.into_iter();
        all.find(|one| one.as_str() == name)
            .unwrap_or(Self::Unknown)
    }

    /// Chooses context families when the request omits an explicit list.
    pub const fn default_includes(self) -> &'static [Include] {
        use Include::*;
        match self {
            Self::Debugging => &[PriorBugs, InfraTopology, Timeline],
            Self::Definition => &[Docs, Resources, Features, InfraTopology],
            Self::Docs => &[Docs, Resources, Decisions],
            Self::Feature => &[
                CodingPreferences,
                Features,
                InfraTopology,
                Decisions,
                Owners,
                Docs,
            ],
            Self::Onboarding => &[InfraTopology, CodingPreferences, Docs, Owners],
            Self::Operations => &[InfraTopology, Timeline, Owners],
            Self::Planning => &[InfraTopology, Decisions, Timeline, Docs],
            Self::Refactor => &[InfraTopology, CodingPreferences, Timeline],
            Self::Review => &[CodingPreferences, Decisions, Timeline, Owners],
            Self::Security => &[InfraTopology, PriorBugs, Decisions],
            Self::Test => &[CodingPreferences, Timeline],
            Self::Unknown => &[InfraTopology, Timeline, Decisions, Docs, Resources],
        }
    }
}

/// How much of a page of `requested` items a family filled (INC-2).
pub const fn coverage(found: usize, requested: usize) -> CoverageStatus {
    if found == 0 {
        CoverageStatus::Empty
    } else if found >= requested {
        CoverageStatus::Complete
    } else if found >= requested.div_ceil(2) {
        CoverageStatus::Partial
    } else {
        CoverageStatus::Sparse
    }
}

/// How far to trust an answer: as far as its worst family (INC-2).
pub fn confidence(families: impl IntoIterator<Item = CoverageStatus>) -> &'static str {
    let rank = |status| match status {
        CoverageStatus::Empty | CoverageStatus::Sparse => 0,
        CoverageStatus::Partial => 1,
        CoverageStatus::Complete => 2,
    };
    match families.into_iter().map(rank).min() {
        None => "unknown",
        Some(0) => "low",
        Some(1) => "medium",
        Some(_) => "high",
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    /// INC-2, for every count, without overflow.
    #[kani::proof]
    fn coverage_follows_the_share_of_the_page() {
        let (found, requested): (usize, usize) = (kani::any(), kani::any());
        let (wide_found, wide_requested) = (found as u128, requested as u128);
        let expected = if wide_found == 0 {
            CoverageStatus::Empty
        } else if wide_found >= wide_requested {
            CoverageStatus::Complete
        } else if 2 * wide_found >= wide_requested {
            CoverageStatus::Partial
        } else {
            CoverageStatus::Sparse
        };
        assert!(coverage(found, requested) == expected);
    }
}
