//! What a quality report looks at, and how it judges two claims that conflict.
//!
//! Enforces `QLT-1` and `QLT-3` from `spec/rust-port/core-invariants.md`.

use crate::claims::UtcMicros;
use crate::ontology::EdgeType;

const MAX_FINDINGS: i64 = 500;
const DEFAULT_FINDINGS: i64 = 50;
const MIN_SCAN: usize = 100;
const MAX_SCAN: usize = 5000;

/// Graph checks available individually or through the summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Report {
    /// Return aggregate quality information.
    Summary,
    /// Check graph consistency.
    Integrity,
    /// Find entities that may describe the same thing.
    DuplicateCandidates,
    /// Flag assertions that need a freshness check.
    StaleFacts,
    /// Find competing facts in the same scope.
    ConflictingClaims,
    /// Find entities without relationships.
    OrphanEntities,
    /// Find assertions with weak confidence.
    LowConfidence,
    /// Compare projected state with stored facts.
    ProjectionDrift,
    /// Check labels against the expected entity type.
    EntityLabelDrift,
}

impl Report {
    /// The reports that the summary runs.
    pub const DEEP: [Self; 7] = [
        Self::DuplicateCandidates,
        Self::StaleFacts,
        Self::ConflictingClaims,
        Self::OrphanEntities,
        Self::LowConfidence,
        Self::ProjectionDrift,
        Self::EntityLabelDrift,
    ];

    /// Returns the name accepted by the quality interface.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Summary => "summary",
            Self::Integrity => "integrity",
            Self::DuplicateCandidates => "duplicate-candidates",
            Self::StaleFacts => "stale-facts",
            Self::ConflictingClaims => "conflicting-claims",
            Self::OrphanEntities => "orphan-entities",
            Self::LowConfidence => "low-confidence",
            Self::ProjectionDrift => "projection-drift",
            Self::EntityLabelDrift => "entity-label-drift",
        }
    }

    /// The report that `name` or one of its short forms names.
    pub fn parse(name: &str) -> Result<Self, String> {
        let name = name.trim().to_lowercase().replace('_', "-");
        let full = match name.as_str() {
            "duplicates" | "duplicate" => "duplicate-candidates",
            "stale" => "stale-facts",
            "conflicts" | "conflicting" => "conflicting-claims",
            "orphans" => "orphan-entities",
            "low-confidence-claims" => "low-confidence",
            "drift" => "projection-drift",
            "label-drift" | "labels" => "entity-label-drift",
            name => name,
        };
        let all = || {
            [Self::Summary, Self::Integrity]
                .into_iter()
                .chain(Self::DEEP)
        };
        all().find(|one| one.as_str() == full).ok_or_else(|| {
            let mut known: Vec<_> = all().map(Self::as_str).collect();
            known.sort_unstable();
            let known = known.join(", ");
            format!("unknown quality report '{full}'; expected one of: {known}")
        })
    }
}

/// How many findings a report lists. Zero asks for the default (QLT-1).
pub const fn finding_limit(requested: i64) -> usize {
    let requested = if requested == 0 {
        DEFAULT_FINDINGS
    } else {
        requested
    };
    if requested < 1 {
        1
    } else if requested > MAX_FINDINGS {
        MAX_FINDINGS as usize
    } else {
        requested as usize
    }
}

/// How many claims a report of `limit` findings scans (QLT-1).
pub const fn scan_limit(limit: usize) -> usize {
    let wanted = limit.saturating_mul(20);
    if wanted < MIN_SCAN {
        MIN_SCAN
    } else if wanted > MAX_SCAN {
        MAX_SCAN
    } else {
        wanted
    }
}

/// The question that a predicate answers once for each subject (QLT-3).
pub const fn exclusive_family(edge: EdgeType) -> Option<&'static str> {
    match edge {
        EdgeType::OwnedBy => Some("owner_binding"),
        EdgeType::SectionOf => Some("document_structure"),
        _ => None,
    }
}

/// Why two live claims cannot both hold (QLT-3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Conflict {
    /// They start at the same time.
    Contradiction,
    /// The newer one should end the older one.
    SupersessionPending,
    /// Nothing says which is newer.
    Overlap,
}

impl Conflict {
    /// Classifies competing claims by comparing their start times.
    pub const fn between(a: Option<UtcMicros>, b: Option<UtcMicros>) -> Self {
        match (a, b) {
            (Some(a), Some(b)) if a.0 == b.0 => Self::Contradiction,
            (Some(_), Some(_)) => Self::SupersessionPending,
            _ => Self::Overlap,
        }
    }

    /// Returns the report spelling of the conflict class.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Contradiction => "contradiction",
            Self::SupersessionPending => "supersession_pending",
            Self::Overlap => "overlap",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// QLT-3: a predicate is exclusive exactly if the ontology says that a
    /// subject has one value of it.
    #[test]
    fn the_exclusive_families_are_the_singletons() {
        for edge in EdgeType::ALL {
            assert_eq!(exclusive_family(edge).is_some(), edge.spec().singleton);
        }
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    /// QLT-1, for every limit, without overflow.
    #[kani::proof]
    fn a_report_is_bounded() {
        let requested: i64 = kani::any();
        let limit = finding_limit(requested);
        assert!(1 <= limit && limit <= 500);
        if 1 <= requested && requested <= 500 {
            assert!(limit as i64 == requested);
        }
        let scan = scan_limit(limit);
        assert!(limit <= scan && scan <= 5000);
        assert!(scan == (limit * 20).clamp(100, 5000));
        let _ = scan_limit(kani::any());
    }

    /// QLT-3.
    #[kani::proof]
    fn a_conflict_has_no_direction() {
        let (a, b): (Option<i64>, Option<i64>) = (kani::any(), kani::any());
        let (a, b) = (a.map(UtcMicros), b.map(UtcMicros));
        let conflict = Conflict::between(a, b);
        assert!(conflict == Conflict::between(b, a));
        assert!((conflict == Conflict::Contradiction) == (a.is_some() && a == b));
        assert!((conflict == Conflict::Overlap) == (a.is_none() || b.is_none()));
    }
}
