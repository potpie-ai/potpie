//! Decisions that every host must take the same way (PRO-8 to PRO-10).

use crate::protocol::catalog::Operation;
use crate::protocol::envelope::{DestructiveIntent, Selector};
use crate::protocol::error::ErrorCategory;

/// The HTTP status of a response that fails with `category` (PRO-8).
///
/// 200 means that the host answered. A managed host's gateway may read any
/// other status as an outage, so a missing pot must not get one.
pub const fn http_status(category: ErrorCategory) -> u16 {
    match category {
        ErrorCategory::Authentication => 401,
        ErrorCategory::Authorization => 403,
        ErrorCategory::Protocol => 400,
        ErrorCategory::ProtocolTransport => 503,
        ErrorCategory::DaemonInternal => 500,
        ErrorCategory::Selection
        | ErrorCategory::ResourceLifecycle
        | ErrorCategory::Domain
        | ErrorCategory::Dependency
        | ErrorCategory::EngineLifecycle => 200,
    }
}

/// Whether an operation may run, given the caller's intent (PRO-9).
pub fn is_confirmed(
    operation: Operation,
    selector: &Selector,
    request_id: &str,
    intent: Option<&DestructiveIntent>,
) -> bool {
    !operation.spec().destructive
        || intent.is_some_and(|intent| {
            intent.confirmed
                && intent.operation == operation.as_str()
                && intent.selector == *selector
                && intent.request_id == request_id
        })
}

/// The protocol versions a peer speaks: never empty, never below 1 (PRO-10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProtocolRange {
    min: i64,
    max: i64,
}

impl ProtocolRange {
    pub const fn new(min: i64, max: i64) -> Option<Self> {
        if min >= 1 && min <= max {
            Some(Self { min, max })
        } else {
            None
        }
    }

    pub const fn min(self) -> i64 {
        self.min
    }

    pub const fn max(self) -> i64 {
        self.max
    }

    pub const fn contains(self, version: i64) -> bool {
        self.min <= version && version <= self.max
    }

    pub const fn overlaps(self, other: Self) -> bool {
        self.min <= other.max && other.min <= self.max
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_host_and_protocol_errors_change_the_http_status() {
        use ErrorCategory::*;
        for &category in ErrorCategory::ALL {
            let expected = match category {
                Authentication => 401,
                Authorization => 403,
                Protocol => 400,
                ProtocolTransport => 503,
                DaemonInternal => 500,
                _ => 200,
            };
            assert_eq!(http_status(category), expected, "{category:?}");
        }
    }

    /// PRO-9: every operation pair, selector kind, and equal or unequal text.
    #[test]
    fn only_destructive_operations_need_their_own_confirmed_intent() {
        let selectors = [
            Selector::Active,
            Selector::Explicit("a".into()),
            Selector::Explicit("b".into()),
            Selector::Repository("a".into()),
            Selector::Repository("b".into()),
        ];
        for &operation in Operation::ALL {
            let free = !operation.spec().destructive;
            assert_eq!(is_confirmed(operation, &Selector::Active, "r", None), free);
            for &named in Operation::ALL {
                for selector in &selectors {
                    for confirmed in [false, true] {
                        let intent = DestructiveIntent {
                            confirmed,
                            operation: named.as_str().into(),
                            selector: selector.clone(),
                            request_id: "r".into(),
                        };
                        for target in &selectors {
                            let same = confirmed && named == operation && selector == target;
                            let runs = |id| is_confirmed(operation, target, id, Some(&intent));
                            assert_eq!(runs("r"), free || same);
                            assert_eq!(runs("other"), free);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn ranges_overlap_exactly_when_they_share_a_version() {
        let (low, high) = (kani::any(), kani::any());
        let client = ProtocolRange::new(low, high);
        assert!(client.is_some() == (low > 0 && low <= high));
        let Some(client) = client else { return };
        let version: i64 = kani::any();
        assert!(client.contains(version) == (low..=high).contains(&version));
        let host = ProtocolRange::new(kani::any(), kani::any());
        let Some(host) = host else { return };
        if client.contains(version) && host.contains(version) {
            assert!(client.overlaps(host));
        }
        if client.overlaps(host) {
            let shared = client.min.max(host.min);
            assert!(shared >= 1 && client.contains(shared) && host.contains(shared));
        }
        assert!(client.overlaps(host) == host.overlaps(client));
        kani::cover!(client.overlaps(host));
    }
}
