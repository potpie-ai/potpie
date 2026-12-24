//! Decisions that every host must take the same way (PRO-8 to PRO-11).

use crate::catalog::{Control, Operation};
use crate::envelope::{DestructiveIntent, Selector};
use crate::error::ErrorCategory;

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

/// What a compatibility ticket allows (PRO-11).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(kani, derive(kani::Arbitrary))]
pub enum TicketScope {
    /// Every operation the host serves.
    Full,
    /// Only reading the status of the daemon and stopping it.
    Control,
}

impl TicketScope {
    pub fn for_catalogs(client: &str, host: &str) -> Self {
        if client == host {
            Self::Full
        } else {
            Self::Control
        }
    }

    /// Whether the ticket allows a call. `None` is any call but a control.
    pub const fn allows(self, control: Option<Control>) -> bool {
        match self {
            Self::Full => true,
            Self::Control => matches!(control, Some(Control::Status | Control::Shutdown)),
        }
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn a_refusal_about_a_pot_is_an_answer_and_a_host_failure_is_not() {
        let category: ErrorCategory = kani::any();
        let answered = matches!(
            category,
            ErrorCategory::Selection
                | ErrorCategory::ResourceLifecycle
                | ErrorCategory::Domain
                | ErrorCategory::Dependency
                | ErrorCategory::EngineLifecycle
        );
        let status = http_status(category);
        assert!((status == 200) == answered);
        assert!(answered || (400..600).contains(&status));
        // 409 and 413 belong to the endpoint.
        assert!(status != 409 && status != 413);
    }

    fn text() -> String {
        let byte: u8 = kani::any();
        kani::assume(byte.is_ascii_alphabetic());
        String::from(byte as char)
    }

    fn selector() -> Selector {
        match kani::any::<u8>() % 3 {
            0 => Selector::Active,
            1 => Selector::Explicit(text()),
            _ => Selector::Repository(text()),
        }
    }

    #[kani::proof]
    #[kani::unwind(18)]
    fn a_destructive_operation_needs_its_own_confirmed_intent() {
        let operation: Operation = kani::any();
        let named: Operation = kani::any();
        kani::assume(named.spec().destructive && operation.spec().destructive);
        let (target, request_id) = (selector(), text());
        let intent = DestructiveIntent {
            confirmed: kani::any(),
            operation: named.as_str().to_owned(),
            selector: selector(),
            request_id: text(),
        };
        let same = intent.confirmed
            && named == operation
            && intent.selector == target
            && intent.request_id == request_id;
        assert!(is_confirmed(operation, &target, &request_id, Some(&intent)) == same);
        kani::cover!(same);
    }

    #[kani::proof]
    fn no_intent_runs_only_what_is_not_destructive() {
        let operation: Operation = kani::any();
        assert!(
            is_confirmed(operation, &Selector::Active, "", None) != operation.spec().destructive
        );
    }

    #[kani::proof]
    fn ranges_overlap_exactly_when_they_share_a_version() {
        let client = ProtocolRange::new(kani::any(), kani::any());
        let host = ProtocolRange::new(kani::any(), kani::any());
        let (Some(client), Some(host)) = (client, host) else {
            return;
        };
        let version: i64 = kani::any();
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

    #[kani::proof]
    fn a_control_ticket_never_runs_an_operation() {
        assert!(!TicketScope::Control.allows(None));
        let control: Control = kani::any();
        assert!(
            TicketScope::Control.allows(Some(control)) == !matches!(control, Control::Handshake)
        );
        assert!(TicketScope::Full.allows(None) && TicketScope::Full.allows(Some(control)));
    }
}
