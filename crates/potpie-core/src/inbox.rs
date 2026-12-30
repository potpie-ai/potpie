//! Who may change an inbox item, and when.
//!
//! Enforces invariants `INB-1` through `INB-3` from
//! `spec/rust-port/core-invariants.md`.

use serde::{Deserialize, Serialize};

use crate::claims::UtcMicros;

/// Stage of an inbox item in the review queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(kani, derive(kani::Arbitrary))]
#[serde(rename_all = "snake_case")]
pub enum InboxStatus {
    /// A reviewer applied the proposed change.
    Applied,
    /// An actor holds a review lease.
    Claimed,
    /// Review ended without an application.
    Closed,
    /// The item awaits a reviewer.
    Pending,
    /// A reviewer declined the item.
    Rejected,
}

impl InboxStatus {
    /// Every status, in the order of its name.
    pub const ALL: [Self; 5] = [
        Self::Applied,
        Self::Claimed,
        Self::Closed,
        Self::Pending,
        Self::Rejected,
    ];

    /// Returns the stored status name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Applied => "applied",
            Self::Claimed => "claimed",
            Self::Closed => "closed",
            Self::Pending => "pending",
            Self::Rejected => "rejected",
        }
    }

    /// Looks up an exact status name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|status| status.as_str() == name)
    }

    /// Returns whether further transitions are forbidden.
    pub const fn is_final(self) -> bool {
        matches!(self, Self::Applied | Self::Closed | Self::Rejected)
    }
}

/// Why an item stayed as it was.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InboxRefusal {
    /// The item is applied, rejected or closed.
    Final,
    /// Another actor's lease still runs.
    Held,
}

/// Decides whether `actor` may claim or close an item at `now`.
///
/// `holder` and `lease_end` are the item's claim. They mean nothing unless its
/// status is claimed.
pub fn refuse_change(
    status: InboxStatus,
    holder: Option<&str>,
    lease_end: Option<UtcMicros>,
    actor: &str,
    now: UtcMicros,
) -> Option<InboxRefusal> {
    if status.is_final() {
        return Some(InboxRefusal::Final);
    }
    let runs = status == InboxStatus::Claimed && lease_end.is_none_or(|end| end > now);
    (runs && holder.is_some_and(|holder| holder != actor)).then_some(InboxRefusal::Held)
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    fn actor() -> &'static str {
        if kani::any() {
            "a"
        } else {
            "b"
        }
    }

    /// INB-1 to INB-3: each outcome holds exactly when its rule says so.
    #[kani::proof]
    #[kani::unwind(3)]
    fn verify_inbox_change_rules() {
        let status: InboxStatus = kani::any();
        let holder = kani::any::<bool>().then(actor);
        let lease_end = kani::any::<bool>().then(|| UtcMicros(kani::any()));
        let (actor, now) = (actor(), UtcMicros(kani::any()));

        let refusal = refuse_change(status, holder, lease_end, actor, now);

        let done = status == InboxStatus::Applied
            || status == InboxStatus::Rejected
            || status == InboxStatus::Closed;
        assert_eq!(refusal == Some(InboxRefusal::Final), done);

        let lapsed = matches!(lease_end, Some(end) if end.0 <= now.0);
        let other_holds = matches!(holder, Some(name) if name != actor);
        let held = status == InboxStatus::Claimed && !lapsed && other_holds;
        assert_eq!(refusal == Some(InboxRefusal::Held), held);

        kani::cover!(refusal.is_none() && status == InboxStatus::Claimed && other_holds);
        kani::cover!(refusal.is_none() && holder == Some(actor) && !lapsed);
        kani::cover!(refusal == Some(InboxRefusal::Held) && lease_end.is_none());
    }
}
