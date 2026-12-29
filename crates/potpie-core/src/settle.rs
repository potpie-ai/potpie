//! Settles a new claim against the claims that are stored already.
//!
//! Enforces `CLM-6` to `CLM-8` from `spec/rust-port/core-invariants.md`. The
//! choice is made once, while a plan is prepared, and the write applies it as
//! it is.

use crate::claims::{
    singleton_overlap, ClaimInterval, ClaimLifecycleError, ClaimRow, ClaimWriteResolution,
    UtcMicros,
};
use crate::ontology::EvidenceStrength;

/// The properties that say what a claim means. Saying a claim again never
/// changes one of them.
const MEANING: [&str; 12] = [
    "policy_kind",
    "prescription",
    "strength",
    "audience",
    "symptom_signature",
    "fix_steps",
    "verification_status",
    "resolution_status",
    "change_kind",
    "ticket_key",
    "pr_number",
    "code_scope",
];

/// The properties that repeat the interval of a claim.
const TIMES: [&str; 4] = ["valid_at", "valid_from", "invalid_at", "valid_until"];

/// Decides which record `incoming` becomes, and which claims it supersedes.
///
/// `stored` holds every claim with the subject and predicate of `incoming`, as
/// the earlier operations of the same write leave them. `now` is the time of
/// the write. A new record keeps the ID of `incoming`.
pub fn settle(
    incoming: &ClaimRow,
    stored: &[ClaimRow],
    singleton: bool,
    now: UtcMicros,
) -> Result<ClaimWriteResolution, ClaimLifecycleError> {
    let start = incoming.interval.valid_at.unwrap_or(now);
    let asked = ClaimInterval {
        valid_at: Some(start),
        ..incoming.interval
    };
    asked.validate()?;

    let mut same = stored.iter().filter(|claim| {
        !claim.retired && incoming.same_logical_claim(claim) && asked.overlaps(claim.interval)
    });
    let existing = same.next();
    if same.next().is_some() {
        return Err(ClaimLifecycleError::AmbiguousIncarnation);
    }
    let mut settled = incoming.clone();
    settled.interval = match existing {
        Some(existing) => {
            refuse_new_meaning(incoming, existing)?;
            extend(asked, existing.interval, now)?
        }
        None => asked,
    };

    let mut superseded = Vec::new();
    if singleton && incoming.evidence_strength == EvidenceStrength::Deterministic {
        for claim in stored {
            if singleton_overlap(&settled, claim) {
                let from = settled.interval.valid_at;
                let from = from.ok_or(ClaimLifecycleError::SingletonSimultaneousOrFuture)?;
                refuse_supersession(claim.interval, from, now)?;
                superseded.push(claim.record_id.clone());
            }
        }
    }
    let record_id = existing.unwrap_or(incoming).record_id.clone();
    let is_stored = existing.is_some();
    // A superseded value ends where the settled claim starts. A claim that is
    // said again starts where it did, which can be before this assertion.
    ClaimWriteResolution::new(
        record_id,
        is_stored,
        settled.interval.valid_at.unwrap_or(start),
        settled.interval,
        superseded,
        false,
    )
}

/// The interval of a stored claim that is said again (`CLM-6`).
const fn extend(
    asked: ClaimInterval,
    stored: ClaimInterval,
    now: UtcMicros,
) -> Result<ClaimInterval, ClaimLifecycleError> {
    if let Some(end) = stored.end() {
        if end.0 <= now.0 {
            return Err(ClaimLifecycleError::OverlapsClosedHistory);
        }
    }
    if let (Some(from), Some(start)) = (asked.valid_at, stored.valid_at) {
        if from.0 < start.0 {
            return Err(ClaimLifecycleError::PrecedesExistingIncarnation);
        }
    }
    if ends_elsewhere(asked.invalid_at, stored.invalid_at)
        || ends_elsewhere(asked.valid_until, stored.valid_until)
    {
        return Err(ClaimLifecycleError::ContentChangeRequiresCorrection("end"));
    }
    Ok(stored)
}

const fn ends_elsewhere(asked: Option<UtcMicros>, stored: Option<UtcMicros>) -> bool {
    match (asked, stored) {
        (None, _) => false,
        (Some(asked), Some(stored)) => asked.0 != stored.0,
        (Some(_), None) => true,
    }
}

/// Whether a claim that starts at `start` may end the stored one (`CLM-7`).
const fn refuse_supersession(
    stored: ClaimInterval,
    start: UtcMicros,
    now: UtcMicros,
) -> Result<(), ClaimLifecycleError> {
    if let Some(end) = stored.end() {
        if end.0 <= now.0 {
            return Err(ClaimLifecycleError::OverlapsClosedHistory);
        }
    }
    match stored.valid_at {
        Some(from) if from.0 >= start.0 => Err(ClaimLifecycleError::SingletonSimultaneousOrFuture),
        _ => Ok(()),
    }
}

fn refuse_new_meaning(incoming: &ClaimRow, stored: &ClaimRow) -> Result<(), ClaimLifecycleError> {
    fn differs<T: PartialEq>(new: &Option<T>, old: &Option<T>) -> bool {
        new.is_some() && new != old
    }
    let fields = [
        ("fact", differs(&incoming.fact, &stored.fact)),
        (
            "description",
            differs(&incoming.description, &stored.description),
        ),
        ("truth", differs(&incoming.truth, &stored.truth)),
        (
            "confidence",
            differs(&incoming.confidence, &stored.confidence),
        ),
    ];
    let properties = MEANING.map(|field| {
        let new = incoming.properties.get(field);
        (field, new.is_some() && new != stored.properties.get(field))
    });
    match fields
        .into_iter()
        .chain(properties)
        .find(|(_, changed)| *changed)
    {
        Some((field, _)) => Err(ClaimLifecycleError::ContentChangeRequiresCorrection(field)),
        None => Ok(()),
    }
}

/// The row that the write stores: `incoming` in the place that was settled.
///
/// `stored` is the record that the claim extends. It keeps its times and
/// whatever `incoming` does not say.
pub fn settled_row(
    incoming: ClaimRow,
    stored: Option<&ClaimRow>,
    resolution: &ClaimWriteResolution,
) -> ClaimRow {
    let mut row = incoming;
    if let Some(stored) = stored {
        let said = std::mem::replace(&mut row.properties, stored.properties.clone());
        row.properties.extend(
            said.into_iter()
                .filter(|(field, value)| !TIMES.contains(&field.as_str()) && !value.is_null()),
        );
        if row.claim_key.is_empty() {
            row.claim_key.clone_from(&stored.claim_key);
        }
        if row.truth.is_none() {
            row.evidence_strength = stored.evidence_strength;
        }
        row.truth = row.truth.or(stored.truth);
        row.confidence = row.confidence.or(stored.confidence);
        row.fact = row.fact.or_else(|| stored.fact.clone());
        row.description = row.description.or_else(|| stored.description.clone());
        if row.source_refs.is_empty() {
            row.source_refs.clone_from(&stored.source_refs);
        }
        if row.evidence.is_empty() {
            row.evidence.clone_from(&stored.evidence);
        }
    }
    row.record_id.clone_from(&resolution.record_id);
    row.interval = resolution.interval;
    row
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::claims::tests::sample_row;
    use crate::claims::{
        apply_claim_to_rows, default_singleton_predicates, validate_incarnation_history,
    };
    use proptest::prelude::*;

    const NOW: UtcMicros = UtcMicros(1_000);

    fn settle_owner(new: &ClaimRow, stored: &[ClaimRow]) -> Result<ClaimWriteResolution, String> {
        settle(new, stored, true, NOW).map_err(|error| error.to_string())
    }

    #[test]
    fn a_claim_said_again_keeps_its_record_and_its_start() {
        let stored = sample_row("old", "team:a", 100, None);
        let mut again = sample_row("new", "team:a", 500, None);
        again.description = Some("said twice".into());
        again.properties.insert("valid_at".into(), "later".into());
        let mut described = stored.clone();
        described.description = again.description.clone();

        let settled = settle_owner(&again, &[described.clone()]).unwrap();
        assert!(settled.existing);
        assert_eq!(settled.record_id, "old");
        assert_eq!(settled.interval, stored.interval);
        let row = settled_row(again.clone(), Some(&described), &settled);
        assert_eq!(row.interval, stored.interval);
        assert_eq!(row.properties.get("valid_at"), None);

        // Another meaning, an earlier start or another end is a correction.
        assert!(settle_owner(&again, std::slice::from_ref(&stored))
            .unwrap_err()
            .contains("description"));
        let earlier = sample_row("new", "team:a", 50, None);
        assert!(settle_owner(&earlier, std::slice::from_ref(&stored)).is_err());
        let ending = sample_row("new", "team:a", 500, Some(2_000));
        assert!(settle_owner(&ending, &[stored]).is_err());
    }

    #[test]
    fn a_new_owner_supersedes_the_old_one_and_a_closed_claim_starts_again() {
        let old = sample_row("old", "team:a", 100, None);
        let new = sample_row("new", "team:b", 500, None);
        let settled = settle_owner(&new, std::slice::from_ref(&old)).unwrap();
        assert_eq!(settled.superseded_record_ids, ["old"]);
        assert_eq!(
            (settled.existing, settled.record_id.as_str()),
            (false, "new")
        );
        // Two owners from the same moment have no order.
        let rival = sample_row("new", "team:b", 100, None);
        assert!(settle_owner(&rival, std::slice::from_ref(&old)).is_err());
        // A stated owner that is confirmed later held all along, so the other
        // one ends where it started.
        let mut stated = sample_row("stated", "team:b", 300, None);
        stated.evidence_strength = EvidenceStrength::Stated;
        let settled = settle_owner(&new, &[old.clone(), stated]).unwrap();
        assert_eq!(settled.record_id, "stated");
        assert_eq!(settled.superseded_record_ids, ["old"]);
        assert_eq!(settled.effective_at, UtcMicros(300));
        // A weaker claim ends nothing.
        let mut weak = new.clone();
        weak.evidence_strength = EvidenceStrength::Stated;
        let settled = settle_owner(&weak, &[old]).unwrap();
        assert!(settled.superseded_record_ids.is_empty());

        let ended = sample_row("old", "team:a", 100, Some(400));
        let back = sample_row("new", "team:a", 500, None);
        let settled = settle_owner(&back, std::slice::from_ref(&ended)).unwrap();
        assert_eq!(
            (settled.existing, settled.record_id.as_str()),
            (false, "new")
        );
        // A claim about the time that has ended is a correction.
        let within = sample_row("new", "team:a", 300, None);
        assert!(settle_owner(&within, &[ended]).is_err());
    }

    proptest! {
        /// `CLM-8`: a settled write never breaks the history of a claim.
        #[test]
        fn settled_writes_keep_a_valid_history(
            writes in prop::collection::vec(
                (0u8..3, 0i64..1_500, prop::option::of(1i64..600), any::<bool>()), 1..12
            )
        ) {
            let singletons = default_singleton_predicates();
            let mut rows: Vec<ClaimRow> = Vec::new();
            for (index, (team, start, length, strong)) in writes.into_iter().enumerate() {
                let object = format!("team:{team}");
                let end = length.map(|length| start + length);
                let mut new = sample_row(&format!("r{index}"), &object, start, end);
                if !strong {
                    new.evidence_strength = EvidenceStrength::Stated;
                }
                let Ok(settled) = settle(&new, &rows, true, NOW) else { continue };
                let existing = rows.iter().find(|row| row.record_id == settled.record_id);
                prop_assert_eq!(existing.is_some(), settled.existing);
                let before = rows.clone();
                let row = settled_row(new, existing, &settled);
                let next = apply_claim_to_rows(&rows, &row, &settled);
                // A stated claim beside a deterministic one is left for the store to refuse.
                if !strong && validate_incarnation_history(&next, &singletons).is_err() {
                    continue;
                }
                rows = next;
                prop_assert!(validate_incarnation_history(&rows, &singletons).is_ok());
                for old in &before {
                    let now = rows.iter().find(|row| row.record_id == old.record_id).unwrap();
                    prop_assert_eq!(now.interval.valid_at, old.interval.valid_at);
                    if old.interval.end().is_some_and(|end| end <= NOW) {
                        prop_assert_eq!(now.interval, old.interval);
                    }
                }
            }
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    fn any_time() -> Option<UtcMicros> {
        kani::any::<bool>().then(|| UtcMicros(kani::any()))
    }

    fn any_interval() -> ClaimInterval {
        let interval = ClaimInterval {
            valid_at: any_time(),
            invalid_at: any_time(),
            valid_until: any_time(),
        };
        kani::assume(interval.validate().is_ok());
        interval
    }

    /// `CLM-6`: saying a claim again never moves it and never reopens it.
    #[kani::proof]
    fn prove_clm6_repeating_a_claim_keeps_its_interval() {
        let (asked, stored) = (any_interval(), any_interval());
        let now = UtcMicros(kani::any());
        let result = extend(asked, stored, now);
        let allowed = stored.end().is_none_or(|end| end > now)
            && (asked.valid_at.is_none() || asked.valid_at >= stored.valid_at)
            && (asked.invalid_at.is_none() || asked.invalid_at == stored.invalid_at)
            && (asked.valid_until.is_none() || asked.valid_until == stored.valid_until);
        assert!(result.is_ok() == allowed);
        if let Ok(kept) = result {
            kani::cover!(
                stored.valid_at.is_some()
                    && asked.valid_at > stored.valid_at
                    && asked.overlaps(stored)
            );
            assert!(kept == stored);
        }
    }

    /// `CLM-7`: the old value ends where the new one starts. It keeps a
    /// positive duration and the two never overlap.
    #[kani::proof]
    fn prove_clm7_supersession_leaves_no_overlap() {
        let (stored, new) = (any_interval(), any_interval());
        let now = UtcMicros(kani::any());
        let Some(start) = new.valid_at else { return };
        kani::assume(stored.overlaps(new));
        let allowed = refuse_supersession(stored, start, now).is_ok();
        assert!(
            allowed == (stored.end().is_none_or(|end| end > now) && stored.valid_at < Some(start))
        );
        if allowed {
            kani::cover!(stored.valid_at.is_some() && stored.end().is_some());
            let closed = ClaimInterval {
                invalid_at: Some(start),
                ..stored
            };
            assert!(closed.validate().is_ok());
            assert!(!closed.overlaps(new));
        }
    }
}
