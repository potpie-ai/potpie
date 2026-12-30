//! Bounded drawings of a pot's graph: a walk from one entity, and the whole.
//!
//! Enforces `INS-1` to `INS-5` from `spec/rust-port/core-invariants.md`. A
//! store supplies the claims of an entity. This module picks and orders them,
//! so every store gives the same answer.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashSet};

use crate::claims::{ClaimRow, UtcMicros};
use crate::identity::short_entity_key;

/// Upper bound on entities in one graph drawing.
pub const MAX_NODES: usize = 2000;
/// Upper bound on relationships in one graph drawing.
pub const MAX_EDGES: usize = 4000;
const MAX_DEPTH: i64 = 4;

/// Whether a claim is part of the graph at `now` (INS-1).
fn is_current(claim: &ClaimRow, now: UtcMicros) -> bool {
    !claim.retired && claim.interval.invalid_at.is_none() && claim.interval.is_active_at(now)
}

/// The order in which a cut keeps claims (INS-5).
fn edge_order(a: &ClaimRow, b: &ClaimRow) -> Ordering {
    a.subject_key
        .cmp(&b.subject_key)
        .then_with(|| a.object_key.cmp(&b.object_key))
        .then_with(|| a.predicate.cmp(&b.predicate))
        .then_with(|| a.claim_key.cmp(&b.claim_key))
        .then_with(|| a.record_id.cmp(&b.record_id))
}

/// The hops that a walk takes (INS-2).
const fn bounded_depth(requested: i64) -> usize {
    if requested < 1 {
        1
    } else if requested > MAX_DEPTH {
        MAX_DEPTH as usize
    } else {
        requested as usize
    }
}

/// The claims that an answer holds (INS-2).
const fn bounded_edges(requested: i64) -> usize {
    if requested < 0 {
        0
    } else if requested > MAX_EDGES as i64 {
        MAX_EDGES
    } else {
        requested as usize
    }
}

/// The claims that a drawing keeps.
#[derive(Debug, Default)]
pub struct Drawn {
    /// Relationships retained after applying the bounds.
    pub claims: Vec<ClaimRow>,
    /// Whether a bound left something out (INS-4).
    pub truncated: bool,
}

/// A walk out from one entity.
#[derive(Debug, Clone)]
pub struct Walk {
    /// Entity key where traversal starts.
    pub root: String,
    /// Whether it follows claims from their subject to their object.
    pub outward: bool,
    /// Whether it follows claims from their object to their subject.
    pub inward: bool,
    predicates: Vec<String>,
    depth: usize,
    asked_deeper: bool,
    max_edges: usize,
    now: UtcMicros,
}

impl Walk {
    /// `direction` is `out`, `in` or `both`. Any other name follows no claim.
    /// Without `predicates`, the walk follows them all.
    pub fn new(
        root: &str,
        depth: i64,
        direction: &str,
        predicates: &[String],
        limit: i64,
        now: UtcMicros,
    ) -> Self {
        Self {
            root: short_entity_key(root),
            outward: matches!(direction, "out" | "both"),
            inward: matches!(direction, "in" | "both"),
            predicates: predicates
                .iter()
                .filter(|name| !name.is_empty())
                .map(|name| name.to_uppercase())
                .collect(),
            depth: bounded_depth(depth),
            asked_deeper: depth > MAX_DEPTH,
            max_edges: bounded_edges(limit),
            now,
        }
    }

    /// Stores can apply the walk's case-insensitive filter to indexed names
    /// before reading any claims. No filter means every predicate.
    pub fn predicate_filter(&self) -> Option<impl Fn(&str) -> bool + '_> {
        (!self.predicates.is_empty())
            .then_some(|name: &str| self.predicates.contains(&name.to_uppercase()))
    }

    fn follows(&self, claim: &ClaimRow) -> bool {
        is_current(claim, self.now)
            && self
                .predicate_filter()
                .is_none_or(|accept| accept(&claim.predicate))
    }

    /// Walks breadth first. Returns the entities it reached and the claims.
    ///
    /// `touching` returns the claims that leave (`outward`) or enter
    /// (`inward`) one of the given entities, except those that it returned
    /// before. It may leave out retired claims.
    pub fn run<E>(
        &self,
        mut touching: impl FnMut(&BTreeSet<String>) -> Result<Vec<ClaimRow>, E>,
    ) -> Result<(BTreeSet<String>, Drawn), E> {
        let mut visited = BTreeSet::from([self.root.clone()]);
        let mut frontier = visited.clone();
        let mut drawn = Drawn::default();
        for _ in 0..self.depth {
            if frontier.is_empty() {
                break;
            }
            let mut hop = touching(&frontier)?;
            hop.retain(|claim| self.follows(claim));
            hop.sort_unstable_by(edge_order);
            frontier.clear();
            for claim in hop {
                let new: BTreeSet<_> = [&claim.subject_key, &claim.object_key]
                    .into_iter()
                    .filter(|key| !visited.contains(*key))
                    .cloned()
                    .collect();
                if drawn.claims.len() >= self.max_edges || visited.len() + new.len() > MAX_NODES {
                    drawn.truncated = true;
                    return Ok((visited, drawn));
                }
                visited.extend(new.iter().cloned());
                frontier.extend(new);
                drawn.claims.push(claim);
            }
        }
        if self.asked_deeper && !frontier.is_empty() {
            drawn.truncated = touching(&frontier)?.iter().any(|one| self.follows(one));
        }
        Ok((visited, drawn))
    }
}

/// The whole pot, as the graph explorer draws it.
#[derive(Debug, Clone)]
pub struct Overview {
    include_invalidated: bool,
    max_edges: usize,
    now: UtcMicros,
}

impl Overview {
    /// No limit, or a negative one, is the bound of INS-2.
    pub fn new(include_invalidated: bool, limit: Option<i64>, now: UtcMicros) -> Self {
        Self {
            include_invalidated,
            max_edges: match limit {
                Some(limit) if limit >= 0 => bounded_edges(limit),
                _ => MAX_EDGES,
            },
            now,
        }
    }

    /// Whether an entity comes after the others: a section of a document.
    pub fn comes_last(key: &str) -> bool {
        key.starts_with("docsection:")
    }

    /// Picks the claims between the entities `keys`, which are in the order
    /// of their keys with the sections of documents last.
    ///
    /// `leaving` returns the claims about one entity. It may leave out retired
    /// ones. This stops asking once the page is full.
    pub fn run<E>(
        &self,
        keys: &[&str],
        mut leaving: impl FnMut(&str) -> Result<Vec<ClaimRow>, E>,
    ) -> Result<Drawn, E> {
        let drawn: HashSet<&str> = keys.iter().copied().collect();
        let mut claims = Vec::new();
        let mut last = Vec::new();
        for &key in keys {
            let mut found = leaving(key)?;
            found.retain(|claim| {
                !claim.retired
                    && (self.include_invalidated || is_current(claim, self.now))
                    && drawn.contains(claim.object_key.as_str())
            });
            found.sort_unstable_by(edge_order);
            let (sections, others): (Vec<_>, Vec<_>) = found
                .into_iter()
                .partition(|one| Self::comes_last(key) || Self::comes_last(&one.object_key));
            claims.extend(others);
            last.extend(sections);
            if claims.len() > self.max_edges {
                break;
            }
        }
        if claims.len() <= self.max_edges {
            last.sort_unstable_by(edge_order);
            claims.extend(last);
        }
        let truncated = claims.len() > self.max_edges;
        claims.truncate(self.max_edges);
        Ok(Drawn { claims, truncated })
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    /// INS-2, and a request within the bounds is taken as it is.
    #[kani::proof]
    fn every_request_is_bounded() {
        let requested: i64 = kani::any();
        let depth = bounded_depth(requested);
        assert!((1..=MAX_DEPTH as usize).contains(&depth));
        if (1..=MAX_DEPTH).contains(&requested) {
            assert!(depth as i64 == requested);
        }
        let edges = bounded_edges(requested);
        assert!(edges <= MAX_EDGES);
        if (0..=MAX_EDGES as i64).contains(&requested) {
            assert!(edges as i64 == requested);
        }
    }
}
