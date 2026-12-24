//! Admits operations, orders their locks, and drains them at shutdown.
//!
//! `spec/rust-port/tla/OperationCoordinator.tla` models it with callers that
//! give up while they wait. The model takes two things as given:
//! - Admission is one step. Here the lifecycle state and the number of
//!   operations change under one lock, so a drain that saw nobody has also
//!   closed the door.
//! - Locks are fair. `tokio::sync::RwLock` serves its waiters in order.

use std::collections::BTreeMap;
use std::sync::Arc;

use potpie_protocol::{LifecycleState, Operation, Safety};
use tokio::sync::{watch, Mutex, OwnedRwLockReadGuard, OwnedRwLockWriteGuard, RwLock};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ConflictKey {
    Context(String),
    Resource(String),
    Daemon(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockMode {
    Read,
    Write,
}

#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum CoordinatorError {
    #[error("daemon is draining and cannot accept new operations")]
    Draining,
    #[error("daemon is not ready (state: {0:?})")]
    NotReady(LifecycleState),
}

enum HeldLock {
    Read(#[allow(dead_code)] OwnedRwLockReadGuard<()>),
    Write(#[allow(dead_code)] OwnedRwLockWriteGuard<()>),
}

struct Admission {
    state: LifecycleState,
    in_flight: usize,
}

/// The place of one operation, from before its first wait, and the locks it
/// has so far.
pub struct OperationPermit {
    locks: Vec<HeldLock>,
    admission: Arc<watch::Sender<Admission>>,
}

impl Drop for OperationPermit {
    fn drop(&mut self) {
        // The locks go first, so that a drain that sees nobody finds them free.
        self.locks.clear();
        self.admission.send_if_modified(|admission| {
            admission.in_flight -= 1;
            admission.in_flight == 0
        });
    }
}

/// Deadlock-free, FIFO-fair operation coordinator.
pub struct OperationCoordinator {
    locks: Mutex<BTreeMap<ConflictKey, Arc<RwLock<()>>>>,
    admission: Arc<watch::Sender<Admission>>,
}

impl OperationCoordinator {
    pub fn new(initial_state: LifecycleState) -> Self {
        let admission = Admission {
            state: initial_state,
            in_flight: 0,
        };
        Self {
            locks: Mutex::new(BTreeMap::new()),
            admission: Arc::new(watch::Sender::new(admission)),
        }
    }

    pub fn lifecycle_state(&self) -> LifecycleState {
        self.admission.borrow().state
    }

    pub fn set_ready(&self) {
        self.set_state(LifecycleState::Ready);
    }

    fn set_state(&self, state: LifecycleState) {
        self.admission
            .send_modify(|admission| admission.state = state);
    }

    pub fn in_flight_count(&self) -> usize {
        self.admission.borrow().in_flight
    }

    /// Counts one more operation, unless the coordinator is not `Ready`.
    fn admit(&self) -> Result<OperationPermit, CoordinatorError> {
        let mut state = LifecycleState::Ready;
        self.admission.send_if_modified(|admission| {
            state = admission.state;
            if state == LifecycleState::Ready {
                admission.in_flight += 1;
            }
            // A drain waits only for fewer operations.
            false
        });
        match state {
            LifecycleState::Ready => Ok(OperationPermit {
                locks: Vec::new(),
                admission: Arc::clone(&self.admission),
            }),
            LifecycleState::Draining => Err(CoordinatorError::Draining),
            state => Err(CoordinatorError::NotReady(state)),
        }
    }

    /// Acquire a sorted set of `(ConflictKey, LockMode)` locks after verifying
    /// the coordinator is `Ready`. Deduplicates identical keys, upgrading to
    /// `Write` if any requirement on that key requests `Write`.
    ///
    /// Dropping the future gives back the place and every lock it had.
    pub async fn acquire(
        &self,
        requirements: &[(ConflictKey, LockMode)],
    ) -> Result<OperationPermit, CoordinatorError> {
        let mut permit = self.admit()?;

        // Deduplicate and strictly sort by ConflictKey Ord (`BTreeMap`).
        let mut ordered: BTreeMap<ConflictKey, LockMode> = BTreeMap::new();
        for (key, mode) in requirements {
            ordered
                .entry(key.clone())
                .and_modify(|existing| {
                    if *mode == LockMode::Write {
                        *existing = LockMode::Write;
                    }
                })
                .or_insert(*mode);
        }

        for (key, mode) in ordered {
            let rw = self.lock_for(key).await;
            let guard = match mode {
                LockMode::Read => HeldLock::Read(rw.read_owned().await),
                LockMode::Write => HeldLock::Write(rw.write_owned().await),
            };
            permit.locks.push(guard);
        }

        Ok(permit)
    }

    /// Refuses new operations and waits until every admitted one is gone.
    pub async fn drain_and_stop(&self) {
        self.set_state(LifecycleState::Draining);
        let mut admission = self.admission.subscribe();
        let drained = admission.wait_for(|admission| admission.in_flight == 0);
        drained.await.expect("the coordinator keeps the sender");
        self.set_state(LifecycleState::Stopped);
    }

    async fn lock_for(&self, key: ConflictKey) -> Arc<RwLock<()>> {
        let mut guard = self.locks.lock().await;
        Arc::clone(
            guard
                .entry(key)
                .or_insert_with(|| Arc::new(RwLock::new(()))),
        )
    }
}

/// The locks one operation takes for one pot.
pub fn conflict_requirements(operation: Operation, pot_id: &str) -> Vec<(ConflictKey, LockMode)> {
    let spec = operation.spec();
    let pot = |mode| (ConflictKey::Context(pot_id.to_owned()), mode);
    match (spec.safety, spec.resource) {
        (Safety::ContextRead, _) => vec![pot(LockMode::Read)],
        (Safety::ContextReadResourceWrite, Some(resource)) => vec![
            pot(LockMode::Read),
            (
                ConflictKey::Resource(format!("{}:{pot_id}", resource.kind)),
                LockMode::Write,
            ),
        ],
        _ => vec![pot(LockMode::Write)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::pin::{pin, Pin};
    use std::task::{Context, Poll, Waker};
    use std::time::Duration;

    fn context(id: &str) -> ConflictKey {
        ConflictKey::Context(id.into())
    }

    fn resource(id: &str) -> ConflictKey {
        ConflictKey::Resource(id.into())
    }

    /// Runs `future` up to its next wait.
    fn step<F: Future>(future: Pin<&mut F>) -> Poll<F::Output> {
        future.poll(&mut Context::from_waker(Waker::noop()))
    }

    #[tokio::test]
    async fn concurrent_reads_run_in_parallel_while_writes_exclude() {
        let coord = OperationCoordinator::new(LifecycleState::Ready);
        let read = [(context("pot"), LockMode::Read)];
        let write = [(context("pot"), LockMode::Write)];

        let first = coord.acquire(&read).await.unwrap();
        let second = coord.acquire(&read).await.unwrap();
        assert_eq!(coord.in_flight_count(), 2);

        let mut writer = pin!(coord.acquire(&write));
        assert!(step(writer.as_mut()).is_pending());
        drop(first);
        assert!(step(writer.as_mut()).is_pending());
        drop(second);
        drop(writer.await.unwrap());
        assert_eq!(coord.in_flight_count(), 0);
    }

    #[tokio::test]
    async fn drain_blocks_new_entries_and_waits_for_in_flight() {
        let coord = OperationCoordinator::new(LifecycleState::Ready);
        let read = [(context("pot"), LockMode::Read)];

        let permit = coord.acquire(&read).await.unwrap();
        let mut drain = pin!(coord.drain_and_stop());
        assert!(step(drain.as_mut()).is_pending());
        assert_eq!(coord.lifecycle_state(), LifecycleState::Draining);
        let refused = coord.acquire(&read).await.err();
        assert_eq!(refused, Some(CoordinatorError::Draining));

        drop(permit);
        drain.await;
        assert_eq!(coord.lifecycle_state(), LifecycleState::Stopped);
    }

    /// A caller that gives up at either wait gives back its place and the
    /// locks it had, and wakes the drain.
    #[tokio::test]
    async fn an_abandoned_acquisition_does_not_hold_back_a_drain() {
        let both = [
            (context("pot"), LockMode::Write),
            (resource("index"), LockMode::Write),
        ];
        for held in &both {
            let coord = Arc::new(OperationCoordinator::new(LifecycleState::Ready));
            let holder = coord.acquire(std::slice::from_ref(held)).await.unwrap();
            let mut waiting = Box::pin(coord.acquire(&both));
            assert!(step(waiting.as_mut()).is_pending());
            assert_eq!(coord.in_flight_count(), 2);
            drop(holder);
            assert_eq!(coord.in_flight_count(), 1);

            let drain = tokio::spawn({
                let coord = Arc::clone(&coord);
                async move { coord.drain_and_stop().await }
            });
            while coord.lifecycle_state() != LifecycleState::Draining {
                tokio::task::yield_now().await;
            }
            drop(waiting);
            let drained = tokio::time::timeout(Duration::from_secs(5), drain).await;
            drained.expect("the drain ends").unwrap();
            assert_eq!(coord.in_flight_count(), 0);

            coord.set_ready();
            let mut again = pin!(coord.acquire(&both));
            assert!(step(again.as_mut()).is_ready(), "{held:?} is free");
        }
    }

    #[tokio::test]
    async fn reverse_ordered_multi_key_acquisitions_do_not_deadlock() {
        let coord = OperationCoordinator::new(LifecycleState::Ready);
        let (pot, index) = (context("pot"), resource("index"));
        let forward = [
            (pot.clone(), LockMode::Write),
            (index.clone(), LockMode::Write),
        ];
        let backward = [(index.clone(), LockMode::Write), (pot, LockMode::Write)];

        // Taken in the order asked for, each would hold what the other waits for.
        let holder = coord.acquire(&[(index, LockMode::Read)]).await.unwrap();
        let mut first = Box::pin(coord.acquire(&backward));
        let mut second = Box::pin(coord.acquire(&forward));
        assert!(step(first.as_mut()).is_pending());
        assert!(step(second.as_mut()).is_pending());
        drop(holder);
        assert!(step(first.as_mut()).is_ready());
        assert!(step(second.as_mut()).is_ready());
    }
}
