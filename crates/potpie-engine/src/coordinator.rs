//! Admission, ordered locking and graceful shutdown.
//!
//! `spec/rust-port/tla/OperationCoordinator.tla` checks a bounded model of
//! admission, cancellation and drain with FIFO locks. A call counts from
//! admission, even while queued. Dropping its acquisition future gives the
//! count back, just like dropping a completed permit.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use potpie_core::protocol::{LifecycleState, Operation, Safety};
use tokio::sync::{
    Mutex as AsyncMutex, Notify, OwnedRwLockReadGuard, OwnedRwLockWriteGuard, RwLock,
};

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

struct State {
    lifecycle: LifecycleState,
    in_flight: usize,
}

/// Admission and drain must see the lifecycle and count together. No lock
/// acquisition or other async work takes place under this mutex.
struct Gate {
    state: Mutex<State>,
    drained: Notify,
}

impl Gate {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// An admitted operation, holding the locks acquired so far.
pub struct OperationPermit {
    locks: Vec<HeldLock>,
    gate: Arc<Gate>,
}

impl Drop for OperationPermit {
    fn drop(&mut self) {
        self.locks.clear();
        let mut state = self.gate.lock();
        state.in_flight -= 1;
        if state.in_flight == 0 && state.lifecycle == LifecycleState::Draining {
            drop(state);
            self.gate.drained.notify_waiters();
        }
    }
}

/// Thread-safe, deadlock-free, FIFO-fair operation coordinator.
pub struct OperationCoordinator {
    locks: AsyncMutex<BTreeMap<ConflictKey, Arc<RwLock<()>>>>,
    gate: Arc<Gate>,
}

impl OperationCoordinator {
    pub fn new(initial_state: LifecycleState) -> Self {
        Self {
            locks: AsyncMutex::new(BTreeMap::new()),
            gate: Arc::new(Gate {
                state: Mutex::new(State {
                    lifecycle: initial_state,
                    in_flight: 0,
                }),
                drained: Notify::new(),
            }),
        }
    }

    pub fn lifecycle_state(&self) -> LifecycleState {
        self.gate.lock().lifecycle
    }

    /// Open admission unless shutdown has already started.
    pub fn set_ready(&self) {
        let mut state = self.gate.lock();
        if !matches!(
            state.lifecycle,
            LifecycleState::Draining | LifecycleState::Stopped
        ) {
            state.lifecycle = LifecycleState::Ready;
        }
    }

    pub fn in_flight_count(&self) -> usize {
        self.gate.lock().in_flight
    }

    /// Acquire a sorted set of `(ConflictKey, LockMode)` locks after verifying
    /// the coordinator is `Ready`. Deduplicates identical keys, upgrading to
    /// `Write` if any requirement on that key requests `Write`.
    pub async fn acquire(
        &self,
        requirements: &[(ConflictKey, LockMode)],
    ) -> Result<OperationPermit, CoordinatorError> {
        {
            let mut state = self.gate.lock();
            match state.lifecycle {
                LifecycleState::Ready => state.in_flight += 1,
                LifecycleState::Draining => return Err(CoordinatorError::Draining),
                other => return Err(CoordinatorError::NotReady(other)),
            }
        }
        // Own the count before the first possible cancellation point.
        let mut permit = OperationPermit {
            locks: Vec::new(),
            gate: Arc::clone(&self.gate),
        };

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

        permit.locks.reserve(ordered.len());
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

    /// Transition to `Draining` (blocking all new admissions) and wait until
    /// every active `OperationPermit` has been dropped (`CloseOnlyWhenEmpty`).
    pub async fn drain_and_stop(&self) {
        loop {
            // Register before checking the count so the last drop cannot
            // notify between our check and the creation of this future.
            let notified = self.gate.drained.notified();
            {
                let mut state = self.gate.lock();
                if state.in_flight == 0 {
                    state.lifecycle = LifecycleState::Stopped;
                    return;
                }
                state.lifecycle = LifecycleState::Draining;
            }
            notified.await;
        }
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
    use std::task::{Context, Waker};
    use std::time::Duration;

    #[tokio::test]
    async fn concurrent_reads_run_in_parallel_while_writes_exclude() {
        let coord = OperationCoordinator::new(LifecycleState::Ready);
        let key = ConflictKey::Context("pot-1".into());

        // Two reads acquire simultaneously without blocking.
        let p1 = coord
            .acquire(&[(key.clone(), LockMode::Read)])
            .await
            .unwrap();
        let p2 = coord
            .acquire(&[(key.clone(), LockMode::Read)])
            .await
            .unwrap();
        assert_eq!(coord.in_flight_count(), 2);

        // The next reader cannot pass the queued writer.
        let write = [(key.clone(), LockMode::Write)];
        let read = [(key, LockMode::Read)];
        let mut writer = Box::pin(coord.acquire(&write));
        let mut reader = Box::pin(coord.acquire(&read));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(writer.as_mut().poll(&mut cx).is_pending());
        assert!(reader.as_mut().poll(&mut cx).is_pending());
        drop(p1);
        assert!(writer.as_mut().poll(&mut cx).is_pending());
        drop(p2);
        let held = writer.await.unwrap();
        assert!(reader.as_mut().poll(&mut cx).is_pending());
        drop(held);
        drop(reader.await.unwrap());
        assert_eq!(coord.in_flight_count(), 0);
    }

    #[tokio::test]
    async fn cancelling_during_lock_lookup_wakes_every_drain() {
        let coord = OperationCoordinator::new(LifecycleState::Ready);
        let _map = coord.locks.lock().await;
        let keys = [(ConflictKey::Context("pot".into()), LockMode::Write)];
        let mut pending = Box::pin(coord.acquire(&keys));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(pending.as_mut().poll(&mut cx).is_pending());
        let mut drains = [
            Box::pin(coord.drain_and_stop()),
            Box::pin(coord.drain_and_stop()),
        ];
        for drain in &mut drains {
            assert!(drain.as_mut().poll(&mut cx).is_pending());
        }
        drop(pending);
        for drain in &mut drains {
            assert!(drain.as_mut().poll(&mut cx).is_ready());
        }
        assert_eq!(coord.in_flight_count(), 0);
        assert_eq!(coord.lifecycle_state(), LifecycleState::Stopped);
    }

    #[tokio::test]
    async fn abandoning_a_queued_acquisition_releases_its_locks_and_its_count() {
        for partial in [false, true] {
            let coord = OperationCoordinator::new(LifecycleState::Ready);
            let context = ConflictKey::Context("pot".into());
            let resource = ConflictKey::Resource("snapshot".into());
            let blocked = if partial { &resource } else { &context };
            let holder = coord
                .acquire(&[(blocked.clone(), LockMode::Write)])
                .await
                .unwrap();
            // Inverted input order and duplicate modes: the context must be
            // held exclusively before the acquisition waits on the resource.
            let keys = [
                (resource, LockMode::Write),
                (context.clone(), LockMode::Write),
                (context.clone(), LockMode::Read),
            ];
            let mut pending = Box::pin(coord.acquire(&keys));
            let mut cx = Context::from_waker(Waker::noop());
            assert!(pending.as_mut().poll(&mut cx).is_pending());
            assert_eq!(coord.in_flight_count(), 2);
            let first = coord.lock_for(context).await;
            assert!(first.try_read().is_err());

            let mut drain = Box::pin(coord.drain_and_stop());
            assert!(drain.as_mut().poll(&mut cx).is_pending());
            drop(holder);
            assert!(drain.as_mut().poll(&mut cx).is_pending());
            // Cancel even after the blocked lock woke its waiter.
            drop(pending);
            assert!(first.try_write().is_ok());
            tokio::time::timeout(Duration::from_secs(1), drain)
                .await
                .expect("the cancelled acquisition must not hold the drain open");
            assert_eq!(coord.in_flight_count(), 0);
            assert_eq!(coord.lifecycle_state(), LifecycleState::Stopped);
        }
    }

    #[tokio::test]
    async fn drain_blocks_new_entries_and_waits_for_in_flight() {
        let coord = OperationCoordinator::new(LifecycleState::Starting);
        let keys = [(ConflictKey::Context("pot-1".into()), LockMode::Write)];
        assert_eq!(
            coord.acquire(&keys).await.err(),
            Some(CoordinatorError::NotReady(LifecycleState::Starting))
        );
        coord.set_ready();
        let permit = coord.acquire(&keys).await.unwrap();
        let mut queued = Box::pin(coord.acquire(&keys));
        let mut drain = Box::pin(coord.drain_and_stop());
        let mut cx = Context::from_waker(Waker::noop());
        assert!(queued.as_mut().poll(&mut cx).is_pending());
        assert!(drain.as_mut().poll(&mut cx).is_pending());

        // A late startup signal cannot reopen admission.
        coord.set_ready();
        assert_eq!(coord.lifecycle_state(), LifecycleState::Draining);
        assert_eq!(
            coord.acquire(&[]).await.err(),
            Some(CoordinatorError::Draining)
        );

        // The waiter was admitted before the drain and can still finish.
        drop(permit);
        let last = queued.await.unwrap();
        assert!(drain.as_mut().poll(&mut cx).is_pending());
        drop(last);
        tokio::time::timeout(Duration::from_secs(1), drain)
            .await
            .unwrap();
        coord.set_ready();
        assert_eq!(coord.lifecycle_state(), LifecycleState::Stopped);
        assert_eq!(
            coord.acquire(&keys).await.err(),
            Some(CoordinatorError::NotReady(LifecycleState::Stopped))
        );
    }

    #[tokio::test]
    async fn reverse_ordered_multi_key_acquisitions_do_not_deadlock() {
        let coord = Arc::new(OperationCoordinator::new(LifecycleState::Ready));
        let k_ctx = ConflictKey::Context("pot-a".into());
        let k_res = ConflictKey::Resource("snap:/tmp/out.json".into());

        let c1 = Arc::clone(&coord);
        let c2 = Arc::clone(&coord);
        let a = k_ctx.clone();
        let b = k_res.clone();
        let t1 = tokio::spawn(async move {
            for _ in 0..20 {
                let _p = c1
                    .acquire(&[(a.clone(), LockMode::Write), (b.clone(), LockMode::Write)])
                    .await
                    .unwrap();
            }
        });
        let t2 = tokio::spawn(async move {
            for _ in 0..20 {
                let _p = c2
                    .acquire(&[
                        (k_res.clone(), LockMode::Write),
                        (k_ctx.clone(), LockMode::Write),
                    ])
                    .await
                    .unwrap();
            }
        });
        t1.await.unwrap();
        t2.await.unwrap();
    }
}
