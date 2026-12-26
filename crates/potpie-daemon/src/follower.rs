//! Follows the ledger stream that the environment names (`LED-9`, `LED-10`).

use std::path::PathBuf;
use std::time::Duration;

use potpie_engine::ScopedPot;
use potpie_runtime::ledger::{Follower, Pass, Stream, Trouble};
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio::time::sleep;

const SHORTEST: Duration = Duration::from_secs(30);
const LONGEST: Duration = Duration::from_secs(300);

pub struct Following {
    stop: watch::Sender<bool>,
    task: JoinHandle<()>,
}

impl Following {
    pub fn start(home: PathBuf, stream: Stream, pot: ScopedPot) -> Self {
        let (stop, mut stopped) = watch::channel(false);
        let task = tokio::spawn(async move {
            if let Err(reason) = follow(home, stream, pot, &mut stopped).await {
                crate::log!("potpie-daemon stopped following the ledger: {reason}");
            }
        });
        Self { stop, task }
    }

    /// Returns after the merge that is being written.
    pub async fn stop(self) {
        let _ = self.stop.send(true);
        let _ = self.task.await;
    }
}

/// A wait that doubles until something happens.
struct Pause(Duration);

impl Pause {
    fn next(&mut self) -> Duration {
        let now = self.0;
        self.0 = (now * 2).min(LONGEST);
        // Daemons that started together do not stay together.
        let part = uuid::Uuid::new_v4().as_u128() % 100;
        now.mul_f64(1.0 - part as f64 / 1000.0)
    }
}

async fn follow(
    home: PathBuf,
    stream: Stream,
    pot: ScopedPot,
    stopped: &mut watch::Receiver<bool>,
) -> Result<(), String> {
    let mut follower = loop {
        if let Some(follower) = Follower::open(&home, stream.clone(), pot.clone())? {
            break follower;
        }
        tokio::select! {
            () = sleep(SHORTEST) => {}
            _ = stopped.changed() => return Ok(()),
        }
    };
    let (mut idle, mut failed) = (Pause(SHORTEST), Pause(SHORTEST));
    loop {
        let page = tokio::select! {
            page = follower.fetch(false) => page,
            _ = stopped.changed() => return Ok(()),
        };
        let pass = match page {
            Ok(page) => follower.apply(page, || *stopped.borrow()).await,
            Err(trouble) => Err(trouble),
        };
        if *stopped.borrow() {
            return Ok(());
        }
        let wait = match pass {
            Ok(pass) => {
                failed = Pause(SHORTEST);
                report(&pass);
                if pass.moved {
                    idle = Pause(SHORTEST);
                }
                if pass.has_more {
                    continue;
                }
                idle.next()
            }
            Err(trouble) if trouble.is_final() => return Err(advice(&trouble)),
            Err(trouble) => {
                let wait = failed.next();
                let seconds = wait.as_secs();
                crate::log!("potpie-daemon: {trouble}; it asks again in {seconds} s");
                wait
            }
        };
        tokio::select! {
            () = sleep(wait) => {}
            _ = stopped.changed() => return Ok(()),
        }
    }
}

fn report(pass: &Pass) {
    if let Some((event, reason)) = pass.refused.first() {
        let count = pass.refused.len();
        crate::log!("potpie-daemon: {count} merges of the ledger wait; {event}: {reason}");
    }
}

fn advice(trouble: &Trouble) -> String {
    let advice = match trouble {
        Trouble::Gap { .. } => "add what is missing, and then accept the gap",
        _ => "restore the access, and then restart the daemon",
    };
    format!("{trouble}; {advice}")
}
