//! The queue of events and metrics that nobody has sent yet, in the file that
//! the Python release used.
//!
//! A command only appends a line here. At its exit it starts a detached
//! `potpie` that sends the lines, so the command never waits for the network.
//! The daemon sends them on a task of its own. One sender runs at a time: it
//! holds a system lock on a lock file, which also names its process ID.

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};

use crate::runtime::config::{atomic_write_file, config_dir};

/// The queue never grows past this. When it is full, new records are lost.
const MAX_BYTES: u64 = 512 * 1024;
/// Set in the environment of a sender, which never starts another one.
pub const SENDER_VARIABLE: &str = "POTPIE_TELEMETRY_FLUSHER";
/// The hidden first argument that makes `potpie` a sender.
pub const SENDER_ARGUMENT: &str = "__send-telemetry";
/// The longest a command waits for the queue's lock before it drops a record.
const LOCK_WAIT: Duration = Duration::from_millis(50);
/// Set while the last wait for a lock ran out. Attempts then only try once,
/// so a command waits for a held lock at most once, and the daemon waits
/// again once it gets a lock.
static LOCK_STUCK: AtomicBool = AtomicBool::new(false);

fn folder() -> PathBuf {
    config_dir().join("telemetry")
}

fn path() -> PathBuf {
    folder().join("spool.jsonl")
}

fn lock_path() -> PathBuf {
    folder().join("spool.lock")
}

/// Appends one record. A full disk or a read-only home loses the record and
/// nothing else.
pub fn append(mut record: Map<String, Value>) -> bool {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    record.insert("ts".to_owned(), seconds.as_secs_f64().into());
    let mut line = Value::Object(record).to_string();
    line.push('\n');
    let path = path();
    if fs::metadata(&path).is_ok_and(|found| found.len() >= MAX_BYTES) {
        return false;
    }
    let Some(rotation) = lock_file("spool.rotate.lock") else {
        return false;
    };
    // Appenders share the lock, and `take` waits for them all.
    if !acquire(|| rotation.try_lock_shared()) {
        return false;
    }
    // One write of a short line with O_APPEND never interleaves with another.
    let write = |mut file: File| file.write_all(line.as_bytes()).is_ok();
    let open = || OpenOptions::new().append(true).open(&path);
    let written = match open() {
        Ok(file) => write(file),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            // Only this user may read the queue, on Windows too, so only a
            // private write creates it, under the lock that `take` needs.
            let _ = rotation.unlock();
            if !acquire(|| rotation.try_lock()) {
                return false;
            }
            if !path.exists() && atomic_write_file(&path, b"", true).is_err() {
                return false;
            }
            open().is_ok_and(write)
        }
        Err(_) => false,
    };
    // `potpie telemetry disable` saves the refusal, then deletes the queue.
    // Asking again while the lock still keeps that deletion out means either
    // this append sees the refusal and deletes the queue itself, or it wrote
    // before the refusal and the deletion removes the record. A failed write
    // can leave part of a line, so it asks too.
    if super::Settings::load().state != super::State::Enabled {
        let _ = fs::remove_file(&path);
        return false;
    }
    written
}

/// Tries a lock until `LOCK_WAIT` passes, so a process stopped while it holds
/// the lock never stalls another command.
pub(super) fn acquire(attempt: impl Fn() -> Result<(), TryLockError>) -> bool {
    let wait = if LOCK_STUCK.load(Ordering::Relaxed) {
        Duration::ZERO
    } else {
        LOCK_WAIT
    };
    let deadline = Instant::now() + wait;
    loop {
        match attempt() {
            Ok(()) => {
                LOCK_STUCK.store(false, Ordering::Relaxed);
                return true;
            }
            Err(TryLockError::WouldBlock) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(TryLockError::WouldBlock) => {
                LOCK_STUCK.store(true, Ordering::Relaxed);
                return false;
            }
            Err(_) => return false,
        }
    }
}

/// A file in the telemetry folder whose system lock guards other files.
/// `spool.rotate.lock` keeps appends out of a queue that `take` moves aside.
pub(super) fn lock_file(name: &str) -> Option<File> {
    let _ = fs::create_dir_all(folder());
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    options.open(folder().join(name)).ok()
}

/// Whether records wait to be sent.
pub fn has_records() -> bool {
    fs::metadata(path()).is_ok_and(|found| found.len() > 0)
}

/// Moves the queue aside and reads it. Commands that append meanwhile start a
/// new queue, which the next round takes.
pub fn take() -> Vec<Map<String, Value>> {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let name = format!("spool.{}.{}.jsonl", std::process::id(), stamp.as_millis());
    let taken = folder().join(name);
    let Some(rotation) = lock_file("spool.rotate.lock").filter(|file| acquire(|| file.try_lock()))
    else {
        return Vec::new();
    };
    let moved = fs::rename(path(), &taken);
    drop(rotation);
    if moved.is_err() {
        return Vec::new();
    }
    let text = fs::read_to_string(&taken).unwrap_or_default();
    let _ = fs::remove_file(&taken);
    text.lines()
        .filter_map(|line| match serde_json::from_str(line.trim()) {
            Ok(Value::Object(record)) => Some(record),
            _ => None,
        })
        .collect()
}

/// Drops whatever waits. `potpie telemetry disable` calls it.
pub fn discard() {
    // The queue goes even when an appender holds the lock too long; that
    // appender deletes what it writes once it sees the refusal.
    let rotation = lock_file("spool.rotate.lock");
    let _ = rotation.as_ref().map(|file| acquire(|| file.try_lock()));
    let _ = fs::remove_file(path());
}

/// The lock of the one sender. The system releases it when the sender ends,
/// however it ends.
pub struct SenderLock(#[allow(dead_code)] File);

/// Takes the lock of the sender. `None` when another sender holds it.
pub fn lock() -> Option<SenderLock> {
    let _ = fs::create_dir_all(folder());
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    let mut file = options.open(lock_path()).ok()?;
    file.try_lock().ok()?;
    let _ = file.set_len(0);
    let _ = write!(file, "{}", std::process::id());
    Some(SenderLock(file))
}

/// Whether a sender holds the lock.
fn is_locked() -> bool {
    let Ok(file) = OpenOptions::new().read(true).write(true).open(lock_path()) else {
        return false;
    };
    matches!(file.try_lock(), Err(std::fs::TryLockError::WouldBlock))
}

/// Starts a detached `potpie` that sends the queue, unless nothing waits, a
/// sender runs, or this process is a sender.
pub fn start_sender() {
    if std::env::var_os(SENDER_VARIABLE).is_some() || !has_records() || is_locked() {
        return;
    }
    let Ok(program) = std::env::current_exe() else {
        return;
    };
    let mut command = Command::new(program);
    command
        .arg(SENDER_ARGUMENT)
        .env(SENDER_VARIABLE, "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // A Ctrl+C in the terminal of the command must not reach the sender.
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut command, 0);
    #[cfg(windows)]
    {
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        std::os::windows::process::CommandExt::creation_flags(
            &mut command,
            CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW,
        );
    }
    let _ = command.spawn();
}
