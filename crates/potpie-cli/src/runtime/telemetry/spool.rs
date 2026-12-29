//! The queue of events and metrics that nobody has sent yet, in the file that
//! the Python release used.
//!
//! A command only appends a line here. At its exit it starts a detached
//! `potpie` that sends the lines, so the command never waits for the network.
//! The daemon sends them on a task of its own. One sender runs at a time: it
//! holds a system lock on a lock file, which also names its process ID.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};

use crate::runtime::config::{atomic_write_file, config_dir};

/// The queue never grows past this. When it is full, new records are lost.
const MAX_BYTES: u64 = 512 * 1024;
/// Set in the environment of a sender, which never starts another one.
pub const SENDER_VARIABLE: &str = "POTPIE_TELEMETRY_FLUSHER";
/// The hidden first argument that makes `potpie` a sender.
pub const SENDER_ARGUMENT: &str = "__send-telemetry";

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
    let Some(rotation) = rotation_lock() else {
        return false;
    };
    // Only this user may read the queue, on Windows too, so it starts as a
    // private file.
    if !path.exists() && rotation.lock().is_ok() {
        if !path.exists() {
            let _ = atomic_write_file(&path, b"", true);
        }
        let _ = rotation.unlock();
    }
    // Appenders share the lock, and `take` waits for them all.
    if rotation.lock_shared().is_err() {
        return false;
    }
    let mut options = OpenOptions::new();
    options.append(true).create(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    // One write of a short line with O_APPEND never interleaves with another.
    options
        .open(path)
        .and_then(|mut file| file.write_all(line.as_bytes()))
        .is_ok()
}

/// The lock that keeps appends out of a queue that `take` moves aside.
fn rotation_lock() -> Option<File> {
    let _ = fs::create_dir_all(folder());
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    options.open(folder().join("spool.rotate.lock")).ok()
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
    let Some(rotation) = rotation_lock().filter(|file| file.lock().is_ok()) else {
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
    let rotation = rotation_lock();
    let _ = rotation.as_ref().map(File::lock);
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
