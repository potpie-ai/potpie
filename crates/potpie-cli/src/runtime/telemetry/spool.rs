//! The queue of events and metrics that nobody has sent yet, in the file that
//! the Python release used.
//!
//! A command only appends a line here. At its exit it starts a detached
//! `potpie` that sends the lines, so the command never waits for the network.
//! The daemon sends them on a task of its own. One sender runs at a time, held
//! by a lock file with its process ID.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};

use crate::runtime::config::config_dir;

/// The queue never grows past this. When it is full, new records are lost.
const MAX_BYTES: u64 = 512 * 1024;
/// A lock older than this belongs to a sender that is gone.
const STALE_LOCK: Duration = Duration::from_secs(300);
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
    let _ = fs::create_dir_all(folder());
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
    if fs::rename(path(), &taken).is_err() {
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
    let _ = fs::remove_file(path());
}

/// Takes the lock of the sender. `false` when a live sender holds it.
pub fn lock() -> bool {
    for _ in 0..2 {
        let _ = fs::create_dir_all(folder());
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        match options.open(lock_path()) {
            Ok(mut file) => {
                let _ = write!(file, "{}", std::process::id());
                return true;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                if is_locked() || fs::remove_file(lock_path()).is_err() {
                    return false;
                }
            }
            Err(_) => return false,
        }
    }
    false
}

/// Gives the lock back.
pub fn unlock() {
    let _ = fs::remove_file(lock_path());
}

/// Whether a live sender holds the lock. A stale lock counts as free.
fn is_locked() -> bool {
    let path = lock_path();
    let Ok(text) = fs::read_to_string(&path) else {
        return false;
    };
    let modified = fs::metadata(&path).and_then(|found| found.modified());
    let age = modified.ok().and_then(|at| at.elapsed().ok());
    if age.is_none_or(|age| age > STALE_LOCK) {
        return false;
    }
    text.trim().parse::<i32>().is_ok_and(is_alive)
}

#[cfg(unix)]
fn is_alive(pid: i32) -> bool {
    let Some(pid) = rustix::process::Pid::from_raw(pid) else {
        return false;
    };
    match rustix::process::test_kill_process(pid) {
        Ok(()) => true,
        Err(error) => error == rustix::io::Errno::PERM,
    }
}

/// Windows has no probe that leaves the process alone, so only the age of the
/// lock frees it.
#[cfg(not(unix))]
fn is_alive(_pid: i32) -> bool {
    true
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
