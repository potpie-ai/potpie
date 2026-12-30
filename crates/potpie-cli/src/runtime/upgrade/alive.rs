//! Whether something still writes to an old home (`UPG-2`).

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

use serde_json::Value;

use super::{io, read_json, sources, UpgradeError};

/// The command of a running process.
fn command_of(pid: u32) -> Option<String> {
    let mut command = match cfg!(windows) {
        true => Command::new("tasklist"),
        false => Command::new("ps"),
    };
    let arguments = match cfg!(windows) {
        true => ["/NH", "/FI", &format!("PID eq {pid}")].map(str::to_owned),
        false => ["-o", "args=", &format!("-p{pid}")].map(str::to_owned),
    };
    let done = command.args(arguments).stdin(Stdio::null()).output().ok()?;
    let said = String::from_utf8_lossy(&done.stdout).trim().to_owned();
    let is_there = match cfg!(windows) {
        true => said.contains(&pid.to_string()),
        false => !said.is_empty(),
    };
    is_there.then_some(said)
}

/// Refuses while a daemon runs that took no lock.
pub fn refuse_daemon(home: &Path) -> Result<(), UpgradeError> {
    let stored = fs::read_to_string(home.join("daemon.pid")).ok();
    let pid = stored.and_then(|text| text.trim().parse::<u32>().ok());
    let Some(pid) = pid.filter(|pid| *pid != std::process::id()) else {
        return Ok(());
    };
    // Another process can have the ID by now.
    let is_ours = |command: String| {
        let command = command.to_ascii_lowercase();
        command.contains("potpie") || command.contains("python")
    };
    if !command_of(pid).is_some_and(is_ours) {
        return Ok(());
    }
    let message = format!("an older Potpie daemon (pid {pid}) has the home open");
    Err(UpgradeError::new("home_in_use", message)
        .next("stop it with 'potpie daemon stop', or end that process, and try again"))
}

/// Stops the FalkorDB Lite server that an old daemon left behind, once it has
/// saved. Refuses if somebody still uses it.
pub fn stop_graph_server(file: &Path) -> Result<(), UpgradeError> {
    let settings_file = sources::beside(file, ".settings");
    let Ok(Some(settings)) = read_json::<Value>(&settings_file) else {
        return Ok(());
    };
    let pid_file = settings["pidfile"].as_str().map(Path::new);
    let pid = pid_file.and_then(|path| fs::read_to_string(path).ok());
    let pid = pid.and_then(|text| text.trim().parse::<u32>().ok());
    let runs = |pid: u32| command_of(pid).is_some_and(|command| command.contains("redis"));
    if let Some(pid) = pid.filter(|pid| runs(*pid)) {
        // In a copy of a home, these are the settings of the server of the
        // first one, which saves there. A folder that moved is not there.
        let own = file.parent().and_then(|own| fs::canonicalize(own).ok());
        let saves_to = settings["dbdir"].as_str().map(Path::new);
        let other = saves_to.filter(|to| to.is_dir() && fs::canonicalize(to).ok() != own);
        if let Some(other) = other {
            let message = format!(
                "a FalkorDB Lite server (pid {pid}) keeps the graph of {}, and {} is a copy of \
                 it, so writes can be missing",
                other.display(),
                file.display()
            );
            return Err(UpgradeError::new("old_graph_unsaved", message)
                .next("end that process, which saves its graph, and copy the home again"));
        }
        let is_free = settings["unixsocket"].as_str().is_some_and(save_and_stop);
        if !is_free {
            let message = format!("a FalkorDB Lite server (pid {pid}) has the graph open");
            return Err(UpgradeError::new("home_in_use", message)
                .next("stop the Potpie process that uses it, and try again"));
        }
        for _ in 0..200 {
            if !runs(pid) {
                return fs::remove_file(&settings_file)
                    .or_else(|error| match error.kind() {
                        // The server took it along.
                        std::io::ErrorKind::NotFound => Ok(()),
                        _ => Err(error),
                    })
                    .map_err(|error| io(&settings_file, error));
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let message = format!("the FalkorDB Lite server (pid {pid}) does not stop");
        return Err(UpgradeError::new("home_in_use", message));
    }
    if file.with_file_name("appendonlydir").is_dir() {
        // The log has every write that the server confirmed.
        return Ok(());
    }
    // The server deletes this file as its last step, after it saved. Without
    // the folder nobody can tell, because a restart of the machine empties it.
    if pid_file.is_some_and(|path| !path.exists() && path.parent().is_some_and(Path::is_dir)) {
        return Ok(());
    }
    let message = format!(
        "the graph server of {} ended without saving, so writes can be missing",
        file.display()
    );
    let accept = format!(
        "to go on from its last save, delete {} and try again",
        settings_file.display()
    );
    Err(UpgradeError::new("old_graph_unsaved", message).next(accept))
}

/// Asks a server without other clients to save and end.
#[cfg(unix)]
fn save_and_stop(socket: &str) -> bool {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::os::unix::net::UnixStream;

    let ask = || -> std::io::Result<bool> {
        let mut stream = UnixStream::connect(socket)?;
        stream.set_read_timeout(Some(std::time::Duration::from_secs(10)))?;
        stream.write_all(b"CLIENT LIST\r\n")?;
        let mut answer = BufReader::new(stream.try_clone()?);
        let mut length = String::new();
        answer.read_line(&mut length)?;
        let length = length.trim().trim_start_matches('$').parse().unwrap_or(0);
        let mut clients = vec![0; length];
        answer.read_exact(&mut clients)?;
        let clients = String::from_utf8_lossy(&clients);
        if clients
            .lines()
            .filter(|line| !line.trim().is_empty())
            .count()
            != 1
        {
            return Ok(false);
        }
        stream.write_all(b"SHUTDOWN SAVE\r\n")?;
        Ok(true)
    };
    ask().unwrap_or(false)
}

#[cfg(not(unix))]
fn save_and_stop(_socket: &str) -> bool {
    false
}
