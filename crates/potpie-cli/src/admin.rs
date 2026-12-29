//! `potpie status`, `doctor`, `config`, `backend` and `daemon`.

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::{Duration, SystemTime};

use clap::Subcommand;
use potpie_cli::runtime::config::{find_setting, ConfigStore, SETTINGS};
use potpie_cli::runtime::upgrade::is_in_use;
use potpie_core::protocol::requests::PotStatusRequest;
use potpie_core::protocol::{OperationResult, Payload, Timestamp};
use serde_json::{json, Value};

use crate::client::{log_path, wrong_answer, ClientError, Daemon};
use crate::hosts::{Managed, Origin};
use crate::say;
use crate::session::{current_remote, to_json, working_folder, Session};

/// How often `daemon logs --follow` looks for new lines.
const FOLLOW_INTERVAL: Duration = Duration::from_millis(400);
/// How long an acknowledged shutdown may take to drain.
const STOP_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Subcommand)]
pub enum ConfigCmd {
    List,
    /// Read one setting, or all of them.
    Get {
        key: Option<String>,
    },
    Set {
        key: String,
        value: String,
    },
    Unset {
        key: String,
    },
    /// Show the value in effect and where it comes from.
    Explain {
        key: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum BackendCmd {
    List,
    Status,
    /// Name the profile that the next daemon uses.
    Use {
        profile: String,
    },
    Doctor,
}

#[derive(Debug, Subcommand)]
pub enum DaemonCmd {
    Start,
    /// Exit with 0 if the daemon answers, and with 2 if it does not.
    Status,
    Stop,
    Restart,
    /// Show the end of the daemon log.
    Logs {
        /// Print new lines until you interrupt it.
        #[arg(long, short)]
        follow: bool,
        /// How many lines to show. 0 is the whole file.
        #[arg(long, short = 'n', default_value_t = 200)]
        tail: usize,
        /// Only lines from this ISO time on, or from an age such as `15m`.
        #[arg(long, value_parser = parse_since)]
        since: Option<SystemTime>,
    },
}

pub async fn status(session: &Session, harness: &str) -> Result<Value, ClientError> {
    let selector = session.selector().await?;
    let request = Payload::DataPlaneStatus(Default::default());
    let plane = to_json(session.run_in(selector.clone(), request, false).await?)?;
    let request = Payload::HostPotStatus(PotStatusRequest {});
    let OperationResult::HostPotStatus(pot) = session.ask(selector, request).await? else {
        return Err(wrong_answer());
    };
    let sources: Vec<_> = pot.sources.iter().map(|source| &source.name).collect();
    let next = match (&pot.active_pot, plane["backend_ready"] == true) {
        (None, _) => "run 'potpie setup' to create and activate a pot",
        (_, false) => "run 'potpie backend doctor'",
        _ => "run 'potpie resolve \"<task>\"' to get the context for your work",
    };
    Ok(json!({
        "profile": session.origin.as_str(),
        "daemon_up": session.origin == Origin::Local || is_up(&session.home).await,
        "active_pot": pot.active_pot.map(|pot| pot.name),
        "backend_ready": plane["backend_ready"],
        "data_plane": plane,
        "skills": crate::skills::nudge(&session.home, harness),
        "pot_summary": { "pot_count": pot.pot_count, "sources": sources },
        "recommended_next_action": next,
    }))
}

/// Opens the explorer of the local daemon, with a code that works once.
pub async fn open_ui(session: &Session, open: bool) -> Result<Value, ClientError> {
    if session.origin == Origin::Managed {
        return Err(ClientError::unavailable(
            "not_implemented",
            "Capability not implemented: the local explorer shows only the pots of this machine",
            Some("open the web page of the managed host, or pass '--host local'".to_owned()),
        ));
    }
    let pot = match &session.pot {
        Some(pot) => Some(session.pots().resolve_live_pot(Some(pot))?.pot_id),
        None => None,
    };
    let daemon = Daemon::connect(&session.home, true).await?;
    let ui_url = daemon.status().await?.ui_url;
    let (code, expires_in) = daemon.mint_ui_handoff(&ui_url).await?;
    let mut query = url::form_urlencoded::Serializer::new(String::new());
    query.append_pair("host", "local");
    if let Some(pot) = &pot {
        query.append_pair("pot", pot);
    }
    query.append_pair("k", &code);
    let url = format!("{ui_url}?{}", query.finish());
    let warning = match open && !open_browser(&url) {
        true => Some("no browser opened; open the address yourself"),
        false => None,
    };
    Ok(json!({
        "url": url,
        "pot_id": pot,
        "origin": "local",
        "expires_in": expires_in,
        "warning": warning,
    }))
}

/// Hands an address to the system. It never waits for the browser.
pub fn open_browser(url: &str) -> bool {
    let mut command = if cfg!(target_os = "macos") {
        std::process::Command::new("open")
    } else if cfg!(windows) {
        let mut command = std::process::Command::new("rundll32");
        command.arg("url.dll,FileProtocolHandler");
        command
    } else {
        std::process::Command::new("xdg-open")
    };
    let quiet = std::process::Stdio::null;
    command
        .arg(url)
        .stdin(quiet())
        .stdout(quiet())
        .stderr(quiet());
    command.spawn().is_ok()
}

async fn is_up(home: &Path) -> bool {
    match Daemon::connect(home, false).await {
        Ok(daemon) => daemon.status().await.is_ok(),
        Err(_) => false,
    }
}

pub async fn doctor(session: &Session) -> Result<Value, ClientError> {
    let daemon = match Daemon::connect(&session.home, false).await {
        Ok(daemon) => daemon.status().await,
        Err(error) => Err(error),
    };
    let daemon = match daemon {
        Ok(status) => json!({ "up": true, "status": status }),
        Err(error) => json!({ "up": false, "detail": error.message }),
    };
    let managed = match session.hosts.managed()? {
        Managed::Missing => json!({ "configured": false }),
        Managed::Unusable(problem) => json!({ "configured": false, "problem": problem }),
        Managed::Ready(host) => json!({ "configured": true, "endpoint": host.base_url }),
    };
    let pots = session.pots();
    let active = pots.active_pot()?;
    let folder = working_folder()?;
    let links = pots.links(current_remote().await.as_deref(), Some(&folder))?;
    let effective = pots.checkout(current_remote().await.as_deref(), &folder);
    let config = ConfigStore::new(&session.home);
    let backend = config.resolve("backend", None, None)?;
    let warnings = check_home_filesystem_warnings(&session.home);
    let ready = daemon["up"] == true;
    Ok(json!({
        "ok": warnings.is_empty(),
        "home": session.home.display().to_string(),
        "active_host": session.origin.as_str(),
        "host": managed,
        "daemon": daemon,
        "backend_profile": backend.value,
        "backend_ready": ready,
        "recommended_next_action": (!ready).then_some("run 'potpie daemon start'"),
        "active_pot": active.map(|pot| pot.pot_id),
        "effective_current_repo_pot": effective.ok().map(|pot| pot.pot_id),
        "repo_default_pot": links.default_pot_id,
        "document_parser": { "available": true, "kind": "native" },
        "warnings": warnings,
    }))
}

pub fn run_config(session: &Session, action: ConfigCmd) -> Result<Value, ClientError> {
    let store = ConfigStore::new(&session.home);
    // Settings belong to this machine, on every host.
    let pot_id = match &session.pot {
        Some(pot) => Some(session.pots().resolve_live_pot(Some(pot))?.pot_id),
        None => None,
    };
    let pot = pot_id.as_deref();
    let known = || SETTINGS.map(|setting| setting.key);
    let unknown = |key: &str| {
        ClientError::validation("validation_error", format!("unknown config key '{key}'"))
            .with_detail(json!({ "key": key, "known_keys": known() }))
            .next(format!("use one of: {}", known().join(", ")))
    };
    match action {
        ConfigCmd::List | ConfigCmd::Get { key: None } => {
            let mut stored = store.load()?.global;
            stored.iter_mut().for_each(|(key, value)| shown(key, value));
            let mut answer = json!({ "config": stored, "known_keys": known() });
            if let Some(pot) = pot {
                let mut settings = store.pot_settings(pot)?;
                settings
                    .iter_mut()
                    .for_each(|(key, value)| shown(key, value));
                answer["pot"] = json!({ "pot_id": pot, "settings": settings });
            }
            Ok(answer)
        }
        ConfigCmd::Get { key: Some(key) } => {
            let mut value = match pot {
                Some(pot) => store.pot_settings(pot)?.remove(&key),
                None => store.load()?.global.remove(&key),
            };
            if let Some(value) = &mut value {
                shown(&key, value);
            }
            let mut answer = json!({ key: value });
            if let Some(pot) = pot {
                answer["pot_id"] = pot.into();
            }
            Ok(answer)
        }
        ConfigCmd::Set { key, value } => {
            if find_setting(&key).is_none() {
                return Err(unknown(&key));
            }
            let value = value.trim();
            if value.is_empty() {
                return Err(
                    ClientError::validation("validation_error", "value cannot be empty.")
                        .next(format!("potpie config unset {key}")),
                );
            }
            store.set(&key, value, pot)?;
            let mut value = value.to_owned();
            shown(&key, &mut value);
            Ok(json!({ "key": key, "value": value, "persisted": true, "pot_id": pot }))
        }
        ConfigCmd::Unset { key } => {
            let removed = store.unset(&key, pot)?;
            Ok(json!({ "key": key, "removed": removed, "pot_id": pot }))
        }
        ConfigCmd::Explain { key } => {
            let setting = find_setting(&key).ok_or_else(|| unknown(&key))?;
            let mut item = store.resolve(&key, pot, None)?;
            if let Some(value) = &mut item.value {
                shown(&key, value);
            }
            Ok(json!({
                "key": key,
                "value": item.value,
                "source": item.source,
                "choices": setting.choices,
                "env": setting.env_var,
                "default": setting.default_value,
                "pot_id": pot,
            }))
        }
    }
}

/// Hides a key, and what can hold one in an address: the user, the query and
/// the fragment.
pub fn shown(key: &str, value: &mut String) {
    const SECRET: [&str; 7] = [
        "token",
        "secret",
        "password",
        "passwd",
        "api_key",
        "apikey",
        "credential",
    ];
    let name = key.to_lowercase().replace('-', "_");
    if SECRET.iter().any(|word| name.contains(word)) {
        *value = "<redacted>".into();
        return;
    }
    if !name.contains("url") && !value.contains("://") || !value.contains(['@', '?', '#']) {
        return;
    }
    let url = url::Url::parse(value).ok().filter(url::Url::has_host);
    *value = match url {
        Some(mut url) => {
            let _ = url.set_username("");
            let _ = url.set_password(None);
            url.set_query(None);
            url.set_fragment(None);
            url.into()
        }
        // Nobody can tell which part of it is secret.
        None => "<redacted>".into(),
    };
}

pub async fn run_backend(session: &Session, action: BackendCmd) -> Result<Value, ClientError> {
    let store = ConfigStore::new(&session.home);
    let active = store.resolve("backend", None, None)?.value;
    let profiles = find_setting("backend").map_or(&[][..], |setting| setting.choices);
    match action {
        BackendCmd::List => Ok(json!({ "profiles": profiles, "active": active })),
        BackendCmd::Use { profile } => {
            store.set("backend", &profile, None)?;
            Ok(json!({
                "profile": profile,
                "persisted": true,
                "recommended_next_action": "run 'potpie daemon restart' to use it",
            }))
        }
        BackendCmd::Status | BackendCmd::Doctor => {
            let request = Payload::DataPlaneStatus(Default::default());
            let plane = to_json(session.run(request).await?)?;
            Ok(json!({
                "profile": plane["backend_profile"],
                "ready": plane["backend_ready"],
                "capability_ready": plane["capabilities"],
                "detail": plane["detail"],
            }))
        }
    }
}

pub async fn run_daemon(session: &Session, action: DaemonCmd) -> Result<Value, ClientError> {
    let home = &session.home;
    match action {
        DaemonCmd::Start => to_json(Daemon::connect(home, true).await?.status().await?),
        DaemonCmd::Status => to_json(Daemon::connect(home, false).await?.status().await?),
        DaemonCmd::Stop => {
            let daemon = Daemon::connect_to_stop(home).await?;
            let reply = daemon.shutdown("cli_stop").await?;
            if reply.accepted {
                wait_until_gone(home, &daemon, "stop", STOP_TIMEOUT).await?;
            }
            to_json(reply)
        }
        DaemonCmd::Restart => {
            match Daemon::connect_to_stop(home).await {
                Ok(daemon) => {
                    daemon.shutdown("cli_restart").await?;
                    wait_until_gone(home, &daemon, "restart", STOP_TIMEOUT).await?;
                }
                // Something runs that this command cannot stop.
                Err(error) if error.code != "daemon_not_running" && is_in_use(home) => {
                    return Err(error);
                }
                Err(_) => {}
            }
            to_json(Daemon::connect(home, true).await?.status().await?)
        }
        DaemonCmd::Logs {
            follow,
            tail,
            since,
        } => {
            let path = log_path(home);
            let (lines, end) = read_tail(&path, tail, since)?;
            if follow {
                follow_log(session, &path, lines, end).await?;
                return Ok(Value::Null);
            }
            let path = path.exists().then(|| path.display().to_string());
            Ok(json!({ "lines": lines, "log_file": path, "follow": false }))
        }
    }
}

/// A daemon finishes its started writes before it goes. A second one cannot
/// open the home until then.
async fn wait_until_gone(
    home: &Path,
    daemon: &Daemon,
    action: &str,
    limit: Duration,
) -> Result<(), ClientError> {
    let deadline = std::time::Instant::now() + limit;
    loop {
        if daemon.has_stopped(home) {
            return Ok(());
        }
        if std::time::Instant::now() >= deadline {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    Err(ClientError::unavailable(
        "daemon_stop_timeout",
        format!(
            "the daemon still finishes its work after {} seconds",
            limit.as_secs()
        ),
        Some(format!(
            "read 'potpie daemon logs', then run 'potpie daemon {action}' again"
        )),
    ))
}

fn log_error(error: &std::io::Error) -> ClientError {
    ClientError::validation("io_error", format!("cannot read the daemon log: {error}"))
}

/// The last lines of a log, and where they end. It reads blocks from the end,
/// because the file can be large.
fn read_tail(
    path: &Path,
    tail: usize,
    since: Option<SystemTime>,
) -> Result<(Vec<String>, u64), ClientError> {
    const BLOCK: u64 = 64 * 1024;
    let mut file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok((Vec::new(), 0)),
        Err(e) => return Err(log_error(&e)),
    };
    let end = file.metadata().map_err(|e| log_error(&e))?.len();
    let mut start = end;
    let mut bytes: Vec<u8> = Vec::new();
    // One more line break than lines, so that the first line is whole.
    while start > 0 && (tail == 0 || breaks(&bytes) <= tail) {
        let size = start.min(if tail == 0 { end } else { BLOCK });
        start -= size;
        let mut block = vec![0; size as usize];
        file.seek(SeekFrom::Start(start))
            .and_then(|_| file.read_exact(&mut block))
            .map_err(|e| log_error(&e))?;
        block.append(&mut bytes);
        bytes = block;
    }
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    let first = match tail {
        0 => 0,
        tail => lines.len().saturating_sub(tail),
    };
    // A line without a time belongs to the one before it. Without one, nobody
    // knows how old it is, and it can be the failure that someone looks for.
    let mut wanted = true;
    let kept = lines[first..].iter().filter(|line| {
        if let (Some(since), Some(time)) = (since, line_time(line)) {
            wanted = time >= since;
        }
        wanted
    });
    Ok((kept.map(|line| (*line).to_owned()).collect(), end))
}

fn breaks(bytes: &[u8]) -> usize {
    bytes.iter().filter(|byte| **byte == b'\n').count()
}

fn line_time(line: &str) -> Option<SystemTime> {
    let word = line.split_whitespace().next()?;
    system_time(&Timestamp::parse(word)?)
}

fn system_time(time: &Timestamp) -> Option<SystemTime> {
    let micros = u64::try_from(time.utc_micros()).ok()?;
    Some(SystemTime::UNIX_EPOCH + Duration::from_micros(micros))
}

fn parse_since(text: &str) -> Result<SystemTime, String> {
    if let Ok(seconds) = crate::graph::parse_duration(text) {
        let age = Duration::from_secs(seconds.unsigned_abs());
        return SystemTime::now()
            .checked_sub(age)
            .ok_or_else(|| "the age is too large".to_owned());
    }
    Timestamp::parse(text)
        .and_then(|time| system_time(&time))
        .ok_or_else(|| "expected an ISO 8601 time, or an age such as 30s, 15m, 2h or 1d".to_owned())
}

/// Prints each new line. With `--json`, a line is one JSON object.
async fn follow_log(
    session: &Session,
    path: &Path,
    lines: Vec<String>,
    mut end: u64,
) -> Result<(), ClientError> {
    let print = |line: &str| match session.json {
        true => say(json!({ "line": line })),
        false => say(line),
    };
    if !lines.iter().all(|line| print(line)) {
        return Ok(());
    }
    let mut rest: Vec<u8> = Vec::new();
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => return Ok(()),
            () = tokio::time::sleep(FOLLOW_INTERVAL) => {}
        }
        let Ok(mut file) = std::fs::File::open(path) else {
            continue;
        };
        let size = file.metadata().map_err(|e| log_error(&e))?.len();
        if size < end {
            // The file was replaced.
            end = 0;
            rest.clear();
        }
        let read = file
            .seek(SeekFrom::Start(end))
            .and_then(|_| file.read_to_end(&mut rest));
        end += read.map_err(|e| log_error(&e))? as u64;
        while let Some(at) = rest.iter().position(|byte| *byte == b'\n') {
            let line: Vec<u8> = rest.drain(..=at).collect();
            if !print(String::from_utf8_lossy(&line).trim_end()) {
                return Ok(());
            }
        }
    }
}

/// Warn on WSL2 / Linux if `$CONTEXT_ENGINE_HOME` lives on a Windows 9P/drvfs mount
/// (`/mnt/c`, etc.) or `tmpfs`, where LMDB mmap/fsync semantics or durability degrade.
fn check_home_filesystem_warnings(home: &Path) -> Vec<String> {
    let mut warnings = Vec::new();
    let canonical = std::fs::canonicalize(home).unwrap_or_else(|_| home.to_path_buf());
    let path_str = canonical.to_string_lossy();

    #[cfg(target_os = "linux")]
    {
        if let Ok(mounts) = std::fs::read_to_string("/proc/mounts") {
            let mut best_len = 0usize;
            let mut best_fstype: Option<&str> = None;
            for line in mounts.lines() {
                let mut parts = line.split_whitespace();
                let _dev = parts.next();
                let Some(mnt) = parts.next() else { continue };
                let Some(fstype) = parts.next() else { continue };
                let matches = if mnt == "/" {
                    path_str.starts_with('/')
                } else {
                    path_str == mnt
                        || (path_str.starts_with(mnt)
                            && path_str.as_bytes().get(mnt.len()) == Some(&b'/'))
                };
                if matches && mnt.len() >= best_len {
                    best_len = mnt.len();
                    best_fstype = Some(fstype);
                }
            }
            if let Some(fs) = best_fstype {
                if fs == "9p" || fs == "drvfs" {
                    warnings.push(format!(
                        "$CONTEXT_ENGINE_HOME ({}) is on a Windows {} mount; move it to a Linux ext4 path (e.g. ~/.potpie) for safe LMDB mmap and fast I/O",
                        canonical.display(),
                        fs
                    ));
                } else if fs == "tmpfs" {
                    warnings.push(format!(
                        "$CONTEXT_ENGINE_HOME ({}) is on tmpfs (volatile RAM); data will not survive reboot",
                        canonical.display()
                    ));
                }
            }
        }
    }

    if path_str.starts_with("/mnt/") && warnings.is_empty() {
        warnings.push(format!(
            "$CONTEXT_ENGINE_HOME ({}) appears to be under /mnt/; prefer a native filesystem path for LMDB performance and durability",
            canonical.display()
        ));
    }
    warnings
}

#[cfg(test)]
#[tokio::test]
async fn stop_waits_for_the_runtime_lock_but_not_a_successor() {
    use potpie_cli::daemon::{DaemonConfig, RunningDaemon};
    use potpie_cli::runtime::config::remove_daemon_records;

    let dir = tempfile::tempdir().unwrap();
    let home = dir.path();
    let mut config = DaemonConfig::for_home(home);
    config.tcp_addr = Some(([127, 0, 0, 1], 0).into());
    let old = RunningDaemon::start(config.clone()).await.unwrap();
    let client = Daemon::connect_to_stop(home).await.unwrap();
    assert!(client.shutdown("cli_stop").await.unwrap().accepted);

    // The daemon removes its records before dropping the lock on the stores.
    remove_daemon_records(home, &old.instance_id);
    let wait = || wait_until_gone(home, &client, "stop", Duration::ZERO);
    let error = wait().await.unwrap_err();
    assert_eq!(error.code, "daemon_stop_timeout");
    assert_eq!(error.exit_code, crate::EXIT_UNAVAILABLE);
    old.wait_and_shutdown().await;

    // The next boot even has the same PID in this test.
    let next = RunningDaemon::start(config).await.unwrap();
    wait().await.unwrap();
    assert!(!next.shutdown_signal.is_triggered());
    next.shutdown().await;
}
