//! `potpie telemetry`: the choice of the user, which the Python release shares
//! (CLI-6 in `spec/rust-port/interfaces.md`). This CLI sends nothing itself.

use std::path::PathBuf;

use clap::Subcommand;
use potpie_cli::runtime::config::atomic_write_file;
use serde_json::{json, Value};

use crate::accounts::store::config_dir;
use crate::client::ClientError;

#[derive(Debug, Subcommand)]
pub enum TelemetryCmd {
    /// Show whether telemetry may be sent.
    Status,
    /// Allow anonymous telemetry.
    Enable,
    /// Refuse all telemetry.
    Disable,
}

fn path() -> PathBuf {
    config_dir().join("telemetry").join("settings.json")
}

/// A file that nobody can read counts as a refusal.
fn is_allowed() -> bool {
    match std::fs::read(path()) {
        Err(error) => error.kind() == std::io::ErrorKind::NotFound,
        Ok(bytes) => {
            let saved: Value = serde_json::from_slice(&bytes).unwrap_or_default();
            saved["enabled"] == true
        }
    }
}

pub fn run(action: TelemetryCmd) -> Result<Value, ClientError> {
    let choice = match action {
        TelemetryCmd::Status => None,
        TelemetryCmd::Enable => Some(true),
        TelemetryCmd::Disable => Some(false),
    };
    if let Some(enabled) = choice {
        let content = format!("{{\n  \"enabled\": {enabled},\n  \"schema_version\": 1\n}}\n");
        atomic_write_file(&path(), content.as_bytes(), true).map_err(|error| {
            ClientError::unavailable(
                "telemetry_preference_write_failed",
                "Could not update telemetry preference.",
                Some("check that the Potpie config directory is writable, then retry".to_owned()),
            )
            .with_detail(error.to_string().into())
        })?;
    }
    let blocked = std::env::var("POTPIE_TELEMETRY_DISABLED").unwrap_or_default();
    let blocked = blocked.trim().to_lowercase();
    let is_blocked = !matches!(blocked.as_str(), "" | "0" | "false" | "no" | "off");
    let (state, sink) = match (is_blocked, is_allowed()) {
        (true, _) => ("blocked", "blocked"),
        (_, false) => ("disabled", "disabled"),
        // Nothing is sent, whatever the user allows.
        (_, true) => ("enabled", "disabled"),
    };
    Ok(json!({ "telemetry": state, "crash_reports": sink, "analytics": sink }))
}
