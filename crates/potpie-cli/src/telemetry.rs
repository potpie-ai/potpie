//! `potpie telemetry`: the choice of the user, in the file that the Python
//! release shares (CLI-6 in `spec/rust-port/interfaces.md`).

use clap::Subcommand;
use potpie_cli::runtime::config::atomic_write_file;
use potpie_cli::runtime::telemetry::{self as reporting, preference_path, Settings};
use serde_json::Value;

use crate::client::ClientError;

#[derive(Debug, Subcommand)]
pub enum TelemetryCmd {
    /// Show whether telemetry may be sent.
    Status,
    /// Allow anonymous telemetry.
    Enable,
    /// Refuse all telemetry, and drop what waits to be sent.
    Disable,
}

pub fn run(action: TelemetryCmd) -> Result<Value, ClientError> {
    let choice = match action {
        TelemetryCmd::Status => None,
        TelemetryCmd::Enable => Some(true),
        TelemetryCmd::Disable => Some(false),
    };
    if let Some(enabled) = choice {
        let content = format!("{{\n  \"enabled\": {enabled},\n  \"schema_version\": 1\n}}\n");
        atomic_write_file(&preference_path(), content.as_bytes(), true).map_err(|error| {
            ClientError::unavailable(
                "telemetry_preference_write_failed",
                "Could not update telemetry preference.",
                Some("check that the Potpie config directory is writable, then retry".to_owned()),
            )
            .with_detail(error.to_string().into())
        })?;
    }
    if choice == Some(false) {
        reporting::stop();
    }
    Ok(Settings::load().status())
}
