//! `potpie-daemon` binary entrypoint.

#![forbid(unsafe_code)]

use std::net::SocketAddr;
use std::path::PathBuf;

use clap::Parser;
use potpie_cli::daemon::{DaemonConfig, RunningDaemon};
use potpie_cli::runtime::config::default_home;
use potpie_cli::runtime::ledger::Stream;
use potpie_store::DurabilityMode;

#[derive(Debug, Parser)]
#[command(
    name = "potpie-daemon",
    version,
    about = "Native Rust Potpie local daemon"
)]
struct Args {
    /// Context engine home directory (defaults to $CONTEXT_ENGINE_HOME or ~/.potpie).
    #[arg(long)]
    home: Option<PathBuf>,

    /// Bind typed operations endpoint on loopback TCP instead of a Unix domain socket.
    #[arg(long)]
    tcp: Option<SocketAddr>,

    /// Port for the loopback `/ui` graph explorer server (0 = ephemeral).
    #[arg(long, default_value_t = 0)]
    ui_port: u16,

    /// The built pages of the graph explorer. Without it, the folder `ui` next
    /// to this program.
    #[arg(long)]
    ui_dist: Option<PathBuf>,

    /// Durability mode for LMDB (`strict` or `bulk`).
    #[arg(long, default_value = "strict")]
    durability: String,
}

/// Where a release has the pages.
fn installed_ui() -> Option<PathBuf> {
    let program = std::env::current_exe().and_then(std::fs::canonicalize);
    let folder = program.ok()?.with_file_name("ui");
    folder.join("index.html").is_file().then_some(folder)
}

#[tokio::main]
async fn main() {
    let args = Args::parse();
    potpie_cli::runtime::telemetry::start_daemon();
    let home = args.home.unwrap_or_else(default_home);
    let durability = match args.durability.as_str() {
        "bulk" => DurabilityMode::Bulk,
        _ => DurabilityMode::Strict,
    };

    let ledger = Stream::from_env(|name| std::env::var(name).ok()).unwrap_or_else(|reason| {
        potpie_cli::log!("potpie-daemon does not follow a ledger: {reason}");
        None
    });

    let config = DaemonConfig {
        home,
        tcp_addr: args.tcp,
        ui_addr: SocketAddr::from(([127, 0, 0, 1], args.ui_port)),
        ui_dist_dir: args.ui_dist.or_else(installed_ui),
        durability,
        ledger,
    };

    let daemon = match RunningDaemon::start(config).await {
        Ok(d) => d,
        Err(err) => {
            potpie_cli::log!("potpie-daemon failed to start: {err}");
            std::process::exit(2);
        }
    };
    potpie_cli::log!(
        "potpie-daemon {} is ready (pid {}, home {}, explorer {})",
        env!("CARGO_PKG_VERSION"),
        std::process::id(),
        daemon.home.display(),
        daemon.ui_url,
    );

    let signal = daemon.shutdown_signal.clone();
    tokio::spawn(async move {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{signal as unix_signal, SignalKind};
            let mut sigterm = unix_signal(SignalKind::terminate()).ok();
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = async {
                    if let Some(ref mut s) = sigterm {
                        s.recv().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => {}
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
        }
        signal.trigger();
    });

    daemon.wait_and_shutdown().await;
    potpie_cli::log!("potpie-daemon stopped (pid {})", std::process::id());
}
