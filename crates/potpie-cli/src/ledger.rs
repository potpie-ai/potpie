//! `potpie ledger`: follows a feed of merges into a pot. The rules are LED-1
//! to LED-10 in `spec/rust-port/core-invariants.md`.

use std::path::Path;
use std::time::Duration;

use clap::{Args, Subcommand};
use potpie_cli::runtime::config::{find_setting, ConfigStore};
use potpie_cli::runtime::ledger::{captured_position, progress, Follower, Pot, Stream, Trouble};
use potpie_core::protocol::{BoundaryError, OperationResult, Payload, Selector};
use serde_json::{json, Value};

use crate::client::ClientError;
use crate::session::{to_json, Session};

const SHORTEST: u64 = 30;

#[derive(Debug, Subcommand)]
pub enum LedgerCmd {
    /// Show which ledger is named, and whether `follow` can reach one.
    Status,
    /// The sources of a managed ledger.
    Sources {
        #[command(subcommand)]
        action: SourcesCmd,
    },
    /// Search the events of a managed ledger.
    Query {
        #[arg(long)]
        source: Option<String>,
        #[arg(long)]
        r#type: Option<String>,
        #[arg(long)]
        since: Option<String>,
        #[arg(long)]
        until: Option<String>,
        #[arg(long, default_value_t = 100)]
        limit: u64,
    },
    /// Name the ledger of this machine.
    Use {
        /// `managed` or `self-hosted`.
        binding: String,
        /// The address of a self-hosted ledger.
        url: Option<String>,
        #[arg(long)]
        org: Option<String>,
    },
    /// Forget the ledger of this machine.
    Disconnect,
    /// Read events of a managed ledger once.
    Pull {
        #[arg(long)]
        source: String,
        #[arg(long)]
        filter: Option<String>,
    },
    /// Show how far a feed is stored and recorded.
    Progress(Feed),
    /// Record the merges of a feed in a pot, until you interrupt it.
    Follow {
        #[command(flatten)]
        feed: Feed,
        /// Stop when nothing is left to read.
        #[arg(long)]
        once: bool,
        /// Go on after events that the ledger no longer has.
        #[arg(long)]
        accept_expired: bool,
        /// The longest wait between two empty reads.
        #[arg(long, default_value_t = SHORTEST, value_parser = clap::value_parser!(u64).range(30..=300))]
        max_idle_seconds: u64,
    },
}

#[derive(Debug, Subcommand)]
pub enum SourcesCmd {
    List,
}

#[derive(Debug, Args)]
pub struct Feed {
    /// The source, such as github:1234.
    #[arg(long)]
    source: String,
    /// The feed. Without it, POTPIE_LEDGER_FEED_ID or the ID of the pot.
    #[arg(long)]
    feed: Option<String>,
}

fn missing(what: &str) -> ClientError {
    ClientError::unavailable(
        "not_implemented",
        format!("Capability not implemented: ledger.{what} — no ledger serves it yet"),
        Some("follow a feed with 'potpie ledger follow --pot <pot> --source <source>'".to_owned()),
    )
}

pub async fn run(session: &Session, action: LedgerCmd) -> Result<Value, ClientError> {
    let config = ConfigStore::new(&session.home);
    let saved = |key: &str| -> Result<Option<String>, ClientError> {
        debug_assert!(find_setting(key).is_some());
        let mut value = config.resolve(key, None, None)?.value;
        if let Some(value) = &mut value {
            crate::admin::shown(key, value);
        }
        Ok(value)
    };
    match action {
        LedgerCmd::Status => {
            let set = |name| std::env::var(name).is_ok_and(|value| !value.trim().is_empty());
            let ready = set("POTPIE_LEDGER_URL") && set("POTPIE_LEDGER_TOKEN");
            Ok(json!({
                "available": ready,
                "binding": saved("ledger.binding")?.unwrap_or_else(|| "none".to_owned()),
                "url": saved("ledger.url")?,
                "org": saved("ledger.org")?,
                "detail": match ready {
                    true => "'potpie ledger follow' reads the feed at POTPIE_LEDGER_URL",
                    false => "set POTPIE_LEDGER_URL and POTPIE_LEDGER_TOKEN to follow a feed",
                },
            }))
        }
        LedgerCmd::Sources {
            action: SourcesCmd::List,
        } => Ok(json!({ "sources": [] })),
        LedgerCmd::Query { .. } => Err(missing("query")),
        LedgerCmd::Pull { .. } => Err(missing("pull")),
        LedgerCmd::Use { binding, url, org } => {
            let known = match binding.trim().to_lowercase().as_str() {
                "managed" => "managed",
                "self-hosted" | "self_hosted" => "self_hosted",
                _ => {
                    let message = format!("unknown ledger binding '{binding}'");
                    return Err(ClientError::validation("validation_error", message)
                        .next("use 'managed' or 'self-hosted <url>'"));
                }
            };
            if known == "self_hosted" && url.is_none() {
                let message = "self-hosted ledger requires a URL";
                return Err(ClientError::validation("validation_error", message)
                    .next("run 'potpie ledger use self-hosted <url>'"));
            }
            config.set("ledger.binding", known, None)?;
            for (key, value) in [("ledger.org", &org), ("ledger.url", &url)] {
                if let Some(value) = value {
                    config.set(key, value, None)?;
                }
            }
            Ok(json!({
                "binding": known,
                "url": match url {
                    Some(_) => saved("ledger.url")?,
                    None => None,
                },
                "org": org,
                "persisted": true,
                "active": false,
            }))
        }
        LedgerCmd::Disconnect => {
            config.set("ledger.binding", "none", None)?;
            Ok(json!({ "binding": "none", "persisted": true }))
        }
        LedgerCmd::Progress(feed) => {
            let stream = stream(session, feed).await?;
            let captured = captured_position(&stream).await.map_err(stopped)?;
            let local = progress(&session.home, &stream).map_err(stopped)?;
            let mut answer = to_json(local)?;
            answer["pot_id"] = stream.pot.into();
            answer["feed_id"] = stream.feed.into();
            answer["source"] = stream.source.into();
            answer["captured_position"] = captured;
            Ok(answer)
        }
        LedgerCmd::Follow {
            feed,
            once,
            accept_expired,
            max_idle_seconds,
        } => {
            let stream = stream(session, feed).await?;
            follow(session, stream, once, accept_expired, max_idle_seconds).await
        }
    }
}

async fn stream(session: &Session, feed: Feed) -> Result<Stream, ClientError> {
    // A merge must not land in whatever pot is active.
    if session.pot.is_none() {
        let message = "a feed needs the pot that it goes to";
        return Err(ClientError::validation("validation_error", message).next("pass --pot <pot>"));
    }
    let pot = crate::pots::pot_id(session, session.selector().await?).await?;
    let named = feed.feed.filter(|feed| !feed.trim().is_empty());
    let variable = |name: &str| match name {
        "LEDGER_POT_ID" => Some(pot.clone()),
        "LEDGER_SOURCE" => Some(feed.source.clone()),
        "POTPIE_LEDGER_FEED_ID" if named.is_some() => named.clone(),
        _ => std::env::var(name).ok(),
    };
    let stream = Stream::from_env(variable);
    let invalid = |reason: String| {
        ClientError::validation("validation_error", reason)
            .next("set POTPIE_LEDGER_URL and POTPIE_LEDGER_TOKEN, and pass --source")
    };
    stream
        .map_err(invalid)?
        .ok_or_else(|| invalid("a feed needs a source".to_owned()))
}

/// The pot of a follower, through the host of the session.
struct Destination<'a> {
    session: &'a Session,
    pot: String,
}

impl Pot for Destination<'_> {
    async fn ask(&self, payload: Payload) -> Result<OperationResult, BoundaryError> {
        let selector = Selector::Explicit(self.pot.clone());
        let answer = self.session.run_in(selector, payload, false).await;
        answer.map_err(|error| BoundaryError::domain(error.code, error.message))
    }
}

async fn follow(
    session: &Session,
    stream: Stream,
    once: bool,
    accept_expired: bool,
    longest: u64,
) -> Result<Value, ClientError> {
    let pot = stream.pot.clone();
    let destination = Destination {
        session,
        pot: pot.clone(),
    };
    let unusable = |reason: String| ClientError::unavailable("ledger_journal_failed", reason, None);
    let follower = Follower::open(Path::new(&session.home), stream, destination);
    let mut follower = follower.map_err(unusable)?.ok_or_else(|| {
        ClientError::validation("conflict", "another follower owns this stream")
            .next("stop the other 'potpie ledger follow', or the daemon that follows it")
    })?;
    let (stop, stopping) = tokio::sync::watch::channel(false);
    tokio::spawn(async move {
        let _ = tokio::signal::ctrl_c().await;
        let _ = stop.send(true);
        // The write that has started ends first. Nothing else listens.
        std::future::pending::<()>().await;
    });
    let mut until = stopping.clone();
    let mut verified = 0;
    let mut idle = SHORTEST;
    let finish = |verified: usize| Ok(json!({ "verified": verified, "pot_id": pot }));
    loop {
        let page = tokio::select! {
            page = follower.fetch(accept_expired) => page,
            _ = until.changed() => return finish(verified),
        };
        let pass = match page {
            Ok(page) => follower.apply(page, || *stopping.borrow()).await,
            Err(trouble) => Err(trouble),
        };
        let wait = match pass {
            Ok(pass) => {
                verified += pass.verified;
                for (event, reason) in &pass.refused {
                    eprintln!("{event} waits: {reason}");
                }
                if *stopping.borrow() {
                    return finish(verified);
                }
                if pass.has_more {
                    continue;
                }
                if let Some((event, reason)) = pass.refused.first().filter(|_| once) {
                    let message = format!("{} merges wait; {event}: {reason}", pass.refused.len());
                    return Err(
                        ClientError::unavailable("ledger_merges_wait", message, None)
                            .with_detail(json!({ "verified": verified })),
                    );
                }
                if once {
                    return finish(verified);
                }
                idle = match pass.moved {
                    true => SHORTEST,
                    false => (idle * 2).min(longest),
                };
                idle
            }
            Err(trouble) if once || trouble.is_final() => return Err(stopped(trouble)),
            Err(trouble) => {
                eprintln!("{trouble}; it asks again in {SHORTEST} s");
                SHORTEST
            }
        };
        // Followers that started together do not stay together.
        let part = uuid::Uuid::new_v4().as_u128() % 100;
        let wait = Duration::from_secs(wait).mul_f64(1.0 - part as f64 / 1000.0);
        tokio::select! {
            () = tokio::time::sleep(wait) => {}
            _ = until.changed() => return finish(verified),
        }
    }
}

fn stopped(trouble: Trouble) -> ClientError {
    let message = trouble.to_string();
    match trouble {
        Trouble::Denied(status) => ClientError {
            next_action: Some("check the reader token and its grant for this stream".to_owned()),
            ..ClientError::auth(
                match status {
                    401 => "unauthorized",
                    _ => "forbidden",
                },
                message,
            )
        },
        Trouble::Gap { earliest } => ClientError::validation("cursor_expired", message)
            .with_detail(json!({ "earliest_cursor": earliest }))
            .next("add what is missing, and then run it with --accept-expired"),
        _ => ClientError::unavailable(
            "unavailable",
            message,
            Some("check the address and the health of the ledger, then retry".to_owned()),
        ),
    }
}
