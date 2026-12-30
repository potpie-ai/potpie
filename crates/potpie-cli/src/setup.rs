//! `potpie setup`: prepares this machine, and can run again at any time
//! (CLI-7 in `spec/rust-port/interfaces.md`).

use std::path::PathBuf;

use clap::Args;
use potpie_cli::runtime::config::{find_setting, ConfigStore, LocalStateError};
use potpie_cli::runtime::local::embedding_cache;
use potpie_cli::runtime::telemetry::events;
use potpie_cli::runtime::upgrade;
use potpie_core::repository::RepositoryIdentity;
use potpie_engine::embed::{
    ConfigurableEmbedder, EmbedderMode, OnnxEmbedder, OnnxEmbedderConfig, DEFAULT_ONNX_MODEL_ID,
};
use potpie_store::Embedder;
use serde_json::{json, Value};

use crate::answer::Answer;
use crate::client::{find_daemon_binary, on_path, ClientError, Daemon};
use crate::session::{current_remote, working_folder, Session};
use crate::skills::{self, Place, SkillsCmd};
use crate::{accounts, pots};

const DEFAULT_POT: &str = "default";
const DEFAULT_REPO: &str = ".";
const DEFAULT_AGENT: &str = "claude";
/// The settings that a daemon reads when it starts.
const DAEMON_SETTINGS: [&str; 3] = ["backend", "embedder", "embedding_model"];

#[derive(Debug, Args)]
pub struct SetupArgs {
    /// The repository to register in the pot. The default is the current one.
    #[arg(long)]
    repo: Option<String>,
    /// The coding agent that gets the skills, or `default` for none. Without
    /// it, `claude` gets them.
    #[arg(long)]
    agent: Option<String>,
    /// The storage profile that the daemon uses.
    #[arg(long)]
    backend: Option<String>,
    /// Kept for old scripts. Setup never scans a repository.
    #[arg(long)]
    scan: bool,
    /// Show the steps and run none.
    #[arg(long)]
    dry_run: bool,
    /// Kept for old scripts. Setup asks nothing.
    #[arg(long, short)]
    yes: bool,
    /// Start the daemon. This is the default.
    #[arg(long, overrides_with = "in_process")]
    daemon: bool,
    /// Start no daemon. The first command that needs one starts it.
    #[arg(long)]
    in_process: bool,
    /// `auto`, `onnx`, `local` or `none`.
    #[arg(long)]
    embeddings: Option<String>,
    #[arg(long)]
    embedding_model: Option<String>,
    /// The Python of the release that wrote this home, to read its FalkorDB or
    /// Ladybug graph. Without it, setup looks for an installed one.
    #[arg(long, value_name = "PYTHON")]
    reader: Option<PathBuf>,
    /// Put back the home of a Python release as it was before its upgrade, if
    /// setup kept a backup, and do nothing else.
    #[arg(long, conflicts_with = "dry_run")]
    restore_backup: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    Done,
    Skipped,
    Failed,
}

/// What a step did, in words.
type Outcome = Result<(State, String), ClientError>;

fn done(detail: impl Into<String>) -> Outcome {
    Ok((State::Done, detail.into()))
}

fn skipped(detail: impl Into<String>) -> Outcome {
    Ok((State::Skipped, detail.into()))
}

/// The steps in order, what each does, and whether setup always fails without
/// it. The others fail it if the user asked for them.
const STEPS: [(&str, &str, bool); 8] = [
    (
        "migrator.migrate",
        "upgrade the data of an older release",
        true,
    ),
    // Before the settings, because a daemon cannot start with a model that does
    // not load.
    (
        "embeddings.model",
        "fetch and load the embedding model",
        false,
    ),
    ("config", "write the settings", true),
    ("installer", "find potpie-daemon and what PATH starts", true),
    ("pot.default", "create the pot and make it active", true),
    ("daemon", "start the daemon, which opens the stores", true),
    ("source", "register the repository in the pot", false),
    ("skills", "install the skills of the agent", false),
];

struct Setup<'a> {
    session: &'a Session,
    arguments: SetupArgs,
    pot: String,
    steps: Vec<Value>,
    /// The new embedding settings do not work, so the old ones stay.
    keeps_embedder: bool,
    /// A daemon runs with settings that are no longer the stored ones.
    is_daemon_old: bool,
}

impl SetupArgs {
    fn repo(&self) -> &str {
        self.repo.as_deref().unwrap_or(DEFAULT_REPO).trim()
    }

    fn agent(&self) -> &str {
        self.agent.as_deref().unwrap_or(DEFAULT_AGENT).trim()
    }

    fn embedder(&self) -> Option<&str> {
        self.embeddings.as_deref().map(mode)
    }

    /// Whether setup fails without a step.
    fn needs(&self, step: &str, embedder: Option<&str>) -> bool {
        match step {
            "installer" | "daemon" => !self.in_process,
            // `auto` has a fallback. A model that the user names has none.
            "embeddings.model" => embedder == Some("onnx") || self.embedding_model.is_some(),
            "source" => self.repo.is_some(),
            "skills" => self.agent.is_some(),
            step => STEPS.iter().any(|(name, _, hard)| *name == step && *hard),
        }
    }
}

/// The name of a mode of the Python release, as this one knows it.
fn mode(typed: &str) -> &str {
    match typed.trim() {
        "sentence-transformers" | "sentence_transformers" | "fastembed" | "minilm" => "onnx",
        typed => typed,
    }
}

pub async fn run(session: &Session, arguments: SetupArgs) -> Result<Answer, ClientError> {
    if arguments.restore_backup {
        let restored = upgrade::restore(&session.home)?;
        let next = "use the release that wrote it; this one upgrades it again with 'potpie setup'";
        return Ok(json!({
            "restored_format": restored.format,
            "set_aside": restored.set_aside,
            "next_steps": [next],
        })
        .into());
    }
    let config = ConfigStore::new(&session.home);
    // A wrong value must not stop halfway.
    for (key, value) in [
        ("backend", arguments.backend.as_deref()),
        ("embedder", arguments.embedder()),
    ] {
        let choices = find_setting(key).map_or(&[][..], |setting| setting.choices);
        if let Some(value) = value.filter(|value| !choices.contains(value)) {
            let message = format!("'{value}' is not a value of '{key}'");
            return Err(ClientError::validation("validation_error", message)
                .next(format!("use one of: {}", choices.join(", "))));
        }
    }
    let agent = arguments.agent();
    if !agent.eq_ignore_ascii_case("default") {
        skills::check_agent(&session.home, agent)?;
    }
    let effective = |key: &str, given: Option<&str>| -> Result<Option<String>, ClientError> {
        let given = given.map(str::to_owned);
        Ok(given.or(config.resolve(key, None, None)?.value))
    };
    let host_mode = match arguments.in_process {
        true => "in_process",
        false => "daemon",
    };
    let pot = session
        .pot
        .clone()
        .unwrap_or_else(|| DEFAULT_POT.to_owned());
    let embedder = effective("embedder", arguments.embedder())?;
    let plan = json!({
        "mode": "local",
        "host_mode": host_mode,
        "backend": effective("backend", arguments.backend.as_deref())?,
        "repo": pots::shown_repository(arguments.repo()),
        "pot": pot,
        "agent": arguments.agent(),
        "scan": arguments.scan,
        "embeddings": embedder,
        "embedding_model": effective("embedding_model", arguments.embedding_model.as_deref())?,
    });
    // The ID of a pot is no name for a new one.
    let known = session.pots().load().ok();
    let known = known.and_then(|state| state.pots.get(&pot).cloned());
    if let Some(archived) = known.filter(|known| known.archived) {
        return Err(LocalStateError::PotArchived(archived.pot_id).into());
    }
    let reported = events::setup_plan(&plan, arguments.repo.as_deref(), arguments.yes);
    events::setup_started(&reported, session.json, arguments.dry_run);
    if arguments.dry_run {
        let steps = STEPS.map(|(step, action, _)| {
            let skips = arguments.in_process && matches!(step, "installer" | "daemon");
            json!({
                "step": step,
                "hard": arguments.needs(step, embedder.as_deref()),
                "action": action,
                "skip_reason": skips.then_some("setup starts no daemon"),
            })
        });
        events::setup_previewed(&reported, &steps);
        let preview = json!({ "dry_run": true, "ok_to_run": true, "plan": plan, "steps": steps });
        return Ok(preview.into());
    }
    let mut setup = Setup {
        session,
        arguments,
        pot,
        steps: Vec::new(),
        keeps_embedder: false,
        is_daemon_old: false,
    };
    let started = std::time::Instant::now();
    let ok = setup.run_steps(&config, embedder.as_deref()).await;
    events::setup_completed(&reported, ok, &setup.steps, started);
    let report = json!({
        "ok": ok,
        "plan": plan,
        "steps": setup.steps,
        "next_steps": setup.next_steps(),
    });
    Ok(Answer {
        exit: if ok {
            crate::EXIT_OK
        } else {
            crate::EXIT_DEGRADED
        },
        // A person has seen each step already.
        shown: Some(json!({ "ok": ok, "next_steps": report["next_steps"] })),
        ..report.into()
    })
}

impl Setup<'_> {
    /// Runs every step that can still help. Only a home in another format
    /// stops the rest, because they would write to it.
    async fn run_steps(&mut self, config: &ConfigStore, embedder: Option<&str>) -> bool {
        let mut ok = true;
        for (step, _, _) in STEPS {
            let hard = self.arguments.needs(step, embedder);
            let started = std::time::Instant::now();
            events::setup_step_started(step, hard);
            let starts = !self.arguments.in_process;
            let outcome = match step {
                "migrator.migrate" => self.upgrade_home(),
                "config" => self.write_settings(config).await,
                "installer" | "daemon" if !starts => skipped("setup starts no daemon"),
                "installer" => check_programs(),
                "embeddings.model" => {
                    let model = self.arguments.embedding_model.as_deref();
                    prepare_model(config, embedder, model).await
                }
                "pot.default" => self.choose_pot(),
                "daemon" => self.start_daemon().await,
                "source" => self.register_repository().await,
                _ => self.install_skills(),
            };
            let failed = !self.report(step, hard, outcome);
            let state = self.steps.last().and_then(|one| one["state"].as_str());
            events::setup_step_completed(step, state.unwrap_or("failed"), hard, started);
            ok &= !(failed && hard);
            self.keeps_embedder |= failed && hard && step == "embeddings.model";
            if failed && step == "migrator.migrate" {
                break;
            }
        }
        ok
    }

    /// Keeps the outcome of a step, and tells a person at once.
    fn report(&mut self, step: &str, hard: bool, outcome: Outcome) -> bool {
        let (state, detail) = outcome.unwrap_or_else(|error| {
            let next = error.next_action.map(|next| format!("; {next}"));
            (State::Failed, error.message + &next.unwrap_or_default())
        });
        let state_name = match state {
            State::Done => "done",
            State::Skipped => "skipped",
            State::Failed => "failed",
        };
        if !self.session.json {
            eprintln!(
                "{state_name:>8}  {step}: {}",
                crate::answer::printable(&detail)
            );
        }
        self.steps.push(json!({
            "step": step,
            "state": state_name,
            "detail": detail,
            "hard": hard,
            "metadata": {},
        }));
        state != State::Failed
    }

    fn upgrade_home(&self) -> Outcome {
        let reader = self.arguments.reader.as_deref();
        let env = |name: &str| std::env::var(name).ok();
        match upgrade::upgrade(&self.session.home, reader, &env)? {
            Some(report) => done(report.summary()),
            None => {
                let kept = upgrade::kept_backup(&self.session.home);
                let kept = kept.map_or(String::new(), |kept| format!(". {kept}"));
                skipped(format!("the home is in the format of this release{kept}"))
            }
        }
    }

    async fn write_settings(&mut self, config: &ConfigStore) -> Outcome {
        config.set("profile", "local", None)?;
        let now = || -> Result<Vec<_>, LocalStateError> {
            let read = |key| Ok(config.resolve(key, None, None)?.value);
            DAEMON_SETTINGS.into_iter().map(read).collect()
        };
        let before = now()?;
        let arguments = &self.arguments;
        for (key, value) in [
            ("backend", arguments.backend.as_deref()),
            ("embedder", arguments.embedder()),
            ("embedding_model", arguments.embedding_model.as_deref()),
        ] {
            let keeps = self.keeps_embedder && key != "backend";
            if let Some(value) = value.filter(|_| !keeps) {
                config.set(key, value, None)?;
            }
        }
        let home = &self.session.home;
        self.is_daemon_old = before != now()? && Daemon::connect(home, false).await.is_ok();
        let path = config.path().display().to_string();
        done(match self.keeps_embedder {
            true => format!("{path}, with the embedding settings from before"),
            false => path,
        })
    }

    /// Makes the pot active, and creates it if the name is new. The steps after
    /// this one use its ID.
    fn choose_pot(&mut self) -> Outcome {
        let pots = self.session.pots();
        let (pot, created) = match pots.load()?.pots.contains_key(&self.pot) {
            true => (pots.use_pot(&self.pot)?, false),
            false => pots.create(&self.pot, true)?,
        };
        self.pot.clone_from(&pot.pot_id);
        let word = if created { "created" } else { "found" };
        done(format!(
            "{word} '{}' ({}), now the active pot",
            pot.name, pot.pot_id
        ))
    }

    async fn start_daemon(&self) -> Outcome {
        let daemon = Daemon::connect(&self.session.home, true).await?;
        let status = daemon.status().await?;
        let old = match self.is_daemon_old {
            true => ". It still uses the settings from before",
            false => "",
        };
        done(format!(
            "ready with the profile '{}' (pid {}){old}",
            status.backend_profile, status.pid
        ))
    }

    async fn register_repository(&self) -> Outcome {
        let typed = self.arguments.repo();
        if typed.is_empty() {
            return skipped("no repository was named");
        }
        if matches!(typed, "." | "current") && current_remote().await.is_none() {
            let folder = working_folder()?;
            let root = crate::documents::git(&folder, &["rev-parse", "--show-toplevel"]).await;
            if root.is_none() {
                return skipped(format!("{} is not a git repository", folder.display()));
            }
        }
        let session = self.session;
        let pot = session.pots().resolve_live_pot(Some(&self.pot))?.pot_id;
        let location = pots::repository(session, typed).await?;
        // People run setup again after a failure. That must not undo a choice
        // that they made with `pot default set`.
        let listed = pots::listing(session, Some(location.clone())).await?;
        let default = listed.repo_default_pot_id;
        let is_live = |id: &str| session.pots().resolve_live_pot(Some(id)).is_ok();
        let keeps = default.as_deref().is_some_and(is_live);
        let shown = RepositoryIdentity::parse(&location);
        let shown = shown.map_or(location.clone(), |one| one.key().to_owned());
        pots::register(session, &pot, location, None, !keeps).await?;
        done(match default.filter(|default| keeps && *default != pot) {
            Some(other) => format!("registered {shown}; its default pot stays {other}"),
            None => format!("registered {shown}"),
        })
    }

    fn install_skills(&self) -> Outcome {
        let agent = self.arguments.agent();
        if agent.eq_ignore_ascii_case("default") {
            return skipped("no agent was named");
        }
        let place = Place {
            agent: agent.to_owned(),
            scope: "global".to_owned(),
            path: None,
        };
        let action = SkillsCmd::Install {
            skill_id: None,
            place,
        };
        let answer = skills::run(&self.session.home, action)?;
        let changed = answer["changed"].as_array().map_or(0, Vec::len);
        let kept = &answer["metadata"]["preserved_user_edits"];
        let kept: Vec<_> = kept.as_array().into_iter().flatten().collect();
        let mut detail = format!("{changed} skills written for {agent}");
        if !kept.is_empty() {
            let kept: Vec<_> = kept.iter().filter_map(|id| id.as_str()).collect();
            detail += &format!(
                "; kept your own files of {}. 'potpie skills install <id> --agent {agent}' replaces them",
                kept.join(", ")
            );
        }
        done(detail)
    }

    /// What setup leaves to the user, because it needs a decision.
    fn next_steps(&self) -> Vec<&'static str> {
        let mut next = vec!["run 'potpie status' to see what the pot has"];
        if self.is_daemon_old {
            next.insert(0, "run 'potpie daemon restart' to use the new settings");
        }
        let accounts = accounts::Store::open().load();
        if !accounts.is_ok_and(|accounts| accounts::has_github(&accounts)) {
            next.push("run 'potpie github login' to read your repositories");
        }
        next
    }
}

/// Finds the daemon, and says if a terminal starts another release (UPG-9).
fn check_programs() -> Outcome {
    let Some(daemon) = find_daemon_binary() else {
        return Err(ClientError::unavailable(
            "daemon_not_installed",
            "potpie-daemon is neither next to potpie nor on PATH",
            None,
        ));
    };
    let mut detail = daemon.display().to_string();
    let own = std::env::current_exe().and_then(std::fs::canonicalize).ok();
    for (name, wanted) in [("potpie", own), ("potpie-daemon", Some(daemon))] {
        let found = on_path(name);
        let is_same = found.as_deref().map(std::fs::canonicalize).transpose();
        if is_same.is_ok_and(|found| found == wanted) {
            continue;
        }
        detail += &match found {
            Some(other) => format!(
                ". On PATH, {name} is {}. Remove that one, such as with 'uv tool uninstall potpie'",
                other.display()
            ),
            None => format!(". {name} is not on PATH"),
        };
    }
    done(detail)
}

/// Fetches the model and loads it as the daemon will, so that a problem shows
/// here, before the settings change.
async fn prepare_model(
    config: &ConfigStore,
    embedder: Option<&str>,
    model: Option<&str>,
) -> Outcome {
    let wanted = embedder.and_then(EmbedderMode::parse).unwrap_or_default();
    if matches!(wanted, EmbedderMode::None | EmbedderMode::Local) {
        return skipped("this embedding mode needs no model");
    }
    let stored = config.resolve("embedding_model", None, None)?.value;
    let model = model.or(stored.as_deref());
    let model = model.unwrap_or(DEFAULT_ONNX_MODEL_ID);
    let cache = embedding_cache(config);
    let is_new = OnnxEmbedder::is_runtime_compiled() && crate::model::fetch(&cache, model).await?;
    let unavailable =
        |error: String| ClientError::unavailable("embedding_model_unavailable", error, None);
    let loaded = ConfigurableEmbedder::resolve(wanted, Some(model), &cache);
    match loaded.map_err(|error| unavailable(error.to_string()))? {
        Some(ConfigurableEmbedder::Onnx(one)) => {
            one.embed("ready")
                .map_err(|error| unavailable(error.to_string()))?;
            let cache = cache.display();
            done(match is_new {
                true => format!("fetched the ONNX model to {cache}. A daemon that already runs needs 'potpie daemon restart' to use it"),
                false => format!("the ONNX model in {cache} is ready"),
            })
        }
        _ if OnnxEmbedder::is_runtime_compiled() => {
            // `auto` hides why. Setup is the place to say it.
            let config = OnnxEmbedderConfig::new(model, &cache);
            let why = OnnxEmbedder::load(config).err();
            let why = why.map_or(String::new(), |error| format!(": {error}"));
            Err(unavailable(format!(
                "the built-in hashing embedder is used{why}"
            )))
        }
        _ => skipped("this build has no ONNX Runtime, so the built-in hashing embedder is used"),
    }
}
