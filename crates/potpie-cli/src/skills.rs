//! `potpie skills`: the recipes that a coding agent reads (SKL-1 to SKL-4 in
//! `spec/rust-port/interfaces.md`). Every command only touches files of this
//! machine.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use clap::{Args, Subcommand};
use potpie_cli::runtime::config::atomic_write_file;
use potpie_cli::runtime::telemetry::events;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::client::ClientError;

const HARNESS_HOME_ENV: &str = "POTPIE_HARNESS_HOME";
const SKILL_FILE: &str = "SKILL.md";

/// Lists the packaged files. A test compares them with the folder.
macro_rules! bundled {
    ($($path:literal),* $(,)?) => {
        /// Each file of the bundle, as `<skill>/<path>`, with its text.
        const BUNDLE: &[(&str, &str)] = &[$((
            $path,
            include_str!(concat!(
                "../templates/agent_bundle/.agents/skills/",
                $path
            )),
        )),*];
    };
}
bundled![
    "potpie-change-timeline/SKILL.md",
    "potpie-cli/SKILL.md",
    "potpie-cli/agents/openai.yaml",
    "potpie-debug-memory/SKILL.md",
    "potpie-graph/SKILL.md",
    "potpie-graph/agents/openai.yaml",
    "potpie-graph/references/protocols.md",
    "potpie-infra-architecture/SKILL.md",
    "potpie-project-preferences/SKILL.md",
    "potpie-repo-baseline/SKILL.md",
    "potpie-resource-document/SKILL.md",
    "potpie-source-ingestion/SKILL.md",
];
const ROUTING: &str = include_str!("../templates/routing/POTPIE.md");

/// Where one coding agent looks, under the home folder or a repository.
struct Layout {
    agent: &'static str,
    global_skills: &'static str,
    global_instructions: Option<&'static str>,
    project_skills: &'static str,
    project_instructions: Option<&'static str>,
}

const LAYOUTS: [Layout; 4] = [
    Layout {
        agent: "claude",
        global_skills: ".claude/skills",
        global_instructions: Some(".claude/CLAUDE.md"),
        project_skills: ".claude/skills",
        project_instructions: Some("CLAUDE.md"),
    },
    Layout {
        agent: "codex",
        global_skills: ".agents/skills",
        global_instructions: Some(".codex/AGENTS.md"),
        project_skills: ".agents/skills",
        project_instructions: Some("AGENTS.md"),
    },
    Layout {
        agent: "cursor",
        global_skills: ".cursor/skills",
        global_instructions: None,
        project_skills: ".cursor/skills",
        project_instructions: Some("AGENTS.md"),
    },
    Layout {
        agent: "opencode",
        global_skills: ".config/opencode/skills",
        global_instructions: None,
        project_skills: ".opencode/skills",
        project_instructions: None,
    },
];

#[derive(Debug, Clone, Args)]
pub struct Place {
    /// `claude`, `codex`, `cursor` or `opencode`.
    #[arg(long, default_value = "claude")]
    pub agent: String,
    /// `global` is the home folder, and `project` a repository.
    #[arg(long, default_value = "global", value_parser = ["global", "project"], ignore_case = true)]
    pub scope: String,
    /// A folder in the repository. It implies `--scope project`.
    #[arg(long)]
    pub path: Option<String>,
}

#[derive(Debug, Subcommand)]
pub enum SkillsCmd {
    List(Place),
    /// Install one skill, or all of them and the note in the agent's
    /// instructions.
    Install {
        skill_id: Option<String>,
        #[command(flatten)]
        place: Place,
    },
    /// Update one skill, or all that are installed. Files that you changed
    /// stay as they are.
    Update {
        skill_id: Option<String>,
        #[arg(long, conflicts_with = "skill_id")]
        all: bool,
        #[command(flatten)]
        place: Place,
    },
    /// Remove one skill, or all of them.
    Remove {
        #[arg(required_unless_present = "all", conflicts_with = "all")]
        skill_id: Option<String>,
        #[arg(long)]
        all: bool,
        #[command(flatten)]
        place: Place,
    },
    /// What is installed, missing or out of date.
    Status(Place),
    /// Not available yet.
    Add {
        source: String,
    },
}

/// What an install recorded for a skill.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct Record {
    #[serde(skip_serializing_if = "Option::is_none")]
    version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sha256: Option<String>,
    /// The digest of each file that an install wrote, by its path in the bundle.
    /// Releases before 2.2.0 recorded only `SKILL.md`.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    files: BTreeMap<String, String>,
    /// The user removed it by name, so an install of everything skips it.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    disabled: bool,
}

struct Skill {
    id: &'static str,
    version: &'static str,
}

/// The skills of this build, sorted by ID.
fn catalog() -> Vec<Skill> {
    let files = BUNDLE.iter().filter_map(|(path, text)| {
        let id = path.strip_suffix(SKILL_FILE)?.strip_suffix('/')?;
        let version = front_matter(text, "version").unwrap_or("1");
        let hidden = front_matter(text, "recommended")
            .is_some_and(|value| ["false", "no", "0"].contains(&value));
        (!hidden).then_some(Skill { id, version })
    });
    files.collect()
}

fn front_matter<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let header = text.strip_prefix("---\n")?.split_once("\n---\n")?.0;
    let line = header.lines().find_map(|line| {
        let (name, value) = line.trim().split_once(':')?;
        (name.trim() == key).then_some(value.trim())
    })?;
    Some(line.trim_matches(['"', '\'']))
}

fn invalid(message: impl Into<String>) -> ClientError {
    ClientError::validation("validation_error", message)
}

fn unknown(id: &str) -> ClientError {
    let known: Vec<_> = catalog().iter().map(|skill| skill.id).collect();
    invalid(format!(
        "Unknown skill '{id}'. Available: {}.",
        known.join(", ")
    ))
}

fn blocked(path: &Path, error: &std::io::Error) -> ClientError {
    let exists = path.ancestors().skip(1).find(|folder| folder.is_dir());
    ClientError::validation(
        "skills_target_unwritable",
        format!("Cannot change {}: {error}.", path.display()),
    )
    .next(format!(
        "make '{}' writable, or point somewhere else with '--path <dir>'",
        exists.unwrap_or(path).display()
    ))
}

fn digest(bytes: &[u8]) -> String {
    let hash = Sha256::digest(bytes);
    hash.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The files of one agent, in the home folder or in one repository.
struct Target {
    layout: &'static Layout,
    scope: &'static str,
    /// The home folder, or the root of the repository.
    root: PathBuf,
    skills: PathBuf,
    instructions: Option<PathBuf>,
    manifest: PathBuf,
}

impl Target {
    fn new(home: &Path, place: &Place) -> Result<Self, ClientError> {
        let agent = place.agent.trim().to_lowercase();
        let layout = LAYOUTS.iter().find(|layout| layout.agent == agent);
        let layout = layout.ok_or_else(|| {
            let known = LAYOUTS.map(|layout| layout.agent);
            invalid(format!(
                "No install target registered for agent '{}'. Known: {}.",
                place.agent,
                known.join(", ")
            ))
        })?;
        let project = place.path.is_some() || place.scope.eq_ignore_ascii_case("project");
        if !project {
            let root = harness_home()?;
            return Ok(Self {
                skills: root.join(layout.global_skills),
                instructions: layout.global_instructions.map(|file| root.join(file)),
                manifest: home.join(format!("skill_manifest_{agent}_global.json")),
                scope: "global",
                layout,
                root,
            });
        }
        let folder = expand(place.path.as_deref().unwrap_or("."))?;
        let mut above = folder.ancestors();
        let root = above.find(|folder| folder.join(".git").exists());
        let root = root.unwrap_or(&folder).to_owned();
        // Two repositories can have the same name, so the hash of the path
        // tells them apart. Python wrote the same names.
        let hash = digest(root.display().to_string().as_bytes());
        let name = root.file_name().unwrap_or_default().to_string_lossy();
        let name = slug(&name);
        Ok(Self {
            skills: root.join(layout.project_skills),
            instructions: layout.project_instructions.map(|file| root.join(file)),
            manifest: home.join(format!(
                "skill_manifest_{agent}_project_{name}_{}.json",
                &hash[..12]
            )),
            scope: "project",
            layout,
            root,
        })
    }

    fn file(&self, id: &str) -> PathBuf {
        self.skills.join(id).join(SKILL_FILE)
    }

    /// What was recorded. A manifest that cannot be read records nothing,
    /// because the files say what is installed.
    fn records(&self) -> BTreeMap<String, Record> {
        #[derive(Deserialize)]
        struct Manifest {
            skills: Map<String, Value>,
        }
        let Ok(bytes) = std::fs::read(&self.manifest) else {
            return self.old_records();
        };
        let Ok(manifest) = serde_json::from_slice::<Manifest>(&bytes) else {
            return BTreeMap::new();
        };
        let rows = manifest.skills.into_iter();
        rows.filter_map(|(id, row)| Some((id, serde_json::from_value(row).ok()?)))
            .collect()
    }

    /// The three files that releases before the manifest wrote.
    fn old_files(&self) -> [PathBuf; 3] {
        let name = self.manifest.file_name().unwrap_or_default();
        let name = name.to_string_lossy();
        let rest = name.trim_start_matches("skill_manifest_");
        ["skills_", "skill_hashes_", "skill_disabled_"]
            .map(|prefix| self.manifest.with_file_name(format!("{prefix}{rest}")))
    }

    fn old_records(&self) -> BTreeMap<String, Record> {
        let mut records: BTreeMap<String, Record> = BTreeMap::new();
        for (at, path) in self.old_files().iter().enumerate() {
            let read = std::fs::read(path).unwrap_or_default();
            let rows: Map<String, Value> = serde_json::from_slice(&read).unwrap_or_default();
            for (id, value) in rows {
                let record = records.entry(id).or_default();
                let text = value.as_str().map(str::to_owned);
                match at {
                    0 => record.version = text,
                    1 => record.sha256 = text,
                    _ => record.disabled = value != false,
                }
            }
        }
        records
    }

    fn save(&self, records: &BTreeMap<String, Record>) -> Result<(), ClientError> {
        let kept = records.iter().filter(|(_, one)| **one != Record::default());
        let skills: BTreeMap<_, _> = kept.collect();
        let mut bytes = serde_json::to_vec_pretty(&json!({ "format": 1, "skills": skills }))
            .map_err(|e| ClientError::validation("encode_error", e.to_string()))?;
        bytes.push(b'\n');
        if let Some(home) = self.manifest.parent() {
            std::fs::create_dir_all(home).map_err(|e| blocked(&self.manifest, &e))?;
        }
        atomic_write_file(&self.manifest, &bytes, false)
            .map_err(|e| invalid(format!("cannot write {}: {e}", self.manifest.display())))?;
        // The manifest has it all now.
        for path in self.old_files() {
            let _ = std::fs::remove_file(path);
        }
        Ok(())
    }

    fn is_installed(&self, id: &str) -> bool {
        self.file(id).exists()
    }

    /// Whether every file is what this build carries.
    fn is_intact(&self, id: &str) -> bool {
        files(id).all(|(path, text)| {
            std::fs::read(self.skills.join(path)).is_ok_and(|bytes| bytes == text.as_bytes())
        })
    }

    /// Whether a file of a skill is the user's: nothing recorded what is in it
    /// now, and this build does not carry it.
    fn is_foreign(&self, path: &str, record: Option<&Record>) -> bool {
        let Ok(now) = std::fs::read(self.skills.join(path)) else {
            // A folder or a file that nobody can read is not ours either.
            return self.skills.join(path).symlink_metadata().is_ok();
        };
        let now = digest(&now);
        let carried = BUNDLE.iter().find(|(name, _)| *name == path);
        if carried.is_some_and(|(_, text)| digest(text.as_bytes()) == now) {
            return false;
        }
        let Some(record) = record else {
            return true;
        };
        if let Some(written) = record.files.get(path) {
            return *written != now;
        }
        match &record.sha256 {
            Some(written) if path.ends_with(SKILL_FILE) => *written != now,
            // An older release wrote it, and did not say so.
            Some(_) => !record.files.is_empty(),
            None => record.version.is_none(),
        }
    }

    /// The files of a skill, from this build and from the last install.
    fn paths<'a>(&self, id: &'a str, record: Option<&'a Record>) -> BTreeSet<&'a str> {
        let written = record.into_iter().flat_map(|record| record.files.keys());
        let carried = files(id).map(|(path, _)| path);
        carried.chain(written.map(String::as_str)).collect()
    }

    /// Whether an install would replace something that the user wrote.
    fn is_edited(&self, id: &str, record: Option<&Record>) -> bool {
        files(id).any(|(path, _)| self.is_foreign(path, record))
    }

    fn write(&self, skill: &Skill, record: &mut Record) -> Result<(), ClientError> {
        for (path, text) in files(skill.id) {
            write(&self.skills.join(path), text)?;
            let written = digest(text.as_bytes());
            if path.ends_with(SKILL_FILE) {
                record.sha256 = Some(written.clone());
            }
            record.files.insert(path.to_owned(), written);
        }
        record.version = Some(skill.version.to_owned());
        Ok(())
    }

    fn metadata(&self) -> Value {
        // For the home folder, the skills are all that is there.
        let root = match self.scope {
            "global" => &self.skills,
            _ => &self.root,
        };
        json!({ "scope": self.scope, "target_root": root.display().to_string() })
    }

    /// Puts the note about Potpie in the instructions of the agent, or takes
    /// it out. The text around it belongs to the user.
    fn route(&self, add: bool, metadata: &mut Value) -> Result<(), ClientError> {
        if let Some(path) = &self.instructions {
            let before = match std::fs::read_to_string(path) {
                Ok(text) => text,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
                Err(e) => return Err(blocked(path, &e)),
            };
            let after = if add {
                with_note(&before)
            } else {
                without_note(&before)
            };
            if after != before {
                if after.is_empty() {
                    std::fs::remove_file(path).map_err(|e| blocked(path, &e))?;
                    prune(path, &self.root);
                } else {
                    write(path, &after)?;
                }
                // Python names it from its own folder in the home folder.
                let shown = match self.scope {
                    "global" => path.file_name().map(PathBuf::from).unwrap_or_default(),
                    _ => path.strip_prefix(&self.root).unwrap_or(path).to_owned(),
                };
                metadata["support_files"] = json!([shown]);
            }
        }
        if self.scope == "project" && self.layout.agent == "claude" {
            self.sweep(metadata)?;
        }
        Ok(())
    }

    /// Removes the slash commands that old releases wrote into a repository,
    /// if nobody changed them.
    fn sweep(&self, metadata: &mut Value) -> Result<(), ClientError> {
        let (mut removed, mut left) = (Vec::new(), Vec::new());
        for (name, shipped) in RETIRED_COMMANDS {
            let shown = format!(".claude/commands/{name}");
            let path = self.root.join(&shown);
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            if shipped.contains(&&*digest(text.replace("\r\n", "\n").as_bytes())) {
                std::fs::remove_file(&path).map_err(|e| blocked(&path, &e))?;
                prune(&path, &self.root);
                removed.push(shown);
            } else {
                left.push(json!({
                    "path": shown,
                    "recommended_next_action": "Potpie no longer ships this command and this copy \
                        was edited; delete it if you no longer use it.",
                }));
            }
        }
        let plugin = self
            .root
            .join(".claude/potpie-plugin/.claude-plugin/plugin.json");
        let plugin = std::fs::read(plugin).unwrap_or_default();
        let plugin: Value = serde_json::from_slice(&plugin).unwrap_or_default();
        if plugin["name"] == "potpie" {
            left.push(json!({
                "path": ".claude/potpie-plugin",
                "recommended_next_action": "Potpie no longer ships a Claude Code plugin. In Claude \
                    Code run '/plugin marketplace remove potpie', then delete \
                    '.claude/potpie-plugin/'.",
            }));
        }
        if !removed.is_empty() {
            metadata["retired_files_removed"] = json!(removed);
        }
        if !left.is_empty() {
            metadata["leftovers"] = json!(left);
        }
        Ok(())
    }
}

/// The slash commands of old releases, with the hashes of what they shipped.
const RETIRED_COMMANDS: [(&str, [&str; 6]); 2] = [
    (
        "potpie-feature.md",
        [
            "37376dd13143b3606d5f2c8c6ad66a83d084ca8e8bd48b7d14dda709187367e8",
            "42ec892a825ba2a026c21709ff543777bf5e5c67c6886762daec1980ecbb8d5f",
            "45475ab13ab3f9c94625b5a3be35aadbacb2e7656a82e93a7a747b6828f0d385",
            "667aebfb2e23f9c3797e61441bc2294bfcc7fb406ceb80f4e321e11a34b6d43c",
            "80f7ebf684c2124fe686312460591ded0ff455495c0cf114a121f70d4e40a468",
            "fa0dc815b5e330d64d9bb909af3db117cde32205f410b667ecfc314d85ccc1d8",
        ],
    ),
    (
        "potpie-record.md",
        [
            "20b01220be5369e3ac63a8930ce814c0f223ccc0d4a7c897f346275d0b8e2e93",
            "2d8380e61c141c4244d08defd7bc77b0660461050c3bbec16d08a22a1f749ea7",
            "598dece2a755203bb7b449c499d4ac2a0ecede9311936d57e286b11a62bb71bf",
            "8078b147c6be8e4b3c7c2b3cfc6adb014336efdcb8c81f2946ead8cd35570526",
            "8ec9c00249a67875298d3a55267013096be2cc17086a986f954599004d0f77e2",
            "c2f57c4822f92a2e01499999a0a831e2d1b2f4523b7b1ff0c313605ce840ccbf",
        ],
    ),
];

fn files(id: &str) -> impl Iterator<Item = (&'static str, &'static str)> + '_ {
    let of_skill = move |path: &str| path.split('/').next() == Some(id);
    BUNDLE
        .iter()
        .copied()
        .filter(move |(path, _)| of_skill(path))
}

fn harness_home() -> Result<PathBuf, ClientError> {
    let named = std::env::var(HARNESS_HOME_ENV).ok();
    let named = named.filter(|path| !path.trim().is_empty());
    named
        .map(|path| PathBuf::from(path.trim()))
        .or_else(std::env::home_dir)
        .ok_or_else(|| invalid("there is no home folder; set HOME or pass --path"))
}

/// A folder that exists. A mistyped one must not grow a new tree.
fn expand(typed: &str) -> Result<PathBuf, ClientError> {
    let path = match (typed.strip_prefix("~/"), std::env::home_dir()) {
        (Some(rest), Some(home)) => home.join(rest),
        _ => PathBuf::from(typed),
    };
    let found = path.canonicalize().map_err(|_| {
        invalid(format!("No such directory: {}", path.display()))
            .next("create it first, or pass the path you meant to '--path'")
    })?;
    match found.is_dir() {
        true => Ok(found),
        false => Err(invalid(format!(
            "--path expects a directory, but {} is a file.",
            found.display()
        ))
        .next("pass the directory that holds it")),
    }
}

/// A name with each run of other characters as one `-`.
fn slug(name: &str) -> String {
    let mut slug = String::new();
    for c in name.chars() {
        match c.is_ascii_alphanumeric() || "._-".contains(c) {
            true => slug.push(c),
            // A run of these is one `-`.
            false if slug.ends_with('\0') => {}
            false => slug.push('\0'),
        }
    }
    let slug = slug.replace('\0', "-");
    match slug.trim_matches('-') {
        "" => "project".to_owned(),
        slug => slug.to_owned(),
    }
}

fn write(path: &Path, text: &str) -> Result<(), ClientError> {
    let folder = path.parent().unwrap_or(path);
    std::fs::create_dir_all(folder)
        .and_then(|()| std::fs::write(path, text))
        .map_err(|e| blocked(path, &e))
}

/// Removes the folders above `path` that are empty now, but not `root`.
fn prune(path: &Path, root: &Path) {
    let above = path.ancestors().skip(1);
    for folder in above.take_while(|folder| *folder != root && folder.starts_with(root)) {
        // It fails for a folder that still has files.
        if std::fs::remove_dir(folder).is_err() {
            return;
        }
    }
}

/// The places of the note in a file. An older name of the marks counts too.
fn note(text: &str) -> Option<std::ops::Range<usize>> {
    let find = |words: [&str; 2], from: usize| {
        let found = words.iter().filter_map(|word| {
            let at = text[from..].find(word)? + from;
            Some(at..at + word.len())
        });
        found.min_by_key(|range| range.start)
    };
    let starts = ["<!-- potpie-start -->", "<!-- context-engine-start -->"];
    let ends = ["<!-- potpie-end -->", "<!-- context-engine-end -->"];
    let start = find(starts, 0)?;
    let end = find(ends, start.end)?;
    Some(start.start..end.end)
}

fn with_note(text: &str) -> String {
    let routing = ROUTING.trim();
    if let Some(at) = note(text) {
        let (before, after) = (&text[..at.start], &text[at.end..]);
        // Two notes would contradict each other after an update.
        return format!("{before}{routing}{}", strip_notes(after));
    }
    match text.trim() {
        "" => format!("{routing}\n"),
        _ => format!("{}\n\n{routing}\n", text.trim_end()),
    }
}

fn strip_notes(text: &str) -> String {
    let mut text = text.to_owned();
    while let Some(at) = note(&text) {
        text.replace_range(at, "");
    }
    text
}

fn without_note(text: &str) -> String {
    if note(text).is_none() {
        return text.to_owned();
    }
    match strip_notes(text).trim() {
        "" => String::new(),
        rest => format!("{rest}\n"),
    }
}

pub fn run(home: &Path, action: SkillsCmd) -> Result<Value, ClientError> {
    match action {
        SkillsCmd::List(place) => list(&Target::new(home, &place)?),
        SkillsCmd::Status(place) => {
            let target = Target::new(home, &place)?;
            let state = state(&target);
            Ok(json!({
                "agent": target.layout.agent,
                "scope": target.scope,
                "installed": state.installed,
                "missing": state.missing,
                "outdated": state.outdated,
                "drifted": state.drifted,
                "disabled": state.disabled,
            }))
        }
        SkillsCmd::Install { skill_id, place } => {
            install(&Target::new(home, &place)?, skill_id.as_deref(), false)
        }
        SkillsCmd::Update {
            skill_id,
            all: _,
            place,
        } => install(&Target::new(home, &place)?, skill_id.as_deref(), true),
        SkillsCmd::Remove {
            skill_id,
            all: _,
            place,
        } => remove(&Target::new(home, &place)?, skill_id.as_deref()),
        SkillsCmd::Add { source } => Err(add(&source)),
    }
}

/// Refuses an agent that gets no skills.
pub fn check_agent(home: &Path, agent: &str) -> Result<(), ClientError> {
    let place = Place {
        agent: agent.to_owned(),
        scope: "global".to_owned(),
        path: None,
    };
    Target::new(home, &place).map(drop)
}

fn list(target: &Target) -> Result<Value, ClientError> {
    let records = target.records();
    let rows = catalog().into_iter().map(|skill| {
        let (installed, record) = (target.is_installed(skill.id), records.get(skill.id));
        let version = record.and_then(|record| record.version.as_deref());
        json!({
            "id": skill.id,
            "version": skill.version,
            "installed": installed,
            "installed_version": installed.then_some(version.unwrap_or("unknown")),
            "drifted": installed && !target.is_intact(skill.id),
            "disabled": record.is_some_and(|record| record.disabled),
        })
    });
    let rows: Vec<_> = rows.collect();
    Ok(json!({ "agent": target.layout.agent, "scope": target.scope, "skills": rows }))
}

/// The skills of a target, by what should happen to them.
#[derive(Default)]
struct State {
    installed: Vec<&'static str>,
    missing: Vec<&'static str>,
    outdated: Vec<&'static str>,
    drifted: Vec<&'static str>,
    disabled: Vec<&'static str>,
}

fn state(target: &Target) -> State {
    let records = target.records();
    let mut state = State::default();
    for skill in catalog() {
        let record = records.get(skill.id);
        if record.is_some_and(|record| record.disabled) {
            state.disabled.push(skill.id);
        } else if !target.is_installed(skill.id) {
            state.missing.push(skill.id);
        } else {
            let current = record.and_then(|one| one.version.as_deref()) == Some(skill.version);
            let intact = target.is_intact(skill.id);
            if !intact {
                state.drifted.push(skill.id);
            }
            match current && intact {
                true => state.installed.push(skill.id),
                false => state.outdated.push(skill.id),
            }
        }
    }
    state
}

/// Installs one named skill, or all of them. An update only touches those that
/// are installed. Only a named install replaces a file that the user changed.
fn install(target: &Target, named: Option<&str>, update: bool) -> Result<Value, ClientError> {
    let mut records = target.records();
    let (mut changed, mut preserved) = (Vec::new(), Vec::new());
    let skills = catalog();
    if let Some(id) = named {
        if !skills.iter().any(|skill| skill.id == id) {
            return Err(unknown(id));
        }
    }
    let chosen = skills.iter().filter(|skill| {
        let record = records.get(skill.id);
        match named {
            Some(id) => skill.id == id,
            None if update => target.is_installed(skill.id),
            None => record.is_none_or(|record| !record.disabled),
        }
    });
    let chosen: Vec<_> = chosen.collect();
    for skill in chosen {
        let installed = target.is_installed(skill.id);
        let record = records.get(skill.id);
        let version = record.and_then(|record| record.version.as_deref());
        if installed && version == Some(skill.version) && target.is_intact(skill.id) {
            continue;
        }
        let replaces = named.is_some() && !update;
        if !replaces && target.is_edited(skill.id, record) {
            preserved.push(skill.id);
            continue;
        }
        let record = records.entry(skill.id.to_owned()).or_default();
        target.write(skill, record)?;
        if !update {
            record.disabled = false;
        }
        changed.push(skill.id);
        // An install that stops halfway knows what it wrote.
        target.save(&records)?;
    }
    let mut metadata = target.metadata();
    if named.is_none() {
        target.route(true, &mut metadata)?;
    }
    if !preserved.is_empty() {
        metadata["preserved_user_edits"] = json!(preserved);
    }
    Ok(json!({
        "agent": target.layout.agent,
        "scope": target.scope,
        "changed": changed,
        "metadata": metadata,
    }))
}

fn remove(target: &Target, named: Option<&str>) -> Result<Value, ClientError> {
    let mut records = target.records();
    let skills = catalog();
    let (mut removed, mut absent, mut kept) = (Vec::new(), Vec::new(), Vec::new());
    let ids = skills.iter().map(|skill| skill.id);
    let ids: Vec<_> = match named {
        Some(id) => ids.filter(|one| *one == id).collect(),
        None => ids.filter(|id| target.is_installed(id)).collect(),
    };
    if let (Some(id), true) = (named, ids.is_empty()) {
        return Err(unknown(id));
    }
    for id in ids {
        if !target.is_installed(id) {
            absent.push(id);
            continue;
        }
        let record = records.get(id);
        let paths = target.paths(id, record).into_iter();
        for path in paths.filter(|path| !target.is_foreign(path, record)) {
            let path = target.skills.join(path);
            match std::fs::remove_file(&path) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                    return Err(blocked(&path, &e))
                }
                _ => prune(&path, &target.root),
            }
        }
        // What is left belongs to the user from now on.
        let disabled = named.is_some() || record.is_some_and(|record| record.disabled);
        let record = Record {
            disabled,
            ..Record::default()
        };
        records.insert(id.to_owned(), record);
        match target.is_installed(id) {
            true => {}
            false => removed.push(id),
        }
        let folder = target.skills.join(id);
        if folder.exists() {
            kept.push(folder.display().to_string());
        }
        target.save(&records)?;
    }
    let mut metadata = target.metadata();
    if !absent.is_empty() {
        metadata["not_installed"] = json!(absent);
    }
    if !kept.is_empty() {
        // Files here that no install wrote, or that the user changed.
        metadata["kept_user_files"] = json!(kept);
    }
    if named.is_none() {
        target.route(false, &mut metadata)?;
    }
    Ok(json!({
        "agent": target.layout.agent,
        "scope": target.scope,
        "removed": removed,
        "metadata": metadata,
    }))
}

/// Says first what is wrong with a source, and then that no source works yet.
fn add(source: &str) -> ClientError {
    let text = source.trim();
    let remote = ["http://", "https://", "git://", "ssh://"];
    if !remote.iter().any(|scheme| text.starts_with(scheme)) {
        let path = Path::new(text);
        let file = if path.is_dir() {
            path.join(SKILL_FILE)
        } else {
            path.to_owned()
        };
        if text.is_empty() || !file.is_file() || !file.ends_with(SKILL_FILE) {
            return invalid(format!(
                "'{text}' is not a skill source. Pass a directory with a {SKILL_FILE}, or an \
                 https URL."
            ));
        }
    }
    ClientError::unavailable(
        "not_implemented",
        format!("Capability not implemented: skills.catalog.add — '{text}' cannot be registered"),
        Some("install a packaged skill with 'potpie skills install [<id>]'".to_owned()),
    )
}

/// What `potpie status` says about the skills of an agent.
pub fn nudge(home: &Path, agent: &str) -> Value {
    let place = Place {
        agent: agent.to_owned(),
        scope: "global".to_owned(),
        path: None,
    };
    let state = Target::new(home, &place).map(|target| state(&target));
    let state = state.unwrap_or_default();
    let stale = !state.missing.is_empty() || !state.outdated.is_empty();
    json!({
        "agent": agent,
        "missing": state.missing,
        "outdated": state.outdated,
        "install_command": stale.then(|| format!("potpie skills install --agent {agent}")),
    })
}

/// Runs a `potpie skills` command that a person typed, and reports it as the
/// Python release did. Setup installs skills through [`run`], unreported.
pub fn run_reported(home: &Path, action: SkillsCmd) -> Result<Value, ClientError> {
    let started = std::time::Instant::now();
    let (verb, place) = match &action {
        SkillsCmd::Install { place, .. } => ("install", place),
        SkillsCmd::Update { place, .. } => ("update", place),
        SkillsCmd::Remove { place, .. } => ("remove", place),
        _ => return run(home, action),
    };
    let agent = place.agent.clone();
    let scope = match place.path {
        Some(_) => "project".to_owned(),
        None => place.scope.clone(),
    };
    let answer = run(home, action);
    let changed = answer.as_ref().ok().map(|answer| {
        let rows = answer.get("changed").or(answer.get("removed"));
        rows.and_then(Value::as_array).map_or(0, Vec::len)
    });
    if verb == "install" {
        let (outcome, failure) = match (&answer, changed) {
            (Ok(_), Some(0)) => ("already_installed", None),
            (Ok(_), _) => ("installed", None),
            (Err(error), _) if error.code == "skills_target_unwritable" => {
                ("failed", Some("permission_denied"))
            }
            (Err(error), _) if error.code == "validation_error" => ("failed", Some("filesystem")),
            (Err(_), _) => ("failed", Some("unexpected")),
        };
        events::skills_installed(&agent, &scope, outcome, started, failure);
    }
    if let Some(count) = changed {
        let command = format!("skills {verb}");
        events::usage(&command, "skills_result", Some(count), None, Map::new());
    }
    answer
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    use super::*;

    fn target(home: &Path, repository: &Path) -> Target {
        std::fs::create_dir_all(repository.join(".git")).unwrap();
        let place = Place {
            agent: "claude".to_owned(),
            scope: "global".to_owned(),
            path: Some(repository.display().to_string()),
        };
        Target::new(home, &place).unwrap()
    }

    #[test]
    fn the_build_carries_every_packaged_file() {
        let root =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("templates/agent_bundle/.agents/skills");
        let mut found = Vec::new();
        let mut folders = vec![root.clone()];
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(folder).unwrap() {
                let path = entry.unwrap().path();
                match path.is_dir() {
                    true => folders.push(path),
                    false => {
                        let path = path.strip_prefix(&root).unwrap();
                        found.push(path.to_str().unwrap().replace('\\', "/"));
                    }
                }
            }
        }
        found.sort();
        let bundled: Vec<_> = BUNDLE.iter().map(|(path, _)| *path).collect();
        assert_eq!(found, bundled);
    }

    /// The `potpie` commands of a text, in its shell blocks and in its prose.
    fn commands(text: &str) -> Vec<String> {
        let mut found = Vec::new();
        let mut prose = String::new();
        let mut shell: Option<String> = None;
        for line in text.lines().map(str::trim) {
            match (&mut shell, line) {
                (None, "```bash") => shell = Some(String::new()),
                (Some(_), "```") => found.extend(shell.take()),
                (Some(block), _) => {
                    let line = line.split(" #").next().unwrap_or_default();
                    match line.strip_suffix('\\') {
                        Some(part) => block.push_str(part),
                        None => block.extend([line, "\n"]),
                    }
                }
                (None, _) => prose.extend([line, " "]),
            }
        }
        let shell = found.iter().flat_map(|block| block.lines());
        let spans = prose.split('`').skip(1).step_by(2);
        let ours = shell.chain(spans).map(str::trim);
        let ours = ours.filter(|line| line.starts_with("potpie "));
        ours.map(str::to_owned).collect()
    }

    /// Why this CLI cannot run `line`.
    fn problem(line: &str) -> Option<String> {
        let mut root = crate::Cli::command();
        root.build();
        let mut command = &root;
        let mut in_command = true;
        for word in line.split_whitespace().skip(1) {
            if let Some(flag) = word.strip_prefix("--") {
                let flag = flag.split('=').next().unwrap_or_default();
                let has = |one: &clap::Command| {
                    let mut names = one
                        .get_arguments()
                        .filter_map(|argument| argument.get_long_and_visible_aliases());
                    names.any(|names| names.contains(&flag))
                };
                if !(has(command) || has(&root)) {
                    return Some(format!("{line}: no --{flag}"));
                }
            } else if in_command && command.has_subcommands() {
                match command.find_subcommand(word) {
                    Some(child) => command = child,
                    None => return Some(format!("{line}: no {word}")),
                }
                in_command = command.has_subcommands();
            }
        }
        None
    }

    /// An agent runs what a skill tells it to.
    #[test]
    fn every_command_that_a_skill_teaches_exists() {
        let texts = BUNDLE.iter().map(|(path, text)| (*path, *text));
        let mut taught = 0;
        let mut problems = Vec::new();
        for (path, text) in texts.chain([("POTPIE.md", ROUTING)]) {
            for line in commands(text) {
                taught += 1;
                problems.extend(problem(&line).map(|what| format!("{path}: {what}")));
            }
        }
        assert!(taught > 100, "{taught}");
        assert_eq!(problems, [""; 0]);
        for wrong in ["potpie grpah read", "potpie --json graph read --nope"] {
            assert!(problem(wrong).is_some(), "{wrong}");
        }
    }

    #[test]
    fn an_install_keeps_what_the_user_wrote_and_a_removal_leaves_only_that() {
        let (home, folder) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let target = target(home.path(), folder.path());
        let notes = target.instructions.clone().unwrap();
        std::fs::write(&notes, "# Mine\n").unwrap();

        let done = install(&target, None, false).unwrap();
        assert_eq!(done["changed"].as_array().unwrap().len(), catalog().len());
        assert_eq!(done["metadata"]["support_files"], json!(["CLAUDE.md"]));
        let text = std::fs::read_to_string(&notes).unwrap();
        assert!(text.starts_with("# Mine\n\n<!-- "), "{text}");
        let again = install(&target, None, false).unwrap();
        assert_eq!(again["changed"], json!([]));
        assert!(again["metadata"].get("support_files").is_none());

        // An edited skill survives a sweep, and only its name replaces it.
        let edited = target.file("potpie-cli");
        std::fs::write(&edited, "mine").unwrap();
        for update in [false, true] {
            let kept = install(&target, None, update).unwrap();
            assert_eq!(
                kept["metadata"]["preserved_user_edits"],
                json!(["potpie-cli"])
            );
        }
        assert_eq!(state(&target).drifted, ["potpie-cli"]);
        install(&target, Some("potpie-cli"), false).unwrap();
        assert!(target.is_intact("potpie-cli"));

        // A skill that was removed by name stays away until it is named again.
        remove(&target, Some("potpie-cli")).unwrap();
        assert_eq!(install(&target, None, false).unwrap()["changed"], json!([]));
        assert_eq!(state(&target).disabled, ["potpie-cli"]);

        remove(&target, None).unwrap();
        assert_eq!(std::fs::read_to_string(&notes).unwrap(), "# Mine\n");
        assert!(!folder.path().join(".claude").exists());
        assert!(remove(&target, Some("nope")).is_err());
    }

    /// CLI-8: a file belongs to the user unless an install wrote what is in it.
    #[test]
    fn a_file_that_no_install_wrote_is_kept() {
        let (home, folder) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let target = target(home.path(), folder.path());
        let read = |path: &Path| std::fs::read_to_string(path).unwrap();
        let reference = target.skills.join("potpie-graph/references/protocols.md");
        write(&target.file("potpie-cli"), "mine").unwrap();
        write(&reference, "mine too").unwrap();
        let done = install(&target, None, false).unwrap();
        assert_eq!(
            done["metadata"]["preserved_user_edits"],
            json!(["potpie-cli", "potpie-graph"])
        );
        assert_eq!(read(&target.file("potpie-cli")), "mine");
        assert_eq!(read(&reference), "mine too");

        for id in ["potpie-cli", "potpie-graph"] {
            install(&target, Some(id), false).unwrap();
        }
        let note = target.skills.join("potpie-cli/note.txt");
        write(&note, "a note").unwrap();
        write(&reference, "mine again").unwrap();
        let removed = remove(&target, None).unwrap();
        assert_eq!(
            removed["removed"].as_array().unwrap().len(),
            catalog().len()
        );
        let kept = ["potpie-cli", "potpie-graph"].map(|id| target.skills.join(id));
        assert_eq!(removed["metadata"]["kept_user_files"], json!(kept));
        assert_eq!(
            (read(&note), read(&reference)),
            ("a note".into(), "mine again".into())
        );
        assert!(!target.is_installed("potpie-graph"));
        assert!(!target.skills.join("potpie-graph/agents").exists());
        assert!(!target.skills.join("potpie-debug-memory").exists());

        // An edited skill stays where it is, and says so.
        let edited = target.file("potpie-debug-memory");
        install(&target, Some("potpie-debug-memory"), false).unwrap();
        std::fs::write(&edited, "mine").unwrap();
        let refused = remove(&target, Some("potpie-debug-memory")).unwrap();
        assert_eq!(refused["removed"], json!([]));
        assert_eq!(read(&edited), "mine");
    }

    #[test]
    fn the_records_of_old_releases_move_to_the_manifest() {
        let (home, folder) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let target = target(home.path(), folder.path());
        let [versions, _, disabled] = target.old_files();
        std::fs::write(&versions, r#"{"potpie-graph": "7"}"#).unwrap();
        std::fs::write(&disabled, r#"{"potpie-cli": true}"#).unwrap();
        assert_eq!(state(&target).disabled, ["potpie-cli"]);
        install(&target, Some("potpie-graph"), false).unwrap();
        assert!(!versions.exists() && !disabled.exists());
        assert!(target.records()["potpie-cli"].disabled);
    }

    #[test]
    fn a_note_with_an_old_mark_is_replaced() {
        let old = "a\n<!-- context-engine-start -->x<!-- context-engine-end -->\nb\n";
        let new = with_note(old);
        assert_eq!(new, format!("a\n{}\nb\n", ROUTING.trim()));
        assert_eq!(with_note(&new), new);
        assert_eq!(slug("my  repo!"), "my-repo");
        assert_eq!(slug("--"), "project");
    }
}
