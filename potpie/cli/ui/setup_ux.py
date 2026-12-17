"""Setup wizard UI for the root-owned setup service flow."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import click

from potpie.cli.commands._common import get_store
from potpie.cli.telemetry.onboarding_events import (
    agent_skills_failure_kind,
    capture_agent_skills_install_outcome,
    capture_agent_skills_selection_outcome,
    capture_github_prompt_outcome,
    capture_github_prompt_shown,
    capture_project_binding_event,
    capture_wizard_event,
    elapsed_ms,
    now_ms,
    onboarding_entrypoint,
)
from potpie.cli.ui.setup_wizard_ui import (
    SetupWizardUI,
    StepStatus,
    is_interactive_tty,
    live_ui_enabled,
)
from potpie_context_engine.core.lifecycle import SetupPlan, SetupReport
from potpie.setup.contracts import (
    NoOpSetupObserver,
    SetupObserver,
    SetupOrchestrator,
)

# Real orchestrator step_id -> (running label, done label). See
# application/services/setup_orchestrator.py for the canonical step list.
STEP_LABELS: dict[str, tuple[str, str]] = {
    "config": ("Creating config files…", "Config files ready"),
    "installer": ("Installing CLI / service…", "CLI ready"),
    "embeddings.model": (
        "Setting up search model…",
        # Neutral, because the detail says the outcome: ready on a device, or
        # the built-in embedder with the extra to install.
        "Search model",
    ),
    "backend.provision": ("Provisioning graph backend…", "Backend ready"),
    "pot.init": ("Initializing control plane…", "Control plane ready"),
    "state_store.provision": ("Preparing state store…", "State store ready"),
    "migrator.migrate": ("Running migrations…", "Migrations applied"),
    "pot.default": ("Creating default pot…", "Default pot created"),
    "daemon": ("Starting daemon…", "Daemon ready"),
    "auth": ("Initializing local auth…", "Local auth ready"),
    "source": ("Registering repo…", "Repo registered"),
    "skills": ("Installing agent skills…", "Skills installed"),
    "scan": ("Scanning repository…", "Repository scanned"),
}

# Rows that get the animated "chomp" glyph while running.
CHOMP_STEPS = frozenset(
    {"embeddings.model", "backend.provision", "state_store.provision", "daemon", "scan"}
)

# Lifecycle StepResult.state -> wizard ChecklistStep status. A soft
# not_implemented step is informational (warn), not a failure.
STATE_MAP: dict[str, StepStatus] = {
    "done": "done",
    "skipped": "skipped",
    "failed": "failed",
    "planned": "pending",
    "not_implemented": "warn",
}

# Synthetic per-row dwell so the (already-complete) run reads as live.
_MIN_DWELL_S = 0.18

# Soft steps that are hidden when they only report no-op / stub outcomes.
_UI_HIDE_WHEN: dict[str, frozenset[str]] = {
    "auth": frozenset({"done", "failed", "not_implemented", "skipped"}),
    "source": frozenset({"skipped"}),
    "state_store.provision": frozenset({"skipped"}),
}


def _visible_in_checklist(step: Any) -> bool:
    hidden = _UI_HIDE_WHEN.get(step.step)
    if hidden is None:
        return True
    return step.state not in hidden


def rich_enabled(*, as_json: bool) -> bool:
    """True when setup may use repainting Rich Live regions."""
    return live_ui_enabled(as_json=as_json)


def interactive_onboarding_enabled(*, as_json: bool) -> bool:
    """True when setup can ask post-run onboarding prompts."""
    if as_json:
        return False
    return is_interactive_tty()


class _CompositeSetupObserver:
    def __init__(self, *observers: SetupObserver | None) -> None:
        self._observers = tuple(
            observer for observer in observers if observer is not None
        )

    def step_started(self, *, step: str, hard: bool) -> None:
        for observer in self._observers:
            try:
                observer.step_started(step=step, hard=hard)
            except Exception:  # noqa: BLE001 - one observer must not block another.
                continue

    def step_completed(self, *, result: Any, duration_ms: int) -> None:
        for observer in self._observers:
            try:
                observer.step_completed(result=result, duration_ms=duration_ms)
            except Exception:  # noqa: BLE001 - one observer must not block another.
                continue


class _PlainSetupObserver:
    def __init__(self, planned_steps: list[Any], *, agent: str) -> None:
        self._visible_steps = {step.step for step in planned_steps}
        self._agent = agent

    def step_started(self, *, step: str, hard: bool) -> None:
        del hard
        if step not in self._visible_steps:
            return
        running, _done = _step_labels(step, agent=self._agent)
        click.echo(f"› {running}", err=True)

    def step_completed(self, *, result: Any, duration_ms: int) -> None:
        del duration_ms
        if result.step not in self._visible_steps:
            return
        _running, done = _step_labels(result.step, agent=self._agent)
        mark = {
            "done": "✓",
            "skipped": "–",
            "failed": "✗",
            "not_implemented": "!",
        }.get(result.state, "!")
        line = f"{mark} {done}"
        if result.detail:
            line = f"{line} {result.detail}"
        click.echo(line, err=True)


def run_setup_live(
    setup: SetupOrchestrator,
    plan: SetupPlan,
    *,
    repo: Path,
    agent: str,
    scan: bool,
    use_rich: bool,
    config_home: Path | None = None,
    pot_name: str | None = None,
    observer: SetupObserver | None = None,
    defer_embeddings: bool = False,
) -> SetupReport:
    """Run setup behind one spinner, then print only the outcomes.

    The individual steps (config, backend, control plane, daemon) are
    diagnostics: they appear only when a hard step fails.
    """
    del agent, scan, use_rich, config_home, pot_name
    from potpie.cli.ui.setup_wizard_ui import stderr_console

    started_ms = now_ms()
    capture_wizard_event("cli_onboarding_wizard_shown")
    console = stderr_console()
    console.print(f"[bold]Potpie setup[/bold] · {_display_path(repo)}")
    if _telemetry_enabled():
        console.print(
            "[dim]Usage and crash reporting is on. "
            "Turn off: potpie telemetry disable[/dim]"
        )
    setup.set_observer(observer or NoOpSetupObserver())
    with console.status("Setting up Potpie…"):
        report = (
            setup.run(plan, defer_embeddings=True)
            if defer_embeddings
            else setup.run(plan)
        )

    failed_step_id = _first_hard_failed_step(report)
    if failed_step_id is not None:
        failed = next(step for step in report.steps if step.step == failed_step_id)
        _running, label = _step_labels(failed_step_id, agent=plan.agent)
        console.print(f"[red]✗ {label} failed[/red]")
        if failed.detail:
            console.print(f"  {failed.detail}", markup=False)
        console.print("Run with verbose logs: potpie -v setup")
        capture_wizard_event(
            "cli_onboarding_wizard_failed_view_shown",
            duration_ms=elapsed_ms(started_ms),
            failed_step=failed_step_id,
        )
        return report

    for line in _setup_outcome_lines(report, repo=repo):
        console.print(line, markup=False)
    capture_wizard_event(
        "cli_onboarding_wizard_completed",
        duration_ms=elapsed_ms(started_ms),
    )
    return report


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return f"~/{resolved.relative_to(Path.home())}"
    except ValueError:
        return str(resolved)


def _telemetry_enabled() -> bool:
    from potpie.cli.telemetry import settings

    try:
        return settings.load_telemetry_status().telemetry == "enabled"
    except Exception:  # noqa: BLE001 - a notice must not fail setup.
        return False


def _setup_outcome_lines(report: Any, *, repo: Path) -> list[str]:
    """Verified outcomes only, in the user's words."""
    steps = {step.step: step for step in report.steps}
    lines = ["✓ Potpie is running locally"]
    pot = report.plan.pot
    source = steps.get("source")
    name = repo.resolve().name
    if source is not None and source.state == "done":
        lines.append(f"✓ Added {name} to the {pot} pot")
    elif source is not None and (source.metadata or {}).get("already_registered"):
        lines.append(f"✓ {name} is in the {pot} pot")
    elif source is not None and source.state == "failed":
        lines.append(f"! Could not add {name} to the {pot} pot: {source.detail}")
    skills = steps.get("skills")
    if skills is not None and skills.state == "done":
        lines.append(f"✓ Installed skills for {_agent_label(report.plan.agent)}")
    return lines


def run_setup_plain(
    setup: SetupOrchestrator,
    plan: SetupPlan,
    *,
    repo: Path,
    agent: str,
    scan: bool,
    observer: SetupObserver | None = None,
    defer_embeddings: bool = False,
) -> SetupReport:
    """Run setup with deterministic streaming lines for non-live terminals."""
    preview = setup.preview(plan)
    visible_steps = [
        step
        for step in preview.steps
        if _visible_in_preview(step)
        and not (defer_embeddings and step.step == "embeddings.model")
    ]
    click.echo("Potpie Setup", err=True)
    click.echo("Setting up local onboarding for this repo.", err=True)
    extras = f"repo={repo.resolve()} agent={agent}"
    if scan:
        extras += " scan=on"
    click.echo(extras, err=True)
    click.echo("", err=True)
    setup.set_observer(
        _CompositeSetupObserver(
            _PlainSetupObserver(visible_steps, agent=agent),
            observer,
        )
    )
    if defer_embeddings:
        return setup.run(plan, defer_embeddings=True)
    return setup.run(plan)


def render_setup_report(
    report: Any,
    *,
    repo: Path,
    agent: str,
    scan: bool,
    use_rich: bool,
    config_home: Path | None = None,
    pot_name: str | None = None,
) -> None:
    """Replay a completed ``SetupReport`` through the animated checklist."""
    started_ms = now_ms()
    capture_wizard_event("cli_onboarding_wizard_shown")
    wizard = SetupWizardUI(use_rich=use_rich)
    visible_steps = [step for step in report.steps if _visible_in_checklist(step)]
    for step in visible_steps:
        running, done = _step_labels(step.step, agent=agent)
        wizard.add_step(
            step.step, running, chomp=step.step in CHOMP_STEPS, done_label=done
        )

    wizard.run_intro(repo=repo, agent=agent, scan=scan)

    failed_step_id: str | None = None
    with wizard.live():
        for step in visible_steps:
            with wizard.run_step(step.step):
                if use_rich:
                    time.sleep(_MIN_DWELL_S)
                row = wizard.get(step.step)
                row.status = STATE_MAP.get(step.state, "warn")
                if step.detail:
                    row.detail = step.detail
            if step.state == "failed" and step.hard and failed_step_id is None:
                failed_step_id = step.step
                break

    if failed_step_id is not None:
        wizard.print_failed(step_id=failed_step_id)
        capture_wizard_event(
            "cli_onboarding_wizard_failed_view_shown",
            duration_ms=elapsed_ms(started_ms),
            failed_step=failed_step_id,
        )
        return

    _print_complete_summary(
        wizard,
        report,
        config_home=config_home,
        pot_name=pot_name,
        started_ms=started_ms,
    )


def _visible_in_preview(step: Any) -> bool:
    if step.step == "auth":
        return False
    if step.step == "source" and step.skip_reason:
        return False
    if step.step == "state_store.provision" and step.skip_reason:
        return False
    return True


def _first_hard_failed_step(report: Any) -> str | None:
    for step in report.steps:
        if step.hard and not step.ok:
            return step.step
    return None


def _print_complete_summary(
    wizard: SetupWizardUI,
    report: Any,
    *,
    config_home: Path | None,
    pot_name: str | None,
    started_ms: int,
) -> None:
    setup_path = str(config_home / "config.json") if config_home else ""
    data_path = str(config_home) if config_home else ""
    wizard.print_complete_summary(
        setup_path=setup_path,
        data_path=data_path,
        pot_name=None
        if report.plan.defer_default_pot
        else (pot_name or report.plan.pot),
        already_setup=False,
    )
    capture_wizard_event(
        "cli_onboarding_wizard_completed",
        duration_ms=elapsed_ms(started_ms),
    )


def _step_labels(step_id: str, *, agent: str) -> tuple[str, str]:
    running, done = STEP_LABELS.get(step_id, (step_id, step_id))
    if step_id == "skills":
        running = f"Installing agent skills ({agent})…"
    return running, done


# Agent harnesses supported by ``install_agent_bundle`` (repo-local templates);
# ``default`` is the plain AGENTS.md bundle, an alias of codex's layout.
POST_SETUP_AGENT_OPTIONS: tuple[tuple[str, str], ...] = (
    ("claude", "Claude"),
    ("cursor", "Cursor"),
    ("opencode", "OpenCode"),
    ("codex", "Codex"),
    ("default", "AGENTS.md (OpenAI / generic)"),
)
POST_SETUP_AGENT_ORDER: tuple[str, ...] = tuple(
    option_id for option_id, _ in POST_SETUP_AGENT_OPTIONS
)


def install_agents_to_repo(repo: Path, agents: list[str]) -> list[tuple[str, Any]]:
    """Copy packaged skill bundles into *repo* for each harness id."""
    from potpie.skills.harnesses import AGENT_TYPES
    from potpie.skills.installer import install_agent_bundle

    results: list[tuple[str, Any]] = []
    for agent in agents:
        key = agent.strip().lower()
        if key not in AGENT_TYPES:
            continue
        results.append((key, install_agent_bundle(repo, agent=key)))
    return results


def install_agents_globally(agents: list[str]) -> list[tuple[str, Any]]:
    """Install packaged skill bundles into each harness's global skill location."""
    from potpie.cli.commands._common import get_skill_service
    from potpie.skills.harnesses import AGENT_TYPES

    skills = get_skill_service()
    results: list[tuple[str, Any]] = []
    for agent in agents:
        key = agent.strip().lower()
        if key not in AGENT_TYPES or key == "default":
            continue
        results.append((key, skills.install(agent=key, scope="global")))
    return results


def _agent_label(agent: str) -> str:
    labels = dict(POST_SETUP_AGENT_OPTIONS)
    key = agent.strip().lower()
    if key in labels:
        return labels[key]
    return key.replace("_", " ").title()


def _install_agents_globally_with_progress(agents: list[str]) -> list[str]:
    """Install skills for each agent; return the agents that now have them."""
    done: list[str] = []
    for agent in agents:
        started_ms = now_ms()
        try:
            result = install_agents_globally([agent])
        except (KeyboardInterrupt, EOFError):
            capture_agent_skills_install_outcome(
                agent=agent,
                entrypoint="post_setup_agent_skills",
                scope="global",
                outcome="cancelled",
                duration_ms=elapsed_ms(started_ms),
            )
            raise
        except Exception as exc:  # noqa: BLE001
            capture_agent_skills_install_outcome(
                agent=agent,
                entrypoint="post_setup_agent_skills",
                scope="global",
                outcome="failed",
                duration_ms=elapsed_ms(started_ms),
                failure_kind=agent_skills_failure_kind(exc),
            )
            raise
        capture_agent_skills_install_outcome(
            agent=agent,
            entrypoint="post_setup_agent_skills",
            scope="global",
            outcome="installed" if _result_changed(result) else "already_installed",
            duration_ms=elapsed_ms(started_ms),
        )
        done.append(agent)
    return done


def _result_changed(result: list[tuple[str, Any]]) -> bool:
    return any(bool(getattr(item, "changed", ())) for _, item in result)


def _format_agent_list(labels: list[str], *, conjunction: str = "and") -> str:
    if len(labels) <= 1:
        return labels[0] if labels else ""
    if len(labels) == 2:
        return f"{labels[0]} {conjunction} {labels[1]}"
    return f"{', '.join(labels[:-1])}, {conjunction} {labels[-1]}"


def _agent_usage_hint(agent_ids: list[str]) -> str | None:
    if not agent_ids:
        return None
    labels = [_agent_label(agent_id) for agent_id in agent_ids]
    return f"Open {_format_agent_list(labels)} — Potpie skills are ready to use."


def _globally_installed_harnesses() -> list[str]:
    """Harnesses that already have Potpie skills on disk (any prior setup run)."""
    from potpie.cli.commands._common import get_skill_service

    skills = get_skill_service()
    installed: list[str] = []
    for agent in POST_SETUP_AGENT_ORDER:
        if agent == "default":
            continue
        try:
            status = skills.status(agent=agent, scope="global")
        except ValueError:
            continue
        if status.installed:
            installed.append(agent)
    return installed


def _skippable(exc: BaseException) -> bool:
    """Ctrl-C, end of input, or a login command's own cancel (exit 130)."""
    import typer

    # typer.Abort is Typer's own class, not a click.Abort subclass.
    if isinstance(exc, (KeyboardInterrupt, EOFError, click.Abort, typer.Abort)):
        return True
    return isinstance(exc, typer.Exit) and getattr(exc, "exit_code", None) == 130


def _try_login(handler) -> None:
    """Run a login handler; a failed login leaves setup running."""
    import typer

    try:
        handler()
    except typer.Exit as exc:
        if getattr(exc, "exit_code", None) == 130:
            raise


def _github_status() -> dict[str, Any]:
    return get_store().get_integration_status("github")


def _github_already_authenticated() -> bool:
    try:
        status = _github_status()
    except Exception:  # noqa: BLE001
        return False
    if not bool(status.get("authenticated")):
        return False
    login = str(status.get("login") or "").strip()
    suffix = f" as {login}" if login else ""
    from potpie.cli.ui.output import print_plain_line

    print_plain_line(f"✓ GitHub connected{suffix}", as_json=False, markup=False)
    return True


# Signs that a coding agent is installed: an executable on PATH, or its
# configuration directory under the harness home.
_AGENT_MARKERS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "claude": (("claude",), (".claude",)),
    "cursor": (("cursor", "cursor-agent"), (".cursor",)),
    "opencode": (("opencode",), (".config/opencode",)),
    "codex": (("codex",), (".codex",)),
}


def installed_agents() -> list[str]:
    """Coding agents found on this machine, in picker order."""
    import shutil

    from potpie.skills.harness_home import harness_home

    home = harness_home()
    found: list[str] = []
    for agent in POST_SETUP_AGENT_ORDER:
        markers = _AGENT_MARKERS.get(agent)
        if markers is None:
            continue
        executables, config_dirs = markers
        if any(shutil.which(name) for name in executables) or any(
            (home / path).exists() for path in config_dirs
        ):
            found.append(agent)
    return found


def _ask_agents(agents: list[str]) -> list[str]:
    """Questionary checkbox with every detected agent ticked.

    ``unsafe_ask`` raises ``KeyboardInterrupt`` instead of returning ``None``,
    so the caller decides what Ctrl-C means.
    """
    import sys

    import questionary
    from prompt_toolkit.output import create_output

    from potpie.cli.ui.brand import LOGO_COLOR
    from potpie.cli.ui.setup_wizard_ui import _setup_console_uses_stderr

    style = questionary.Style(
        [
            ("qmark", f"fg:{LOGO_COLOR} bold"),
            ("question", "bold"),
            ("pointer", f"fg:{LOGO_COLOR} bold"),
            ("highlighted", f"fg:{LOGO_COLOR}"),
            ("selected", f"fg:{LOGO_COLOR}"),
            ("instruction", "fg:#808080"),
        ]
    )
    return questionary.checkbox(
        "Install Potpie skills for all projects?",
        choices=[
            questionary.Choice(_agent_label(agent), value=agent, checked=True)
            for agent in agents
        ],
        instruction="↑/↓ Move · Space Toggle · Enter Continue",
        qmark="?",
        style=style,
        # The next line names the agents that got skills; no "done (N selections)".
        erase_when_done=True,
        # Same stream as the rest of setup, so `potpie setup > log` still shows it.
        output=create_output(
            stdout=sys.stderr if _setup_console_uses_stderr() else sys.stdout
        ),
    ).unsafe_ask()


def _maybe_prompt_agent_skills(*, setup_agent: str) -> list[str]:
    """Ask which detected agents get skills; return the agents that got them."""
    import typer

    from potpie.cli.ui.output import print_plain_line

    del setup_agent
    started_ms = now_ms()
    detected = installed_agents()
    selected: list[str] = []
    if detected:
        try:
            selected = list(_ask_agents(detected) or [])
        except (KeyboardInterrupt, EOFError):
            capture_agent_skills_selection_outcome(
                selection_outcome="cancelled",
                selected_agents=(),
                duration_ms=elapsed_ms(started_ms),
            )
            raise typer.Exit(code=130) from None

    agents = [agent for agent in detected if agent in frozenset(selected)]
    capture_agent_skills_selection_outcome(
        selection_outcome="selected" if agents else "skipped",
        selected_agents=tuple(agents),
        duration_ms=elapsed_ms(started_ms),
    )
    if not agents:
        print_plain_line(
            # Ticking nothing leaves skills from an earlier run in place.
            ("Skipped installing skills." if detected else "No coding agent found.")
            + " Add skills later: "
            "potpie skills install --agent <claude|codex|cursor|opencode>",
            as_json=False,
            markup=False,
        )
        return []
    done = _install_agents_globally_with_progress(agents)
    labels = [_agent_label(agent) for agent in done]
    print_plain_line(
        f"✓ Installed skills for {_format_agent_list(labels)}",
        as_json=False,
        markup=False,
    )
    return done


def _maybe_prompt_github() -> None:
    """Optional GitHub login; Ctrl-C at the question or while waiting skips it."""
    import typer

    from potpie.cli.auth.github_commands import github_login_impl
    from potpie.cli.ui.output import print_plain_line

    if _github_already_authenticated():
        capture_github_prompt_outcome("skipped", duration_ms=0)
        return
    started_ms = now_ms()
    capture_github_prompt_shown(default_answer=False)
    try:
        from potpie.cli.ui.setup_wizard_ui import _setup_console_uses_stderr

        # Same stream as the picker, so `potpie setup > log` still shows it.
        confirmed = typer.confirm(
            "Connect GitHub to access private repos?",
            default=False,
            err=_setup_console_uses_stderr(),
        )
        capture_github_prompt_outcome(
            "accepted" if confirmed else "declined",
            duration_ms=elapsed_ms(started_ms),
        )
        if not confirmed:
            print_plain_line(
                "GitHub skipped. Connect later: potpie github login",
                as_json=False,
                markup=False,
            )
            return
        print_plain_line("Ctrl+C skips GitHub.", as_json=False, markup=False)
        with onboarding_entrypoint("post_setup_github_prompt"):
            _try_login(github_login_impl)
    except BaseException as exc:
        if not _skippable(exc):
            raise
        capture_github_prompt_outcome("aborted", duration_ms=elapsed_ms(started_ms))
        # Ctrl-C can land after the login saved credentials; say so, not "skipped".
        if _github_already_authenticated():
            return
        print_plain_line(
            "GitHub skipped. Connect later: potpie github login",
            as_json=False,
            markup=False,
        )


class BackgroundEmbeddings:
    """Prepare the embedding model on a worker thread while the user answers.

    The worker only records its result; the main thread does all printing,
    so nothing writes to the terminal while a question is on screen.
    """

    def __init__(
        self,
        setup: SetupOrchestrator,
        plan: SetupPlan,
        *,
        observer: SetupObserver | None = None,
    ) -> None:
        import threading

        self.result: Any = None
        embedder = getattr(getattr(setup, "backend", None), "embedder", None)
        self._will_download = callable(getattr(embedder, "prepare", None))
        setup.set_observer(observer or NoOpSetupObserver())
        self._thread = threading.Thread(
            target=self._run,
            args=(setup, plan),
            name="potpie-embeddings",
            daemon=True,
        )

    def _run(self, setup: SetupOrchestrator, plan: SetupPlan) -> None:
        self.result = setup.prepare_embeddings(plan)

    def start(self) -> "BackgroundEmbeddings":
        """Start the download silently; the user hears about it only if
        setup ends up waiting for it."""
        import os

        # Library progress bars would draw over the prompts.
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        self._thread.start()
        return self

    def finish(self) -> None:
        """Block on a download still running once everything else is done.

        Only then does a progress bar appear; a finished download says
        nothing, and a failed one says that built-in search is in use.
        """
        if self._thread.is_alive():
            from rich.progress import (
                BarColumn,
                Progress,
                TextColumn,
                TimeElapsedColumn,
            )

            from potpie.cli.ui.setup_wizard_ui import stderr_console

            with Progress(
                TextColumn("Finishing search model download (~87 MB)"),
                BarColumn(),
                TimeElapsedColumn(),
                console=stderr_console(),
                transient=True,
            ) as progress:
                progress.add_task("download", total=None)
                self._thread.join()
        result = self.result
        if result is None or result.state == "done":
            return
        from potpie.cli.ui.output import print_plain_line

        if self._will_download:
            message = "! Model download failed. Using built-in search."
        elif result.state == "failed":
            # An explicitly requested model that cannot load says how to fix
            # it; the automatic fallback is "skipped" and stays quiet.
            message = f"! Search model unavailable: {result.detail}"
        else:
            return
        print_plain_line(message, as_json=False, markup=False)


def maybe_prompt_github_login(
    *,
    repo: Path | None = None,
    setup_agent: str = "claude",
    default_pot_name: str = "default",
    embeddings: BackgroundEmbeddings | None = None,
) -> None:
    """After the setup run: coding agents, then GitHub, then the next step.

    ``embeddings`` downloads while the user answers.
    """
    del default_pot_name
    if not is_interactive_tty():
        capture_github_prompt_outcome("skipped", duration_ms=0)
        if embeddings is not None:
            embeddings.start().finish()
        return

    if embeddings is not None:
        embeddings.start()

    if repo is not None:
        capture_project_binding_event(
            "cli_onboarding_project_binding_started",
            entrypoint="post_setup_first_pot",
            properties={"repo_provided": True, "agent": setup_agent},
        )
        _maybe_prompt_agent_skills(setup_agent=setup_agent)

    _maybe_prompt_github()

    if embeddings is not None:
        embeddings.finish()

    _print_setup_finished(repo=repo)


def _print_setup_finished(*, repo: Path | None) -> None:
    from potpie.cli.ui.output import print_plain_line

    agents = _globally_installed_harnesses()
    print_plain_line("", as_json=False, markup=False)
    if not agents:
        print_plain_line("Check your setup: potpie status", as_json=False, markup=False)
        return
    labels = _format_agent_list(
        [_agent_label(agent) for agent in agents], conjunction="or"
    )
    where = f" in {repo.resolve().name}" if repo is not None else ""
    for line in (
        f"Open {labels}{where} and ask:",
        "“Use Potpie to build a baseline for this repository.”",
    ):
        print_plain_line(line, as_json=False, markup=False)


__all__ = [
    "STEP_LABELS",
    "STATE_MAP",
    "CHOMP_STEPS",
    "rich_enabled",
    "interactive_onboarding_enabled",
    "run_setup_live",
    "run_setup_plain",
    "render_setup_report",
    "maybe_prompt_github_login",
    "BackgroundEmbeddings",
    "installed_agents",
    "install_agents_globally",
    "install_agents_to_repo",
    "POST_SETUP_AGENT_OPTIONS",
    "POST_SETUP_AGENT_ORDER",
]
