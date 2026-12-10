"""Tests for root help: first-run guidance + current auth command and cloud preview."""

from __future__ import annotations

import json
import re
import subprocess
import sys

import pytest
import typer
from typer.testing import CliRunner

from potpie.cli import main as host_cli

pytestmark = pytest.mark.unit

# Rich help on CI injects ANSI between glyphs (e.g. "╭─" + codes + " Legacy"),
# so assertions must run on a stripped view of the text.
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _root_help() -> str:
    result = CliRunner().invoke(
        host_cli.app,
        ["--help"],
        color=False,
        env={"NO_COLOR": "1", "TERM": "dumb"},
    )
    assert result.exit_code == 0, result.output
    return _strip_ansi(result.stdout)


def _panel_body(help_text: str, title: str) -> str:
    """Return the body of a Rich help panel titled ``title`` (until the next panel)."""
    pattern = rf"╭─\s*{re.escape(title)}\s*─+╮\n(.*?)(?=\n╭─|\Z)"
    match = re.search(pattern, help_text, flags=re.DOTALL)
    assert match is not None, f"panel {title!r} not found in:\n{help_text}"
    return match.group(1)


def test_root_help_includes_first_run_block() -> None:
    help_text = _root_help()

    assert "First run:" in help_text
    assert "potpie setup --repo . --agent <harness>" in help_text
    assert "potpie doctor" in help_text
    assert "potpie status" in help_text


def test_auth_is_current_and_cloud_is_outside_default_commands_panel() -> None:
    help_text = _root_help()
    commands = _panel_body(help_text, "Commands")

    assert re.search(r"^\s*│\s*auth\b", commands, flags=re.MULTILINE)
    assert re.search(r"^\s*│\s*cloud\b", commands, flags=re.MULTILINE) is None


def test_cloud_lives_in_coming_soon_panel() -> None:
    help_text = _root_help()
    coming_soon = _panel_body(help_text, "Coming soon")

    assert re.search(r"^\s*│\s*cloud\b", coming_soon, flags=re.MULTILINE)
    assert "in development" in coming_soon.lower()
    assert "not implemented" not in coming_soon.lower()


def test_coming_soon_panel_follows_commands() -> None:
    help_text = _root_help()

    commands_idx = help_text.index("╭─ Commands")
    coming_soon_idx = help_text.index("╭─ Coming soon")

    assert commands_idx < coming_soon_idx


def _root_command_names(app: typer.Typer) -> set[str]:
    commands = {
        str(command.name or command.callback.__name__.replace("_", "-"))
        for command in app.registered_commands
        if command.callback is not None
    }
    return commands | {str(group.name) for group in app.registered_groups}


@pytest.mark.parametrize(
    "names", [names for names, _attach in host_cli._COMMAND_SOURCES]
)
def test_a_command_source_attaches_exactly_the_commands_it_declares(
    names: tuple[str, ...],
) -> None:
    # ``run_cli`` picks the source to load from these names, so a command a
    # source adds without declaring would exist in ``--help`` and nowhere else.
    for name in names:
        assert _root_command_names(host_cli.build_app((name,))) == set(names)


def test_full_app_is_every_declared_command() -> None:
    declared = {name for names, _attach in host_cli._COMMAND_SOURCES for name in names}

    assert _root_command_names(host_cli.app) == declared


def test_one_command_loads_only_its_own_command_module() -> None:
    script = (
        "import json, sys\n"
        "from potpie.cli import main\n"
        "try:\n"
        "    main.run_cli(['code', '--help'])\n"
        "except BaseException:\n"
        "    pass\n"
        "print('\\n' + json.dumps(sorted(sys.modules)))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    loaded = set(json.loads(result.stdout.splitlines()[-1]))

    command_modules = {
        name.removeprefix("potpie.cli.commands.")
        for name in loaded
        if name.startswith("potpie.cli.commands.")
    }
    assert command_modules == {"_common", "code"}
    # The engine facade and the operation catalog cost more to import than
    # most commands take to run; a command that calls neither loads neither.
    assert "potpie_context_engine.context_engine" not in loaded
    assert "potpie.runtime.operations" not in loaded
