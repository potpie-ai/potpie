"""Write the commands and flags of the Python CLI to tests/contracts/cli_surface.json.

The Rust CLI must offer all of them (CLI-1 in spec/rust-port/interfaces.md).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from typer.main import get_command

TARGET = Path(__file__).parents[1] / "tests" / "contracts" / "cli_surface.json"


def commands(command: Any, path: tuple[str, ...]) -> Iterator[tuple[str, Any]]:
    """Every command that can run, by its full name."""
    children = getattr(command, "commands", None)
    if children is None or command.invoke_without_command:
        yield " ".join(path), command
    for name, child in sorted((children or {}).items()):
        yield from commands(child, (*path, name))


def flags(command: Any) -> dict[str, list[str]]:
    options = [one for one in command.params if one.param_type_name == "option"]
    return {
        "arguments": [
            one.name for one in command.params if one.param_type_name == "argument"
        ],
        "flags": sorted(
            name
            for option in options
            for name in (*option.opts, *option.secondary_opts)
            if name != "--help"
        ),
        "required": sorted(option.opts[0] for option in options if option.required),
    }


def surface() -> dict[str, dict[str, list[str]]]:
    from potpie.cli.app import app

    found = commands(get_command(app), ())
    return {name: flags(command) for name, command in found if name}


if __name__ == "__main__":
    TARGET.write_text(json.dumps(surface(), indent=1, sort_keys=True) + "\n")
