"""Interactive TTY prompts (arrow-key menus) for the host CLI."""

from __future__ import annotations

import sys

from rich.console import Console
from rich.text import Text

from potpie.cli.ui.brand import (
    LOGO_STYLE,
    UI_FOCUS_STYLE,
    UI_MUTED_STYLE,
)
from potpie.cli.ui.setup_wizard_ui import is_interactive_tty

_SUBTLE_SEPARATOR_CHAR = "─"


def _stderr_console() -> Console:
    return Console(stderr=True)


def _option_line(*, focused: bool, label: str, chosen: bool = False) -> Text:
    prefix = "> " if (focused or chosen) else "  "
    if chosen:
        style = LOGO_STYLE
    elif focused:
        style = UI_FOCUS_STYLE
    else:
        style = UI_MUTED_STYLE
    return Text.assemble((prefix, style), (label, style))


def _read_key() -> str:
    """Read one navigation key; unknown keys are ignored by callers."""
    if not sys.stdin.isatty():
        return "enter"

    if sys.platform == "win32":
        import msvcrt

        ch = msvcrt.getwch()
        if ch in ("\r", "\n"):
            return "enter"
        if ch == " ":
            return "space"
        if ch in ("x", "X"):
            return "toggle"
        if ch in ("y", "Y"):
            return "yes"
        if ch in ("n", "N"):
            return "no"
        if ch == "\x00" or ch == "\xe0":
            ch2 = msvcrt.getwch()
            if ch2 == "H":
                return "up"
            if ch2 == "P":
                return "down"
        if ch == "\x1b":
            return "ignore"
        return "ignore"

    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch1 = sys.stdin.read(1)
        if ch1 == "\x03":
            raise KeyboardInterrupt
        if ch1 in ("\r", "\n"):
            return "enter"
        if ch1 == " ":
            return "space"
        if ch1 in ("x", "X"):
            return "toggle"
        if ch1 in ("y", "Y"):
            return "yes"
        if ch1 in ("n", "N"):
            return "no"
        if ch1 == "\x1b":
            rest = sys.stdin.read(2)
            if rest == "[A":
                return "up"
            if rest == "[B":
                return "down"
            return "ignore"
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    return "ignore"


def _cursor_up_and_clear_lines(count: int) -> None:
    if count <= 0:
        return
    sys.stderr.write(f"\033[{count}A")
    for _ in range(count):
        sys.stderr.write("\033[2K")


def _draw_options(
    console: Console,
    *,
    selected: int,
    yes_label: str,
    no_label: str,
    repaint: bool,
    chosen_index: int | None = None,
) -> None:
    if repaint:
        _cursor_up_and_clear_lines(2)
    console.print(
        _option_line(
            focused=selected == 0 and chosen_index is None,
            label=yes_label,
            chosen=chosen_index == 0,
        )
    )
    console.print(
        _option_line(
            focused=selected == 1 and chosen_index is None,
            label=no_label,
            chosen=chosen_index == 1,
        )
    )


def prompt_yes_no(
    message: str,
    *,
    default: bool = True,
    yes_label: str = "Yes",
    no_label: str = "No",
) -> bool:
    """Arrow-key yes/no menu; focus is white, chosen row is green."""
    if not is_interactive_tty():
        import typer

        return typer.confirm(message, default=default)

    selected = 0 if default else 1
    console = _stderr_console()

    console.print()
    console.print(message)
    _draw_options(
        console,
        selected=selected,
        yes_label=yes_label,
        no_label=no_label,
        repaint=False,
    )

    try:
        sys.stderr.write("\033[?25l")
        while True:
            key = _read_key()
            if key == "up":
                selected = (selected - 1) % 2
                _draw_options(
                    console,
                    selected=selected,
                    yes_label=yes_label,
                    no_label=no_label,
                    repaint=True,
                )
            elif key == "down":
                selected = (selected + 1) % 2
                _draw_options(
                    console,
                    selected=selected,
                    yes_label=yes_label,
                    no_label=no_label,
                    repaint=True,
                )
            elif key == "yes":
                _draw_options(
                    console,
                    selected=0,
                    yes_label=yes_label,
                    no_label=no_label,
                    repaint=True,
                    chosen_index=0,
                )
                return True
            elif key == "no":
                _draw_options(
                    console,
                    selected=1,
                    yes_label=yes_label,
                    no_label=no_label,
                    repaint=True,
                    chosen_index=1,
                )
                return False
            elif key == "enter":
                _draw_options(
                    console,
                    selected=selected,
                    yes_label=yes_label,
                    no_label=no_label,
                    repaint=True,
                    chosen_index=selected,
                )
                return selected == 0
            elif key == "ignore":
                continue
    except KeyboardInterrupt:
        raise
    finally:
        sys.stderr.write("\033[?25h")
        console.print()


__all__ = [
    "prompt_yes_no",
]
