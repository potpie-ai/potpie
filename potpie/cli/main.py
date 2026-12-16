"""The ``potpie`` console entrypoint (see ``[project.scripts]``).

``resolve``, ``search`` and ``record`` against the running local daemon are
answered by :mod:`potpie.cli.fast_path`, which loads neither the command
framework nor the operation catalog. Every other invocation, and any of those
three the fast path declines, runs the Typer app in :mod:`potpie.cli.app`.

This module stays import-light so the fast path is reached first. The app's
names (``app``, ``build_app``, ``run_cli`` ...) are still read from here; they
load :mod:`potpie.cli.app` when first asked for.

    Run: ``potpie --help`` (or ``python -m potpie.cli.main --help``)
"""

from __future__ import annotations

import sys


def main() -> None:
    from potpie.cli.fast_path import try_run

    exit_code = try_run(sys.argv[1:])
    if exit_code is not None:
        raise SystemExit(exit_code)
    from potpie.cli.app import main as run_app

    run_app()


def run_cli(argv: list[str] | None = None) -> None:
    """Invoke the Typer app with the documented parse-error contract."""
    from potpie.cli.app import run_cli as run_app_cli

    run_app_cli(argv)


def __getattr__(name: str) -> object:
    if name.startswith("__"):
        # ``from potpie.cli.main import main``, which is what the installed
        # ``potpie`` script runs, probes ``__path__``. That is not a request
        # for the app.
        raise AttributeError(name)
    from potpie.cli import app as app_module

    return getattr(app_module, name)


if __name__ == "__main__":
    main()
