"""Post-setup GitHub login prompt."""

from __future__ import annotations

import pytest
import typer

from potpie.cli.commands import _common
from potpie.cli.ui import setup_ux
from tests._auth_fakes import InMemoryCredentialStore


@pytest.fixture(autouse=True)
def _reset_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(_common._state, "store", None)


def test_maybe_prompt_github_login_runs_github_when_confirmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(setup_ux, "is_interactive_tty", lambda: True)
    _common.set_store(InMemoryCredentialStore())
    calls: list[str] = []

    monkeypatch.setattr(
        "typer.confirm",
        lambda *_a, **_k: True,
    )
    monkeypatch.setattr(
        setup_ux,
        "_ask_agents",
        lambda *_a, **_k: [],
    )
    monkeypatch.setattr(
        "potpie.cli.auth.github_commands.github_login_impl",
        lambda: calls.append("github"),
    )

    monkeypatch.setattr(setup_ux, "_print_setup_finished", lambda **_k: None)
    setup_ux.maybe_prompt_github_login(repo=None)

    assert calls == ["github"]


@pytest.mark.parametrize(
    "interrupt",
    [typer.Exit(code=130), KeyboardInterrupt()],
)
def test_ctrl_c_during_github_login_skips_github_and_finishes_setup(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    interrupt: BaseException,
) -> None:
    monkeypatch.setattr(setup_ux, "is_interactive_tty", lambda: True)
    _common.set_store(InMemoryCredentialStore())
    finished: list[bool] = []

    monkeypatch.setattr("typer.confirm", lambda *_a, **_k: True)

    def _login() -> None:
        raise interrupt

    monkeypatch.setattr("potpie.cli.auth.github_commands.github_login_impl", _login)
    monkeypatch.setattr(
        setup_ux, "_print_setup_finished", lambda **_k: finished.append(True)
    )

    setup_ux.maybe_prompt_github_login(repo=None)

    assert finished == [True]
    assert "GitHub skipped. Connect later: potpie github login" in (
        capsys.readouterr().out
    )


def test_declining_github_says_how_to_connect_later(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(setup_ux, "is_interactive_tty", lambda: True)
    _common.set_store(InMemoryCredentialStore())
    monkeypatch.setattr("typer.confirm", lambda *_a, **_k: False)
    monkeypatch.setattr(
        "potpie.cli.auth.github_commands.github_login_impl",
        lambda: pytest.fail("declined GitHub must not start a login"),
    )
    monkeypatch.setattr(setup_ux, "_print_setup_finished", lambda **_k: None)

    setup_ux.maybe_prompt_github_login(repo=None)

    assert "Connect later: potpie github login" in capsys.readouterr().out


def test_github_question_goes_to_the_setup_stream_not_redirected_stdout(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(setup_ux, "is_interactive_tty", lambda: True)
    _common.set_store(InMemoryCredentialStore())
    monkeypatch.setattr("typer._click.termui.visible_prompt_func", lambda _p: "n")
    monkeypatch.setattr(setup_ux, "_print_setup_finished", lambda **_k: None)

    setup_ux.maybe_prompt_github_login(repo=None)

    captured = capsys.readouterr()
    assert "Connect GitHub" in captured.err
    assert "Connect GitHub" not in captured.out


def test_ctrl_c_at_the_github_question_skips_github_and_finishes_setup(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(setup_ux, "is_interactive_tty", lambda: True)
    _common.set_store(InMemoryCredentialStore())
    finished: list[bool] = []

    def _interrupt(_prompt: str) -> str:
        raise KeyboardInterrupt

    # The real typer.confirm turns Ctrl-C into typer.Abort, not click.Abort.
    monkeypatch.setattr("typer._click.termui.visible_prompt_func", _interrupt)
    monkeypatch.setattr(
        setup_ux, "_print_setup_finished", lambda **_k: finished.append(True)
    )

    setup_ux.maybe_prompt_github_login(repo=None)

    assert finished == [True]
    assert "GitHub skipped" in capsys.readouterr().out


def test_maybe_prompt_github_login_skips_when_already_authenticated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(setup_ux, "is_interactive_tty", lambda: True)
    store = InMemoryCredentialStore()
    store.write_provider_credentials(
        "github",
        {
            "access_token": "stored-token",
            "account": {"login": "octocat", "email": "octo@example.com"},
        },
    )
    _common.set_store(store)
    messages: list[str] = []

    monkeypatch.setattr(
        "potpie.cli.ui.output.print_plain_line",
        lambda message, **_kwargs: messages.append(message),
    )
    monkeypatch.setattr(
        "typer.confirm",
        lambda *_a, **_k: pytest.fail("GitHub prompt should be skipped"),
    )
    monkeypatch.setattr(
        setup_ux,
        "_ask_agents",
        lambda *_a, **_k: [],
    )
    monkeypatch.setattr(
        "potpie.cli.auth.github_commands.github_login_impl",
        lambda: pytest.fail("GitHub login should be skipped"),
    )

    monkeypatch.setattr(setup_ux, "_print_setup_finished", lambda **_k: None)
    setup_ux.maybe_prompt_github_login(repo=None)

    assert messages == ["✓ GitHub connected as octocat"]


def test_maybe_prompt_github_login_prompts_when_status_check_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(setup_ux, "is_interactive_tty", lambda: True)
    calls: list[str] = []

    def _fail_status() -> dict[str, object]:
        raise RuntimeError("credential store unavailable")

    monkeypatch.setattr(setup_ux, "_github_status", _fail_status)
    monkeypatch.setattr(
        "typer.confirm",
        lambda *_a, **_k: True,
    )
    monkeypatch.setattr(
        setup_ux,
        "_ask_agents",
        lambda *_a, **_k: [],
    )
    monkeypatch.setattr(
        "potpie.cli.auth.github_commands.github_login_impl",
        lambda: calls.append("github"),
    )

    monkeypatch.setattr(setup_ux, "_print_setup_finished", lambda **_k: None)
    setup_ux.maybe_prompt_github_login(repo=None)

    assert calls == ["github"]


def test_maybe_prompt_github_login_skips_when_not_tty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(setup_ux, "is_interactive_tty", lambda: False)
    called = False

    def _boom() -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(
        "potpie.cli.auth.github_commands.github_login_impl",
        _boom,
    )
    setup_ux.maybe_prompt_github_login()
    assert called is False
