"""Layered settings: request, pot, env, global, default, and the CLI over them."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from potpie.cli import main as cli_main
from potpie.cli.commands import _common
from potpie.config import settings as settings_module
from potpie.config.local import LocalConfigService
from potpie.config.settings import (
    GLOBAL_AND_POT,
    Setting,
    SettingError,
    SettingsRegistry,
    SettingsResolver,
    float_between,
    switch_setting,
)
from potpie.pots.local_store import LocalPotStore

runner = CliRunner()


def _registry(*, with_real: bool = False) -> SettingsRegistry:
    registry = SettingsRegistry()
    for setting in settings_module.SETTINGS if with_real else ():
        registry.register(setting)
    registry.register(
        Setting(
            "demo.mode",
            "Example tri-state.",
            default="off",
            choices=("on", "off", "auto"),
            scopes=GLOBAL_AND_POT,
            env="POTPIE_DEMO_MODE",
        )
    )
    registry.register(switch_setting("demo.global_only", "Global switch."))
    registry.register(
        Setting(
            "demo.share", "A fraction.", default="0.33", validate=float_between(0, 1)
        )
    )
    return registry


class _Pots:
    def __init__(self, values: dict[str, dict[str, str]]) -> None:
        self.values = values

    def pot_settings(self, *, pot_id: str) -> dict[str, str]:
        return self.values.get(pot_id, {})


def _resolver(*, global_=None, pots=None, env=None) -> SettingsResolver:
    return SettingsResolver(
        config=dict(global_ or {}),
        pots=_Pots(pots or {}),
        registry=_registry(),
        environ=env or {},
    )


def test_each_layer_wins_over_the_ones_below_it() -> None:
    resolver = _resolver(
        global_={"demo.mode": "on"},
        pots={"p1": {"demo.mode": "auto"}},
        env={"POTPIE_DEMO_MODE": "off"},
    )

    assert resolver.resolve("demo.mode", pot_id="p1", request="on").source == "request"
    assert resolver.resolve("demo.mode", pot_id="p1").to_dict() == {
        "key": "demo.mode",
        "value": "auto",
        "source": "pot",
    }
    # Another pot has no value of its own, so the environment decides.
    other = resolver.resolve("demo.mode", pot_id="p2")
    assert (other.value, other.source) == ("off", "env")
    no_env = _resolver(global_={"demo.mode": "on"})
    assert no_env.resolve("demo.mode", pot_id="p2").source == "global"
    assert _resolver().resolve("demo.mode").to_dict()["source"] == "default"


def test_a_global_only_setting_ignores_a_pot_value() -> None:
    resolver = _resolver(
        global_={"demo.global_only": "true"},
        pots={"p1": {"demo.global_only": "off"}},
    )
    resolved = resolver.resolve("demo.global_only", pot_id="p1")
    assert (resolved.value, resolved.source) == ("on", "global")


def test_a_bad_stored_value_names_its_layer_instead_of_falling_through() -> None:
    resolver = _resolver(
        global_={"demo.mode": "on"}, pots={"p1": {"demo.mode": "sometimes"}}
    )
    with pytest.raises(SettingError, match=r"\[from the pot setting\]") as exc:
        resolver.resolve("demo.mode", pot_id="p1")
    assert "--pot" in exc.value.recommended_next_action

    with pytest.raises(SettingError, match="from 0 to 1"):
        _resolver(global_={"demo.share": "1.5"}).resolve("demo.share")


def test_a_registered_default_must_itself_be_valid() -> None:
    with pytest.raises(SettingError):
        SettingsRegistry().register(
            Setting("x", "bad default", default="maybe", choices=("on", "off"))
        )


@pytest.fixture
def home(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    monkeypatch.delenv("POTPIE_DEMO_MODE", raising=False)
    monkeypatch.setattr(settings_module, "SETTINGS", _registry(with_real=True))
    from potpie.cli.commands import bootstrap

    registry = settings_module.SETTINGS
    monkeypatch.setattr(bootstrap, "SETTINGS", registry)
    monkeypatch.setattr(
        bootstrap, "KNOWN_CONFIG_KEYS", bootstrap.KNOWN_CONFIG_KEYS + registry.keys()
    )
    from potpie.config import local as config_local

    monkeypatch.setattr(
        config_local,
        "KNOWN_CONFIG_KEYS",
        config_local.KNOWN_CONFIG_KEYS + registry.keys(),
    )
    monkeypatch.setattr(
        bootstrap, "get_config_service", lambda: LocalConfigService(home=tmp_path)
    )
    _common.set_json(True)
    yield tmp_path
    _common.set_json(False)


def _cli(*args: str, code: int = 0) -> dict:
    result = runner.invoke(cli_main.app, ["--json", "config", *args])
    assert result.exit_code == code, result.stdout
    return json.loads(result.stdout)


def test_cli_sets_explains_and_unsets_a_pot_value(home) -> None:
    store = LocalPotStore(home=home)
    pot_id = store.create(name="shop", use=True)["pot_id"]

    _cli("set", "demo.mode", "on")
    assert _cli("set", "demo.mode", "AUTO", "--pot", "shop")["pot_id"] == pot_id
    assert store.pot_settings(pot_id=pot_id) == {"demo.mode": "auto"}
    # The global file is untouched by a pot write.
    assert LocalConfigService(home=home).get("demo.mode") == "on"

    explained = _cli("explain", "demo.mode")
    assert (explained["value"], explained["source"]) == ("auto", "pot")
    assert explained["layers"]["global"] == "on"
    assert explained["layers"]["default"] == "off"

    assert _cli("list", "--pot", "shop")["pot"]["settings"] == {"demo.mode": "auto"}
    assert _cli("unset", "demo.mode", "--pot", "shop")["removed"] is True
    assert _cli("explain", "demo.mode")["source"] == "global"


def test_cli_refuses_a_pot_value_for_a_global_only_key_or_a_bad_value(home) -> None:
    LocalPotStore(home=home).create(name="shop", use=True)

    refused = _cli("set", "demo.global_only", "on", "--pot", "shop", code=1)
    assert "only be set globally" in refused["message"]
    bad = _cli("set", "demo.mode", "sometimes", "--pot", "shop", code=1)
    assert bad["detail"]["values"] == ["on", "off", "auto"]
    assert (
        LocalPotStore(home=home).pot_settings(
            pot_id=LocalPotStore(home=home).active()["pot_id"]
        )
        == {}
    )
