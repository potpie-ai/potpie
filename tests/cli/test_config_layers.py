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
    SETTINGS,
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


def test_the_catalog_reads_older_key_names_and_computes_defaults(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))

    def resolve(key: str, config: dict[str, str]):
        return SettingsResolver(config=config, environ={}).resolve(key)

    # The runtime reads the older name when the current one is not set.
    legacy = resolve("embedding_model", {"sentence_transformer_model": "custom/m"})
    assert (legacy.value, legacy.source) == ("custom/m", "global")
    both = {"embedding_model": "new/m", "sentence_transformer_model": "custom/m"}
    assert resolve("embedding_model", both).value == "new/m"
    assert resolve("embedder", {"embedding_backend": "SBERT"}).value == "sbert"
    with pytest.raises(SettingError, match="embedder must be one of"):
        resolve("embedder", {"embedder": "bogus"})
    # The repair names the older key that holds the bad value.
    with pytest.raises(SettingError) as exc:
        resolve("embedder", {"embedding_backend": "bogus"})
    assert exc.value.recommended_next_action == (
        "potpie config unset embedding_backend"
    )

    # The legacy backend variable sits between the current one and config.json.
    saved = {"backend": "ladybug"}
    legacy_env = SettingsResolver(
        config=saved, environ={"GRAPH_DB_BACKEND": "embedded"}
    ).resolve("backend")
    assert (legacy_env.value, legacy_env.source) == ("embedded", "env")
    both_env = {"CONTEXT_ENGINE_BACKEND": "ladybug", "GRAPH_DB_BACKEND": "x"}
    assert (
        SettingsResolver(config=saved, environ=both_env).resolve("backend").value
        == "ladybug"
    )

    assert resolve("embedder", {}).to_dict() == {
        "key": "embedder",
        "value": "local",
        "source": "default",
    }
    # The cache default follows the home at the time of the call.
    assert resolve("embedding_cache", {}).value == str(
        tmp_path / "models" / "sentence-transformers"
    )
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path / "other"))
    assert resolve("embedding_cache", {}).value.startswith(str(tmp_path / "other"))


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


def test_explain_refuses_a_bad_pot_and_names_a_bad_stored_value(home) -> None:
    store = LocalPotStore(home=home)
    pot_id = store.create(name="shop", use=True)["pot_id"]

    # --pot is checked for every key, so a typo is never silently ignored.
    assert _cli("explain", "demo.global_only", "--pot", "shop", code=1)[
        "message"
    ].endswith("only be set globally, not per pot")
    assert _cli("explain", "demo.mode", "--pot", "nope", code=1)["code"]
    assert _cli("explain", "demo.mode", "--pot", "  ", code=1)["message"] == (
        "The pot ref is empty."
    )

    store.set_pot_setting(pot_id=pot_id, key="demo.mode", value="sometimes")
    bad = _cli("explain", "demo.mode", code=1)
    assert "[from the pot setting]" in bad["message"]
    assert _cli("get", "demo.mode", "--pot", "shop")["demo.mode"] == "sometimes"

    # The rejected value is quoted as `get` shows it, without its credential.
    store.set_pot_setting(
        pot_id=pot_id, key="demo.mode", value="https://bob:hunter2@example.com"
    )
    bad = _cli("explain", "demo.mode", code=1)["message"]
    assert "hunter2" not in bad
    assert "[from the pot setting]" in bad
    # Not even a malformed URL, which redaction cannot parse, is quoted.
    store.set_pot_setting(pot_id=pot_id, key="demo.mode", value="https://bob:pw@[bad")
    assert "pw@" not in _cli("explain", "demo.mode", code=1)["message"]
    # Overridden by a valid pot value, it is still not shown.
    LocalConfigService(home=home).set("demo.mode", "https://bob:pw@[bad")
    store.set_pot_setting(pot_id=pot_id, key="demo.mode", value="auto")
    explained = _cli("explain", "demo.mode")
    assert (explained["source"], explained["layers"]["global"]) == ("pot", "<invalid>")


def test_explain_uses_the_one_pot_linked_to_this_repo(
    home, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalPotStore(home=home)
    pot_id = store.create(name="shop")["pot_id"]
    # Archiving the active pot leaves no active pot and no repo default.
    store.archive(ref=store.create(name="old", use=True)["pot_id"])
    assert store.active() is None
    repo = home / "repo"
    repo.mkdir()
    store.add_source(pot_id=pot_id, kind="repo", location=str(repo))
    store.set_pot_setting(pot_id=pot_id, key="demo.mode", value="auto")
    monkeypatch.chdir(repo)

    explained = _cli("explain", "demo.mode")

    assert (explained["pot_id"], explained["source"]) == (pot_id, "pot")


def test_older_key_names_follow_their_settings_rules(
    home, monkeypatch: pytest.MonkeyPatch
) -> None:
    from potpie.cli.commands import bootstrap

    monkeypatch.setattr(bootstrap, "SETTINGS", SETTINGS)
    LocalPotStore(home=home).create(name="shop", use=True)

    refused = _cli(
        "set", "embedding_provider", "sentence-transformers", "--pot", "shop", code=1
    )
    assert "only be set globally" in refused["message"]
    assert (
        "embedder must be one of" in _cli("set", "embedder", "bogus", code=1)["message"]
    )
    # A refused value is quoted without a credential typed into it.
    refused = _cli("set", "embedder", "https://bob:hunter2@example.com", code=1)
    assert "hunter2" not in refused["message"]
    assert _cli("set", "embedding_backend", "auto")["value"] == "auto"
    assert LocalConfigService(home=home).get("embedding_backend") == "auto"


def test_pot_unset_removes_a_null_value_and_archived_pots_refuse_writes(
    home,
) -> None:
    store = LocalPotStore(home=home)
    pot_id = store.create(name="shop")["pot_id"]
    state = json.loads((home / "pots.json").read_text())
    state["pots"][pot_id]["settings"] = {"demo.mode": None}
    (home / "pots.json").write_text(json.dumps(state))

    assert store.unset_pot_setting(pot_id=pot_id, key="demo.mode") is True
    assert (
        json.loads((home / "pots.json").read_text())["pots"][pot_id]["settings"] == {}
    )
    assert store.unset_pot_setting(pot_id=pot_id, key="demo.mode") is False

    # Settings that are not an object are refused, not read as empty.
    from potpie.config.local_state import LocalStateUnreadableError

    for malformed in ([], False, 0, ""):
        state = json.loads((home / "pots.json").read_text())
        state["pots"][pot_id]["settings"] = malformed
        (home / "pots.json").write_text(json.dumps(state))
        with pytest.raises(LocalStateUnreadableError):
            store.unset_pot_setting(pot_id=pot_id, key="demo.mode")
    state["pots"][pot_id]["settings"] = {}
    (home / "pots.json").write_text(json.dumps(state))

    # The store checks liveness under its own lock, so a write that passed
    # the service's check just before an archive still stops.
    store.archive(ref=pot_id)
    with pytest.raises(KeyError):
        store.set_pot_setting(pot_id=pot_id, key="demo.mode", value="on")
    with pytest.raises(KeyError):
        store.unset_pot_setting(pot_id=pot_id, key="demo.mode")


def test_explain_without_any_pot_uses_the_global_layers(home) -> None:
    _cli("set", "demo.mode", "auto")

    explained = _cli("explain", "demo.mode")

    assert (explained["source"], explained["pot_id"]) == ("global", None)


def test_a_host_without_pot_settings_refuses_as_not_implemented(
    home, monkeypatch: pytest.MonkeyPatch
) -> None:
    from potpie.cli.commands import bootstrap

    LocalPotStore(home=home).create(name="shop", use=True)

    class _Managed:
        def active_pot(self):
            return None

    monkeypatch.setattr(bootstrap, "pot_directory", lambda runtime=None: _Managed())

    refused = _cli("set", "demo.mode", "on", "--pot", "shop", code=2)
    assert refused["code"] == "not_implemented"
    # explain has no pot layer there, and claims no pot.
    assert _cli("explain", "demo.mode")["pot_id"] is None


def test_a_blank_value_is_refused_not_stored(home) -> None:
    _cli("set", "demo.share", "   ", code=1)
    assert LocalConfigService(home=home).get("demo.share") is None


def test_pot_settings_are_text_and_a_corrupt_entry_stops_writes(home) -> None:
    from potpie.config.local_state import LocalStateUnreadableError
    from potpie.pots.local_service import LocalPotManagementService

    store = LocalPotStore(home=home)
    pot_id = store.create(name="shop")["pot_id"]
    service = LocalPotManagementService(store=store, backend=None)

    # A pot ref by name reaches the store by id.
    service.set_pot_setting(pot_id="shop", key="demo.mode", value="on")
    assert store.pot_settings(pot_id=pot_id) == {"demo.mode": "on"}

    state = json.loads((home / "pots.json").read_text())
    state["pots"][pot_id]["settings"] = {"demo.mode": True}
    (home / "pots.json").write_text(json.dumps(state))
    assert store.pot_settings(pot_id=pot_id) == {"demo.mode": "True"}

    state["pots"][pot_id]["settings"] = ["on"]
    (home / "pots.json").write_text(json.dumps(state))
    with pytest.raises(LocalStateUnreadableError):
        service.set_pot_setting(pot_id=pot_id, key="demo.mode", value="off")
    assert json.loads((home / "pots.json").read_text())["pots"][pot_id]["settings"] == [
        "on"
    ]


def test_registry_rejects_aliases_without_choices_and_unknown_scopes() -> None:
    with pytest.raises(ValueError, match="aliases"):
        SettingsRegistry().register(Setting("x", "d", aliases={"true": "on"}))
    with pytest.raises(ValueError, match="scopes"):
        SettingsRegistry().register(Setting("x", "d", scopes=frozenset({"team"})))
