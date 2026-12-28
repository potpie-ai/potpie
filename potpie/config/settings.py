"""Typed settings and their layered resolution.

Every key ``potpie config set`` accepts is a :class:`Setting` in
:data:`SETTINGS`: its allowed values, its default, the environment variable that
overrides it, and whether it can also be set for a single pot. A value is
resolved through these layers, first match wins:

    request  a value the caller passed for this one call
    pot      the pot's own setting (``potpie config set KEY VALUE --pot P``)
    env      the setting's environment variable
    global   ``<home>/config.json`` (``potpie config set KEY VALUE``)
    default  the setting's built-in default

Layers a setting does not support are skipped: a global-only key never reads
a pot value. A stored value that is not allowed is an error naming the layer
that holds it, never a silent fall-through: a typo that quietly selected the
default would only be found by wondering why a setting had no effect.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol

Layer = Literal["request", "pot", "env", "global", "default"]
LAYERS: tuple[Layer, ...] = ("request", "pot", "env", "global", "default")

GLOBAL = frozenset({"global"})
GLOBAL_AND_POT = frozenset({"global", "pot"})

_SWITCH: Mapping[str, str] = MappingProxyType(
    {
        "on": "on",
        "true": "on",
        "yes": "on",
        "1": "on",
        "off": "off",
        "false": "off",
        "no": "off",
        "0": "off",
    }
)


class SettingError(ValueError):
    """A value a setting does not allow, or a layer it does not support."""

    def __init__(self, message: str, *, next_action: str | None = None) -> None:
        super().__init__(message)
        # The CLI boundary renders ValueError as validation_error and reads the
        # repair off the instance.
        self.recommended_next_action = next_action


@dataclass(frozen=True, slots=True)
class Setting:
    """One configurable key and the rules for its values."""

    key: str
    description: str
    default: str | None = None
    choices: tuple[str, ...] = ()
    """Allowed values after normalization; empty allows any text."""
    aliases: Mapping[str, str] = field(default_factory=dict)
    """Accepted spellings mapped to a choice, such as ``true`` to ``on``."""
    validate: Callable[[str], str] | None = None
    """Normalizes a value or raises ``ValueError``; for values ``choices`` cannot list."""
    default_factory: Callable[[], str] | None = None
    """Computes the default when it is read, for one that depends on the home."""
    fallback_keys: tuple[str, ...] = ()
    """Older ``config.json`` names the runtime still reads, after ``key``."""
    fallback_env: tuple[str, ...] = ()
    """Older environment variables the runtime still reads, after ``env``."""
    scopes: frozenset[str] = GLOBAL
    env: str | None = None
    restart_required: bool = False

    def default_value(self) -> str | None:
        if self.default_factory is not None:
            return self.default_factory()
        return self.default

    def normalize(self, value: object) -> str:
        if isinstance(value, bool):
            value = "on" if value else "off"
        text = str(value).strip()
        if self.choices:
            token = text.lower()
            token = self.aliases.get(token, token)
            if token not in self.choices:
                raise SettingError(
                    f"{self.key} must be one of: {', '.join(self.choices)} (got {text!r})",
                    next_action=f"potpie config set {self.key} {self.choices[0]}",
                )
            text = token
        if self.validate is not None:
            try:
                text = self.validate(text)
            except SettingError:
                raise
            except ValueError as exc:
                raise SettingError(f"{self.key}: {exc}") from exc
        return text


class SettingsRegistry:
    """The catalog of settings, in registration order."""

    def __init__(self) -> None:
        self._settings: dict[str, Setting] = {}

    def register(self, setting: Setting) -> Setting:
        if setting.key in self._settings:
            raise ValueError(f"setting {setting.key!r} is already registered")
        if not setting.scopes or not setting.scopes <= GLOBAL_AND_POT:
            raise ValueError(
                f"setting {setting.key!r} scopes must be a non-empty subset of "
                f"{sorted(GLOBAL_AND_POT)}"
            )
        if setting.aliases and not set(setting.aliases.values()) <= set(
            setting.choices
        ):
            raise ValueError(f"setting {setting.key!r} aliases must map to its choices")
        if setting.default is not None and (setting.choices or setting.validate):
            setting.normalize(setting.default)
        self._settings[setting.key] = setting
        return setting

    def get(self, key: str) -> Setting | None:
        return self._settings.get(key)

    def canonical(self, key: str) -> Setting | None:
        """The setting ``key`` names, either as its key or as a fallback key."""
        setting = self._settings.get(key)
        if setting is not None:
            return setting
        return next((s for s in self if key in s.fallback_keys), None)

    def fallback_keys(self) -> tuple[str, ...]:
        return tuple(key for setting in self for key in setting.fallback_keys)

    def require(self, key: str) -> Setting:
        setting = self._settings.get(key)
        if setting is None:
            raise SettingError(
                f"unknown setting {key!r}",
                next_action=f"use one of: {', '.join(self._settings)}",
            )
        return setting

    def keys(self) -> tuple[str, ...]:
        return tuple(self._settings)

    def __contains__(self, key: object) -> bool:
        return key in self._settings

    def __iter__(self) -> Iterator[Setting]:
        return iter(self._settings.values())


def float_between(low: float, high: float) -> Callable[[str], str]:
    def check(value: str) -> str:
        try:
            number = float(value)
        except ValueError:
            raise ValueError(f"expected a number from {low:g} to {high:g}") from None
        if not low <= number <= high:
            raise ValueError(f"expected a number from {low:g} to {high:g}")
        return f"{number:g}"

    return check


def _resource_index_profile(value: str) -> str:
    """A profile the resource index registry accepts, normalized as it reads it."""
    from potpie_context_engine.adapters.outbound.resources.index import KNOWN_PROFILES

    name = value.strip().lower().replace("-", "_")
    if name in {"off", "disabled"}:
        name = "none"
    if name not in KNOWN_PROFILES:
        raise SettingError(
            f"resource_index must be one of: {', '.join(KNOWN_PROFILES)} (got {value!r})",
            next_action="potpie config set resource_index qdrant_hybrid",
        )
    return name


def _backend_profile(value: str) -> str:
    """A graph backend profile the registry accepts, in its canonical form.

    Daemons started without ``CONTEXT_ENGINE_BACKEND`` build this backend, so
    a typo here would stop every later start.
    """
    from potpie_context_engine.adapters.outbound.graph.backends import KNOWN_PROFILES

    # The registry's own spelling rules (``build_backend``).
    name = value.strip().lower().replace("-", "_")
    if name == "falkordblite":
        name = "falkordb_lite"
    if name not in KNOWN_PROFILES:
        raise SettingError(
            f"unknown graph backend profile {value!r}; "
            f"use one of: {', '.join(KNOWN_PROFILES)}",
            next_action=f"use one of: {', '.join(KNOWN_PROFILES)}",
        )
    return name


def _backend_default() -> str:
    from potpie_context_engine.core.lifecycle import default_setup_backend

    return default_setup_backend()


def _embedder_mode(value: str) -> str:
    """A mode the local embedder recognizes, spelled as it normalizes it.

    The embedder treats an unknown mode as ``local``, so a typo would quietly
    select hashing instead of the model the operator asked for.
    """
    from potpie_context_engine.domain.embedding_modes import (
        AUTO_SENTENCE_TRANSFORMER_ALIASES,
        DISABLED_EMBEDDER_ALIASES,
        EXPLICIT_SENTENCE_TRANSFORMER_ALIASES,
        HASHING_EMBEDDER_ALIASES,
        normalize_embedding_mode,
    )

    mode = normalize_embedding_mode(value)
    known = (
        DISABLED_EMBEDDER_ALIASES
        | HASHING_EMBEDDER_ALIASES
        | AUTO_SENTENCE_TRANSFORMER_ALIASES
        | EXPLICIT_SENTENCE_TRANSFORMER_ALIASES
    )
    if not mode or mode not in known:
        raise SettingError(
            "embedder must be one of: auto, sentence-transformers, local, none "
            f"(got {value!r})",
            next_action="potpie config set embedder auto",
        )
    return mode


def _embedding_cache_default() -> str:
    # The embedder's own default, read from the home at the time of the call.
    from potpie.config.local_paths import default_home

    return str(default_home() / "models" / "onnx")


def switch_setting(key: str, description: str, **kwargs: Any) -> Setting:
    return Setting(
        key=key,
        description=description,
        choices=("on", "off"),
        aliases=_SWITCH,
        **kwargs,
    )


SETTINGS = SettingsRegistry()
for _setting in (
    Setting("profile", "Runtime profile written by setup."),
    Setting(
        "backend",
        "Graph backend profile setup saved. A daemon starts on "
        "CONTEXT_ENGINE_BACKEND, then this value, then the platform default.",
        default_factory=_backend_default,
        validate=_backend_profile,
        env="CONTEXT_ENGINE_BACKEND",
        fallback_env=("GRAPH_DB_BACKEND",),
    ),
    Setting("home", "Potpie home directory.", env="CONTEXT_ENGINE_HOME"),
    Setting(
        "embedder",
        "Embedding mode: auto, sentence-transformers, local, or none.",
        default="local",
        validate=_embedder_mode,
        fallback_keys=("embedding_provider", "embedding_backend"),
        env="CONTEXT_ENGINE_EMBEDDER",
    ),
    Setting(
        "embedding_model",
        "Embedding model name, from the models fastembed supports.",
        default="all-MiniLM-L6-v2",
        fallback_keys=("sentence_transformer_model",),
        env="CONTEXT_ENGINE_EMBEDDING_MODEL",
    ),
    Setting(
        "embedding_cache",
        "Where embedding model weights are cached.",
        default_factory=_embedding_cache_default,
        env="CONTEXT_ENGINE_EMBEDDING_CACHE",
    ),
    Setting(
        "embedding_device",
        "Where the embedding model runs: auto, cpu, or cuda.",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        env="CONTEXT_ENGINE_EMBEDDING_DEVICE",
    ),
    Setting("ledger.binding", "Event ledger binding."),
    Setting("ledger.org", "Event ledger organization."),
    Setting("ledger.url", "Event ledger URL."),
    Setting(
        "resource_index",
        "Retrieval index over stored document chunks.",
        # Mirrors the index registry's ``DEFAULT_PROFILE`` and its spellings.
        default="qdrant_hybrid",
        validate=_resource_index_profile,
        env="CONTEXT_ENGINE_RESOURCE_INDEX",
    ),
    Setting(
        "search.code",
        "Search the pot's local checkouts alongside project memory: on, off, "
        "or auto (on when the query looks like an identifier or path, or the "
        "intent is code work).",
        default="off",
        choices=("on", "off", "auto"),
        aliases=_SWITCH,
        scopes=GLOBAL_AND_POT,
        env="POTPIE_SEARCH_CODE",
    ),
    Setting(
        "search.code.profile",
        "Code index backend: workspace_scan or none.",
        default="workspace_scan",
        choices=("workspace_scan", "none"),
        restart_required=True,
    ),
    Setting(
        "search.code.max_share",
        "Largest share of a search result budget code may take when other "
        "sources also answered.",
        default="0.33",
        validate=float_between(0, 1),
        scopes=GLOBAL_AND_POT,
    ),
    Setting(
        "search.code.resolve_max_share",
        "The same cap for resolve, which gathers task context rather than "
        "looking something up.",
        default="0.25",
        validate=float_between(0, 1),
        scopes=GLOBAL_AND_POT,
    ),
    Setting(
        "search.fusion",
        "How sources merge: score (sort by ranker score) or weighted_rrf "
        "(reciprocal rank across sources).",
        default="score",
        choices=("score", "weighted_rrf"),
        scopes=GLOBAL_AND_POT,
    ),
    switch_setting(
        "graph.protocols",
        "Opt-in protocol ontology.",
        default="off",
        restart_required=True,
    ),
):
    SETTINGS.register(_setting)


@dataclass(frozen=True, slots=True)
class ResolvedSetting:
    """A setting's effective value and the layer that supplied it."""

    key: str
    value: str | None
    source: Layer

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "value": self.value, "source": self.source}


class _GlobalValues(Protocol):
    def get(self, key: str) -> str | None: ...


class _PotValues(Protocol):
    def pot_settings(self, *, pot_id: str) -> Mapping[str, str]: ...


@dataclass(slots=True)
class SettingsResolver:
    """Resolves settings through request, pot, env, global and default."""

    config: _GlobalValues
    pots: _PotValues | None = None
    registry: SettingsRegistry = field(default_factory=lambda: SETTINGS)
    environ: Mapping[str, str] = field(default_factory=lambda: os.environ)

    def layers(
        self, key: str, *, pot_id: str | None = None, request: object = None
    ) -> dict[Layer, str | None]:
        """Every layer's raw value for ``key``; ``None`` where a layer is unset."""
        setting = self.registry.require(key)
        values: dict[Layer, str | None] = dict.fromkeys(LAYERS)
        if request is not None:
            values["request"] = str(request)
        if "pot" in setting.scopes and pot_id and self.pots is not None:
            values["pot"] = self.pots.pot_settings(pot_id=pot_id).get(key)
        env_name = self._env_name(setting)
        if env_name:
            values["env"] = self.environ.get(env_name)
        global_key = self._global_key(setting)
        if global_key:
            values["global"] = self.config.get(global_key)
        values["default"] = setting.default_value()
        return values

    def _env_name(self, setting: Setting) -> str | None:
        """The variable the runtime reads: the first set one, in order."""
        names = (setting.env, *setting.fallback_env) if setting.env else ()
        return next(
            (name for name in names if (self.environ.get(name) or "").strip()),
            setting.env,
        )

    def _global_key(self, setting: Setting) -> str | None:
        """The ``config.json`` name the runtime reads: the first set one."""
        if "global" not in setting.scopes:
            return None
        return next(
            (
                name
                for name in (setting.key, *setting.fallback_keys)
                if (raw := self.config.get(name)) is not None and raw.strip()
            ),
            setting.key,
        )

    def resolve(
        self, key: str, *, pot_id: str | None = None, request: object = None
    ) -> ResolvedSetting:
        return self.resolve_layers(
            key, self.layers(key, pot_id=pot_id, request=request)
        )

    def resolve_layers(
        self, key: str, layers: Mapping[Layer, str | None]
    ) -> ResolvedSetting:
        """The first set value among ``layers``, as returned by :meth:`layers`."""
        setting = self.registry.require(key)
        for layer, raw in layers.items():
            if raw is None or not str(raw).strip():
                continue
            try:
                value = setting.normalize(raw)
            except SettingError as exc:
                raise SettingError(
                    f"{exc} [from the {layer} setting]",
                    next_action=self._repair(setting, layer),
                ) from exc
            return ResolvedSetting(key=key, value=value, source=layer)
        return ResolvedSetting(key=key, value=None, source="default")

    def _repair(self, setting: Setting, layer: Layer) -> str | None:
        # Names the key or variable that holds the value, which can be an
        # older name: unsetting the current one would remove nothing.
        if layer == "pot":
            return f"potpie config unset {setting.key} --pot <pot>"
        if layer == "env":
            return f"unset {self._env_name(setting)} or set it to an allowed value"
        if layer == "global":
            return f"potpie config unset {self._global_key(setting)}"
        return None


__all__ = [
    "GLOBAL",
    "GLOBAL_AND_POT",
    "LAYERS",
    "ResolvedSetting",
    "SETTINGS",
    "Setting",
    "SettingError",
    "SettingsRegistry",
    "SettingsResolver",
    "float_between",
    "switch_setting",
]
