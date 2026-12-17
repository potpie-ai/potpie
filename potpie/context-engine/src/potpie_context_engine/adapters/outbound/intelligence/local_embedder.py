"""Context-graph embedders.

The Trigger Model non-negotiable: retrieval must work with **no API key and no
external embeddings service**, on the user's machine. This is the default OSS
embedder. It is a real local embedding model in the feature-hashing family: text
is tokenized into words *and* character n-grams, each feature is hashed (via a
stable digest, so embeddings are identical across processes — required for the
JSON-persisted embedded backend) into a fixed-dimension accumulator with a signed
contribution, then L2-normalized.

Why this beats the old Jaccard stub for V1.5 recall:

- It scores in continuous vector space, so near-misses rank above noise instead
  of collapsing to 0.
- Character n-grams catch morphological variants (``retry`` / ``retries`` /
  ``retrying`` share trigrams) and typos — the paraphrase failure mode Jaccard
  misses entirely.

It is intentionally swappable: ``build_embedder`` reads ``CONTEXT_ENGINE_EMBEDDER``
first, then Potpie's local setup config. Before setup, the dependency-free hashing
embedder remains the no-config fallback. With the ``embeddings`` extra installed,
``potpie setup`` selects :class:`OnnxEmbedder`, which runs a sentence-transformers
model (``all-MiniLM-L6-v2`` by default) through ONNX Runtime via ``fastembed``, on
the CPU, or on an NVIDIA GPU with the ``embeddings-gpu`` extra. No PyTorch.
``CONTEXT_ENGINE_EMBEDDER=none`` disables embeddings and the store falls back to a
*labeled* lexical match.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import math
import os
import threading
import warnings
from contextlib import contextmanager
from functools import lru_cache
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

from potpie_context_engine.domain.embedding_modes import (
    AUTO_SENTENCE_TRANSFORMER_ALIASES,
    DISABLED_EMBEDDER_ALIASES,
    EXPLICIT_SENTENCE_TRANSFORMER_ALIASES,
    HASHING_EMBEDDER_ALIASES,
    SEMANTIC_EMBEDDER_ALIASES,
    SEMANTIC_EMBEDDINGS_INSTALL_HINT,
    normalize_embedding_mode,
)
from potpie_context_engine.core.ports.resource_index import (
    embedding_model_is_calibrated,
)
from potpie_context_engine.domain.ports.embedder import EmbedderPort
from potpie_context_engine.domain.words import words as split_words

_DEFAULT_DIMENSIONS = 256
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
_CHAR_NGRAM_MIN = 3
_CHAR_NGRAM_MAX = 4
#: Words up to this length share cached contributions; longer ones are rare.
_CACHED_WORD_CHARS = 24
_KNOWN_MODEL_DIMS = {
    "all-minilm-l6-v2": 384,
    "sentence-transformers/all-minilm-l6-v2": 384,
}
#: Hub organisation of the models Potpie names without one, such as the default.
_DEFAULT_MODEL_ORG = "sentence-transformers"
_CUDA_PROVIDER = "CUDAExecutionProvider"
_MODEL_LOAD_LOCK = threading.Lock()
#: Loggers that print download chatter while a model loads. Newer huggingface_hub
#: downloads through httpx2, which logs every request at INFO.
_LOADER_LOGGERS = ("huggingface_hub", "httpx2")
logger = logging.getLogger(__name__)


@dataclass(slots=True)
class HashingEmbedder:
    """Deterministic feature-hashing embedder (the bundled local default)."""

    dimensions: int = _DEFAULT_DIMENSIONS
    # v2: words in every script, not ASCII only. The new name tells stores
    # that vectors written by v1 are in a different space and need re-embedding.
    name: str = "local-hashing-v2"

    calibrated: bool = False
    """Its cosine ranks, but does not measure meaning — see ``EmbedderPort``.

    Feature hashing projects lexical overlap through random signs, so two
    passages that say the same thing in different words are not near each other
    and the *magnitude* carries almost no signal. Measured: blending this
    cosine into resource relevance costs 0.047 top-1 against ignoring it."""

    def __post_init__(self) -> None:
        # A non-positive dimension would crash at runtime (modulo-by-zero in
        # ``_bucket`` for 0, negative indexing for <0); reject it up front.
        self.dimensions = int(self.dimensions)
        if self.dimensions <= 0:
            raise ValueError("HashingEmbedder.dimensions must be a positive integer")

    def embed(self, text: str) -> tuple[float, ...]:
        vec = [0.0] * self.dimensions
        if text:
            # Letters, digits and combining marks in any script. Underscore
            # still separates words, as the ASCII-only pattern did.
            for word in split_words(text, underscore=False):
                contributions = (
                    _word_contributions(word, self.dimensions)
                    if len(word) <= _CACHED_WORD_CHARS
                    # A long identifier has a feature per character; caching
                    # thousands of them would hold megabytes for one-off words.
                    else _word_contributions.__wrapped__(word, self.dimensions)
                )
                for idx, value in contributions:
                    vec[idx] += value
        return _l2_normalize(vec)

    def embed_many(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        return [self.embed(t) for t in texts]


@dataclass(slots=True)
class OnnxEmbedder:
    """Local sentence embedder: an ONNX export run by ONNX Runtime via ``fastembed``.

    ``all-MiniLM-L6-v2`` through ONNX gives the same vectors as through
    sentence-transformers and PyTorch (cosine 1.0 on every text measured), so
    the identity below deliberately keeps the old ``sentence-transformers/``
    name: an index built by the PyTorch embedder keeps its vectors.
    """

    model_name: str = DEFAULT_EMBEDDING_MODEL
    device: str = "auto"
    """``auto`` (CUDA when ONNX Runtime offers it), ``cpu``, or ``cuda``."""
    cache_folder: str | None = None
    _model: Any = None
    _fallback_reason: str | None = None

    @property
    def name(self) -> str:
        return f"sentence-transformers/{self.model_name}"

    @property
    def calibrated(self) -> bool:
        """Whether the absolute thresholds were measured on *this* model.

        A trained sentence encoder's cosine is evidence, but its scale is the
        model's own: the blend and confidence bands were measured on
        ``all-MiniLM-L6-v2`` and mean nothing on another encoder. So only a
        model listed in ``CALIBRATED_EMBEDDING_MODELS`` claims calibration;
        any other model ranks by its cosine and is judged on coverage.
        """
        return embedding_model_is_calibrated(self.model_name)

    @property
    def dimensions(self) -> int:
        # A model's own size wins over configuration before the load too, so
        # an index provisioned before the model loads matches its vectors.
        known = _KNOWN_MODEL_DIMS.get((self.model_name or "").strip().lower())
        if known is not None:
            return known
        try:
            from fastembed import TextEmbedding

            # fastembed's registry, read without loading the model.
            return int(TextEmbedding.get_embedding_size(self.fastembed_model))
        except (ImportError, ValueError):
            configured = _configured_embedding_dimensions()
            if self._model is None and configured is not None:
                return configured
            raise

    @property
    def fastembed_model(self) -> str:
        """The model id fastembed knows, such as ``sentence-transformers/all-MiniLM-L6-v2``."""
        model = (self.model_name or "").strip()
        return model if "/" in model else f"{_DEFAULT_MODEL_ORG}/{model}"

    @property
    def active_device(self) -> str:
        """``cuda`` or ``cpu``: where the loaded model actually runs."""
        session = getattr(getattr(self._model, "model", None), "model", None)
        get_providers = getattr(session, "get_providers", None)
        providers = get_providers() if callable(get_providers) else []
        return "cuda" if providers and providers[0] == _CUDA_PROVIDER else "cpu"

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_many([text or ""])[0]

    def embed_many(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        model = self._get_model()
        return [
            tuple(float(x) for x in vector.tolist())
            for vector in model.embed(list(texts), batch_size=32)
        ]

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        # One load at a time: the daemon embeds from several threads, and two
        # first loads would each build the model and race on the quiet block.
        with _MODEL_LOAD_LOCK:
            if self._model is not None:
                return self._model
            with _quiet_model_loading():
                try:
                    from fastembed import TextEmbedding
                    from fastembed.common.types import Device
                    from loguru import logger as fastembed_logger
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError(
                        "Semantic embeddings need fastembed: "
                        f"{SEMANTIC_EMBEDDINGS_INSTALL_HINT}"
                    ) from exc
                # fastembed logs through loguru, straight to stderr.
                fastembed_logger.disable("fastembed")
                cuda = {"cpu": Device.CPU, "cuda": Device.CUDA}.get(
                    normalize_embedding_mode(self.device), Device.AUTO
                )
                kwargs: dict[str, Any] = {"cuda": cuda}
                if self.cache_folder:
                    kwargs["cache_dir"] = str(Path(self.cache_folder).expanduser())
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", RuntimeWarning)
                    self._model = TextEmbedding(self.fastembed_model, **kwargs)
                self._fallback_reason = next(
                    (
                        str(item.message)
                        for item in caught
                        if _CUDA_PROVIDER in str(item.message)
                    ),
                    None,
                )
            # After the quiet block, which silences Hugging Face's logger.
            if self._fallback_reason:
                logger.warning(
                    "embedding model runs on the CPU: %s", self._fallback_reason
                )
        return self._model

    def prepare(self) -> dict[str, object]:
        """Download/load the model and verify a small embedding end to end."""
        probe = self.embed("potpie context graph semantic search")
        metadata: dict[str, object] = {
            "provider": "onnx",
            "model": self.model_name,
            "dimensions": len(probe),
            "device": self.active_device,
            "cache_folder": str(Path(self.cache_folder).expanduser())
            if self.cache_folder
            else None,
        }
        if self._fallback_reason:
            metadata["cuda_unavailable"] = self._fallback_reason
        return metadata


def _word_features(word: str):
    """Yield (token, weight) features of one word: the word plus char n-grams.

    Words carry full weight; subword n-grams carry a smaller weight so exact
    word matches dominate but morphological variants still contribute.
    """
    yield (f"w:{word}", 1.0)
    padded = f"^{word}$"
    for n in range(_CHAR_NGRAM_MIN, _CHAR_NGRAM_MAX + 1):
        if len(padded) < n:
            continue
        for i in range(len(padded) - n + 1):
            yield (f"c{n}:{padded[i : i + n]}", 0.45)


@lru_cache(maxsize=1 << 13)
def _word_contributions(word: str, dimensions: int) -> tuple[tuple[int, float], ...]:
    """What one occurrence of ``word`` adds to a vector, in feature order.

    Cached per word because text repeats its words: hashing every feature of
    every occurrence was nearly all of the time to embed a passage. Applying
    the cached values in the same order gives the same floats as before.
    """
    contributions = []
    for token, weight in _word_features(word):
        idx, sign = _bucket(token, dimensions)
        contributions.append((idx, sign * weight))
    return tuple(contributions)


def _bucket(token: str, dimensions: int) -> tuple[int, float]:
    """Stable bucket index + sign for a feature (process-independent hash)."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    idx = value % dimensions
    sign = 1.0 if (value >> 63) & 1 else -1.0
    return idx, sign


def _l2_normalize(vec: list[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 0.0:
        return tuple(vec)
    return tuple(x / norm for x in vec)


@contextmanager
def _quiet_model_loading() -> Iterator[None]:
    """Let Potpie's setup UI own progress instead of nested third-party bars."""
    previous_hf_progress = os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS")
    previous_tokenizers_parallelism = os.environ.get("TOKENIZERS_PARALLELISM")
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    hf_utils = None
    hf_was_disabled: bool | None = None
    try:
        import huggingface_hub.utils as hf_utils_module
        import huggingface_hub.utils.logging  # noqa: F401 - see the level note below.

        hf_utils = hf_utils_module
        are_disabled = getattr(hf_utils, "are_progress_bars_disabled", None)
        if callable(are_disabled):
            hf_was_disabled = bool(are_disabled())
    except Exception:  # noqa: BLE001 - optional dependency may not be installed yet.
        hf_utils = None

    # After importing huggingface_hub.utils.logging, which resets the library
    # logger to WARNING when first loaded (lazily, mid-download, on newer
    # releases). Only the loader's own loggers: logging.disable would also
    # silence every other thread's warnings while a model downloads.
    loader_loggers = [logging.getLogger(name) for name in _LOADER_LOGGERS]
    previous_levels = [item.level for item in loader_loggers]
    for item in loader_loggers:
        item.setLevel(logging.ERROR)

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", module=r"huggingface_hub(\..*)?")
            warnings.filterwarnings(
                "ignore",
                message=r".*HF_TOKEN.*",
            )
            warnings.filterwarnings(
                "ignore",
                message=r".*HF Hub.*",
            )
            if hf_utils is not None:
                disable_hf = getattr(hf_utils, "disable_progress_bars", None)
                if callable(disable_hf):
                    disable_hf()
            yield
    finally:
        for item, level in zip(loader_loggers, previous_levels):
            item.setLevel(level)
        if previous_hf_progress is None:
            os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)
        else:
            os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = previous_hf_progress
        if previous_tokenizers_parallelism is None:
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
        else:
            os.environ["TOKENIZERS_PARALLELISM"] = previous_tokenizers_parallelism

        if hf_utils is not None and hf_was_disabled is False:
            enable_hf = getattr(hf_utils, "enable_progress_bars", None)
            if callable(enable_hf):
                enable_hf()


def build_embedder() -> EmbedderPort | None:
    """Build the configured embedder (bundled local default, or None to disable).

    ``CONTEXT_ENGINE_EMBEDDER``:
      - unset with no setup config / ``local`` / ``hashing`` → :class:`HashingEmbedder`
      - ``sentence-transformers`` → :class:`OnnxEmbedder`, all-MiniLM-L6-v2 by
        default; warns and uses hashing when the ``embeddings`` extra is missing
      - ``auto`` → :class:`OnnxEmbedder` when the extra is installed, otherwise
        hashing, quietly
      - ``none`` / ``off`` / ``lexical`` → ``None`` (labeled lexical fallback)

    ``CONTEXT_ENGINE_EMBEDDING_MODEL`` names another model fastembed supports, and
    ``CONTEXT_ENGINE_EMBEDDING_DEVICE`` picks ``auto``, ``cpu`` or ``cuda``.
    """
    choice = normalize_embedding_mode(configured_embedder_choice() or "local")
    if choice in DISABLED_EMBEDDER_ALIASES:
        return None
    if choice in HASHING_EMBEDDER_ALIASES:
        return HashingEmbedder()
    if choice in SEMANTIC_EMBEDDER_ALIASES and upgraded_without_embeddings_extra():
        # An upgrade from 2.0.x without the extra: the stored vectors came from
        # MiniLM, and hashing would clear them. Keep them until fastembed is in.
        logger.warning(
            "semantic search is off until the embeddings extra is installed "
            "again; this install still has sentence-transformers from an older "
            "release — %s",
            SEMANTIC_EMBEDDINGS_INSTALL_HINT,
        )
        return None
    if choice in AUTO_SENTENCE_TRANSFORMER_ALIASES:
        if _fastembed_installed():
            return _onnx_embedder()
        return HashingEmbedder()
    if choice in EXPLICIT_SENTENCE_TRANSFORMER_ALIASES:
        if not _fastembed_installed():
            logger.warning(
                "fastembed is not installed; using local hashing embedder — %s",
                SEMANTIC_EMBEDDINGS_INSTALL_HINT,
            )
            return HashingEmbedder()
        return _onnx_embedder()
    # Unknown value: default to the bundled local embedder rather than crashing.
    return HashingEmbedder()


def configured_embedder_choice(*, include_env: bool = True) -> str | None:
    if include_env:
        raw = (os.getenv("CONTEXT_ENGINE_EMBEDDER") or "").strip()
        if raw:
            return raw
    config = _local_config()
    for key in ("embedder", "embedding_provider", "embedding_backend"):
        raw = config.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


def configured_embedding_model(*, include_env: bool = True) -> str:
    if include_env:
        raw = (os.getenv("CONTEXT_ENGINE_EMBEDDING_MODEL") or "").strip()
        if raw:
            return raw
    config = _local_config()
    for key in ("embedding_model", "sentence_transformer_model"):
        raw = config.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return DEFAULT_EMBEDDING_MODEL


#: Env override for where the embedding model runs: ``auto``, ``cpu`` or ``cuda``.
EMBEDDING_DEVICE_ENV = "CONTEXT_ENGINE_EMBEDDING_DEVICE"


def configured_embedding_device(*, include_env: bool = True) -> str:
    if include_env:
        raw = (os.getenv(EMBEDDING_DEVICE_ENV) or "").strip()
        if raw:
            return raw
    raw = _local_config().get("embedding_device")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return "auto"


#: Env override for where embedding model weights are cached.
#:
#: Named once, here, because two things resolve it: this module at build time,
#: and ``setup`` when it records the location in ``config.json``. A second copy
#: of the name is how ``config list`` came to advertise a path the runtime was
#: not using.
EMBEDDING_CACHE_ENV = "CONTEXT_ENGINE_EMBEDDING_CACHE"


def embedding_cache_override() -> str | None:
    """The env-configured cache location, if any — the one that wins at runtime."""
    raw = (os.getenv(EMBEDDING_CACHE_ENV) or "").strip()
    return raw or None


def default_embedding_cache(*, include_env: bool = True) -> str:
    if include_env:
        override = embedding_cache_override()
        if override:
            return override
    config = _local_config()
    raw = config.get("embedding_cache")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return str(_default_home() / "models" / "onnx")


def _onnx_embedder() -> EmbedderPort | None:
    embedder = OnnxEmbedder(
        model_name=configured_embedding_model(),
        device=configured_embedding_device(),
        cache_folder=default_embedding_cache(),
    )
    if not unsupported_embedding_model(embedder.model_name):
        return embedder
    # Not hashing: a different encoder would invalidate every stored vector and
    # be compared against claim vectors from the configured model. Without an
    # embedder, search is the labeled lexical match and stored vectors stay.
    logger.warning(
        "embedding model %s is not one fastembed supports; semantic search is "
        "off until it is changed. Supported models: "
        "TextEmbedding.list_supported_models()",
        embedder.model_name,
    )
    return None


def upgraded_without_embeddings_extra() -> bool:
    """2.0.x's sentence-transformers is installed, but this release's fastembed isn't.

    What a plain ``pip install -U potpie`` leaves behind an install that had
    ``[embeddings]``: its stored vectors are MiniLM's, so it must not hash.
    """
    return (
        not _fastembed_installed()
        and importlib.util.find_spec("sentence_transformers") is not None
    )


def unsupported_embedding_model(model_name: str) -> bool:
    """Whether fastembed is installed and cannot run ``model_name``.

    False without fastembed: then the missing extra is the problem to report.
    """
    if (model_name or "").strip().lower() in _KNOWN_MODEL_DIMS:
        return False
    if not _fastembed_installed():
        return False
    # Only a custom model pays for importing fastembed here; the default stays lazy.
    from fastembed import TextEmbedding

    supported = {
        str(model["model"]).lower() for model in TextEmbedding.list_supported_models()
    }
    return OnnxEmbedder(model_name=model_name).fastembed_model.lower() not in supported


def _fastembed_installed() -> bool:
    return importlib.util.find_spec("fastembed") is not None


def _configured_embedding_dimensions() -> int | None:
    raw = (os.getenv("CONTEXT_ENGINE_EMBEDDING_DIMENSIONS") or "").strip()
    if not raw:
        raw_value = _local_config().get("embedding_dimensions")
        raw = str(raw_value).strip() if raw_value is not None else ""
    if not raw:
        return None
    try:
        dim = int(raw)
    except ValueError:
        return None
    return dim if dim > 0 else None


def _local_config() -> dict[str, object]:
    try:
        with open(_default_home() / "config.json", encoding="utf-8") as fh:
            data = json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _default_home() -> Path:
    raw = (os.getenv("CONTEXT_ENGINE_HOME") or "").strip()
    return Path(raw).expanduser() if raw else Path.home() / ".potpie"


__all__ = [
    "DEFAULT_EMBEDDING_MODEL",
    "EMBEDDING_CACHE_ENV",
    "EMBEDDING_DEVICE_ENV",
    "HashingEmbedder",
    "OnnxEmbedder",
    "SEMANTIC_EMBEDDER_ALIASES",
    "build_embedder",
    "configured_embedder_choice",
    "configured_embedding_device",
    "configured_embedding_model",
    "default_embedding_cache",
    "embedding_cache_override",
    "unsupported_embedding_model",
    "upgraded_without_embeddings_extra",
]
