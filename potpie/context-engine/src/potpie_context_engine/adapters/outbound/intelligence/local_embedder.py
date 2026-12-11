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
embedder remains the no-config fallback. ``potpie setup`` can persist
``sentence-transformers`` so normal ingestion/search uses the stronger local model.
That model runs on ONNX Runtime, which the ``embeddings`` extra installs, when
the model ships an ONNX export. Otherwise it runs on torch, which needs the
``embeddings-torch`` extra; both produce the same vectors.
``CONTEXT_ENGINE_EMBEDDER=none`` disables embeddings and the store falls back to a
*labeled* lexical match.
"""

from __future__ import annotations

import hashlib
import importlib.util
import threading
from functools import lru_cache
import json
import logging
import math
import os
import re
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

from potpie_context_engine.domain.embedding_modes import (
    AUTO_SENTENCE_TRANSFORMER_ALIASES,
    DISABLED_EMBEDDER_ALIASES,
    EXPLICIT_SENTENCE_TRANSFORMER_ALIASES,
    HASHING_EMBEDDER_ALIASES,
    SEMANTIC_EMBEDDER_ALIASES,
    SEMANTIC_EMBEDDINGS_INSTALL_HINT,
    TORCH_EMBEDDINGS_INSTALL_HINT,
    normalize_embedding_mode,
)
from potpie_context_engine.core.ports.resource_index import (
    embedding_model_is_calibrated,
)
from potpie_context_engine.domain.ports.embedder import EmbedderPort

from potpie_context_engine.adapters.outbound.intelligence.onnx_sentence_encoder import (
    OnnxEncoderUnavailable,
    OnnxModelUnreachable,
    OnnxSentenceEncoder,
    load_onnx_encoder,
    onnx_runtime_installed,
)

_DEFAULT_DIMENSIONS = 256
DEFAULT_SENTENCE_TRANSFORMER_MODEL = "all-MiniLM-L6-v2"
_WORD_RE = re.compile(r"[a-z0-9]+")
_CHAR_NGRAM_MIN = 3
_CHAR_NGRAM_MAX = 4
_KNOWN_SENTENCE_TRANSFORMER_DIMS = {
    "all-minilm-l6-v2": 384,
    "sentence-transformers/all-minilm-l6-v2": 384,
}
logger = logging.getLogger(__name__)


@dataclass(slots=True)
class HashingEmbedder:
    """Deterministic feature-hashing embedder (the bundled local default)."""

    dimensions: int = _DEFAULT_DIMENSIONS
    name: str = "local-hashing-v1"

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
            for word in _WORD_RE.findall(text.lower()):
                for idx, value in _word_contributions(word, self.dimensions):
                    vec[idx] += value
        return _l2_normalize(vec)

    def embed_many(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        return [self.embed(t) for t in texts]


@dataclass(slots=True)
class SentenceTransformerEmbedder:
    """Local embedder for a ``sentence-transformers`` model.

    ``runtime`` picks what executes it: ``onnx`` (ONNX Runtime, torch is never
    imported), ``torch`` (the sentence-transformers library, which only the
    ``embeddings-torch`` extra installs), or ``auto``, which uses ONNX Runtime
    on CPU when it can load the model and torch otherwise.
    The vectors are the same, so the name and the stored index do not depend
    on the runtime.
    """

    model_name: str = DEFAULT_SENTENCE_TRANSFORMER_MODEL
    device: str = "cpu"
    cache_folder: str | None = None
    runtime: str = "auto"
    _model: object | None = None
    _load_lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )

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
        if self._model is None:
            configured = _configured_embedding_dimensions()
            if configured is not None:
                return configured
        known = _known_sentence_transformer_dimensions(self.model_name)
        if known is not None:
            return known
        model = self._get_model()
        get_dim = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension", lambda: None
        )
        dim = get_dim()
        return int(dim or 384)

    def embed(self, text: str) -> tuple[float, ...]:
        embedding = self._encode(text or "")
        return tuple(float(x) for x in embedding.tolist())

    def embed_many(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        embeddings = self._encode(list(texts))
        return [tuple(float(x) for x in emb.tolist()) for emb in embeddings]

    def _get_model(self):
        if self._model is not None:
            return self._model
        # The drain thread and a search can both arrive before the first load;
        # without the lock each would read the weights into memory.
        with self._load_lock:
            if self._model is not None:
                return self._model
            with _quiet_transformer_progress():
                model, onnx_skipped = self._load_model()
            if onnx_skipped:
                # Logged outside the quiet block, which drops log records.
                logger.info("running %s on torch: %s", self.model_name, onnx_skipped)
            self._model = model
        return self._model

    def _load_model(self) -> tuple[object, str | None]:
        """The loaded model, and why ONNX Runtime was passed over if it was."""
        onnx_skipped = None
        unreachable = False
        if self.runtime == "onnx" or (self.runtime == "auto" and self.device == "cpu"):
            try:
                return (
                    load_onnx_encoder(self.model_name, cache_folder=self.cache_folder),
                    None,
                )
            except OnnxEncoderUnavailable as exc:
                if self.runtime == "onnx":
                    raise
                onnx_skipped = str(exc)
                unreachable = isinstance(exc, OnnxModelUnreachable)
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:  # noqa: BLE001
            if unreachable:
                # Torch would need the same download, so it is not the repair.
                raise RuntimeError(onnx_skipped) from exc
            if onnx_skipped and onnx_runtime_installed():
                problem = f"ONNX Runtime cannot run {self.model_name} ({onnx_skipped})"
            elif onnx_skipped:
                # Neither runtime is here; the lighter one is the repair.
                raise RuntimeError(
                    f"nothing installed can run {self.model_name}; "
                    f"{SEMANTIC_EMBEDDINGS_INSTALL_HINT}"
                ) from exc
            else:
                problem = (
                    f"running {self.model_name} on torch needs sentence-transformers"
                )
            raise RuntimeError(f"{problem}; {TORCH_EMBEDDINGS_INSTALL_HINT}") from exc
        kwargs = {"device": self.device}
        if self.cache_folder:
            kwargs["cache_folder"] = str(Path(self.cache_folder).expanduser())
        return SentenceTransformer(self.model_name, **kwargs), onnx_skipped

    def _encode(self, inputs: str | list[str]) -> Any:
        # Only the load is quieted. Quieting each encode disabled WARNING logs
        # for the whole process while it ran, which during a long drain is most
        # of the time, and two overlapping calls could leave them disabled.
        model = self._get_model()
        try:
            return model.encode(inputs, show_progress_bar=False)
        except TypeError as exc:
            if "show_progress_bar" not in str(exc):
                raise
            return model.encode(inputs)

    def prepare(self) -> dict[str, object]:
        """Download/load the model and verify a small embedding end to end."""
        # Setup owns the terminal here, so this one encode stays quiet too.
        with _quiet_transformer_progress():
            probe = self.embed("potpie context graph semantic search")
        return {
            "provider": "sentence-transformers",
            "runtime": "onnx"
            if isinstance(self._model, OnnxSentenceEncoder)
            else "torch",
            "model": self.model_name,
            "dimensions": len(probe),
            "cache_folder": str(Path(self.cache_folder).expanduser())
            if self.cache_folder
            else None,
        }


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


@lru_cache(maxsize=1 << 15)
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
def _quiet_transformer_progress() -> Iterator[None]:
    """Let Potpie's setup UI own progress instead of nested third-party bars."""
    previous_hf_progress = os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS")
    previous_tokenizers_parallelism = os.environ.get("TOKENIZERS_PARALLELISM")
    previous_logging_disable = logging.root.manager.disable
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    logging.disable(max(previous_logging_disable, logging.WARNING))

    hf_utils = None
    hf_was_disabled: bool | None = None
    try:
        import huggingface_hub.utils as hf_utils_module

        hf_utils = hf_utils_module
        are_disabled = getattr(hf_utils, "are_progress_bars_disabled", None)
        if callable(are_disabled):
            hf_was_disabled = bool(are_disabled())
    except Exception:  # noqa: BLE001 - optional dependency may not be installed yet.
        hf_utils = None

    transformers_logging = None
    transformers_progress_enabled: bool | None = None
    try:
        from transformers.utils import logging as transformers_logging_module

        transformers_logging = transformers_logging_module
        is_enabled = getattr(transformers_logging, "is_progress_bar_enabled", None)
        if callable(is_enabled):
            transformers_progress_enabled = bool(is_enabled())
    except Exception:  # noqa: BLE001 - optional dependency may not be installed yet.
        transformers_logging = None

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
            if transformers_logging is not None:
                disable_transformers = getattr(
                    transformers_logging, "disable_progress_bar", None
                )
                if callable(disable_transformers):
                    disable_transformers()
            yield
    finally:
        logging.disable(previous_logging_disable)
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
        if transformers_logging is not None and transformers_progress_enabled is True:
            enable_transformers = getattr(
                transformers_logging, "enable_progress_bar", None
            )
            if callable(enable_transformers):
                enable_transformers()


def build_embedder() -> EmbedderPort | None:
    """Build the configured embedder (bundled local default, or None to disable).

    ``CONTEXT_ENGINE_EMBEDDER``:
      - unset with no setup config / ``local`` / ``hashing`` → :class:`HashingEmbedder`
      - ``sentence-transformers`` → all-MiniLM-L6-v2 by default
      - ``auto`` → the sentence-transformers model when ONNX Runtime or
        sentence-transformers is installed, otherwise hashing
      - ``none`` / ``off`` / ``lexical`` → ``None`` (labeled lexical fallback)

    ``CONTEXT_ENGINE_EMBEDDING_MODEL`` overrides the SentenceTransformer model
    name when the sentence-transformers embedder is selected, and
    ``CONTEXT_ENGINE_EMBEDDING_RUNTIME`` (``auto`` / ``onnx`` / ``torch``) what
    runs it.
    """
    choice = normalize_embedding_mode(configured_embedder_choice() or "local")
    if choice in DISABLED_EMBEDDER_ALIASES:
        return None
    if choice in HASHING_EMBEDDER_ALIASES:
        return HashingEmbedder()
    if choice in AUTO_SENTENCE_TRANSFORMER_ALIASES:
        if _semantic_runtime_installed():
            return _sentence_transformer_embedder()
        return HashingEmbedder()
    if choice in EXPLICIT_SENTENCE_TRANSFORMER_ALIASES:
        if not _semantic_runtime_installed():
            logger.warning(
                "nothing installed can run a sentence-transformers model; using "
                "local hashing embedder — %s",
                SEMANTIC_EMBEDDINGS_INSTALL_HINT,
            )
            return HashingEmbedder()
        return _sentence_transformer_embedder()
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
    return DEFAULT_SENTENCE_TRANSFORMER_MODEL


#: Env override for where sentence-transformer weights are cached.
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


def default_sentence_transformer_cache(*, include_env: bool = True) -> str:
    if include_env:
        override = embedding_cache_override()
        if override:
            return override
    config = _local_config()
    raw = config.get("embedding_cache")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return str(_default_home() / "models" / "sentence-transformers")


#: Env choice of what runs the sentence-transformers model: ``auto`` (default),
#: ``onnx`` or ``torch``.
EMBEDDING_RUNTIME_ENV = "CONTEXT_ENGINE_EMBEDDING_RUNTIME"
_EMBEDDING_RUNTIMES = frozenset({"auto", "onnx", "torch"})


def _sentence_transformer_embedder() -> SentenceTransformerEmbedder:
    runtime = (os.getenv(EMBEDDING_RUNTIME_ENV) or "").strip().lower()
    return SentenceTransformerEmbedder(
        model_name=configured_embedding_model(),
        cache_folder=default_sentence_transformer_cache(),
        runtime=runtime if runtime in _EMBEDDING_RUNTIMES else "auto",
    )


def _semantic_runtime_installed() -> bool:
    """Whether something here can run a sentence-transformers model.

    Either runtime counts: the ``embeddings`` extra installs ONNX Runtime and
    not sentence-transformers.
    """
    return onnx_runtime_installed() or _sentence_transformers_installed()


def _sentence_transformers_installed() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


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


def _known_sentence_transformer_dimensions(model_name: str) -> int | None:
    normalized = (model_name or "").strip().lower()
    return _KNOWN_SENTENCE_TRANSFORMER_DIMS.get(normalized)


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
    "DEFAULT_SENTENCE_TRANSFORMER_MODEL",
    "EMBEDDING_CACHE_ENV",
    "EMBEDDING_RUNTIME_ENV",
    "HashingEmbedder",
    "SEMANTIC_EMBEDDER_ALIASES",
    "SentenceTransformerEmbedder",
    "build_embedder",
    "configured_embedder_choice",
    "configured_embedding_model",
    "default_sentence_transformer_cache",
    "embedding_cache_override",
]
