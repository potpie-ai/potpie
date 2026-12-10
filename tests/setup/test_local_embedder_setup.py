"""Setup-time embedding model selection and fallback behavior."""

from __future__ import annotations

import json
import logging
import os
import sys
import types
import warnings
from unittest.mock import MagicMock

import pytest

from potpie_context_engine.adapters.outbound.intelligence import local_embedder
from potpie_context_engine.adapters.outbound.intelligence.local_embedder import (
    HashingEmbedder,
    SentenceTransformerEmbedder,
)
from potpie.config.local import LocalConfigService
from potpie.setup.orchestrator import (
    DefaultSetupOrchestrator,
)
from potpie_context_engine.core.lifecycle import DONE, FAILED, SetupPlan

pytestmark = pytest.mark.unit


def _clear_embedding_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "CONTEXT_ENGINE_EMBEDDER",
        "CONTEXT_ENGINE_EMBEDDING_MODEL",
        "CONTEXT_ENGINE_EMBEDDING_CACHE",
        "CONTEXT_ENGINE_EMBEDDING_DIMENSIONS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_no_config_defaults_to_bundled_hashing_embedder(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    _clear_embedding_env(monkeypatch)

    embedder = local_embedder.build_embedder()

    assert isinstance(embedder, HashingEmbedder)
    assert embedder.name == "local-hashing-v1"


def test_build_embedder_reads_setup_sentence_transformer_config(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "models" / "sentence-transformers"
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "embedder": "sentence-transformers",
                "embedding_model": "all-MiniLM-L6-v2",
                "embedding_cache": str(cache),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    _clear_embedding_env(monkeypatch)
    monkeypatch.setattr(local_embedder, "_semantic_runtime_installed", lambda: True)

    embedder = local_embedder.build_embedder()

    assert isinstance(embedder, SentenceTransformerEmbedder)
    assert embedder.model_name == "all-MiniLM-L6-v2"
    assert embedder.cache_folder == str(cache)


@pytest.mark.parametrize(
    "choice",
    [
        "auto",
        "best",
        "semantic",
        "sentence-transformers",
        "sentence_transformers",
        "sbert",
        "minilm",
        "all-minilm-l6-v2",
    ],
)
def test_semantic_embedder_aliases_fall_back_to_hashing_when_unavailable(
    tmp_path, monkeypatch: pytest.MonkeyPatch, choice: str
) -> None:
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    _clear_embedding_env(monkeypatch)
    monkeypatch.setenv("CONTEXT_ENGINE_EMBEDDER", choice)
    monkeypatch.setattr(local_embedder, "_semantic_runtime_installed", lambda: False)

    embedder = local_embedder.build_embedder()

    assert isinstance(embedder, HashingEmbedder)


def test_onnx_runtime_alone_selects_the_semantic_embedder(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The `embeddings` extra installs ONNX Runtime and not sentence-transformers."""
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    _clear_embedding_env(monkeypatch)
    monkeypatch.setenv("CONTEXT_ENGINE_EMBEDDER", "auto")
    monkeypatch.setattr(
        local_embedder, "_sentence_transformers_installed", lambda: False
    )
    monkeypatch.setattr(local_embedder, "onnx_runtime_installed", lambda: True)

    assert isinstance(local_embedder.build_embedder(), SentenceTransformerEmbedder)

    monkeypatch.setattr(local_embedder, "onnx_runtime_installed", lambda: False)

    assert isinstance(local_embedder.build_embedder(), HashingEmbedder)


def test_known_sentence_transformer_dimension_does_not_load_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_load(_self):
        raise AssertionError("dimensions should not load the model")

    monkeypatch.setattr(SentenceTransformerEmbedder, "_get_model", fail_load)

    embedder = SentenceTransformerEmbedder(model_name="all-MiniLM-L6-v2")

    assert embedder.dimensions == 384


def test_sentence_transformer_prepare_suppresses_nested_progress(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, object] = {}

    class _FakeEmbedding:
        def tolist(self) -> list[float]:
            return [0.1, 0.2, 0.3]

    class _FakeSentenceTransformer:
        def __init__(self, model_name: str, **kwargs: object) -> None:
            calls["model_name"] = model_name
            calls["kwargs"] = kwargs
            calls["init_progress_env"] = os.getenv("HF_HUB_DISABLE_PROGRESS_BARS")

        def encode(self, text: str, **kwargs: object) -> _FakeEmbedding:
            calls["encode_text"] = text
            calls["encode_kwargs"] = kwargs
            calls["encode_progress_env"] = os.getenv("HF_HUB_DISABLE_PROGRESS_BARS")
            return _FakeEmbedding()

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = _FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    monkeypatch.delenv("HF_HUB_DISABLE_PROGRESS_BARS", raising=False)

    embedder = SentenceTransformerEmbedder(
        model_name="test-model",
        cache_folder=str(tmp_path),
        runtime="torch",
    )
    metadata = embedder.prepare()

    assert calls["model_name"] == "test-model"
    assert calls["init_progress_env"] == "1"
    assert calls["encode_progress_env"] == "1"
    assert calls["encode_kwargs"] == {"show_progress_bar": False}
    assert metadata["dimensions"] == 3
    assert os.getenv("HF_HUB_DISABLE_PROGRESS_BARS") is None


#: Token vectors the stand-in ONNX model returns, by token id. Id 0 is what the
#: encoder pads with; its row is huge so pooling over padding cannot pass.
_TOKEN_VECTORS = (
    (900.0, 900.0, 900.0),
    (0.0, 0.0, 1.0),
    (1.0, 0.0, 0.0),
    (0.0, 2.0, 0.0),
    (3.0, 0.0, 4.0),
    (1.0, 1.0, 1.0),
)
_VOCAB = {"[PAD]": 0, "[UNK]": 1, "a": 2, "b": 3, "c": 4, "d": 5}


def _onnx_model_directory(
    root,
    monkeypatch: pytest.MonkeyPatch,
    *,
    modules=("Transformer", "Pooling", "Normalize"),
):
    """A sentence-transformers model directory whose ONNX graph is a stand-in.

    The tokenizer and configuration files are real; only the inference session
    is replaced, by one that returns ``_TOKEN_VECTORS`` for each token id.
    """
    np = pytest.importorskip("numpy")
    onnxruntime = pytest.importorskip("onnxruntime")
    tokenizers = pytest.importorskip("tokenizers")

    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(_VOCAB, "[UNK]"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    root.mkdir()
    tokenizer.save(str(root / "tokenizer.json"))
    (root / "onnx").mkdir()
    (root / "onnx" / "model.onnx").write_bytes(b"stand-in")
    paths = {"Transformer": "", "Pooling": "1_Pooling", "Normalize": "2_Normalize"}
    (root / "modules.json").write_text(
        json.dumps(
            [
                {
                    "idx": idx,
                    "path": paths.get(kind, f"{idx}_{kind}"),
                    "type": f"sentence_transformers.models.{kind}",
                }
                for idx, kind in enumerate(modules)
            ]
        )
    )
    (root / "sentence_bert_config.json").write_text(json.dumps({"max_seq_length": 4}))
    (root / "1_Pooling").mkdir()
    (root / "1_Pooling" / "config.json").write_text(
        json.dumps({"pooling_mode_cls_token": False, "pooling_mode_mean_tokens": True})
    )

    class _Session:
        def __init__(self, path: str, **_kwargs: object) -> None:
            assert path == str(root / "onnx" / "model.onnx")

        def get_inputs(self):
            return [types.SimpleNamespace(name="input_ids")]

        def get_outputs(self):
            return [types.SimpleNamespace(shape=["batch", "sequence", 3])]

        def run(self, _outputs, feed):
            assert feed["attention_mask"].shape == feed["input_ids"].shape
            return [np.asarray(_TOKEN_VECTORS, dtype=np.float32)[feed["input_ids"]]]

    monkeypatch.setattr(onnxruntime, "InferenceSession", _Session)
    return root


def _mean_unit_vector(tokens: str) -> tuple[float, ...]:
    rows = [_TOKEN_VECTORS[_VOCAB[token]] for token in tokens.split()]
    mean = [sum(column) / len(rows) for column in zip(*rows)]
    norm = sum(x * x for x in mean) ** 0.5
    return tuple(x / norm for x in mean)


def test_onnx_runtime_embeds_without_sentence_transformers(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _onnx_model_directory(tmp_path / "model", monkeypatch)
    # Importing sentence-transformers (and so torch) now fails.
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    # More texts than one batch, of unequal length, the longest past the limit.
    texts = ["a", "a b c d a b", "b c", "c", "d d d", "a b", "b"]

    embedder = SentenceTransformerEmbedder(model_name=str(model))
    vectors = embedder.embed_many(texts)

    expected = [_mean_unit_vector(text) for text in texts]
    expected[1] = _mean_unit_vector("a b c d")
    assert vectors == [pytest.approx(row, abs=1e-6) for row in expected]
    assert embedder.embed("b c") == pytest.approx(expected[2], abs=1e-6)
    assert embedder.prepare()["runtime"] == "onnx"
    # The graph and the resource index key stored vectors on these two.
    torch_embedder = SentenceTransformerEmbedder(model_name=str(model), runtime="torch")
    assert embedder.name == torch_embedder.name
    assert embedder.dimensions == 3


@pytest.mark.parametrize("reason", ["no_onnx_export", "unsupported_layout"])
def test_auto_runtime_falls_back_to_torch_when_onnx_cannot_run_the_model(
    tmp_path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    if reason == "no_onnx_export":
        model = _onnx_model_directory(tmp_path / "model", monkeypatch)
        (model / "onnx" / "model.onnx").unlink()
    else:
        model = _onnx_model_directory(
            tmp_path / "model", monkeypatch, modules=("Transformer", "Pooling", "Dense")
        )

    class _FakeSentenceTransformer:
        def __init__(self, model_name: str, **_kwargs: object) -> None:
            self.model_name = model_name

        def encode(self, _text: str, **_kwargs: object):
            return types.SimpleNamespace(tolist=lambda: [0.0, 1.0])

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = _FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    embedder = SentenceTransformerEmbedder(model_name=str(model))

    assert embedder.embed("a b") == (0.0, 1.0)
    assert embedder.prepare()["runtime"] == "torch"

    with pytest.raises(RuntimeError):
        SentenceTransformerEmbedder(model_name=str(model), runtime="onnx").embed("a")


def test_a_model_onnx_cannot_run_names_the_torch_extra_when_torch_is_absent(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _onnx_model_directory(tmp_path / "model", monkeypatch)
    (model / "onnx" / "model.onnx").unlink()
    # Importing sentence-transformers (and so torch) now fails.
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    with pytest.raises(RuntimeError, match=r"potpie\[embeddings-torch\]"):
        SentenceTransformerEmbedder(model_name=str(model)).embed("a b")


def test_a_model_that_cannot_be_downloaded_does_not_send_the_user_to_torch(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnxruntime")
    huggingface_hub = pytest.importorskip("huggingface_hub")

    def offline(*_args: object, **_kwargs: object) -> str:
        raise OSError("no network")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", offline)
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    embedder = SentenceTransformerEmbedder(
        model_name="all-MiniLM-L6-v2", cache_folder=str(tmp_path)
    )

    with pytest.raises(RuntimeError, match="could not be downloaded") as raised:
        embedder.embed("a b")

    assert "embeddings-torch" not in str(raised.value)


def test_quiet_transformer_progress_suppresses_loader_noise(
    recwarn: pytest.WarningsRecorder,
) -> None:
    records: list[logging.LogRecord] = []
    noisy_logger = logging.getLogger("sentence_transformers.base.model")

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _ListHandler()
    old_level = noisy_logger.level
    noisy_logger.setLevel(logging.INFO)
    noisy_logger.addHandler(handler)
    try:
        with local_embedder._quiet_transformer_progress():
            noisy_logger.warning("Loading SentenceTransformer model")
            warnings.warn(
                "Warning: You are sending unauthenticated requests to the HF Hub.",
                UserWarning,
                stacklevel=1,
            )
    finally:
        noisy_logger.removeHandler(handler)
        noisy_logger.setLevel(old_level)

    assert records == []
    assert list(recwarn) == []


def test_setup_config_persists_embedding_defaults(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_embedding_env(monkeypatch)
    service = LocalConfigService(home=tmp_path)

    service.write_defaults(
        SetupPlan(
            embeddings="sentence-transformers",
            embedding_model="all-MiniLM-L6-v2",
        )
    )

    data = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert data["embedder"] == "sentence-transformers"
    assert data["embedding_model"] == "all-MiniLM-L6-v2"
    assert data["embedding_cache"] == str(tmp_path / "models" / "sentence-transformers")


@pytest.mark.parametrize("mode", ["none", "off", "local", "hashing", "default"])
def test_a_mode_that_caches_nothing_records_no_cache_location(
    tmp_path, monkeypatch: pytest.MonkeyPatch, mode
) -> None:
    """A path nothing will ever write to is a guess, not a location: the
    hashing embedder and ``--embeddings none`` hold no model weights."""
    _clear_embedding_env(monkeypatch)
    service = LocalConfigService(home=tmp_path)

    service.write_defaults(SetupPlan(embeddings=mode))

    data = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert "embedding_cache" not in data


def test_the_recorded_cache_is_the_one_the_runtime_resolves(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The environment override wins at runtime, so it is what config records."""
    _clear_embedding_env(monkeypatch)
    override = tmp_path / "shared-weights"
    monkeypatch.setenv(local_embedder.EMBEDDING_CACHE_ENV, str(override))
    service = LocalConfigService(home=tmp_path)

    service.write_defaults(SetupPlan(embeddings="sentence-transformers"))

    data = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert data["embedding_cache"] == str(override)
    assert local_embedder.default_sentence_transformer_cache() == str(override)


def test_setup_reports_semantic_alias_hashing_fallback() -> None:
    orchestrator = _setup_orchestrator_with_embedder(HashingEmbedder())

    step = orchestrator._embedding_model(SetupPlan(embeddings="auto"))  # noqa: SLF001

    assert step.state == FAILED
    assert step.detail.startswith(
        "sentence-transformers is unavailable; using local-hashing-v1"
    )
    assert "potpie[embeddings]" in step.detail
    assert step.metadata["fallback"] == "local-hashing-v1"


def test_explicit_sentence_transformers_without_the_extra_names_it(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    _clear_embedding_env(monkeypatch)
    monkeypatch.setenv("CONTEXT_ENGINE_EMBEDDER", "sentence-transformers")
    monkeypatch.setattr(local_embedder, "_semantic_runtime_installed", lambda: False)

    with caplog.at_level(logging.WARNING, logger=local_embedder.logger.name):
        embedder = local_embedder.build_embedder()

    assert isinstance(embedder, HashingEmbedder)
    assert "potpie[embeddings]" in caplog.text


def test_auto_without_the_extra_falls_back_quietly(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """`auto` is the setup default; it must not warn on every command."""
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    _clear_embedding_env(monkeypatch)
    monkeypatch.setenv("CONTEXT_ENGINE_EMBEDDER", "auto")
    monkeypatch.setattr(local_embedder, "_semantic_runtime_installed", lambda: False)

    with caplog.at_level(logging.WARNING, logger=local_embedder.logger.name):
        embedder = local_embedder.build_embedder()

    assert isinstance(embedder, HashingEmbedder)
    assert caplog.text == ""


def test_setup_defaults_to_auto_embeddings(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from potpie.cli.commands.bootstrap import _setup_embeddings_choice

    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    _clear_embedding_env(monkeypatch)

    assert _setup_embeddings_choice(None) == "auto"
    assert _setup_embeddings_choice("sbert") == "sentence-transformers"


def test_setup_embedding_model_metadata_preserves_resolved_model() -> None:
    class _PreparedEmbedder:
        name = "prepared-embedder"

        def prepare(self) -> dict[str, object]:
            return {"model": "", "cache_folder": None}

    orchestrator = _setup_orchestrator_with_embedder(_PreparedEmbedder())

    step = orchestrator._embedding_model(  # noqa: SLF001
        SetupPlan(embeddings="sentence-transformers", embedding_model="fallback-model")
    )

    assert step.state == DONE
    assert step.detail == "fallback-model ready"
    assert step.metadata["model"] == "fallback-model"


def _setup_orchestrator_with_embedder(embedder: object) -> DefaultSetupOrchestrator:
    backend = MagicMock()
    backend.embedder = embedder
    return DefaultSetupOrchestrator(
        config=MagicMock(),
        installer=MagicMock(),
        backend=backend,
        pots=MagicMock(),
        state_store=MagicMock(),
        migrator=MagicMock(),
        daemon=MagicMock(),
        auth=MagicMock(),
        skills=MagicMock(),
    )
