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
    OnnxEmbedder,
)
from potpie.config.local import LocalConfigService
from potpie.setup.orchestrator import (
    DefaultSetupOrchestrator,
)
from potpie_context_engine.core.lifecycle import DONE, FAILED, SKIPPED, SetupPlan

pytestmark = pytest.mark.unit


def _clear_embedding_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "CONTEXT_ENGINE_EMBEDDER",
        "CONTEXT_ENGINE_EMBEDDING_MODEL",
        "CONTEXT_ENGINE_EMBEDDING_CACHE",
        "CONTEXT_ENGINE_EMBEDDING_DIMENSIONS",
        "CONTEXT_ENGINE_EMBEDDING_DEVICE",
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


def test_build_embedder_reads_setup_config(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 2.0.x config says `sentence-transformers`; it now selects the ONNX model."""
    cache = tmp_path / "models" / "sentence-transformers"
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "embedder": "sentence-transformers",
                "embedding_model": "all-MiniLM-L6-v2",
                "embedding_cache": str(cache),
                "embedding_device": "cpu",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    _clear_embedding_env(monkeypatch)
    monkeypatch.setattr(local_embedder, "_fastembed_installed", lambda: True)

    embedder = local_embedder.build_embedder()

    assert isinstance(embedder, OnnxEmbedder)
    assert embedder.model_name == "all-MiniLM-L6-v2"
    assert embedder.cache_folder == str(cache)
    assert embedder.device == "cpu"


def test_onnx_embedder_keeps_the_torch_embedders_index_identity() -> None:
    """The resource index re-embeds every vector when the name or dimensions
    change. ONNX MiniLM gives the same vectors, so an index built by 2.0.x
    with sentence-transformers must keep them."""
    embedder = OnnxEmbedder(model_name="all-MiniLM-L6-v2")

    assert embedder.name == "sentence-transformers/all-MiniLM-L6-v2"
    assert embedder.dimensions == 384
    assert embedder.calibrated is True
    assert embedder.fastembed_model == "sentence-transformers/all-MiniLM-L6-v2"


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
    monkeypatch.setattr(local_embedder, "_fastembed_installed", lambda: False)

    embedder = local_embedder.build_embedder()

    assert isinstance(embedder, HashingEmbedder)


def _fake_fastembed(
    monkeypatch: pytest.MonkeyPatch, *, providers: list[str], warn: str | None = None
) -> dict[str, object]:
    """Install a fake ``fastembed`` that records how the model was built."""
    calls: dict[str, object] = {}

    class _Session:
        def get_providers(self) -> list[str]:
            return providers

    class _Vector:
        def tolist(self) -> list[float]:
            return [0.6, 0.8]

    class _FakeTextEmbedding:
        def __init__(self, model_name: str, **kwargs: object) -> None:
            calls["model_name"] = model_name
            calls["kwargs"] = kwargs
            calls["progress_env"] = os.getenv("HF_HUB_DISABLE_PROGRESS_BARS")
            self.model = types.SimpleNamespace(model=_Session())
            if warn:
                warnings.warn(warn, RuntimeWarning, stacklevel=1)

        def embed(self, texts, batch_size: int = 256):
            calls["texts"] = list(texts)
            return [_Vector() for _ in texts]

    class _Device:
        CPU, CUDA, AUTO = "cpu", "cuda", "auto"

    fastembed = types.ModuleType("fastembed")
    fastembed.TextEmbedding = _FakeTextEmbedding
    common = types.ModuleType("fastembed.common")
    common_types = types.ModuleType("fastembed.common.types")
    common_types.Device = _Device
    loguru = types.ModuleType("loguru")
    loguru.logger = types.SimpleNamespace(
        disable=lambda name: calls.setdefault("loguru_disabled", name)
    )
    for name, module in (
        ("fastembed", fastembed),
        ("fastembed.common", common),
        ("fastembed.common.types", common_types),
        ("loguru", loguru),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delenv("HF_HUB_DISABLE_PROGRESS_BARS", raising=False)
    return calls


def test_onnx_prepare_loads_quietly_and_reports_the_cpu(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _fake_fastembed(monkeypatch, providers=["CPUExecutionProvider"])

    embedder = OnnxEmbedder(
        model_name="all-MiniLM-L6-v2", device="cpu", cache_folder=str(tmp_path)
    )
    metadata = embedder.prepare()

    assert calls["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert calls["kwargs"] == {"cuda": "cpu", "cache_dir": str(tmp_path)}
    assert calls["progress_env"] == "1"
    assert calls["loguru_disabled"] == "fastembed"
    assert metadata["device"] == "cpu"
    assert metadata["dimensions"] == 2
    assert "cuda_unavailable" not in metadata
    assert os.getenv("HF_HUB_DISABLE_PROGRESS_BARS") is None


def test_onnx_reports_the_gpu_it_runs_on(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_fastembed(
        monkeypatch, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )

    metadata = OnnxEmbedder(device="auto").prepare()

    assert calls["kwargs"] == {"cuda": "auto"}
    assert metadata["device"] == "cuda"


def test_onnx_cuda_fallback_names_the_reason(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    reason = (
        "Attempt to set CUDAExecutionProvider failed. Current providers: "
        "['CPUExecutionProvider']."
    )
    _fake_fastembed(monkeypatch, providers=["CPUExecutionProvider"], warn=reason)

    with caplog.at_level(logging.WARNING, logger=local_embedder.logger.name):
        metadata = OnnxEmbedder(device="cuda").prepare()

    assert metadata["device"] == "cpu"
    assert metadata["cuda_unavailable"] == reason
    assert reason in caplog.text


def test_concurrent_first_loads_build_one_model_and_keep_logging_on(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import threading
    import time

    calls = _fake_fastembed(monkeypatch, providers=["CPUExecutionProvider"])
    fastembed = sys.modules["fastembed"]
    real = fastembed.TextEmbedding
    builds: list[int] = []

    class _SlowTextEmbedding(real):
        def __init__(self, model_name: str, **kwargs: object) -> None:
            builds.append(1)
            time.sleep(0.05)
            super().__init__(model_name, **kwargs)

    monkeypatch.setattr(fastembed, "TextEmbedding", _SlowTextEmbedding)
    embedder = OnnxEmbedder(device="cpu")
    threads = [threading.Thread(target=embedder.embed, args=("x",)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert builds == [1]
    assert calls["texts"] == ["x"]
    with caplog.at_level(logging.WARNING, logger="potpie.unrelated"):
        logging.getLogger("potpie.unrelated").warning("still heard")
    assert "still heard" in caplog.text


def test_embedding_device_comes_from_env_then_config(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    _clear_embedding_env(monkeypatch)
    assert local_embedder.configured_embedding_device() == "auto"

    (tmp_path / "config.json").write_text(
        json.dumps({"embedding_device": "cpu"}), encoding="utf-8"
    )
    assert local_embedder.configured_embedding_device() == "cpu"

    monkeypatch.setenv(local_embedder.EMBEDDING_DEVICE_ENV, "cuda")
    assert local_embedder.configured_embedding_device() == "cuda"


def test_quiet_model_loading_suppresses_loader_noise(
    recwarn: pytest.WarningsRecorder,
) -> None:
    records: list[logging.LogRecord] = []
    noisy_logger = logging.getLogger("huggingface_hub.file_download")

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _ListHandler()
    # Like huggingface_hub's own loggers: no level of their own, so they inherit.
    old_level = noisy_logger.level
    noisy_logger.setLevel(logging.NOTSET)
    noisy_logger.addHandler(handler)
    try:
        with local_embedder._quiet_model_loading():
            noisy_logger.warning("Downloading model files")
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
    assert data["embedding_cache"] == str(tmp_path / "models" / "onnx")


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
    assert local_embedder.default_embedding_cache() == str(override)


def test_base_install_reports_the_builtin_embedder_as_information() -> None:
    """`auto` is the default and the base install leaves the extra out on
    purpose, so setup must not mark the step failed."""
    orchestrator = _setup_orchestrator_with_embedder(HashingEmbedder())

    step = orchestrator._embedding_model(SetupPlan(embeddings="auto"))  # noqa: SLF001

    assert step.state == SKIPPED
    assert step.detail.startswith("using the built-in local-hashing-v1 embedder")
    assert "potpie[embeddings]" in step.detail
    assert step.metadata["fallback"] == "local-hashing-v1"


def test_an_explicit_semantic_choice_without_the_extra_fails_the_step() -> None:
    orchestrator = _setup_orchestrator_with_embedder(HashingEmbedder())

    step = orchestrator._embedding_model(  # noqa: SLF001
        SetupPlan(embeddings="sentence-transformers")
    )

    assert step.state == FAILED
    assert "potpie[embeddings]" in step.detail


@pytest.mark.parametrize(
    ("device", "gpu_present", "hint_shown"),
    [("cpu", True, True), ("cpu", False, False), ("cuda", True, False)],
)
def test_setup_suggests_the_gpu_extra_only_on_cpu_with_an_nvidia_gpu(
    monkeypatch: pytest.MonkeyPatch, device: str, gpu_present: bool, hint_shown: bool
) -> None:
    from potpie.setup import orchestrator as orchestrator_module

    class _Prepared:
        name = "sentence-transformers/all-MiniLM-L6-v2"

        def prepare(self) -> dict[str, object]:
            return {"model": "all-MiniLM-L6-v2", "device": device}

    monkeypatch.setattr(orchestrator_module, "_nvidia_gpu_present", lambda: gpu_present)
    orchestrator = _setup_orchestrator_with_embedder(_Prepared())

    step = orchestrator._embedding_model(SetupPlan(embeddings="auto"))  # noqa: SLF001

    assert step.state == DONE
    assert step.detail.startswith(f"all-MiniLM-L6-v2 ready on {device.upper()}")
    assert ("potpie[embeddings-gpu]" in step.detail) is hint_shown


def test_explicit_sentence_transformers_without_the_extra_names_it(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    _clear_embedding_env(monkeypatch)
    monkeypatch.setenv("CONTEXT_ENGINE_EMBEDDER", "sentence-transformers")
    monkeypatch.setattr(local_embedder, "_fastembed_installed", lambda: False)

    with caplog.at_level(logging.WARNING, logger=local_embedder.logger.name):
        embedder = local_embedder.build_embedder()

    assert isinstance(embedder, HashingEmbedder)
    assert "potpie[embeddings]" in caplog.text


def test_an_unsupported_custom_model_turns_semantic_search_off(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Not hashing: another encoder would invalidate every stored vector and be
    compared against claim vectors from the configured model."""
    pytest.importorskip("fastembed")
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    _clear_embedding_env(monkeypatch)
    monkeypatch.setenv("CONTEXT_ENGINE_EMBEDDER", "sentence-transformers")
    monkeypatch.setenv("CONTEXT_ENGINE_EMBEDDING_MODEL", "acme/internal-encoder")

    with caplog.at_level(logging.WARNING, logger=local_embedder.logger.name):
        embedder = local_embedder.build_embedder()

    assert embedder is None
    assert "acme/internal-encoder" in caplog.text


@pytest.mark.parametrize("choice", ["auto", "sentence-transformers"])
def test_an_upgrade_without_the_extra_keeps_stored_vectors(
    tmp_path, monkeypatch: pytest.MonkeyPatch, choice: str
) -> None:
    """A plain `pip install -U potpie` leaves 2.0.x's sentence-transformers and
    no fastembed. Hashing would change the index identity and clear every
    MiniLM vector, so semantic search turns off instead."""
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    _clear_embedding_env(monkeypatch)
    monkeypatch.setenv("CONTEXT_ENGINE_EMBEDDER", choice)
    monkeypatch.setattr(local_embedder, "_fastembed_installed", lambda: False)
    real_find_spec = local_embedder.importlib.util.find_spec
    monkeypatch.setattr(
        local_embedder.importlib.util,
        "find_spec",
        lambda name, *a: (
            object() if name == "sentence_transformers" else real_find_spec(name, *a)
        ),
    )

    assert local_embedder.build_embedder() is None


def test_auto_without_the_extra_falls_back_quietly(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """`auto` is the setup default; it must not warn on every command."""
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    _clear_embedding_env(monkeypatch)
    monkeypatch.setenv("CONTEXT_ENGINE_EMBEDDER", "auto")
    monkeypatch.setattr(local_embedder, "_fastembed_installed", lambda: False)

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


@pytest.mark.parametrize("saved", ["acme/internal-encoder", "all-MiniLM-L6-v2"])
def test_setup_fails_an_unsupported_model_and_says_where_to_fix_it(
    tmp_path, monkeypatch: pytest.MonkeyPatch, saved: str
) -> None:
    """config set fixes a saved model; an override from the environment or the
    flag wins over config.json, so the fix there is to unset it."""
    pytest.importorskip("fastembed")
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    _clear_embedding_env(monkeypatch)
    (tmp_path / "config.json").write_text(
        json.dumps({"embedding_model": saved}), encoding="utf-8"
    )
    monkeypatch.setenv("CONTEXT_ENGINE_EMBEDDING_MODEL", "acme/internal-encoder")
    orchestrator = _setup_orchestrator_with_embedder(None)

    step = orchestrator._embedding_model(  # noqa: SLF001
        SetupPlan(
            embeddings="sentence-transformers", embedding_model="acme/internal-encoder"
        )
    )

    assert step.state == FAILED
    assert "semantic search is off" in step.detail
    saved_fix = "potpie config set embedding_model all-MiniLM-L6-v2" in step.detail
    override_fix = "CONTEXT_ENGINE_EMBEDDING_MODEL" in step.detail
    assert (saved_fix, override_fix) == (
        (True, False) if saved == "acme/internal-encoder" else (False, True)
    )


@pytest.mark.parametrize(("mode", "state"), [("auto", SKIPPED), ("sbert", FAILED)])
def test_setup_reports_an_upgrade_without_the_extra(
    monkeypatch: pytest.MonkeyPatch, mode: str, state: str
) -> None:
    from potpie.setup import orchestrator as orchestrator_module

    monkeypatch.setattr(
        orchestrator_module, "upgraded_without_embeddings_extra", lambda: True
    )
    orchestrator = _setup_orchestrator_with_embedder(None)

    step = orchestrator._embedding_model(SetupPlan(embeddings=mode))  # noqa: SLF001

    assert step.state == state
    assert "potpie[embeddings]" in step.detail
    assert "stored vectors stay" in step.detail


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


def test_deferred_run_leaves_embeddings_for_prepare_embeddings() -> None:
    class _PreparedEmbedder:
        name = "prepared-embedder"

        def prepare(self) -> dict[str, object]:
            return {"model": "m"}

    orchestrator = _setup_orchestrator_with_embedder(_PreparedEmbedder())
    plan = SetupPlan(repo=None, embeddings="sentence-transformers")

    report = orchestrator.run(plan, defer_embeddings=True)
    step = orchestrator.prepare_embeddings(plan)

    assert "embeddings.model" not in [s.step for s in report.steps]
    assert (step.step, step.state, step.hard) == ("embeddings.model", DONE, False)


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


@pytest.mark.parametrize(
    ("mode", "shown"),
    [("sentence-transformers", True), ("auto", False)],
)
def test_setup_names_an_explicit_model_it_cannot_load(
    mode: str, shown: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    from potpie.cli.ui.setup_ux import BackgroundEmbeddings

    orchestrator = _setup_orchestrator_with_embedder(HashingEmbedder())

    BackgroundEmbeddings(orchestrator, SetupPlan(embeddings=mode)).start().finish()

    # An explicit choice says how to fix it; the automatic fallback is quiet.
    assert ("potpie[embeddings]" in capsys.readouterr().out) is shown


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("all-MiniLM-L6-v2", 384),
        ("BAAI/bge-base-en-v1.5", 768),
        # Not in fastembed's registry: only then does configuration decide.
        ("acme/custom-encoder", 1536),
    ],
)
def test_a_model_reports_its_own_size_before_it_loads(
    monkeypatch: pytest.MonkeyPatch, model: str, expected: int
) -> None:
    # Setup can provision the vector index before the model loads; a stale
    # configured size must not give that index the wrong dimensions.
    monkeypatch.setenv("CONTEXT_ENGINE_EMBEDDING_DIMENSIONS", "1536")

    def _size(name: str) -> int:
        sizes = {"BAAI/bge-base-en-v1.5": 768}
        if name not in sizes:
            raise ValueError(f"Embedding size for model {name} was None.")
        return sizes[name]

    fake = types.ModuleType("fastembed")
    fake.TextEmbedding = types.SimpleNamespace(get_embedding_size=_size)
    monkeypatch.setitem(sys.modules, "fastembed", fake)

    assert local_embedder.OnnxEmbedder(model_name=model).dimensions == expected
