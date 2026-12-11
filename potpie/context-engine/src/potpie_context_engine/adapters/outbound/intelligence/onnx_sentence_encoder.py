"""Run a sentence-transformers model on ONNX Runtime, without importing torch.

A sentence-transformers hub repository usually ships an ONNX export of its
transformer next to the torch weights. Running that export directly gives the
same vectors as ``SentenceTransformer.encode`` (float32 weights, same
tokenizer, same pooling) while the process never loads torch: measured on
``all-MiniLM-L6-v2``, one query embeds in 2.2 ms instead of 5.9 ms and resident
memory after load is 254 MB instead of 950 MB.

Only the plain layout is supported: a transformer, mean or CLS pooling, and an
optional normalize step. Anything else raises :class:`OnnxEncoderUnavailable`,
and the caller falls back to sentence-transformers.
"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ONNX_MODEL = "onnx/model.onnx"
_REQUIRED_MODULES = ("onnxruntime", "tokenizers", "huggingface_hub", "numpy")
#: Texts per inference call. Small on purpose: on CPU a larger batch is slower
#: and its attention buffers cost memory. Measured on 800-character passages
#: with two threads: 4 gives 37.0 texts/s at 290 MB peak, 32 gives 31.7 at 765 MB.
_BATCH_SIZE = 4
_MODULE_PREFIX = "sentence_transformers.models."


class OnnxEncoderUnavailable(RuntimeError):
    """This model cannot run on ONNX Runtime here; the message says why."""


class OnnxModelUnreachable(OnnxEncoderUnavailable):
    """The model's files are not cached and could not be downloaded.

    Kept apart because another runtime does not repair it: torch would need
    the same download.
    """


def onnx_runtime_installed() -> bool:
    return all(importlib.util.find_spec(name) for name in _REQUIRED_MODULES)


@dataclass(slots=True)
class OnnxSentenceEncoder:
    """A loaded model. ``encode`` mirrors ``SentenceTransformer.encode``."""

    _session: Any
    _tokenizer: Any
    _input_names: frozenset[str]
    _pooling: str
    _normalize: bool
    _dimensions: int

    def get_embedding_dimension(self) -> int:
        return self._dimensions

    def encode(self, inputs: str | list[str], **_ignored: object) -> Any:
        """One vector for a string, or one row per text for a list."""
        import numpy as np

        if isinstance(inputs, str):
            return self.encode([inputs])[0]
        out = np.empty((len(inputs), self._dimensions), dtype=np.float32)
        # Each batch pads to its longest text, so batch texts of similar length.
        order = sorted(range(len(inputs)), key=lambda i: -len(inputs[i]))
        for start in range(0, len(order), _BATCH_SIZE):
            rows = order[start : start + _BATCH_SIZE]
            out[rows] = self._encode_batch([inputs[i] for i in rows])
        return out

    def _encode_batch(self, texts: list[str]) -> Any:
        import numpy as np

        encodings = self._tokenizer.encode_batch(texts)
        width = max(len(encoding.ids) for encoding in encodings)
        # Padding is masked out of attention and pooling, so its id is arbitrary.
        ids = np.zeros((len(texts), width), dtype=np.int64)
        mask = np.zeros((len(texts), width), dtype=np.int64)
        for row, encoding in enumerate(encodings):
            ids[row, : len(encoding.ids)] = encoding.ids
            mask[row, : len(encoding.ids)] = 1
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = self._session.run(None, feed)[0]
        if self._pooling == "cls":
            pooled = hidden[:, 0]
        else:
            weights = mask[..., None].astype(np.float32)
            pooled = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
        if self._normalize:
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            pooled = pooled / np.maximum(norms, 1e-12)
        return pooled


def load_onnx_encoder(
    model_name: str, *, cache_folder: str | None = None
) -> OnnxSentenceEncoder:
    """Load ``model_name`` from a local directory or the Hugging Face hub.

    ``cache_folder`` is the hub cache sentence-transformers uses, so both
    runtimes share one copy of the tokenizer and configuration files.
    """
    if not onnx_runtime_installed():
        raise OnnxEncoderUnavailable("onnxruntime is not installed")
    root = _model_directory(model_name, cache_folder)
    try:
        modules = _read_json(root / "modules.json")
        kinds = [str(row["type"]).removeprefix(_MODULE_PREFIX) for row in modules]
        if kinds[:2] != ["Transformer", "Pooling"] or kinds[2:] not in (
            [],
            ["Normalize"],
        ):
            raise OnnxEncoderUnavailable(f"unsupported model layout: {kinds}")
        pooling = _pooling_mode(
            _read_json(root / str(modules[1]["path"]) / "config.json")
        )
        max_length = _read_json(root / "sentence_bert_config.json")["max_seq_length"]
    except (KeyError, TypeError, AttributeError) as exc:
        raise OnnxEncoderUnavailable("unexpected model configuration") from exc
    if not isinstance(max_length, int) or max_length <= 0:
        raise OnnxEncoderUnavailable("the model does not state max_seq_length")

    import onnxruntime
    from tokenizers import Tokenizer

    try:
        tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        session = onnxruntime.InferenceSession(
            str(root / _ONNX_MODEL), providers=["CPUExecutionProvider"]
        )
    except Exception as exc:  # noqa: BLE001 - any load failure means "use torch".
        raise OnnxEncoderUnavailable(f"the ONNX model did not load: {exc}") from exc
    # The shipped tokenizer file pads to a fixed length and may truncate
    # shorter than the model allows; sentence-transformers overrides both.
    tokenizer.enable_truncation(max_length=max_length)
    tokenizer.no_padding()
    shape = session.get_outputs()[0].shape
    if len(shape) != 3 or not isinstance(shape[2], int):
        raise OnnxEncoderUnavailable(f"unexpected ONNX output shape: {shape}")
    return OnnxSentenceEncoder(
        _session=session,
        _tokenizer=tokenizer,
        _input_names=frozenset(node.name for node in session.get_inputs()),
        _pooling=pooling,
        _normalize=kinds[-1] == "Normalize",
        _dimensions=shape[2],
    )


def _model_directory(model_name: str, cache_folder: str | None) -> Path:
    local = Path(model_name).expanduser()
    if local.is_dir():
        if not (local / _ONNX_MODEL).is_file():
            raise OnnxEncoderUnavailable(f"{local} has no {_ONNX_MODEL}")
        return local

    from huggingface_hub import snapshot_download

    repo_id = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
    files = [
        _ONNX_MODEL,
        f"{_ONNX_MODEL}_data",
        "tokenizer.json",
        "modules.json",
        "sentence_bert_config.json",
        "*_Pooling/config.json",
    ]
    cache_dir = str(Path(cache_folder).expanduser()) if cache_folder else None
    # Look in the cache first: once the files are there, loading needs no network.
    for local_files_only in (True, False):
        try:
            root = Path(
                snapshot_download(
                    repo_id,
                    cache_dir=cache_dir,
                    allow_patterns=files,
                    local_files_only=local_files_only,
                )
            )
        except Exception as exc:  # noqa: BLE001 - offline, missing repo, no access.
            if local_files_only:
                continue
            raise OnnxModelUnreachable(
                f"{repo_id} could not be downloaded: {exc}"
            ) from exc
        if (root / _ONNX_MODEL).is_file():
            return root
    raise OnnxEncoderUnavailable(f"{repo_id} has no {_ONNX_MODEL}")


def _pooling_mode(config: dict[str, Any]) -> str:
    enabled = {
        key.removeprefix("pooling_mode_")
        for key, value in config.items()
        if key.startswith("pooling_mode_") and value is True
    }
    if enabled == {"mean_tokens"}:
        return "mean"
    if enabled == {"cls_token"}:
        return "cls"
    raise OnnxEncoderUnavailable(f"unsupported pooling: {sorted(enabled)}")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise OnnxEncoderUnavailable(f"{path.name} is missing or unreadable") from exc


__all__ = [
    "OnnxEncoderUnavailable",
    "OnnxModelUnreachable",
    "OnnxSentenceEncoder",
    "load_onnx_encoder",
    "onnx_runtime_installed",
]
