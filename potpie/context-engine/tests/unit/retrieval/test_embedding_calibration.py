"""Absolute similarity thresholds apply only to the model they were measured on.

``SIMILARITY_BLEND`` and the relevance confidence bands were measured with
``all-MiniLM-L6-v2``. An embedder may call itself ``calibrated`` only for that
model; every other embedder takes the rank-and-coverage fallback the resources
reader already implements for ``similarity_calibrated=False``.
"""

from __future__ import annotations

import pytest

from potpie_context_engine.adapters.outbound.intelligence.local_embedder import (
    DEFAULT_EMBEDDING_MODEL,
    HashingEmbedder,
    OnnxEmbedder,
)
from potpie_context_engine.adapters.outbound.resources.index import (
    SqliteFtsResourceIndex,
    QdrantHybridResourceIndex,
)
from potpie_context_engine.core.ports.resource_index import (
    CALIBRATED_EMBEDDING_MODELS,
    embedding_model_is_calibrated,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("model", "calibrated"),
    [
        ("all-MiniLM-L6-v2", True),
        ("sentence-transformers/all-MiniLM-L6-v2", True),
        ("  ALL-MINILM-L6-V2 ", True),
        ("all-MiniLM-L12-v2", False),
        ("all-mpnet-base-v2", False),
        ("BAAI/bge-small-en-v1.5", False),
        ("", False),
        (None, False),
    ],
)
def test_only_the_measured_model_is_calibrated(model, calibrated) -> None:
    assert embedding_model_is_calibrated(model) is calibrated


@pytest.mark.parametrize(
    ("model", "calibrated"),
    [("all-MiniLM-L6-v2", True), ("all-mpnet-base-v2", False)],
)
def test_onnx_embedder_calibration_follows_its_model(model, calibrated) -> None:
    embedder = OnnxEmbedder(model_name=model)

    assert embedder.calibrated is calibrated
    # Declaring calibration must not load the model.
    assert embedder._model is None


def test_the_default_model_is_the_measured_one() -> None:
    """Changing the default model without re-measuring would silently drop
    every deployment onto the uncalibrated fallback."""
    assert embedding_model_is_calibrated(DEFAULT_EMBEDDING_MODEL)
    assert CALIBRATED_EMBEDDING_MODELS == frozenset({"all-minilm-l6-v2"})


def test_the_hashing_embedder_is_never_calibrated() -> None:
    assert HashingEmbedder().calibrated is False


@pytest.mark.parametrize(
    ("model", "calibrated"),
    [("all-MiniLM-L6-v2", True), ("all-mpnet-base-v2", False)],
)
def test_the_index_reports_its_embedders_calibration(
    tmp_path, model, calibrated
) -> None:
    index = QdrantHybridResourceIndex(
        embedder=OnnxEmbedder(model_name=model), home=tmp_path
    )

    assert index.similarity_calibrated() is calibrated


def test_a_lexical_index_is_never_calibrated(tmp_path) -> None:
    assert SqliteFtsResourceIndex(home=tmp_path).similarity_calibrated() is False


def test_hashing_embedder_embeds_non_latin_text() -> None:
    from potpie_context_engine.adapters.outbound.intelligence.local_embedder import (
        HashingEmbedder,
    )

    embedder = HashingEmbedder()
    for text in ("データベース接続のタイムアウト", "Тайм-аут подключения к базе"):
        assert any(embedder.embed(text))
    assert embedder.embed("snake_case Value") == embedder.embed("snake case value")
    # Devanagari vowel signs are combining marks; dropping them made हि and हा
    # the same word.
    assert embedder.embed("हि") != embedder.embed("हा")


def test_word_overlap_score_ignores_punctuation() -> None:
    from potpie_context_engine.adapters.outbound.graph.canonical_claim_query import (
        embedding_score,
    )

    assert embedding_score("login", "login,") == embedding_score("login", "login")
    # C++ and C# are names of their own, not the word "c".
    assert embedding_score("use C for drivers", "C++") == 0.0
    assert embedding_score("use C# for tools", "c#") > 0.0
    assert embedding_score("Привет, C++ мир", "c++") > 0.0


def test_a_symbol_only_query_matches_facts_that_contain_the_symbol() -> None:
    from potpie_context_engine.adapters.outbound.graph.canonical_claim_query import (
        embedding_score,
    )

    assert embedding_score("dereference with -> here", "->") > 0.0
    assert embedding_score("no arrows here", "->") == 0.0


def test_nan_vector_distance_is_not_a_perfect_match() -> None:
    from potpie_context_engine.adapters.outbound.graph.falkordb_reader import (
        _distance_to_similarity,
    )

    assert _distance_to_similarity(float("nan")) == 0.0
    assert _distance_to_similarity(0.25) == 0.75


def test_a_lone_variation_selector_is_not_a_word() -> None:
    from potpie_context_engine.adapters.outbound.graph.canonical_claim_query import (
        embedding_score,
    )

    assert embedding_score("\u26a0\ufe0f", "\u2764\ufe0f") == 0.0
