"""The curated light corpus contains one scenario per knowledge dimension."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from potpie_context_engine.benchmarks.core.scenario import (
    discover_scenarios,
    load_scenario,
)

import pytest

# tests/unit/benchmarks/test_light_subset.py → ../../../ = context-engine/
BENCHMARKS_ROOT = (
    Path(__file__).resolve().parents[3] / "src" / "potpie_context_engine" / "benchmarks"
)


def _write(tmp_path: Path, body: str, name: str = "s.yaml") -> Path:
    p = tmp_path / name
    p.write_text(body, encoding="utf-8")
    return p


_MINIMAL = """\
id: t_light
use_case: BUG
ingest:
  - {{ event: linear/x.json, at: "0d" }}
query:
  intent: debugging
judge:
  pass_score: 60
  criteria:
    - {{ name: c, weight: 100, pass_threshold: 3, prompt: "ok?" }}
{extra}
"""


def test_loader_defaults_light_to_false(tmp_path: Path):
    s = load_scenario(_write(tmp_path, _MINIMAL.format(extra="")))
    assert s.light is False


def test_loader_picks_up_light_true(tmp_path: Path):
    s = load_scenario(_write(tmp_path, _MINIMAL.format(extra="light: true\n")))
    assert s.light is True


def test_loader_picks_up_light_false_explicit(tmp_path: Path):
    s = load_scenario(_write(tmp_path, _MINIMAL.format(extra="light: false\n")))
    assert s.light is False


@pytest.mark.source_contract
def test_corpus_has_one_light_scenario_per_dimension():
    scenarios = discover_scenarios(BENCHMARKS_ROOT)
    light = [s for s in scenarios if s.light]
    by_dim = Counter(s.use_case for s in light)
    assert dict(by_dim) == {"PREF": 1, "INFRA": 1, "TIME": 1, "BUG": 1, "COMBO": 1}, (
        f"each dimension must have exactly one light scenario; got {dict(by_dim)}"
    )
