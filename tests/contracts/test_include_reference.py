"""The include families of the Python engine, frozen for the Rust port.

The Rust test ``crates/potpie-core/tests/include_reference.rs`` reads the same
file. After a deliberate change::

    uv run python -m tests.contracts.test_include_reference
"""

# ruff: noqa: S101 - pytest contract tests use assertions intentionally.

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from potpie_context_engine.application.readers import (
    coding_preferences,
    decisions,
    docs,
    features,
    infra_topology,
    owners,
    prior_bugs,
    timeline_reader,
)
from potpie_context_engine.application.services.envelope_builder import (
    include_rank_weight,
)
from potpie_context_engine.core.agent_context_port import (
    CONTEXT_INCLUDE_VALUES,
    CONTEXT_INTENTS,
    DEFAULT_INTENT_INCLUDES,
)
from potpie_context_engine.core.graph_views import INCLUDE_TO_VIEW

FAMILIES = Path(__file__).with_name("include_families.json")

PREDICATES = {
    "coding_preferences": (
        coding_preferences.CodingPreferencesReader.__dataclass_fields__[
            "predicate"
        ].default,
    ),
    "decisions": decisions._DECISION_PREDICATES,
    "docs": (*docs._DOC_PREDICATES, docs._STRUCTURE_PREDICATE),
    "features": features._FEATURE_PREDICATES,
    "infra_topology": infra_topology._INFRA_PREDICATES,
    "owners": owners._OWNER_PREDICATES,
    "prior_bugs": prior_bugs._BUG_PREDICATES,
    "timeline": timeline_reader._TIMELINE_PREDICATES,
}


def families() -> dict[str, Any]:
    return {
        "includes": {
            name: {
                "predicates": list(PREDICATES.get(name, ())),
                "view": INCLUDE_TO_VIEW[name],
                "weights": {
                    intent: include_rank_weight(name, intent)
                    for intent in sorted(CONTEXT_INTENTS)
                },
            }
            for name in sorted(CONTEXT_INCLUDE_VALUES)
        },
        "intents": {
            intent: list(DEFAULT_INTENT_INCLUDES[intent])
            for intent in sorted(CONTEXT_INTENTS)
        },
    }


def test_the_frozen_families_are_the_engines() -> None:
    assert json.loads(FAMILIES.read_text(encoding="utf-8")) == families()


if __name__ == "__main__":
    FAMILIES.write_text(json.dumps(families(), indent=2) + "\n", encoding="utf-8")
