"""The graph workbench contract of the Python engine, frozen for the Rust port.

The Rust engine serves ``graph catalog`` and ``graph describe`` from this file.
After a deliberate change::

    uv run python -m tests.contracts.test_workbench_reference
"""

# ruff: noqa: S101 - pytest contract tests use assertions intentionally.

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from potpie_context_engine.application.services.graph_service import _COMMANDS
from potpie_context_engine.core.definition import DEFAULT_GRAPH_DEFINITION
from potpie_context_engine.core.graph_contract import (
    APPLICABLE_MUTATION_OPS,
    DEFERRED_OPS,
    REVIEW_REQUIRED_OPS,
    TRUTH_CLASSES,
)
from potpie_context_engine.core.graph_views import GRAPH_VIEWS
from potpie_context_engine.core.graph_workbench_ontology import (
    _entity_type_contract,
    _relation_type_contract,
    ontology_contract,
)

CONTRACT = (
    Path(__file__).parents[2] / "crates" / "potpie-core" / "src" / "workbench.json"
)


def workbench() -> dict[str, Any]:
    contract = ontology_contract()
    definition = DEFAULT_GRAPH_DEFINITION
    return {
        "commands": list(_COMMANDS),
        "truth_classes": list(TRUTH_CLASSES),
        "mutation_operations": list(APPLICABLE_MUTATION_OPS),
        "review_required_operations": list(REVIEW_REQUIRED_OPS),
        "deferred_operations": list(DEFERRED_OPS),
        "mutation_policies": [one.to_dict() for one in contract.mutation_policies],
        "source_authority_rules": [
            one.to_dict() for one in contract.source_authority_policies
        ],
        "entity_types": [
            {**_entity_type_contract(label).to_dict(), "public": spec.public}
            for label, spec in definition.entity_types.items()
        ],
        "relation_types": [
            {**_relation_type_contract(name).to_dict(), "public": spec.public}
            for name, spec in definition.edge_types.items()
        ],
        "views": [
            {
                "inputs": list(spec.inputs),
                "description": spec.description,
                "contract": contract.view(name).to_dict(include_examples=True),
            }
            for name, spec in GRAPH_VIEWS.items()
        ],
        "subgraphs": [
            {
                "name": one.name,
                "purpose": one.purpose,
                "when_to_use": list(one.when_to_use),
                "entity_types": list(one.entity_types),
                "relation_types": list(one.relation_types),
                "examples": [example.to_dict() for example in one.examples],
            }
            for one in contract.subgraphs
        ],
    }


def test_the_frozen_contract_is_the_engines() -> None:
    assert json.loads(CONTRACT.read_text(encoding="utf-8")) == workbench()


if __name__ == "__main__":
    CONTRACT.write_text(json.dumps(workbench(), indent=2) + "\n", encoding="utf-8")
