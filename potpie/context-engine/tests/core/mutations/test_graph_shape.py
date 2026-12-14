from datetime import datetime, timezone

from potpie_context_engine.core.definition import DEFAULT_GRAPH_DEFINITION
from potpie_context_engine.core.graph_shape import UNLABELED, shape_report
from potpie_context_engine.core.ports.claim_query import ClaimRow


def _claim(
    predicate: str,
    subject: str,
    obj: str,
    *,
    source: str | None = "github",
    subgraph: str | None = "code_topology",
    observed_at: datetime | None = None,
    valid_at: datetime | None = None,
) -> ClaimRow:
    return ClaimRow(
        pot_id="pot",
        predicate=predicate,
        subject_key=subject,
        object_key=obj,
        source_system=source,
        subgraph=subgraph,
        observed_at=observed_at,
        valid_at=valid_at,
    )


def test_shape_counts_types_sources_and_reports_what_is_empty() -> None:
    rows = [
        # The newest github write comes first, so taking the last row is wrong.
        _claim(
            "DEPENDS_ON",
            "svc:api",
            "svc:db",
            observed_at=datetime(2026, 12, 10, 9, tzinfo=timezone.utc),
        ),
        # Naive stamps are UTC; this one is older than the aware one above.
        _claim("DEPENDS_ON", "svc:api", "svc:cache", observed_at=datetime(2026, 12, 9)),
        # No observed_at: the latest observation falls back to valid_at.
        _claim(
            "DECIDED",
            "person:ana",
            "dec:1",
            source="linear",
            subgraph="decisions",
            valid_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
        ),
        _claim("SUPERSEDES", "dec:1", "dec:0", source=None, subgraph=None),
        _claim("INVENTED", "svc:api", "x:1", source="agent", subgraph="memory"),
    ]
    labels = {
        # Two canonical labels and the base label: counted once per canonical label.
        "svc:api": ("Entity", "Service", "Repository"),
        "svc:db": ("Entity", "DataStore"),
        "svc:cache": ("Entity", "DataStore"),
        "person:ana": ("Entity", "Person"),
        "dec:1": ("Entity", "Decision"),
        "dec:0": ("Entity", "Decision"),
        "x:1": ("Entity", "Gizmo"),
        "team:lonely": ("Entity", "Team"),
        # "svc:ghost" has no stored labels at all.
    }

    report = shape_report(
        rows,
        labels=labels,
        definition=DEFAULT_GRAPH_DEFINITION,
        entity_keys=["team:lonely", "svc:ghost", "svc:api"],
        expected_source_systems=["github", "jira"],
    )

    assert report["entities"] == {
        "total": 9,
        "without_claims": 2,
        "by_label": {
            "DataStore": 2,
            "Decision": 2,
            UNLABELED: 1,
            "Gizmo": 1,
            "Person": 1,
            "Repository": 1,
            "Service": 1,
            "Team": 1,
        },
    }
    assert report["claims"] == {
        "total": 5,
        "by_predicate": {"DEPENDS_ON": 2, "DECIDED": 1, "INVENTED": 1, "SUPERSEDES": 1},
        "by_subgraph": {
            "code_topology": 2,
            UNLABELED: 1,
            "decisions": 1,
            "memory": 1,
        },
    }
    assert report["sources"] == [
        {
            "source_system": "github",
            "claims": 2,
            "latest_observed_at": "2026-12-10T09:00:00+00:00",
        },
        {"source_system": UNLABELED, "claims": 1, "latest_observed_at": None},
        {"source_system": "agent", "claims": 1, "latest_observed_at": None},
        {
            "source_system": "linear",
            "claims": 1,
            "latest_observed_at": "2026-11-01T00:00:00+00:00",
        },
    ]

    matrix = {
        (cell["subject_label"], cell["predicate"], cell["object_label"]): cell["claims"]
        for cell in report["matrix"]
    }
    assert matrix == {
        ("Service", "DEPENDS_ON", "DataStore"): 2,
        ("Repository", "DEPENDS_ON", "DataStore"): 2,
        ("Person", "DECIDED", "Decision"): 1,
        ("Decision", "SUPERSEDES", "Decision"): 1,
        ("Service", "INVENTED", "Gizmo"): 1,
        ("Repository", "INVENTED", "Gizmo"): 1,
    }
    assert report["matrix"][0]["claims"] == 2

    empty = report["empty"]
    assert "Team" not in empty["labels"]  # an entity with no claims still counts
    assert {"Feature", "Policy"} <= set(empty["labels"])
    assert not {"Service", "DataStore", "Person", "Decision"} & set(empty["labels"])
    assert "MENTIONS" in empty["predicates"]
    assert not {"DEPENDS_ON", "DECIDED"} & set(empty["predicates"])
    assert "knowledge" in empty["subgraphs"]
    assert not {"code_topology", "decisions", "memory"} & set(empty["subgraphs"])
    assert empty["source_systems"] == ["jira"]
    assert report["off_ontology"] == {"labels": ["Gizmo"], "predicates": ["INVENTED"]}


def test_shape_of_an_empty_pot_lists_every_ontology_type_as_empty() -> None:
    report = shape_report([], labels={}, definition=DEFAULT_GRAPH_DEFINITION)

    assert report["entities"] == {"total": 0, "without_claims": 0, "by_label": {}}
    assert report["sources"] == [] and report["matrix"] == []
    assert report["empty"]["labels"] == sorted(DEFAULT_GRAPH_DEFINITION.entity_types)
    assert report["empty"]["predicates"] == sorted(DEFAULT_GRAPH_DEFINITION.edge_types)
