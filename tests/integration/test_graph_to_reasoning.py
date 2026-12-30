
"""Integration tests for scene graph to biological rule evaluation."""

from biodiagram.reasoning.biological_rules import (
    get_biological_rules,
)
from biodiagram.reasoning.rule_engine import (
    evaluate_biological_rules,
)
from biodiagram.representation.graph_builder import (
    build_scene_graph,
)
from biodiagram.representation.schemas import SceneGraph


def create_sample_scene_graph() -> SceneGraph:
    """Create a scene graph containing a verified biological fact."""

    detections = [
        {
            "node_id": "membrane_001",
            "element_type": "cell membrane",
            "x": 100,
            "y": 100,
            "width": 200,
            "height": 200,
            "confidence": 0.98,
        },
        {
            "node_id": "cell_001",
            "element_type": "cell",
            "x": 150,
            "y": 150,
            "width": 100,
            "height": 100,
            "confidence": 0.95,
        },
    ]

    relationships = [
        {
            "edge_id": "edge_001",
            "source_node_id": "membrane_001",
            "target_node_id": "cell_001",
            "relation_type": "surrounds",
            "confidence": 0.97,
        }
    ]

    return build_scene_graph(
        detections=detections,
        relationships=relationships,
    )


def test_rule_engine_accepts_scene_graph():
    """The rule engine should evaluate a valid SceneGraph."""

    scene_graph = create_sample_scene_graph()

    result = evaluate_biological_rules(scene_graph)

    assert isinstance(result, dict)
    assert result["total_rules"] == len(get_biological_rules())


def test_verified_cell_membrane_rule_matches():
    """The cell membrane surrounding the cell should match its rule."""

    scene_graph = create_sample_scene_graph()

    result = evaluate_biological_rules(scene_graph)

    matched_ids = [
        rule["rule_id"]
        for rule in result["matched_rules"]
    ]

    assert "rule.cell_membrane_surrounds_cell" in matched_ids


def test_rule_engine_reports_matched_count():
    """The result should report the number of matched rules."""

    scene_graph = create_sample_scene_graph()

    result = evaluate_biological_rules(scene_graph)

    assert result["matched_count"] >= 1
    assert result["unmatched_count"] >= 0

    assert (
        result["matched_count"] + result["unmatched_count"]
        == result["total_rules"]
    )


def test_rule_engine_reports_unmatched_biological_facts():
    """Rules without corresponding graph facts should be unmatched."""

    scene_graph = create_sample_scene_graph()

    result = evaluate_biological_rules(scene_graph)

    unmatched_ids = [
        rule["rule_id"]
        for rule in result["unmatched_rules"]
    ]

    assert "rule.nucleus_contains_dna" in unmatched_ids


def test_rule_engine_returns_graph_facts():
    """Extracted facts should contain subject, predicate and object."""

    scene_graph = create_sample_scene_graph()

    result = evaluate_biological_rules(scene_graph)

    assert len(result["graph_facts"]) == 1

    fact = result["graph_facts"][0]

    assert fact["subject"] == "cell membrane"
    assert fact["predicate"] == "surrounds"
    assert fact["object"] == "cell"


def test_rule_engine_returns_explanation_for_matched_rule():
    """Matched rules should include an explanation."""

    scene_graph = create_sample_scene_graph()

    result = evaluate_biological_rules(scene_graph)

    matched_rule = next(
        rule
        for rule in result["results"]
        if rule["rule_id"] == "rule.cell_membrane_surrounds_cell"
    )

    assert matched_rule["status"] == "matched"
    assert matched_rule["explanation"]
    assert matched_rule["matched_fact"] is not None


def test_rule_engine_returns_explanation_for_unmatched_rule():
    """Unmatched rules should explain why no match was found."""

    scene_graph = create_sample_scene_graph()

    result = evaluate_biological_rules(scene_graph)

    unmatched_rule = next(
        rule
        for rule in result["results"]
        if rule["rule_id"] == "rule.nucleus_contains_dna"
    )

    assert unmatched_rule["status"] == "unmatched"
    assert unmatched_rule["explanation"]
    assert unmatched_rule["matched_fact"] is None


def test_rule_engine_handles_empty_scene_graph():
    """An empty scene graph should return all rules as unmatched."""

    scene_graph = SceneGraph()

    result = evaluate_biological_rules(scene_graph)

    assert result["matched_count"] == 0
    assert result["unmatched_count"] == result["total_rules"]


def test_rule_engine_accepts_custom_rules():
    """The engine should evaluate supplied rules instead of defaults."""

    scene_graph = create_sample_scene_graph()

    custom_rules = [
        {
            "id": "rule.test_cell_surrounds",
            "name": "Test Cell Membrane Rule",
            "expected_fact": {
                "subject": "bio.cell_membrane",
                "predicate": "rel.surrounds",
                "object": "bio.cell",
            },
        }
    ]

    result = evaluate_biological_rules(
        scene_graph,
        rules=custom_rules,
    )

    assert result["total_rules"] == 1
    assert result["matched_count"] == 1
    assert result["unmatched_count"] == 0
    assert result["results"][0]["rule_id"] == "rule.test_cell_surrounds"


def test_rule_engine_does_not_assign_marks():
    """Biological rule evaluation should not perform teacher scoring."""

    scene_graph = create_sample_scene_graph()

    result = evaluate_biological_rules(scene_graph)

    assert "score" not in result
    assert "total_marks" not in result
    assert "deductions" not in result
