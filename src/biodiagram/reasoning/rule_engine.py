
"""
BioDiagramAI Deterministic Biological Rule Engine.

Evaluates scene graph relationships against verified biological rules.

Features:
- Deterministic subject-predicate-object matching.
- Uses existing SceneGraph Pydantic schemas.
- Uses verified rules from biological_rules.py by default.
- Normalizes ontology IDs and biological entity names.
- Reports matched and unmatched rules.
- Provides an explanation for each rule result.
- Does not perform teacher assessment or mark deduction.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from biodiagram.reasoning.biological_rules import (
    get_biological_rules,
)
from biodiagram.representation.schemas import SceneGraph


def _normalize(value: Any) -> str:
    """Normalize an entity or relation identifier for comparison."""

    if value is None:
        return ""

    normalized = " ".join(
        str(value).strip().casefold().replace("_", " ").split()
    )

    if normalized.startswith("bio."):
        normalized = normalized[4:]

    if normalized.startswith("rel."):
        normalized = normalized[4:]

    return normalized


def _entity_names(value: Any) -> set[str]:
    """
    Return normalized forms of an entity identifier.

    Examples:
        bio.cell_body -> {"cell body", "cell_body"}
        Nucleus -> {"nucleus"}
    """

    normalized = _normalize(value)

    if not normalized:
        return set()

    return {
        normalized,
        normalized.replace(" ", "_"),
    }


def _matches_entity(
    graph_entity: Any,
    expected_entity: Any,
) -> bool:
    """Check whether a graph entity matches an expected ontology entity."""

    graph_names = _entity_names(graph_entity)
    expected_names = _entity_names(expected_entity)

    return bool(graph_names.intersection(expected_names))


def _get_graph_facts(scene_graph: SceneGraph) -> list[dict[str, str]]:
    """
    Extract normalized subject-predicate-object facts from a scene graph.

    Each edge is converted into a fact using the source and target
    nodes' element_type values.
    """

    nodes_by_id = {
        node.node_id: node
        for node in scene_graph.nodes
    }

    facts: list[dict[str, str]] = []

    for edge in scene_graph.edges:
        source_node = nodes_by_id.get(edge.source_node_id)
        target_node = nodes_by_id.get(edge.target_node_id)

        if source_node is None or target_node is None:
            continue

        facts.append(
            {
                "subject": _normalize(source_node.element_type),
                "predicate": _normalize(edge.relation_type),
                "object": _normalize(target_node.element_type),
            }
        )

    return facts


def _fact_matches(
    graph_fact: Mapping[str, str],
    expected_fact: Mapping[str, Any],
) -> bool:
    """Check whether a graph fact matches an expected biological fact."""

    return (
        _matches_entity(
            graph_fact.get("subject"),
            expected_fact.get("subject"),
        )
        and _matches_entity(
            graph_fact.get("predicate"),
            expected_fact.get("predicate"),
        )
        and _matches_entity(
            graph_fact.get("object"),
            expected_fact.get("object"),
        )
    )


def evaluate_biological_rules(
    scene_graph: SceneGraph,
    rules: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Evaluate biological rules against a scene graph.

    Args:
        scene_graph:
            Structured diagram representation containing nodes and edges.

        rules:
            Optional biological rules. If omitted, the verified initial
            biological rules are loaded from biological_rules.py.

    Returns:
        Dictionary containing:
        - total_rules
        - matched_count
        - unmatched_count
        - matched_rules
        - unmatched_rules
        - results
        - graph_facts

    This function performs biological fact checking only.
    It does not award marks or apply teacher assessment criteria.
    """

    selected_rules = (
        list(rules)
        if rules is not None
        else get_biological_rules()
    )

    graph_facts = _get_graph_facts(scene_graph)

    results: list[dict[str, Any]] = []

    for rule in selected_rules:
        rule_id = str(rule.get("id", "unknown_rule"))
        expected_fact = rule.get("expected_fact", {})

        matched_fact = next(
            (
                fact
                for fact in graph_facts
                if _fact_matches(fact, expected_fact)
            ),
            None,
        )

        if matched_fact is not None:
            results.append(
                {
                    "rule_id": rule_id,
                    "rule_name": rule.get("name", rule_id),
                    "status": "matched",
                    "expected_fact": dict(expected_fact),
                    "matched_fact": matched_fact,
                    "explanation": (
                        "The scene graph contains a relationship "
                        "matching the expected biological fact."
                    ),
                }
            )
        else:
            results.append(
                {
                    "rule_id": rule_id,
                    "rule_name": rule.get("name", rule_id),
                    "status": "unmatched",
                    "expected_fact": dict(expected_fact),
                    "matched_fact": None,
                    "explanation": (
                        "No matching subject-predicate-object "
                        "relationship was found in the scene graph."
                    ),
                }
            )

    matched_rules = [
        result
        for result in results
        if result["status"] == "matched"
    ]

    unmatched_rules = [
        result
        for result in results
        if result["status"] == "unmatched"
    ]

    return {
        "total_rules": len(results),
        "matched_count": len(matched_rules),
        "unmatched_count": len(unmatched_rules),
        "matched_rules": matched_rules,
        "unmatched_rules": unmatched_rules,
        "results": results,
        "graph_facts": graph_facts,
    }
