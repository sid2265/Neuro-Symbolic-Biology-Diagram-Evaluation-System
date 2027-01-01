
"""
BioDiagramAI Deterministic Biological Rule Engine.

Evaluates scene graph relationships against verified biological rules.
Optionally evaluates teacher-defined assessment criteria against the same graph.

Features:
- Deterministic subject-predicate-object matching.
- Uses existing SceneGraph Pydantic schemas.
- Uses verified rules from biological_rules.py by default.
- Normalizes ontology IDs and biological entity names.
- Reports matched and unmatched rules.
- Provides an explanation for each rule result.
- Applies teacher-defined required entities, relations, and criteria when supplied.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from biodiagram.reasoning.assessment_rules import evaluate_assessment_rules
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
    assessment: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Evaluate biological rules against a scene graph.

    Args:
        scene_graph:
            Structured diagram representation containing nodes and edges.

        rules:
            Optional biological rules. If omitted, the verified initial
            biological rules are loaded from biological_rules.py.

        assessment:
            Optional teacher assessment object with a ``rubric`` or
            ``criteria`` array. Assessment-rule objects may also be supplied
            in ``rules`` and will be evaluated as criteria automatically.

    Returns:
        Dictionary containing:
        - total_rules
        - matched_count
        - unmatched_count
        - matched_rules
        - unmatched_rules
        - results
        - graph_facts

    When an assessment is supplied, the result also includes
    ``assessment_result`` with per-criterion component evidence and marks.
    """

    if rules is not None and (
        not isinstance(rules, Sequence) or isinstance(rules, (str, bytes))
    ):
        raise ValueError("rules must be a sequence of rule objects")
    supplied_rules = list(rules) if rules is not None else None
    if supplied_rules is not None and any(
        not isinstance(rule, Mapping) for rule in supplied_rules
    ):
        raise ValueError("Each rule must be a mapping")
    embedded_assessment_rules = [
        rule
        for rule in (supplied_rules or [])
        if rule.get("rule_type") == "assessment"
        or ("criterion" in rule and "expected_fact" not in rule)
    ]
    selected_rules = (
        [
            rule
            for rule in supplied_rules
            if rule not in embedded_assessment_rules
        ]
        if supplied_rules is not None
        else get_biological_rules()
    )
    # A teacher may pass only assessment rules in ``rules``. Keep the global
    # biology checks active so relation criteria can be linked to those results.
    if supplied_rules and not selected_rules and embedded_assessment_rules:
        selected_rules = get_biological_rules()

    graph_facts = _get_graph_facts(scene_graph)

    results: list[dict[str, Any]] = []

    for rule in selected_rules:
        rule_id = str(rule.get("id", "unknown_rule"))
        expected_fact = rule.get("expected_fact", {})
        if not isinstance(expected_fact, Mapping):
            raise ValueError(f"Rule '{rule_id}' expected_fact must be an object")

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

    evaluation = {
        "total_rules": len(results),
        "matched_count": len(matched_rules),
        "unmatched_count": len(unmatched_rules),
        "matched_rules": matched_rules,
        "unmatched_rules": unmatched_rules,
        "results": results,
        "graph_facts": graph_facts,
    }

    assessment_to_evaluate = assessment
    if assessment_to_evaluate is None and embedded_assessment_rules:
        assessment_to_evaluate = embedded_assessment_rules
    if assessment_to_evaluate is not None:
        evaluation["assessment_result"] = evaluate_assessment_rules(
            scene_graph,
            assessment_to_evaluate,
            biological_rule_results=results,
        )

    return evaluation
