"""Apply teacher-defined entities, relations, and rubric criteria."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from biodiagram.representation.schemas import SceneGraph


def _normalize(value: Any) -> str:
    """Normalize ontology IDs, labels, and relation names for comparison."""
    if value is None:
        return ""
    normalized = " ".join(str(value).strip().casefold().replace("_", " ").split())
    if normalized.startswith("bio.") or normalized.startswith("rel."):
        normalized = normalized[4:]
    return normalized


def _same_term(first: Any, second: Any) -> bool:
    """Compare terms after removing namespace and formatting differences."""
    return bool(_normalize(first)) and _normalize(first) == _normalize(second)


def _scene_facts(scene_graph: SceneGraph) -> list[dict[str, Any]]:
    """Build comparable relation facts from valid graph edges."""
    nodes = {node.node_id: node for node in scene_graph.nodes}
    facts: list[dict[str, Any]] = []
    for edge in scene_graph.edges:
        subject = nodes.get(edge.source_node_id)
        object_node = nodes.get(edge.target_node_id)
        if subject is None or object_node is None:
            continue
        facts.append(
            {
                "subject": subject.element_type,
                "object": object_node.element_type,
                "predicate": edge.relation_type,
                "subject_node_id": subject.node_id,
                "object_node_id": object_node.node_id,
                "edge_id": edge.edge_id,
            }
        )
    return facts


def _entity_requirements(criterion: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Normalize entity strings and object-form entity requirements."""
    requirements = criterion.get("required_entities", [])
    if not isinstance(requirements, Sequence) or isinstance(requirements, (str, bytes)):
        raise ValueError("required_entities must be an array")

    alternatives = criterion.get("alternatives", [])
    if not isinstance(alternatives, Sequence) or isinstance(alternatives, (str, bytes)):
        raise ValueError("alternatives must be an array")
    alternatives_by_entity: dict[str, list[str]] = {}
    for alternative in alternatives:
        if not isinstance(alternative, Mapping):
            raise ValueError("Each entity alternative must be an object")
        entity_id = alternative.get("entity_id")
        accepted = alternative.get("accepted_entity_ids", [])
        if not isinstance(entity_id, str) or not isinstance(
            accepted, Sequence
        ) or isinstance(accepted, (str, bytes)):
            raise ValueError(
                "Entity alternatives require an entity_id and accepted_entity_ids"
            )
        alternatives_by_entity[_normalize(entity_id)] = [
            value for value in accepted if isinstance(value, str)
        ]

    normalized: list[dict[str, Any]] = []
    for requirement in requirements:
        if isinstance(requirement, str):
            entity_id = requirement
            accepted_entities = alternatives_by_entity.get(_normalize(entity_id), [])
        elif isinstance(requirement, Mapping):
            entity_id = requirement.get("entity_id", requirement.get("id"))
            accepted_entities = requirement.get("accepted_entity_ids", [])
            if not accepted_entities and isinstance(entity_id, str):
                accepted_entities = alternatives_by_entity.get(
                    _normalize(entity_id), []
                )
        else:
            raise ValueError("Each required entity must be a string or object")

        if not isinstance(entity_id, str) or not entity_id.strip():
            raise ValueError("Each required entity needs a non-empty entity ID")
        if not isinstance(accepted_entities, Sequence) or isinstance(
            accepted_entities, (str, bytes)
        ):
            raise ValueError("accepted_entity_ids must be an array")
        if any(not isinstance(value, str) for value in accepted_entities):
            raise ValueError("accepted_entity_ids must contain strings")
        normalized.append(
            {"entity_id": entity_id, "accepted_entity_ids": list(accepted_entities)}
        )
    return normalized


def _relation_requirements(criterion: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Normalize teacher-required relation facts."""
    requirements = criterion.get("required_relations", [])
    if not isinstance(requirements, Sequence) or isinstance(requirements, (str, bytes)):
        raise ValueError("required_relations must be an array")

    normalized: list[dict[str, Any]] = []
    for requirement in requirements:
        if not isinstance(requirement, Mapping):
            raise ValueError("Each required relation must be an object")
        fact = requirement.get("expected_fact", requirement)
        if not isinstance(fact, Mapping):
            raise ValueError("A required relation expected_fact must be an object")
        subject = fact.get("subject")
        predicate = fact.get("predicate")
        object_id = fact.get("object")
        if not all(
            isinstance(value, str) and value.strip()
            for value in (subject, predicate, object_id)
        ):
            raise ValueError(
                "Each required relation needs non-empty subject, predicate, and object"
            )
        normalized.append(
            {"subject": subject, "predicate": predicate, "object": object_id}
        )
    return normalized


def _criterion_specs(
    assessment: Mapping[str, Any] | Sequence[Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extract rubric criteria from an assessment or assessment-rule list."""
    if isinstance(assessment, Mapping):
        metadata = assessment.get("metadata", {})
        if not isinstance(metadata, Mapping):
            metadata = {}
        raw_criteria = assessment.get("rubric", assessment.get("criteria"))
        assessment_id = assessment.get(
            "assessment_id", metadata.get("assessment_id", "teacher_assessment")
        )
        assessment_name = assessment.get(
            "title",
            assessment.get(
                "name", metadata.get("title", metadata.get("name", assessment_id))
            ),
        )
        declared_total = assessment.get("total_marks", metadata.get("total_marks"))
    elif isinstance(assessment, Sequence) and not isinstance(assessment, (str, bytes)):
        raw_criteria = assessment
        assessment_id = "teacher_assessment"
        assessment_name = "Teacher assessment"
        declared_total = None
    else:
        raise ValueError("assessment must be an object or a sequence of criteria")

    if not isinstance(raw_criteria, Sequence) or isinstance(raw_criteria, (str, bytes)):
        raise ValueError("Assessment must contain a rubric or criteria array")
    if not raw_criteria:
        raise ValueError("Assessment must contain at least one criterion")

    criteria: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    total_marks = 0.0
    for index, raw_criterion in enumerate(raw_criteria):
        if not isinstance(raw_criterion, Mapping):
            raise ValueError(f"Assessment criterion at index {index} must be an object")
        rule_id = raw_criterion.get("id", f"criterion_{index + 1}")
        criterion = raw_criterion.get("criterion", raw_criterion)
        if not isinstance(criterion, Mapping):
            raise ValueError(f"Criterion data for '{rule_id}' must be an object")

        criterion_id = criterion.get(
            "criterion_id", raw_criterion.get("criterion_id", rule_id)
        )
        if not isinstance(criterion_id, str) or not criterion_id.strip():
            raise ValueError(f"Assessment criterion at index {index} needs an ID")
        criterion_id = criterion_id.strip()
        if criterion_id in seen_ids:
            raise ValueError(f"Duplicate assessment criterion ID: {criterion_id}")
        seen_ids.add(criterion_id)

        max_marks = criterion.get(
            "marks", criterion.get("max_marks", criterion.get("weight"))
        )
        if isinstance(max_marks, bool) or not isinstance(max_marks, (int, float)):
            raise ValueError(
                f"Criterion '{criterion_id}' needs numeric marks or weight"
            )
        if not math.isfinite(max_marks) or max_marks < 0:
            raise ValueError(f"Criterion '{criterion_id}' has invalid marks or weight")

        criterion_name = criterion.get(
            "name", raw_criterion.get("name", criterion_id)
        )
        description = criterion.get(
            "description", raw_criterion.get("description", "")
        )
        if not isinstance(criterion_name, str) or not isinstance(description, str):
            raise ValueError(
                f"Criterion '{criterion_id}' name and description must be strings"
            )

        entities = _entity_requirements(criterion)
        relations = _relation_requirements(criterion)
        required_rules = criterion.get("required_rules", [])
        if not isinstance(required_rules, Sequence) or isinstance(
            required_rules, (str, bytes)
        ):
            raise ValueError(
                f"Criterion '{criterion_id}' required_rules must be an array"
            )

        criteria.append(
            {
                "criterion_id": criterion_id,
                "name": criterion_name.strip(),
                "description": description.strip(),
                "max_marks": float(max_marks),
                "required_entities": entities,
                "required_relations": relations,
                "required_rules": list(required_rules),
            }
        )
        total_marks += float(max_marks)

    if isinstance(declared_total, bool) or (
        declared_total is not None
        and (
            not isinstance(declared_total, (int, float))
            or not math.isfinite(declared_total)
            or declared_total < 0
            or not math.isclose(float(declared_total), total_marks, abs_tol=1e-9)
        )
    ):
        raise ValueError("Assessment total_marks must equal the sum of criterion marks")

    return (
        {
            "assessment_id": str(assessment_id),
            "assessment_name": str(assessment_name),
            "total_marks": total_marks,
        },
        criteria,
    )


def _rule_fact_matches(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    return all(
        _same_term(first.get(field), second.get(field))
        for field in ("subject", "predicate", "object")
    )


def evaluate_assessment_rules(
    scene_graph: SceneGraph,
    assessment: Mapping[str, Any] | Sequence[Any],
    biological_rule_results: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate teacher criteria against scene graph entities and relations.

    Criterion marks are awarded proportionally to satisfied required entities,
    relations, and explicitly referenced biological rules. Criteria with no
    evaluable requirements are marked for teacher review.
    """
    if not isinstance(scene_graph, SceneGraph):
        raise ValueError("scene_graph must be a SceneGraph")
    if biological_rule_results is not None and (
        not isinstance(biological_rule_results, Sequence)
        or isinstance(biological_rule_results, (str, bytes))
    ):
        raise ValueError("biological_rule_results must be a sequence")

    assessment_info, criteria = _criterion_specs(assessment)
    nodes = list(scene_graph.nodes)
    facts = _scene_facts(scene_graph)
    graph_entity_names = {
        node.node_id: {node.element_type, node.label or ""} for node in nodes
    }

    biological_results = list(biological_rule_results or [])
    matched_biological_rules = {
        str(result.get("rule_id")): result
        for result in biological_results
        if isinstance(result, Mapping) and result.get("status") == "matched"
    }

    criterion_results: list[dict[str, Any]] = []
    total_awarded = 0.0
    criteria_requiring_review: list[str] = []
    for criterion in criteria:
        components: list[dict[str, Any]] = []
        linked_rule_ids: set[str] = set()

        for requirement in criterion["required_entities"]:
            expected_ids = [
                requirement["entity_id"],
                *requirement["accepted_entity_ids"],
            ]
            matched_nodes = [
                node.node_id
                for node in nodes
                if any(
                    _same_term(expected, observed)
                    for expected in expected_ids
                    for observed in graph_entity_names[node.node_id]
                    if observed
                )
            ]
            components.append(
                {
                    "component_type": "entity",
                    "required": requirement["entity_id"],
                    "satisfied": bool(matched_nodes),
                    "matched_node_ids": matched_nodes,
                    "accepted_alternatives": requirement["accepted_entity_ids"],
                }
            )

        for requirement in criterion["required_relations"]:
            matched_fact = next(
                (fact for fact in facts if _rule_fact_matches(fact, requirement)),
                None,
            )
            matched_rule_ids = [
                rule_id
                for rule_id, result in matched_biological_rules.items()
                if isinstance(result.get("expected_fact"), Mapping)
                and _rule_fact_matches(result["expected_fact"], requirement)
            ]
            linked_rule_ids.update(matched_rule_ids)
            components.append(
                {
                    "component_type": "relation",
                    "required": dict(requirement),
                    "satisfied": matched_fact is not None,
                    "matched_fact": matched_fact,
                    "matched_biological_rule_ids": matched_rule_ids,
                }
            )

        for required_rule in criterion["required_rules"]:
            if isinstance(required_rule, Mapping):
                rule_id = required_rule.get("rule_id", required_rule.get("id"))
            else:
                rule_id = required_rule
            if not isinstance(rule_id, str) or not rule_id.strip():
                raise ValueError(
                    "Criterion "
                    f"'{criterion['criterion_id']}' has an invalid required rule"
                )
            matched = rule_id in matched_biological_rules
            if matched:
                linked_rule_ids.add(rule_id)
            components.append(
                {
                    "component_type": "biological_rule",
                    "required": rule_id,
                    "satisfied": matched,
                }
            )

        total_components = len(components)
        satisfied_components = sum(
            1 for component in components if component["satisfied"]
        )
        max_marks = criterion["max_marks"]
        requires_review = total_components == 0
        awarded_marks = (
            max_marks * satisfied_components / total_components
            if total_components
            else 0.0
        )
        status = "requires_teacher_review" if requires_review else "evaluated"
        if requires_review:
            criteria_requiring_review.append(criterion["criterion_id"])
        total_awarded += awarded_marks
        criterion_results.append(
            {
                "criterion_id": criterion["criterion_id"],
                "criterion_name": criterion["name"],
                "description": criterion["description"],
                "max_marks": max_marks,
                "awarded_marks": round(awarded_marks, 2),
                "credit_ratio": (
                    satisfied_components / total_components if total_components else 0.0
                ),
                "total_components": total_components,
                "satisfied_components": satisfied_components,
                "unsatisfied_components": total_components - satisfied_components,
                "status": status,
                "component_results": components,
                "matched_biological_rule_ids": sorted(linked_rule_ids),
            }
        )

    total_marks = assessment_info["total_marks"]
    awarded_marks = min(round(total_awarded, 2), total_marks)
    return {
        **assessment_info,
        "awarded_marks": awarded_marks,
        "percentage": (
            round(awarded_marks / total_marks * 100, 2) if total_marks else 0.0
        ),
        "criteria_breakdown": criterion_results,
        "teacher_review_required": bool(criteria_requiring_review),
        "criteria_requiring_review": criteria_requiring_review,
    }


def evaluate_assessment_criteria(
    scene_graph: SceneGraph,
    assessment: Mapping[str, Any] | Sequence[Any],
    biological_rule_results: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Alias emphasizing the teacher rubric criteria evaluation operation."""
    return evaluate_assessment_rules(
        scene_graph,
        assessment,
        biological_rule_results=biological_rule_results,
    )
