
"""
BioDiagramAI Explainable Grading Feedback Generator.

Generates student- and teacher-friendly explanations using:
- Assessment scoring results.
- Criterion-level component evidence.
- Biological rule reasoning traces.

Features:
- Explains awarded marks and deductions.
- Identifies satisfied and unsatisfied components.
- Connects component evidence with biological rule traces.
- Provides evidence-based improvement suggestions.
- Highlights criteria requiring teacher review.

This module does not independently evaluate biological correctness,
calculate marks, or modify assessment results.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _format_marks(value: Any) -> str:
    """Format a numeric mark value for readable explanations."""

    return f"{float(value):.2f}".rstrip("0").rstrip(".")


def _validate_scoring_result(
    scoring_result: Mapping[str, Any],
) -> None:
    """Validate the structure of the assessment scoring result."""

    required_fields = (
        "assessment_id",
        "assessment_name",
        "total_marks",
        "awarded_marks",
        "percentage",
        "criteria_breakdown",
        "teacher_review_required",
    )

    for field in required_fields:
        if field not in scoring_result:
            raise ValueError(
                f"Scoring result is missing required field '{field}'."
            )

    if not isinstance(scoring_result["criteria_breakdown"], list):
        raise ValueError(
            "criteria_breakdown must be a list."
        )

    for index, criterion in enumerate(
        scoring_result["criteria_breakdown"],
        start=1,
    ):
        if not isinstance(criterion, Mapping):
            raise ValueError(
                f"Criterion breakdown {index} must be a mapping."
            )


def _get_rule_trace(
    rule_trace: Mapping[str, Any] | None,
) -> dict[str, Mapping[str, Any]]:
    """Index reasoning trace entries by biological rule ID."""

    if rule_trace is None:
        return {}

    if not isinstance(rule_trace, Mapping):
        raise ValueError("Rule trace must be a mapping.")

    traces = rule_trace.get("traces", [])

    if not isinstance(traces, list):
        raise ValueError("Rule trace must contain a list named 'traces'.")

    indexed_traces: dict[str, Mapping[str, Any]] = {}

    for index, entry in enumerate(traces, start=1):

        if not isinstance(entry, Mapping):
            raise ValueError(
                f"Rule trace entry {index} must be a mapping."
            )

        rule_id = entry.get("rule_id")

        if not isinstance(rule_id, str) or not rule_id.strip():
            continue

        indexed_traces[rule_id] = entry

    return indexed_traces


def _explain_component(
    component: Mapping[str, Any],
    rule_traces: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Generate an explanation for an individual component."""

    component_id = str(
        component.get("component_id", "unknown_component")
    )

    satisfied = component.get("satisfied")

    if not isinstance(satisfied, bool):
        raise ValueError(
            f"Component '{component_id}' must contain "
            "a boolean 'satisfied' field."
        )

    rule_id = component.get("rule_id")
    trace = (
        rule_traces.get(rule_id)
        if isinstance(rule_id, str)
        else None
    )

    if satisfied:
        status = "satisfied"
        explanation = (
            f"Component '{component_id}' was successfully satisfied."
        )
        suggestion = None
    else:
        status = "not_satisfied"
        explanation = (
            f"Component '{component_id}' was not satisfied "
            "according to the supplied evaluation evidence."
        )
        suggestion = (
            "Review this component and correct the identified "
            "missing or incorrect element."
        )

    evidence = None
    rule_outcome = None

    if trace is not None:

        evidence = trace.get("evidence")
        rule_outcome = trace.get("outcome")

        reasoning = trace.get("reasoning")

        if isinstance(reasoning, str) and reasoning.strip():
            explanation = f"{explanation} {reasoning}"

        if not satisfied and isinstance(evidence, Mapping):
            suggestion = (
                "Review the biological relationship and the "
                "corresponding scene graph evidence."
            )

    return {
        "component_id": component_id,
        "rule_id": rule_id,
        "status": status,
        "explanation": explanation,
        "rule_outcome": rule_outcome,
        "evidence": evidence,
        "suggestion": suggestion,
    }


def _explain_criterion(
    criterion: Mapping[str, Any],
    rule_traces: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Generate an explanation for one assessment criterion."""

    criterion_id = str(
        criterion.get("criterion_id", "unknown_criterion")
    )

    criterion_name = str(
        criterion.get("criterion_name", criterion_id)
    )

    max_marks = float(criterion.get("max_marks", 0.0))
    awarded_marks = float(criterion.get("awarded_marks", 0.0))

    if max_marks < 0 or awarded_marks < 0:
        raise ValueError(
            f"Invalid marks found for criterion '{criterion_id}'."
        )

    if awarded_marks > max_marks:
        raise ValueError(
            f"Awarded marks exceed maximum marks "
            f"for criterion '{criterion_id}'."
        )

    deduction = round(max_marks - awarded_marks, 2)

    status = criterion.get("status", "unknown")

    if status == "requires_teacher_review":

        return {
            "criterion_id": criterion_id,
            "criterion_name": criterion_name,
            "status": "requires_teacher_review",
            "max_marks": max_marks,
            "awarded_marks": awarded_marks,
            "deduction": deduction,
            "explanation": (
                f"Criterion '{criterion_name}' requires teacher "
                "review because sufficient component-level "
                "evaluation evidence was not provided."
            ),
            "component_explanations": [],
            "improvement_suggestions": [
                "Provide or verify the missing evaluation evidence "
                "before finalizing this criterion."
            ],
        }

    components = criterion.get("component_results", [])

    if not isinstance(components, list):
        raise ValueError(
            f"Component results for criterion '{criterion_id}' "
            "must be a list."
        )

    component_explanations = []

    for component in components:

        if not isinstance(component, Mapping):
            raise ValueError(
                f"Invalid component evidence in criterion "
                f"'{criterion_id}'."
            )

        component_explanations.append(
            _explain_component(component, rule_traces)
        )

    satisfied_count = sum(
        item["status"] == "satisfied"
        for item in component_explanations
    )

    unsatisfied_count = sum(
        item["status"] == "not_satisfied"
        for item in component_explanations
    )

    improvement_suggestions = [
        item["suggestion"]
        for item in component_explanations
        if item["suggestion"] is not None
    ]

    explanation = (
        f"Criterion '{criterion_name}': "
        f"{_format_marks(awarded_marks)} out of "
        f"{_format_marks(max_marks)} marks awarded. "
    )

    if deduction > 0:
        explanation += (
            f"{_format_marks(deduction)} marks were deducted "
            "because some components were not satisfied."
        )
    else:
        explanation += "All available marks were awarded."

    return {
        "criterion_id": criterion_id,
        "criterion_name": criterion_name,
        "status": "evaluated",
        "max_marks": max_marks,
        "awarded_marks": awarded_marks,
        "deduction": deduction,
        "satisfied_components": satisfied_count,
        "unsatisfied_components": unsatisfied_count,
        "explanation": explanation,
        "component_explanations": component_explanations,
        "improvement_suggestions": improvement_suggestions,
    }


def generate_explanations(
    scoring_result: Mapping[str, Any],
    rule_trace: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Generate explainable assessment feedback.

    Args:
        scoring_result:
            Output returned by calculate_assessment_score().

        rule_trace:
            Optional output returned by create_rule_trace().
            Used to connect component evidence with biological
            rule reasoning.

    Returns:
        Structured explanation containing:
        - Assessment information.
        - Total marks and percentage.
        - Criterion-wise explanations.
        - Component-level explanations.
        - Mark deductions.
        - Improvement suggestions.
        - Teacher-review information.

    Raises:
        ValueError: If the supplied scoring result or rule trace
            has an invalid structure.
    """

    if not isinstance(scoring_result, Mapping):
        raise ValueError("Scoring result must be a mapping.")

    _validate_scoring_result(scoring_result)

    rule_traces = _get_rule_trace(rule_trace)

    criteria_explanations = []

    for criterion in scoring_result["criteria_breakdown"]:

        criteria_explanations.append(
            _explain_criterion(
                criterion=criterion,
                rule_traces=rule_traces,
            )
        )

    improvement_suggestions = []

    for criterion in criteria_explanations:
        for suggestion in criterion["improvement_suggestions"]:
            improvement_suggestions.append(
                {
                    "criterion_id": criterion["criterion_id"],
                    "suggestion": suggestion,
                }
            )

    review_criteria = [
        criterion["criterion_id"]
        for criterion in criteria_explanations
        if criterion["status"] == "requires_teacher_review"
    ]

    total_marks = float(scoring_result["total_marks"])
    awarded_marks = float(scoring_result["awarded_marks"])
    percentage = float(scoring_result["percentage"])

    if total_marks < 0 or awarded_marks < 0:
        raise ValueError("Assessment marks cannot be negative.")

    if awarded_marks > total_marks:
        raise ValueError(
            "Awarded assessment marks cannot exceed total marks."
        )

    if not 0.0 <= percentage <= 100.0:
        raise ValueError(
            "Assessment percentage must be between 0 and 100."
        )

    total_deduction = round(
        total_marks - awarded_marks,
        2,
    )

    teacher_review_required = (
        bool(scoring_result["teacher_review_required"])
        or bool(review_criteria)
    )

    if teacher_review_required:
        overall_explanation = (
            "The assessment contains criteria requiring teacher "
            "review. The current marks should not be treated as "
            "a fully verified final result."
        )
    elif total_deduction > 0:
        overall_explanation = (
            "Partial marks were awarded based on the supplied "
            "component-level evaluation evidence."
        )
    else:
        overall_explanation = (
            "All assessment criteria received their full "
            "available marks."
        )

    return {
        "assessment_id": scoring_result["assessment_id"],
        "assessment_name": scoring_result["assessment_name"],
        "total_marks": total_marks,
        "awarded_marks": awarded_marks,
        "total_deduction": total_deduction,
        "percentage": percentage,
        "overall_explanation": overall_explanation,
        "criteria_explanations": criteria_explanations,
        "improvement_suggestions": improvement_suggestions,
        "teacher_review_required": teacher_review_required,
        "criteria_requiring_review": review_criteria,
        "rule_trace_available": rule_trace is not None,
    }
