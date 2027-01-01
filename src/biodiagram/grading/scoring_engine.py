
"""
BioDiagramAI Assessment Scoring Engine.

Calculates student marks using teacher-created assessment rubrics
and component-level evaluation evidence.

Features:
- Uses teacher-configured assessment criteria.
- Integrates the partial-credit calculator.
- Calculates criterion-wise and total marks.
- Calculates the final percentage.
- Identifies criteria requiring teacher review.
- Prevents awarded marks from exceeding maximum marks.

This module does not independently evaluate biological correctness
or define assessment criteria.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from biodiagram.grading.partial_credit import (
    calculate_component_credit,
)
from biodiagram.ontology.assessment_loader import (
    validate_assessment,
)


def calculate_assessment_score(
    assessment: Mapping[str, Any],
    criterion_evidence: Mapping[
        str,
        Sequence[Mapping[str, Any]],
    ],
) -> dict[str, Any]:
    """
    Calculate the final assessment score using rubric evidence.

    Args:
        assessment:
            Teacher-created assessment configuration containing
            assessment ID, rubric criteria and maximum marks.

        criterion_evidence:
            Mapping between criterion IDs and their component results.

            Each component result must contain a boolean 'satisfied'
            field.

            Example:
                {
                    "C1": [
                        {"component_id": "P1", "satisfied": True},
                        {"component_id": "P2", "satisfied": False}
                    ]
                }

    Returns:
        Dictionary containing:
        - assessment_id
        - assessment_name
        - total_marks
        - awarded_marks
        - percentage
        - criteria_breakdown
        - teacher_review_required
        - criteria_requiring_review

    Raises:
        ValueError: If assessment or evidence data is invalid.
    """

    if not isinstance(assessment, Mapping):
        raise ValueError("Assessment must be a mapping.")

    if not isinstance(criterion_evidence, Mapping):
        raise ValueError("Criterion evidence must be a mapping.")

    # Validate and normalize the teacher-created assessment.
    validated_assessment = validate_assessment(dict(assessment))

    rubric = validated_assessment["rubric"]

    valid_criterion_ids = {
        criterion["criterion_id"]
        for criterion in rubric
    }

    # Reject evidence associated with unknown rubric criteria.
    unknown_criterion_ids = (
        set(criterion_evidence.keys()) - valid_criterion_ids
    )

    if unknown_criterion_ids:
        raise ValueError(
            "Evidence contains unknown criterion IDs: "
            f"{sorted(unknown_criterion_ids)}"
        )

    criteria_breakdown: list[dict[str, Any]] = []
    criteria_requiring_review: list[str] = []

    total_awarded_marks = 0.0
    total_max_marks = float(validated_assessment["total_marks"])

    for criterion in rubric:

        criterion_id = criterion["criterion_id"]
        criterion_name = criterion["name"]
        max_marks = float(criterion["max_marks"])

        # Missing evidence must not be treated as successful evaluation.
        if criterion_id not in criterion_evidence:

            criteria_requiring_review.append(criterion_id)

            criteria_breakdown.append(
                {
                    "criterion_id": criterion_id,
                    "criterion_name": criterion_name,
                    "max_marks": max_marks,
                    "awarded_marks": 0.0,
                    "credit_ratio": 0.0,
                    "total_components": 0,
                    "satisfied_components": 0,
                    "unsatisfied_components": 0,
                    "status": "requires_teacher_review",
                    "explanation": (
                        "No component-level evaluation evidence "
                        "was provided for this criterion. "
                        "Teacher review is required."
                    ),
                    "component_results": [],
                }
            )

            continue

        component_results = criterion_evidence[criterion_id]

        if (
            not isinstance(component_results, Sequence)
            or isinstance(component_results, (str, bytes))
        ):
            raise ValueError(
                f"Evidence for criterion '{criterion_id}' "
                "must be a sequence of component results."
            )

        if not component_results:
            raise ValueError(
                f"Evidence for criterion '{criterion_id}' "
                "cannot be empty. Omit the criterion to request "
                "teacher review."
            )

        # Calculate proportional marks for this criterion.
        calculation = calculate_component_credit(
            criterion=criterion,
            component_results=component_results,
        )

        awarded_marks = float(calculation["awarded_marks"])

        # Ensure criterion marks never exceed its maximum.
        awarded_marks = min(awarded_marks, max_marks)

        total_awarded_marks += awarded_marks

        criteria_breakdown.append(
            {
                "criterion_id": criterion_id,
                "criterion_name": criterion_name,
                "max_marks": max_marks,
                "awarded_marks": awarded_marks,
                "credit_ratio": calculation["credit_ratio"],
                "total_components": calculation["total_components"],
                "satisfied_components": calculation[
                    "satisfied_components"
                ],
                "unsatisfied_components": calculation[
                    "unsatisfied_components"
                ],
                "status": "evaluated",
                "explanation": calculation["explanation"],
                "component_results": calculation["component_results"],
            }
        )

    # Protect against floating-point accumulation and over-scoring.
    total_awarded_marks = min(
        round(total_awarded_marks, 2),
        total_max_marks,
    )

    if total_max_marks > 0:
        percentage = (
            total_awarded_marks / total_max_marks
        ) * 100
    else:
        percentage = 0.0

    return {
        "assessment_id": validated_assessment["assessment_id"],
        "assessment_name": validated_assessment["name"],
        "total_marks": total_max_marks,
        "awarded_marks": total_awarded_marks,
        "percentage": round(percentage, 2),
        "criteria_breakdown": criteria_breakdown,
        "teacher_review_required": bool(criteria_requiring_review),
        "criteria_requiring_review": criteria_requiring_review,
    }
