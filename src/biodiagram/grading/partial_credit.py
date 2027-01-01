
"""
BioDiagramAI Partial Credit Calculator.

Calculates proportional marks for partially satisfied
assessment criteria.

The module is independent of biological topics and uses
teacher-configured maximum marks and evidence counts.

It does not evaluate biological correctness or define
assessment criteria.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any


def calculate_partial_credit(
    max_marks: float,
    total_components: int,
    satisfied_components: int,
) -> dict[str, Any]:
    """
    Calculate proportional marks for a partially satisfied criterion.
    """

    if (
        isinstance(max_marks, bool)
        or not isinstance(max_marks, (int, float))
        or not math.isfinite(max_marks)
        or max_marks < 0
    ):
        raise ValueError(
            "Maximum marks must be a finite non-negative number."
        )

    if (
        isinstance(total_components, bool)
        or not isinstance(total_components, int)
        or total_components <= 0
    ):
        raise ValueError(
            "Total components must be a positive integer."
        )

    if (
        isinstance(satisfied_components, bool)
        or not isinstance(satisfied_components, int)
        or not 0 <= satisfied_components <= total_components
    ):
        raise ValueError(
            "Satisfied components must be between zero "
            "and the total number of components."
        )

    validated_max_marks = float(max_marks)

    credit_ratio = satisfied_components / total_components

    awarded_marks = validated_max_marks * credit_ratio

    unsatisfied_components = (
        total_components - satisfied_components
    )

    return {
        "max_marks": validated_max_marks,
        "total_components": total_components,
        "satisfied_components": satisfied_components,
        "unsatisfied_components": unsatisfied_components,
        "credit_ratio": round(credit_ratio, 4),
        "awarded_marks": round(awarded_marks, 2),
        "explanation": (
            f"{satisfied_components} out of {total_components} "
            f"components satisfied. Awarded "
            f"{round(awarded_marks, 2)} out of "
            f"{validated_max_marks} marks."
        ),
    }


def calculate_component_credit(
    criterion: Mapping[str, Any],
    component_results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """
    Calculate partial credit using individual component outcomes.

    Each component result must contain a boolean 'satisfied' field.

    Args:
        criterion:
            Teacher-defined rubric criterion containing max_marks.

        component_results:
            Results for the components associated with that criterion.

    Returns:
        Partial-credit calculation with component-level evidence.

    Raises:
        ValueError: If criterion or component data is invalid.
    """

    if not isinstance(criterion, Mapping):
        raise ValueError("Criterion must be a mapping.")

    max_marks = criterion.get("max_marks")

    if (
        isinstance(max_marks, bool)
        or not isinstance(max_marks, (int, float))
        or not math.isfinite(max_marks)
        or max_marks < 0
    ):
        raise ValueError(
            "Criterion must contain a valid finite "
            "non-negative max_marks value."
        )

    validated_max_marks = float(max_marks)

    if (
        not isinstance(component_results, Sequence)
        or isinstance(component_results, (str, bytes))
        or not component_results
    ):
        raise ValueError(
            "At least one component result is required."
        )

    satisfied_components = 0

    validated_components: list[dict[str, Any]] = []

    for index, component in enumerate(component_results, start=1):

        if not isinstance(component, Mapping):
            raise ValueError(
                f"Component result {index} must be a mapping."
            )

        satisfied = component.get("satisfied")

        if not isinstance(satisfied, bool):
            raise ValueError(
                f"Component result {index} must contain "
                "a boolean 'satisfied' field."
            )

        if satisfied:
            satisfied_components += 1

        validated_components.append(dict(component))

    calculation = calculate_partial_credit(
        max_marks=validated_max_marks,
        total_components=len(validated_components),
        satisfied_components=satisfied_components,
    )

    return {
        "criterion_id": criterion.get("criterion_id"),
        "criterion_name": criterion.get("name"),
        **calculation,
        "component_results": validated_components,
    }
