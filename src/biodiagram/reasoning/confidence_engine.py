
"""
BioDiagramAI Confidence-Based Evaluation Engine.

Determines whether biological rule evaluation has sufficient evidence
for automatic handling or requires teacher review.

Confidence is based on rule coverage and optional upstream evidence
confidence. It is not a guarantee of biological correctness.

This module does not perform teacher assessment or mark deduction.
"""

from __future__ import annotations

from typing import Any, Mapping


def evaluate_confidence(
    evaluation_result: Mapping[str, Any],
    rule_confidences: Mapping[str, float] | None = None,
    auto_threshold: float = 0.90,
    require_all_rules_matched: bool = True,
) -> dict[str, Any]:
    """
    Determine confidence and recommend automatic handling or review.

    Args:
        evaluation_result:
            Output returned by evaluate_biological_rules().

        rule_confidences:
            Optional mapping of rule IDs to upstream evidence confidence
            values in the range 0.0 to 1.0.

        auto_threshold:
            Minimum overall confidence for automatic handling.

        require_all_rules_matched:
            If True, any unmatched biological rule requires teacher review.

    Returns:
        Confidence summary containing:
        - confidence_score
        - confidence_level
        - decision
        - teacher_review_required
        - matched_count
        - unmatched_count
        - rule_confidence_details

    Raises:
        ValueError: If confidence thresholds or result structure are invalid.
    """

    if not 0.0 <= auto_threshold <= 1.0:
        raise ValueError(
            "auto_threshold must be between 0.0 and 1.0."
        )

    results = evaluation_result.get("results")

    if not isinstance(results, list):
        raise ValueError(
            "Evaluation result must contain a list named 'results'."
        )

    supplied_confidences = rule_confidences or {}

    total_rules = len(results)
    matched_count = 0
    unmatched_count = 0
    confidence_values: list[float] = []
    details: list[dict[str, Any]] = []

    for result in results:
        if not isinstance(result, Mapping):
            raise ValueError(
                "Every rule evaluation result must be a mapping."
            )

        rule_id = str(result.get("rule_id", "unknown_rule"))
        status = str(result.get("status", "unknown"))

        if status == "matched":
            matched_count += 1
            default_confidence = 1.0
        elif status == "unmatched":
            unmatched_count += 1
            default_confidence = 0.0
        else:
            default_confidence = 0.0

        confidence = supplied_confidences.get(
            rule_id,
            default_confidence,
        )

        if not isinstance(confidence, (int, float)):
            raise ValueError(
                f"Confidence for rule '{rule_id}' must be numeric."
            )

        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                f"Confidence for rule '{rule_id}' must be "
                "between 0.0 and 1.0."
            )

        confidence = float(confidence)
        confidence_values.append(confidence)

        details.append(
            {
                "rule_id": rule_id,
                "engine_status": status,
                "evidence_confidence": confidence,
            }
        )

    if total_rules == 0:
        confidence_score = 0.0
    else:
        confidence_score = sum(confidence_values) / total_rules

    if confidence_score >= 0.90:
        confidence_level = "high"
    elif confidence_score >= 0.70:
        confidence_level = "moderate"
    else:
        confidence_level = "low"

    all_rules_matched = (
        total_rules > 0
        and matched_count == total_rules
    )

    if require_all_rules_matched and not all_rules_matched:
        teacher_review_required = True
    else:
        teacher_review_required = (
            confidence_score < auto_threshold
        )

    if teacher_review_required:
        decision = "teacher_review"
    else:
        decision = "automatic_handling"

    return {
        "total_rules": total_rules,
        "matched_count": matched_count,
        "unmatched_count": unmatched_count,
        "confidence_score": round(confidence_score, 4),
        "confidence_level": confidence_level,
        "auto_threshold": auto_threshold,
        "decision": decision,
        "teacher_review_required": teacher_review_required,
        "rule_confidence_details": details,
        "explanation": (
            "Teacher review is recommended because the evidence "
            "is incomplete or does not meet the confidence threshold."
            if teacher_review_required
            else
            "The rule evidence meets the configured criteria "
            "for automatic handling."
        ),
    }
