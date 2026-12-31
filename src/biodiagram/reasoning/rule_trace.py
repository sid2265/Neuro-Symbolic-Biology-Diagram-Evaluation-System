
"""
BioDiagramAI Biological Rule Reasoning Trace.

Creates an explainable record of deterministic rule-engine evaluations.

Each trace records:
- Rule ID and rule name.
- Expected biological fact.
- Observed evidence, if available.
- Evaluation outcome.
- Explanation of the result.

This module does not perform biological evaluation or teacher scoring.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping


def create_rule_trace(
    evaluation_result: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Convert rule-engine output into an explainable reasoning trace.

    Args:
        evaluation_result:
            Output dictionary returned by evaluate_biological_rules().

    Returns:
        Structured reasoning trace containing individual rule records
        and an evaluation summary.

    Raises:
        ValueError: If the evaluation result has an invalid structure.
    """

    results = evaluation_result.get("results")

    if not isinstance(results, list):
        raise ValueError(
            "Evaluation result must contain a list named 'results'."
        )

    trace_entries: list[dict[str, Any]] = []

    for index, result in enumerate(results, start=1):
        if not isinstance(result, Mapping):
            raise ValueError(
                f"Rule evaluation result {index} must be a mapping."
            )

        rule_id = str(result.get("rule_id", "unknown_rule"))
        rule_name = str(result.get("rule_name", rule_id))
        status = str(result.get("status", "unknown"))

        expected_fact = result.get("expected_fact", {})
        evidence = result.get("matched_fact")

        if not isinstance(expected_fact, Mapping):
            expected_fact = {}

        if evidence is not None and not isinstance(evidence, Mapping):
            raise ValueError(
                f"Evidence for rule '{rule_id}' must be a mapping."
            )

        if status == "matched":
            outcome = "supported_by_graph"
            reasoning = (
                "A scene graph fact matches the expected biological "
                "subject, predicate, and object."
            )
        elif status == "unmatched":
            outcome = "not_found_in_graph"
            reasoning = (
                "The expected biological relationship was not found "
                "among the extracted scene graph facts."
            )
        else:
            outcome = "evaluation_unknown"
            reasoning = (
                "The rule engine returned an unrecognized evaluation "
                "status. Further inspection is required."
            )

        trace_entries.append(
            {
                "trace_id": f"trace_{index}",
                "rule_id": rule_id,
                "rule_name": rule_name,
                "expected_fact": deepcopy(dict(expected_fact)),
                "evidence": (
                    deepcopy(dict(evidence))
                    if evidence is not None
                    else None
                ),
                "outcome": outcome,
                "engine_status": status,
                "reasoning": reasoning,
                "engine_explanation": str(
                    result.get("explanation", "")
                ),
            }
        )

    matched_count = sum(
        entry["engine_status"] == "matched"
        for entry in trace_entries
    )

    unmatched_count = sum(
        entry["engine_status"] == "unmatched"
        for entry in trace_entries
    )

    return {
        "trace_version": "1.0",
        "total_rules": len(trace_entries),
        "matched_count": matched_count,
        "unmatched_count": unmatched_count,
        "traces": trace_entries,
    }


def get_trace_by_rule(
    trace: Mapping[str, Any],
    rule_id: str,
) -> dict[str, Any] | None:
    """
    Return the reasoning trace for a particular rule ID.

    Returns:
        A copy of the matching trace entry, or None if not found.
    """

    entries = trace.get("traces", [])

    if not isinstance(entries, list):
        return None

    for entry in entries:
        if (
            isinstance(entry, Mapping)
            and entry.get("rule_id") == rule_id
        ):
            return deepcopy(dict(entry))

    return None
