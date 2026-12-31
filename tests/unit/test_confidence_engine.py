
from biodiagram.reasoning.confidence_engine import evaluate_confidence
from biodiagram.reasoning.rule_trace import (
    create_rule_trace,
    get_trace_by_rule,
)


def sample_evaluation():
    return {
        "total_rules": 2,
        "matched_count": 1,
        "unmatched_count": 1,
        "results": [
            {
                "rule_id": "rule.neuron_contains_nucleus",
                "rule_name": "Neuron Contains Nucleus",
                "status": "matched",
                "expected_fact": {
                    "subject": "bio.neuron",
                    "predicate": "rel.contains",
                    "object": "bio.nucleus",
                },
                "matched_fact": {
                    "subject": "neuron",
                    "predicate": "contains",
                    "object": "nucleus",
                },
                "explanation": "Matching fact found.",
            },
            {
                "rule_id": "rule.neuron_has_axon",
                "rule_name": "Neuron Has Axon",
                "status": "unmatched",
                "expected_fact": {
                    "subject": "bio.neuron",
                    "predicate": "rel.composed_of",
                    "object": "bio.axon",
                },
                "matched_fact": None,
                "explanation": "No matching fact found.",
            },
        ],
    }


def test_rule_trace_contains_evidence():
    trace = create_rule_trace(sample_evaluation())

    assert trace["total_rules"] == 2
    assert trace["matched_count"] == 1
    assert trace["unmatched_count"] == 1
    assert len(trace["traces"]) == 2

    assert trace["traces"][0]["rule_id"] == (
        "rule.neuron_contains_nucleus"
    )
    assert trace["traces"][0]["outcome"] == "supported_by_graph"
    assert trace["traces"][0]["evidence"] is not None


def test_get_trace_by_rule():
    trace = create_rule_trace(sample_evaluation())

    result = get_trace_by_rule(
        trace,
        "rule.neuron_contains_nucleus",
    )

    assert result is not None
    assert result["rule_id"] == "rule.neuron_contains_nucleus"


def test_get_trace_returns_none_for_unknown_rule():
    trace = create_rule_trace(sample_evaluation())

    result = get_trace_by_rule(trace, "unknown_rule")

    assert result is None


def test_unmatched_rule_requires_teacher_review():
    result = evaluate_confidence(sample_evaluation())

    assert result["decision"] == "teacher_review"
    assert result["teacher_review_required"] is True
    assert result["confidence_score"] == 0.5


def test_all_matched_rules_can_be_automatically_handled():
    evaluation = sample_evaluation()

    for rule in evaluation["results"]:
        rule["status"] = "matched"
        rule["matched_fact"] = rule["expected_fact"]

    result = evaluate_confidence(evaluation)

    assert result["confidence_score"] == 1.0
    assert result["decision"] == "automatic_handling"
    assert result["teacher_review_required"] is False


def test_low_evidence_confidence_requires_review():
    evaluation = sample_evaluation()

    for rule in evaluation["results"]:
        rule["status"] = "matched"
        rule["matched_fact"] = rule["expected_fact"]

    result = evaluate_confidence(
        evaluation,
        rule_confidences={
            "rule.neuron_contains_nucleus": 0.75,
            "rule.neuron_has_axon": 0.65,
        },
        auto_threshold=0.90,
    )

    assert result["confidence_score"] == 0.70
    assert result["decision"] == "teacher_review"


def test_invalid_threshold_raises_error():
    try:
        evaluate_confidence(
            sample_evaluation(),
            auto_threshold=1.5,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for invalid threshold.")
