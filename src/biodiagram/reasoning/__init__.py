
"""BioDiagramAI biological reasoning package.

Provides biological rule definitions, deterministic evaluation,
confidence-based decision support, and explainable reasoning traces.
"""

from biodiagram.reasoning.biological_rules import (
    get_biological_rule,
    get_biological_rules,
    get_expected_facts,
    get_rules_by_scope,
)

from biodiagram.reasoning.rule_engine import (
    evaluate_biological_rules,
)

from biodiagram.reasoning.confidence_engine import (
    evaluate_confidence,
)

from biodiagram.reasoning.rule_trace import (
    create_rule_trace,
    get_trace_by_rule,
)

__all__ = [
    "get_biological_rule",
    "get_biological_rules",
    "get_expected_facts",
    "get_rules_by_scope",
    "evaluate_biological_rules",
    "evaluate_confidence",
    "create_rule_trace",
    "get_trace_by_rule",
]
