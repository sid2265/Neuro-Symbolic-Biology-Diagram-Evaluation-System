"""Compare student and reference biological diagram scene graphs."""

from collections import Counter
from typing import Any, Mapping

from biodiagram.representation.schemas import SceneGraph


def _read(value: Any, key: str, default: Any = None) -> Any:
    """Read a field from a dictionary or model object."""

    if isinstance(value, Mapping):
        return value.get(key, default)

    return getattr(value, key, default)


def _normalize(value: Any) -> str:
    """Normalize biological entity names for comparison."""

    if value is None:
        return ""

    return " ".join(str(value).strip().casefold().split())


def _nodes(graph: Any) -> list[Any]:
    return list(_read(graph, "nodes", []) or [])


def _edges(graph: Any) -> list[Any]:
    return list(_read(graph, "edges", []) or [])


def _node_signature(node: Any) -> tuple[str, str]:
    """Create a normalized signature for a biological entity."""

    return (
        _normalize(_read(node, "element_type")),
        _normalize(_read(node, "label")),
    )


def _node_id(node: Any) -> str:
    return str(_read(node, "node_id", ""))


def _edge_signature(
    edge: Any,
    node_mapping: dict[str, str] | None = None,
) -> tuple[str, str, str]:
    """Create a directed relationship signature."""

    mapping = node_mapping or {}

    source = str(_read(edge, "source_node_id", ""))
    target = str(_read(edge, "target_node_id", ""))

    return (
        mapping.get(source, source),
        mapping.get(target, target),
        _normalize(_read(edge, "relation_type")),
    )


def _match_nodes(
    student_nodes: list[Any],
    reference_nodes: list[Any],
) -> tuple[
    dict[str, str],
    list[Any],
    list[Any],
    list[dict[str, Any]],
    list[Any],
]:
    """Match student nodes against reference nodes one-to-one."""

    unmatched_reference = list(reference_nodes)

    node_mapping = {}
    extra_nodes = []
    mismatches = []
    exact_matches = []

    # First pass: match exact normalized entity signatures.
    for student_node in student_nodes:
        student_signature = _node_signature(student_node)

        match_index = next(
            (
                index
                for index, reference_node
                in enumerate(unmatched_reference)
                if _node_signature(reference_node) == student_signature
            ),
            None,
        )

        if match_index is None:
            continue

        reference_node = unmatched_reference.pop(match_index)

        student_id = _node_id(student_node)
        reference_id = _node_id(reference_node)

        node_mapping[student_id] = reference_id
        exact_matches.append(student_node)

    # Second pass: identify same-type entities with incorrect labels.
    for student_node in student_nodes:
        student_id = _node_id(student_node)

        if student_id in node_mapping:
            continue

        student_type = _normalize(
            _read(student_node, "element_type")
        )

        match_index = next(
            (
                index
                for index, reference_node
                in enumerate(unmatched_reference)
                if _normalize(
                    _read(reference_node, "element_type")
                ) == student_type
            ),
            None,
        )

        if match_index is None:
            extra_nodes.append(student_node)
            continue

        reference_node = unmatched_reference.pop(match_index)

        reference_id = _node_id(reference_node)
        node_mapping[student_id] = reference_id

        mismatches.append(
            {
                "student_node_id": student_id,
                "reference_node_id": reference_id,
                "mismatch": "label_mismatch",
                "student_label": _read(student_node, "label"),
                "reference_label": _read(reference_node, "label"),
            }
        )

    return (
        node_mapping,
        unmatched_reference,
        extra_nodes,
        mismatches,
        exact_matches,
    )


def compare_graphs(
    student_graph: SceneGraph | Mapping[str, Any],
    reference_graph: SceneGraph | Mapping[str, Any],
) -> dict[str, Any]:
    """
    Compare a student's scene graph with a reference scene graph.

    Identifies matched, missing, extra and incorrectly labelled
    biological entities and relationships.

    Returns:
        A dictionary containing graph differences and similarity metrics.
    """

    student_nodes = _nodes(student_graph)
    reference_nodes = _nodes(reference_graph)

    student_edges = _edges(student_graph)
    reference_edges = _edges(reference_graph)

    (
        node_mapping,
        missing_nodes,
        extra_nodes,
        node_mismatches,
        exact_node_matches,
    ) = _match_nodes(student_nodes, reference_nodes)

    # Create relationship signatures after node mapping.
    reference_edge_counts = Counter(
        _edge_signature(edge)
        for edge in reference_edges
    )

    matched_edges = []
    missing_edges = []
    extra_edges = []

    # Match relationships one-to-one, preserving duplicates.
    for edge in student_edges:
        signature = _edge_signature(edge, node_mapping)

        if reference_edge_counts[signature] > 0:
            matched_edges.append(edge)
            reference_edge_counts[signature] -= 1
        else:
            extra_edges.append(edge)

    # Any remaining reference relationships are missing.
    remaining_reference_edges = reference_edge_counts.copy()

    for edge in reference_edges:
        signature = _edge_signature(edge)

        if remaining_reference_edges[signature] > 0:
            missing_edges.append(edge)
            remaining_reference_edges[signature] -= 1

    # Calculate similarity using exact matches only.
    matched_node_count = len(exact_node_matches)
    matched_edge_count = len(matched_edges)

    reference_element_count = (
        len(reference_nodes) + len(reference_edges)
    )

    student_element_count = (
        len(student_nodes) + len(student_edges)
    )

    total_elements = max(
        reference_element_count,
        student_element_count,
    )

    matched_elements = matched_node_count + matched_edge_count

    similarity = (
        matched_elements / total_elements
        if total_elements
        else 1.0
    )

    return {
        "similarity": round(similarity, 4),

        "matched_node_count": matched_node_count,
        "matched_edge_count": matched_edge_count,

        "missing_nodes": missing_nodes,
        "extra_nodes": extra_nodes,

        "missing_entities": missing_nodes,
        "extra_entities": extra_nodes,

        "node_mismatches": node_mismatches,

        "missing_edges": missing_edges,
        "extra_edges": extra_edges,

        "is_identical": (
            not missing_nodes
            and not extra_nodes
            and not node_mismatches
            and not missing_edges
            and not extra_edges
        ),
    }


def match_graphs(
    student_graph: SceneGraph | Mapping[str, Any],
    reference_graph: SceneGraph | Mapping[str, Any],
) -> dict[str, Any]:
    """Alias for compare_graphs."""

    return compare_graphs(student_graph, reference_graph)
