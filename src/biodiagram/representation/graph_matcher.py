"""Compare student and reference biological diagram scene graphs."""

from typing import Any, Mapping

from biodiagram.representation.schemas import SceneGraph


def _read(value: Any, key: str, default: Any = None) -> Any:
    """Read a field from a dictionary or model object."""

    if isinstance(value, Mapping):
        return value.get(key, default)

    return getattr(value, key, default)


def _normalize(value: Any) -> str:
    """Normalize text for case-insensitive comparison."""

    if value is None:
        return ""
    return " ".join(str(value).strip().lower().split())


def _nodes(graph: Any) -> list[Any]:
    return list(_read(graph, "nodes", []) or [])


def _edges(graph: Any) -> list[Any]:
    return list(_read(graph, "edges", []) or [])


def _node_signature(node: Any) -> tuple[str, str]:
    """Return the biological element type and normalized label."""

    return (
        _normalize(_read(node, "element_type")),
        _normalize(_read(node, "label")),
    )


def _edge_signature(
    edge: Any,
    node_mapping: dict[str, str] | None = None,
) -> tuple[str, str, str]:
    """Return a directed relationship signature."""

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
) -> tuple[dict[str, str], list[Any], list[Any], list[dict[str, Any]]]:
    """Match nodes using element types and labels."""

    unmatched_reference = list(reference_nodes)
    node_mapping = {}
    extra_nodes = []
    mismatches = []

    for student_node in student_nodes:
        student_id = str(_read(student_node, "node_id", ""))
        student_signature = _node_signature(student_node)

        exact_match = next(
            (
                node
                for node in unmatched_reference
                if _node_signature(node) == student_signature
            ),
            None,
        )

        if exact_match is not None:
            reference_id = str(_read(exact_match, "node_id", ""))
            node_mapping[student_id] = reference_id
            unmatched_reference.remove(exact_match)
            continue

        same_type = next(
            (
                node
                for node in unmatched_reference
                if _normalize(_read(node, "element_type"))
                == student_signature[0]
            ),
            None,
        )

        if same_type is not None:
            reference_id = str(_read(same_type, "node_id", ""))
            node_mapping[student_id] = reference_id
            unmatched_reference.remove(same_type)

            mismatches.append(
                {
                    "student_node_id": student_id,
                    "reference_node_id": reference_id,
                    "mismatch": "label_mismatch",
                    "student_label": _read(student_node, "label"),
                    "reference_label": _read(same_type, "label"),
                }
            )
        else:
            extra_nodes.append(student_node)

    return node_mapping, unmatched_reference, extra_nodes, mismatches


def compare_graphs(
    student_graph: SceneGraph | Mapping[str, Any],
    reference_graph: SceneGraph | Mapping[str, Any],
) -> dict[str, Any]:
    """
    Compare a student's scene graph against a reference scene graph.

    Node matching uses element types and normalized labels. Edge matching
    preserves direction and relationship type.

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
    ) = _match_nodes(student_nodes, reference_nodes)

    reference_edge_signatures = {
        _edge_signature(edge)
        for edge in reference_edges
    }

    matched_edges = []
    missing_edges = []
    extra_edges = []

    mapped_student_signatures = [
        _edge_signature(edge, node_mapping)
        for edge in student_edges
    ]

    matched_reference_signatures = set()

    for edge, signature in zip(student_edges, mapped_student_signatures):
        if signature in reference_edge_signatures:
            matched_edges.append(edge)
            matched_reference_signatures.add(signature)
        else:
            extra_edges.append(edge)

    for edge in reference_edges:
        signature = _edge_signature(edge)

        if signature not in matched_reference_signatures:
            missing_edges.append(edge)

    total_elements = (
        len(reference_nodes)
        + len(reference_edges)
    )

    matched_elements = (
        len(node_mapping) - len(node_mismatches)
        + len(matched_edges)
    )

    similarity = (
        matched_elements / total_elements
        if total_elements
        else 1.0
    )

    return {
        "similarity": round(similarity, 4),
        "matched_node_count": len(node_mapping),
        "matched_edge_count": len(matched_edges),
        "missing_nodes": missing_nodes,
        "extra_nodes": extra_nodes,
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
