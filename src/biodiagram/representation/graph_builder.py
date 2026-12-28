"""Build normalized scene graphs from diagram detections."""

from typing import Any, Mapping, Sequence

from biodiagram.representation.schemas import (
    SceneGraph,
    SceneGraphNode,
    SceneGraphEdge,
    SceneGraphLabel,
)


def _normalize_entity_name(value: Any) -> str:
    """Normalize biological entity names for consistent comparison."""

    if value is None:
        return ""

    return " ".join(str(value).strip().casefold().split())


def _clean_text(value: Any) -> str:
    """Remove unnecessary whitespace while preserving display casing."""

    if value is None:
        return ""

    return " ".join(str(value).strip().split())


def _generate_id(prefix: str, index: int, used_ids: set[str]) -> str:
    """Generate a unique ID without overwriting an existing ID."""

    candidate = f"{prefix}_{index}"
    counter = index

    while candidate in used_ids:
        counter += 1
        candidate = f"{prefix}_{counter}"

    return candidate


def build_scene_graph(
    detections: Sequence[Mapping[str, Any]],
    relationships: Sequence[Mapping[str, Any]] | None = None,
    labels: Sequence[Mapping[str, Any]] | None = None,
) -> SceneGraph:
    """
    Convert diagram detections into a normalized scene graph.

    Args:
        detections: Detected diagram elements with position and type.
        relationships: Relationships between detected elements.
        labels: Recognized text labels with their positions.

    Returns:
        A SceneGraph containing normalized nodes, edges and labels.
    """

    nodes = []
    edges = []
    graph_labels = []

    node_ids = set()

    # Normalize detections and create scene graph nodes.
    for index, detection in enumerate(detections, start=1):
        if not isinstance(detection, Mapping):
            raise ValueError("Each detection must be a mapping.")

        node_data = dict(detection)

        element_type = _normalize_entity_name(
            node_data.get("element_type")
        )

        if not element_type:
            raise ValueError(
                f"Detection {index} has no valid element_type."
            )

        node_data["element_type"] = element_type

        if "label" in node_data:
            cleaned_label = _clean_text(node_data["label"])
            node_data["label"] = cleaned_label or None

        node_id = str(
            node_data.get("node_id") or
            _generate_id("node", index, node_ids)
        ).strip()

        if not node_id:
            raise ValueError("Node ID cannot be empty.")

        if node_id in node_ids:
            raise ValueError(f"Duplicate node ID found: {node_id}")

        node_data["node_id"] = node_id
        node_ids.add(node_id)

        nodes.append(SceneGraphNode(**node_data))

    # Construct edges from explicitly supplied relationships.
    edge_ids = set()

    for index, relationship in enumerate(
        relationships or [], start=1
    ):
        if not isinstance(relationship, Mapping):
            raise ValueError("Each relationship must be a mapping.")

        edge_data = dict(relationship)

        edge_id = str(
            edge_data.get("edge_id") or
            _generate_id("edge", index, edge_ids)
        ).strip()

        if not edge_id:
            raise ValueError("Edge ID cannot be empty.")

        if edge_id in edge_ids:
            raise ValueError(f"Duplicate edge ID found: {edge_id}")

        source_id = str(edge_data.get("source_node_id", "")).strip()
        target_id = str(edge_data.get("target_node_id", "")).strip()

        if source_id not in node_ids:
            raise ValueError(f"Unknown source node ID: {source_id}")

        if target_id not in node_ids:
            raise ValueError(f"Unknown target node ID: {target_id}")

        relation_type = _normalize_entity_name(
            edge_data.get("relation_type")
        )

        if not relation_type:
            raise ValueError(
                f"Relationship {index} has no valid relation_type."
            )

        edge_data["edge_id"] = edge_id
        edge_data["source_node_id"] = source_id
        edge_data["target_node_id"] = target_id
        edge_data["relation_type"] = relation_type

        edge_ids.add(edge_id)
        edges.append(SceneGraphEdge(**edge_data))

    # Create normalized recognized text labels.
    label_ids = set()

    for index, label in enumerate(labels or [], start=1):
        if not isinstance(label, Mapping):
            raise ValueError("Each label must be a mapping.")

        label_data = dict(label)

        label_id = str(
            label_data.get("label_id") or
            _generate_id("label", index, label_ids)
        ).strip()

        if not label_id:
            raise ValueError("Label ID cannot be empty.")

        if label_id in label_ids:
            raise ValueError(f"Duplicate label ID found: {label_id}")

        text = _clean_text(label_data.get("text"))

        if not text:
            raise ValueError(
                f"Recognized label {index} has no valid text."
            )

        label_data["label_id"] = label_id
        label_data["text"] = text

        label_ids.add(label_id)
        graph_labels.append(SceneGraphLabel(**label_data))

    return SceneGraph(
        nodes=nodes,
        edges=edges,
        labels=graph_labels,
    )
