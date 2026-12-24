"""Build graph representations from manually supplied diagram detections."""

from typing import Any, Mapping, Sequence

from biodiagram.representation.schemas import (
    SceneGraph,
    SceneGraphNode,
    SceneGraphEdge,
    SceneGraphLabel,
)


def build_scene_graph(
    detections: Sequence[Mapping[str, Any]],
    relationships: Sequence[Mapping[str, Any]] | None = None,
    labels: Sequence[Mapping[str, Any]] | None = None,
) -> SceneGraph:
    """
    Convert manually supplied detections into a scene graph.

    Args:
        detections: Detected diagram elements with position and type.
        relationships: Explicit relationships between detected elements.
        labels: Recognized text labels with their positions.

    Returns:
        A SceneGraph containing nodes, edges and labels.
    """

    nodes = []
    edges = []
    graph_labels = []

    # Convert detections into scene graph nodes.
    for index, detection in enumerate(detections, start=1):
        node_data = dict(detection)

        node_data.setdefault("node_id", f"node_{index}")

        nodes.append(SceneGraphNode(**node_data))

    # Ensure that node IDs are unique.
    node_ids = {node.node_id for node in nodes}

    if len(node_ids) != len(nodes):
        raise ValueError("Duplicate node IDs found in detections.")

    # Track edge IDs to ensure uniqueness.
    edge_ids = set()

    # Convert explicitly supplied relationships into edges.
    for index, relationship in enumerate(
        relationships or [], start=1
    ):
        edge_data = dict(relationship)

        edge_data.setdefault("edge_id", f"edge_{index}")
        if edge_data["edge_id"] in edge_ids:
            raise ValueError(
                f"Duplicate edge ID found: {edge_data['edge_id']}"
            )

        edge_ids.add(edge_data["edge_id"])

        source_id = edge_data["source_node_id"]
        target_id = edge_data["target_node_id"]

        if source_id not in node_ids:
            raise ValueError(
                f"Unknown source node ID: {source_id}"
            )

        if target_id not in node_ids:
            raise ValueError(
                f"Unknown target node ID: {target_id}"
            )

        edges.append(SceneGraphEdge(**edge_data))

    # Track label IDs to ensure uniqueness.
    label_ids = set()

    # Convert separately supplied recognized labels.
    for index, label in enumerate(labels or [], start=1):
        label_data = dict(label)

        label_data.setdefault("label_id", f"label_{index}")

        if label_data["label_id"] in label_ids:
            raise ValueError(
                f"Duplicate label ID found: {label_data['label_id']}"
            )

        label_ids.add(label_data["label_id"])

        graph_labels.append(SceneGraphLabel(**label_data))

    return SceneGraph(
        nodes=nodes,
        edges=edges,
        labels=graph_labels,
    )
