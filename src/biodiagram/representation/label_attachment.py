"""Attach recognized labels to detected diagram entities."""

from math import hypot
from typing import Mapping, Optional

from biodiagram.representation.schemas import SceneGraph


def attach_labels_to_nodes(
    scene_graph: SceneGraph,
    pointer_targets: Optional[Mapping[str, str]] = None,
    max_distance: Optional[float] = None,
) -> SceneGraph:
    """
    Associate recognized text labels with scene graph nodes.

    Args:
        scene_graph: Graph containing detected nodes and OCR labels.
        pointer_targets: Optional mapping of label_id to node_id
            obtained from pointer or arrow detection.
        max_distance: Optional maximum Euclidean distance allowed
            for geometric association. Uses the same coordinate
            units as the scene graph.

    Returns:
        Updated scene graph with labels attached to nodes.

    Notes:
        Pointer evidence takes priority over geometric proximity.
        Nodes without a suitable label remain unchanged.
        The supplied scene graph is updated in place.
    """

    if max_distance is not None and max_distance < 0:
        raise ValueError("max_distance cannot be negative.")

    if not scene_graph.nodes or not scene_graph.labels:
        return scene_graph

    pointer_targets = pointer_targets or {}

    # Create a lookup for valid node IDs.
    node_lookup = {
        node.node_id: node
        for node in scene_graph.nodes
    }

    # Validate explicitly supplied pointer associations.
    for label_id, node_id in pointer_targets.items():
        if node_id not in node_lookup:
            raise ValueError(
                f"Pointer target references unknown node: {node_id}"
            )

        if not any(
            label.label_id == label_id
            for label in scene_graph.labels
        ):
            raise ValueError(
                f"Unknown label ID in pointer mapping: {label_id}"
            )

    # Associate each recognized label with a node.
    for label in scene_graph.labels:

        # First priority: existing pointer evidence.
        if label.label_id in pointer_targets:
            selected_node = node_lookup[
                pointer_targets[label.label_id]
            ]

        else:
            # Second priority: nearest detected entity.
            nearest_node = None
            nearest_distance = float("inf")

            for node in scene_graph.nodes:
                # Calculate distance from the label to the node's bounding box.
                if (
                    node.width is not None
                    and node.height is not None
                    and node.width > 0
                    and node.height > 0
                ):
                    half_width = node.width / 2
                    half_height = node.height / 2

                    dx = max(
                        abs(label.x - node.x) - half_width,
                        0,
                    )

                    dy = max(
                        abs(label.y - node.y) - half_height,
                        0,
                    )

                    distance = hypot(dx, dy)

                else:
                    # Fall back to centre-to-centre distance.
                    distance = hypot(
                        label.x - node.x,
                        label.y - node.y,
                    )

                if distance < nearest_distance:
                    nearest_distance = distance
                    nearest_node = node

            # Skip labels outside the permitted distance.
            if nearest_node is None:
                continue

            if (
                max_distance is not None
                and nearest_distance > max_distance
            ):
                continue

            selected_node = nearest_node

        # Attach the recognized text without duplicating it.
        existing_labels = (
            selected_node.label.split("; ")
            if selected_node.label
            else []
        )

        if label.text not in existing_labels:
            existing_labels.append(label.text)

        selected_node.label = "; ".join(existing_labels)

    return scene_graph