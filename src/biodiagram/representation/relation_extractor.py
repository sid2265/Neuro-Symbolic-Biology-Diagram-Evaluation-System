
"""Extract spatial and structural relationships between diagram elements."""

from typing import Mapping

from biodiagram.representation.schemas import (
    SceneGraph,
    SceneGraphEdge,
)


def _get_bounds(node):
    """Calculate bounding box coordinates for a scene graph node."""

    if node.width is None or node.height is None:
        return None

    if node.width <= 0 or node.height <= 0:
        return None

    half_width = node.width / 2
    half_height = node.height / 2

    return (
        node.x - half_width,
        node.y - half_height,
        node.x + half_width,
        node.y + half_height,
    )


def _contains(outer, inner):
    """Check whether one bounding box contains another."""

    return (
        outer[0] <= inner[0]
        and outer[1] <= inner[1]
        and outer[2] >= inner[2]
        and outer[3] >= inner[3]
        and outer != inner
    )


def _overlaps(box_a, box_b):
    """Check whether two bounding boxes overlap."""

    return (
        box_a[0] < box_b[2]
        and box_a[2] > box_b[0]
        and box_a[1] < box_b[3]
        and box_a[3] > box_b[1]
    )


def _get_direction(node_a, node_b, box_a, box_b):
    """Determine the direction of node A relative to node B."""

    dx = node_b.x - node_a.x
    dy = node_b.y - node_a.y

    if dx == 0 and dy == 0:
        return None

    if box_a is not None and box_b is not None:
        horizontal_gap = max(
            box_b[0] - box_a[2],
            box_a[0] - box_b[2],
            0,
        )

        vertical_gap = max(
            box_b[1] - box_a[3],
            box_a[1] - box_b[3],
            0,
        )

        if horizontal_gap > vertical_gap:
            return "left_of" if dx > 0 else "right_of"

        if vertical_gap > horizontal_gap:
            return "above" if dy > 0 else "below"

    if abs(dx) >= abs(dy):
        return "left_of" if dx > 0 else "right_of"

    return "above" if dy > 0 else "below"


def extract_spatial_relations(
    scene_graph: SceneGraph,
    pointer_targets: Mapping[str, str] | None = None,
) -> SceneGraph:
    """
    Extract spatial and pointer relationships between scene graph nodes.

    Detects:
    - contains
    - overlaps
    - left_of
    - right_of
    - above
    - below
    - points_to

    pointer_targets maps pointer-node IDs to target-node IDs.

    Existing edges are preserved and duplicate relationships
    are not added. The supplied graph is updated in place.
    """

    if len(scene_graph.nodes) < 2:
        return scene_graph

    existing_relations = {
        (
            edge.source_node_id,
            edge.target_node_id,
            edge.relation_type,
        )
        for edge in scene_graph.edges
    }

    existing_edge_ids = {
        edge.edge_id for edge in scene_graph.edges
    }

    valid_node_ids = {
        node.node_id for node in scene_graph.nodes
    }

    edge_number = 1

    # Compare every pair of nodes.
    for index, node_a in enumerate(scene_graph.nodes):

        for node_b in scene_graph.nodes[index + 1:]:

            box_a = _get_bounds(node_a)
            box_b = _get_bounds(node_b)

            relation = None
            source_id = node_a.node_id
            target_id = node_b.node_id

            # Check containment and overlap.
            if box_a is not None and box_b is not None:

                if _contains(box_a, box_b):
                    relation = "contains"

                elif _contains(box_b, box_a):
                    relation = "contains"
                    source_id = node_b.node_id
                    target_id = node_a.node_id

                elif _overlaps(box_a, box_b):
                    relation = "overlaps"

            # Determine direction if no box relationship exists.
            if relation is None:
                relation = _get_direction(
                    node_a,
                    node_b,
                    box_a,
                    box_b,
                )

            if relation is None:
                continue

            relation_key = (
                source_id,
                target_id,
                relation,
            )

            if relation_key in existing_relations:
                continue

            # Find an unused edge ID.
            while f"edge_{edge_number}" in existing_edge_ids:
                edge_number += 1

            edge = SceneGraphEdge(
                edge_id=f"edge_{edge_number}",
                source_node_id=source_id,
                target_node_id=target_id,
                relation_type=relation,
            )

            scene_graph.edges.append(edge)

            existing_relations.add(relation_key)
            existing_edge_ids.add(edge.edge_id)

            edge_number += 1

    # Add explicitly identified pointer relationships.
    if pointer_targets:

        for pointer_id, target_id in pointer_targets.items():

            # Both endpoints must exist in the scene graph.
            if (
                pointer_id not in valid_node_ids
                or target_id not in valid_node_ids
                or pointer_id == target_id
            ):
                continue

            relation_key = (
                pointer_id,
                target_id,
                "points_to",
            )

            if relation_key in existing_relations:
                continue

            while f"edge_{edge_number}" in existing_edge_ids:
                edge_number += 1

            edge = SceneGraphEdge(
                edge_id=f"edge_{edge_number}",
                source_node_id=pointer_id,
                target_node_id=target_id,
                relation_type="points_to",
            )

            scene_graph.edges.append(edge)

            existing_relations.add(relation_key)
            existing_edge_ids.add(edge.edge_id)

            edge_number += 1

    return scene_graph
