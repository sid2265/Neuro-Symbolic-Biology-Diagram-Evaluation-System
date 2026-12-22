
"""Extract initial spatial and structural relationships."""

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


def extract_spatial_relations(
    scene_graph: SceneGraph,
) -> SceneGraph:
    """
    Extract spatial relationships between scene graph nodes.

    Detects:
    - contains
    - overlaps
    - left_of
    - right_of
    - above
    - below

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

            # If no box relationship exists, check direction.
            if relation is None:

                dx = node_b.x - node_a.x
                dy = node_b.y - node_a.y

                # Do not invent a direction for identical centers.
                if dx == 0 and dy == 0:
                    continue

                if abs(dx) >= abs(dy):

                    if dx < 0:
                        relation = "right_of"
                    else:
                        relation = "left_of"

                else:

                    if dy < 0:
                        relation = "below"
                    else:
                        relation = "above"

            # Identify the relationship.
            relation_key = (
                source_id,
                target_id,
                relation,
            )

            # Avoid duplicate relationships.
            if relation_key in existing_relations:
                continue

            # Find an unused edge ID.
            while f"edge_{edge_number}" in existing_edge_ids:
                edge_number += 1

            # Create the relationship edge.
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

    return scene_graph
