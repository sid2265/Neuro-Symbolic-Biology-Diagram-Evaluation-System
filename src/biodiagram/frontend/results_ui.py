
"""Streamlit interface for displaying diagram evaluation results."""

import json
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def _get_value(data, key, default=None):
    """Read a value from either a dictionary or an object."""
    if isinstance(data, dict):
        return data.get(key, default)

    return getattr(data, key, default)


def _as_list(value):
    """Ensure the supplied value is displayed as a list."""
    if value is None:
        return []

    if isinstance(value, (list, tuple)):
        return list(value)

    return []


def _format_confidence(value):
    """Format confidence values for display."""
    if value is None:
        return "Not available"

    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return "Not available"


def _load_image(image_source):
    """Load an image from a path, uploaded file, or PIL image."""
    if image_source is None:
        return None

    try:
        if isinstance(image_source, Image.Image):
            return image_source.convert("RGB").copy()

        if isinstance(image_source, (str, Path)):
            return Image.open(image_source).convert("RGB")

        return Image.open(image_source).convert("RGB")

    except (OSError, ValueError, TypeError):
        return None


def _build_scene_graph_dot(nodes, edges):
    """Create Graphviz DOT text for scene graph visualization."""

    if not nodes:
        return None

    lines = [
        "digraph SceneGraph {",
        '    graph [rankdir="LR", bgcolor="transparent"];',
        '    node [shape=box, style="rounded,filled", '
        'fillcolor="lightblue", fontname="Arial"];',
        '    edge [fontname="Arial"];',
    ]

    node_ids = set()

    for index, node in enumerate(nodes):
        node_id = str(
            _get_value(node, "node_id", f"Node_{index + 1}")
        )

        node_ids.add(node_id)

        label = (
            _get_value(node, "label")
            or _get_value(node, "element_type", "Unknown")
        )

        confidence = _format_confidence(
            _get_value(node, "confidence")
        )

        display_label = (
            f"{label}\nID: {node_id}\nConfidence: {confidence}"
        )

        lines.append(
            f"    {json.dumps(node_id)} "
            f"[label={json.dumps(display_label)}];"
        )

    for edge in edges:
        source = str(
            _get_value(edge, "source_node_id", "")
        )

        target = str(
            _get_value(edge, "target_node_id", "")
        )

        relation = str(
            _get_value(edge, "relation_type", "related to")
        )

        if source in node_ids and target in node_ids:
            lines.append(
                f"    {json.dumps(source)} -> "
                f"{json.dumps(target)} "
                f"[label={json.dumps(relation)}];"
            )

    lines.append("}")

    return "\n".join(lines)



def _create_annotated_image(image, nodes):
    """
    Draw bounding boxes and entity names on a copy
    of the submitted diagram.

    Scene graph x and y represent the centre of each
    detected object. Width and height represent its
    bounding-box dimensions. Coordinates are in pixels.
    """

    if image is None or not nodes:
        return None, 0

    annotated_image = image.copy()
    draw = ImageDraw.Draw(annotated_image)

    image_width, image_height = annotated_image.size
    annotated_count = 0

    for index, node in enumerate(nodes):
        x = _get_value(node, "x")
        y = _get_value(node, "y")
        width = _get_value(node, "width")
        height = _get_value(node, "height")

        if None in (x, y, width, height):
            continue

        try:
            x = float(x)
            y = float(y)
            width = float(width)
            height = float(height)
        except (TypeError, ValueError):
            continue

        if width <= 0 or height <= 0:
            continue

        # Convert centre coordinates into bounding-box corners.
        x1 = int(round(x - width / 2))
        y1 = int(round(y - height / 2))
        x2 = int(round(x + width / 2))
        y2 = int(round(y + height / 2))

        # Ignore boxes completely outside the image.
        if (
            x2 <= 0
            or y2 <= 0
            or x1 >= image_width
            or y1 >= image_height
        ):
            continue

        # Keep coordinates within image boundaries.
        x1 = max(0, min(x1, image_width - 1))
        y1 = max(0, min(y1, image_height - 1))
        x2 = max(0, min(x2, image_width - 1))
        y2 = max(0, min(y2, image_height - 1))

        label = (
            _get_value(node, "label")
            or _get_value(
                node, "element_type", f"Entity {index + 1}"
            )
        )

        node_id = _get_value(node, "node_id", "")
        display_label = f"{label} ({node_id})"

        draw.rectangle(
            (x1, y1, x2, y2),
            outline="red",
            width=3,
        )

        draw.text(
            (x1, max(0, y1 - 18)),
            display_label,
            fill="red",
        )

        annotated_count += 1

    return annotated_image, annotated_count



# --------------------------------------------------
# Main results page
# --------------------------------------------------

def render_results_page(
    image_source=None,
    evaluation_result=None,
    submission_id=None,
):
    """
    Display the uploaded diagram and its evaluation results.

    Args:
        image_source: Image path or uploaded image object.
        evaluation_result: EvaluationResult or PipelineOutput object.
        submission_id: Optional submission identifier.
    """

    st.title("BioDiagramAI - Evaluation Results")

    st.write(
        "Review your uploaded biology diagram, "
        "detected biological entities, OCR labels "
        "and scene graph information."
    )

    st.divider()

    # --------------------------------------------------
    # 1. Display uploaded biology diagram
    # --------------------------------------------------

    st.header("1. Uploaded Biology Diagram")

    original_image = _load_image(image_source)

    if original_image is not None:
        st.image(
            original_image,
            caption="Student's submitted biology diagram",
            use_container_width=True,
        )

        st.caption(
            f"Image dimensions: "
            f"{original_image.width} x {original_image.height} pixels"
        )

    elif image_source is not None:
        st.warning("Unable to load the submitted diagram image.")

    else:
        st.info("No diagram image is available.")

    # --------------------------------------------------
    # 2. Extract evaluation result
    # --------------------------------------------------

    result = evaluation_result

    if result is not None:
        result = _get_value(result, "result", result)

    # --------------------------------------------------
    # 3. Display submission information
    # --------------------------------------------------

    st.header("2. Evaluation Summary")

    actual_submission_id = (
        _get_value(result, "submission_id", submission_id)
        if result is not None
        else submission_id
    )

    status = (
        _get_value(result, "status", "pending")
        if result is not None
        else "pending"
    )

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Submission ID**")
        st.write(actual_submission_id or "Not available")

    with col2:
        st.write("**Evaluation Status**")
        st.write(str(status).replace("_", " ").title())

    # --------------------------------------------------
    # 4. Retrieve scene graph information
    # --------------------------------------------------

    scene_graph = (
        _get_value(result, "scene_graph")
        if result is not None
        else None
    )

    nodes = _as_list(_get_value(scene_graph, "nodes", []))
    edges = _as_list(_get_value(scene_graph, "edges", []))
    labels = _as_list(_get_value(scene_graph, "labels", []))

    st.divider()

    # --------------------------------------------------
    # 5. Annotated diagram
    # --------------------------------------------------

    st.header("3. Annotated Biology Diagram")

    if original_image is None:
        st.info(
            "An annotated diagram cannot be displayed "
            "because the original image is unavailable."
        )

    elif not nodes:
        st.info(
            "No detected entities are available for annotation."
        )

    else:
        annotated_image, annotated_count = (
            _create_annotated_image(original_image, nodes)
        )

        if annotated_count > 0:

            st.image(
                annotated_image,
                caption="Diagram with detected entity bounding boxes",
                use_container_width=True,
            )

            st.success(
                f"Annotated {annotated_count} detected entities."
            )

        else:
            st.info(
                "Bounding-box coordinates are not available "
                "for the detected entities. The original diagram "
                "is displayed above."
            )

    st.divider()

    # --------------------------------------------------
    # 6. Scene graph visualization
    # --------------------------------------------------

    st.header("4. Scene Graph Visualization")

    if nodes:

        dot_graph = _build_scene_graph_dot(nodes, edges)

        st.graphviz_chart(
            dot_graph,
            use_container_width=True,
        )

        st.caption(
            "Nodes represent detected biological entities. "
            "Arrows represent detected relationships."
        )

    else:
        st.info(
            "Scene graph visualization is unavailable "
            "because no nodes have been detected."
        )

    st.divider()

    # --------------------------------------------------
    # 7. Display detected biological entities
    # --------------------------------------------------

    st.header("5. Detected Biological Entities")

    if nodes:

        st.metric("Total Detected Entities", len(nodes))

        entity_data = []

        for node in nodes:
            entity_data.append({
                "Node ID": _get_value(node, "node_id", "N/A"),
                "Entity": (
                    _get_value(node, "label")
                    or _get_value(node, "element_type", "Unknown")
                ),
                "Element Type": _get_value(
                    node, "element_type", "Unknown"
                ),
                "Confidence": _format_confidence(
                    _get_value(node, "confidence")
                ),
                "X Position": _get_value(node, "x"),
                "Y Position": _get_value(node, "y"),
                "Width": _get_value(node, "width"),
                "Height": _get_value(node, "height"),
            })

        st.dataframe(
            entity_data,
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.info("No biological entities have been detected yet.")

    st.divider()

    # --------------------------------------------------
    # 8. Display OCR-extracted labels
    # --------------------------------------------------

    st.header("6. OCR-Extracted Labels")

    if labels:

        st.metric("Total OCR Labels", len(labels))

        label_data = []

        for label in labels:
            label_data.append({
                "Label ID": _get_value(label, "label_id", "N/A"),
                "Extracted Text": _get_value(label, "text", ""),
                "Confidence": _format_confidence(
                    _get_value(label, "confidence")
                ),
                "X Position": _get_value(label, "x"),
                "Y Position": _get_value(label, "y"),
            })

        st.dataframe(
            label_data,
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.info("No OCR labels are available yet.")

    st.divider()

    # --------------------------------------------------
    # 9. Display scene graph nodes
    # --------------------------------------------------

    st.header("7. Scene Graph Nodes")

    if nodes:

        for node in nodes:

            node_id = _get_value(node, "node_id", "Unknown")

            node_label = (
                _get_value(node, "label")
                or _get_value(node, "element_type", "Unknown")
            )

            with st.expander(f"{node_id} - {node_label}"):

                st.write(
                    "**Element Type:**",
                    _get_value(node, "element_type", "Unknown"),
                )

                st.write(
                    "**Position:**",
                    f"X = {_get_value(node, 'x')}, "
                    f"Y = {_get_value(node, 'y')}",
                )

                st.write(
                    "**Width:**",
                    _get_value(node, "width", "Not available"),
                )

                st.write(
                    "**Height:**",
                    _get_value(node, "height", "Not available"),
                )

                st.write(
                    "**Confidence:**",
                    _format_confidence(
                        _get_value(node, "confidence")
                    ),
                )

    else:
        st.info("Scene graph nodes are not available.")

    # --------------------------------------------------
    # 10. Display scene graph relationships
    # --------------------------------------------------

    st.header("8. Scene Graph Relationships")

    if edges:

        st.metric("Total Relationships", len(edges))

        edge_data = []

        for edge in edges:
            edge_data.append({
                "Edge ID": _get_value(edge, "edge_id", "N/A"),
                "Source Node": _get_value(
                    edge, "source_node_id", "N/A"
                ),
                "Relationship": _get_value(
                    edge, "relation_type", "Unknown"
                ),
                "Target Node": _get_value(
                    edge, "target_node_id", "N/A"
                ),
                "Confidence": _format_confidence(
                    _get_value(edge, "confidence")
                ),
            })

        st.dataframe(
            edge_data,
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.info("No scene graph relationships are available yet.")

    st.divider()

    # --------------------------------------------------
    # 11. Display evaluation score
    # --------------------------------------------------

    st.header("9. Evaluation Score")

    score = (
        _get_value(result, "score")
        if result is not None
        else None
    )

    if score is not None:
        st.metric("Evaluation Score", score)

    else:
        st.info(
            "Evaluation score is not available yet. "
            "Automated grading will be integrated in a later stage."
        )

    # --------------------------------------------------
    # 12. Display feedback
    # --------------------------------------------------

    st.header("10. Evaluation Feedback")

    feedback = _as_list(
        _get_value(result, "feedback", [])
        if result is not None
        else []
    )

    if feedback:

        for message in feedback:
            st.write(f"- {message}")

    else:
        st.info("No evaluation feedback is available yet.")

    # --------------------------------------------------
    # 13. Display evaluation errors
    # --------------------------------------------------

    errors = _as_list(
        _get_value(result, "errors", [])
        if result is not None
        else []
    )

    if errors:

        st.header("11. Evaluation Errors")

        for error in errors:
            st.error(str(error))
