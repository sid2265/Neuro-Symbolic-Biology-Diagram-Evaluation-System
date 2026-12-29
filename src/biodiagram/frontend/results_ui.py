"""Streamlit interface for displaying diagram evaluation results."""

import streamlit as st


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

    # 1. Display uploaded biology diagram.
    st.header("1. Uploaded Biology Diagram")

    if image_source is not None:
        st.image(
            image_source,
            caption="Student's submitted biology diagram",
            use_container_width=True,
        )
    else:
        st.info("No diagram image is available.")

    # 2. Extract evaluation result.
    result = evaluation_result

    if result is not None:
        result = _get_value(result, "result", result)

    # 3. Display submission information.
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

    # 4. Retrieve scene graph information.
    scene_graph = (
        _get_value(result, "scene_graph")
        if result is not None
        else None
    )

    nodes = _as_list(_get_value(scene_graph, "nodes", []))
    edges = _as_list(_get_value(scene_graph, "edges", []))
    labels = _as_list(_get_value(scene_graph, "labels", []))

    st.divider()

    # 5. Display detected biological entities.
    st.header("3. Detected Biological Entities")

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
            })

        st.dataframe(
            entity_data,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No biological entities have been detected yet.")

    st.divider()

    # 6. Display OCR-extracted labels.
    st.header("4. OCR-Extracted Labels")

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

    # 7. Display scene graph nodes.
    st.header("5. Scene Graph Nodes")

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
                    "**Confidence:**",
                    _format_confidence(
                        _get_value(node, "confidence")
                    ),
                )
    else:
        st.info("Scene graph nodes are not available.")

    # 8. Display scene graph relationships.
    st.header("6. Scene Graph Relationships")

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

    # 9. Display evaluation score.
    st.header("7. Evaluation Score")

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

    # 10. Display feedback.
    st.header("8. Evaluation Feedback")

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

    # 11. Display evaluation errors.
    errors = _as_list(
        _get_value(result, "errors", [])
        if result is not None
        else []
    )

    if errors:
        st.header("9. Evaluation Errors")

        for error in errors:
            st.error(str(error))
