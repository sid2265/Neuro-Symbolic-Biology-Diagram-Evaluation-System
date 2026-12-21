"""Streamlit interface for displaying diagram evaluation results."""

import streamlit as st


def _get_value(data, key, default=None):
    """Read a value from either a dictionary or an object."""
    if isinstance(data, dict):
        return data.get(key, default)

    return getattr(data, key, default)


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

    st.title("Diagram Evaluation Results")
    st.write(
        "Review your uploaded biology diagram "
        "and its evaluation information."
    )

    st.divider()

    # Display the uploaded diagram.
    st.subheader("Uploaded Biology Diagram")

    if image_source is not None:
        st.image(
            image_source,
            caption="Student's submitted diagram",
            use_container_width=True,
        )
    else:
        st.info("No diagram image is available.")

    # Support both PipelineOutput and EvaluationResult.
    result = evaluation_result

    if result is not None:
        result = _get_value(result, "result", result)

    # Display submission information.
    st.subheader("Evaluation Summary")

    actual_submission_id = (
        _get_value(result, "submission_id", submission_id)
        if result is not None
        else submission_id
    )

    if actual_submission_id:
        st.write(f"Submission ID: {actual_submission_id}")

    status = (
        _get_value(result, "status", "pending")
        if result is not None
        else "pending"
    )

    st.write(f"Evaluation Status: **{status}**")

    # Retrieve scene graph information.
    scene_graph = (
        _get_value(result, "scene_graph")
        if result is not None
        else None
    )

    nodes = _get_value(scene_graph, "nodes", []) if scene_graph else []
    edges = _get_value(scene_graph, "edges", []) if scene_graph else []

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Graph Nodes", len(nodes))

    with col2:
        st.metric("Graph Relationships", len(edges))

    # Display score only when an actual score is available.
    st.subheader("Evaluation Score")

    score = _get_value(result, "score") if result is not None else None

    if score is not None:
        st.metric("Score", score)
    else:
        st.info(
            "Evaluation score is not available yet. "
            "Automated grading will be integrated in a later stage."
        )

    # Display feedback.
    st.subheader("Feedback")

    feedback = (
        _get_value(result, "feedback", [])
        if result is not None
        else []
    )

    if feedback:
        for message in feedback:
            st.write(f"- {message}")
    else:
        st.info("No evaluation feedback available yet.")

    # Display errors, if any.
    errors = (
        _get_value(result, "errors", [])
        if result is not None
        else []
    )

    if errors:
        st.subheader("Evaluation Errors")

        for error in errors:
            st.error(error)