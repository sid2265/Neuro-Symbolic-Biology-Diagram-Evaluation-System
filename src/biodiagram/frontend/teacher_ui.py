
"""Teacher-facing user interface for reviewing student diagrams
and managing assessment rubrics.
"""

import json
from pathlib import Path

import streamlit as st
from PIL import Image
from sqlalchemy.exc import SQLAlchemyError

from biodiagram.backend.database import SessionLocal
from biodiagram.backend.models import (
    Submission,
    EvaluationRecord,
    AssessmentAssignment,
)
from biodiagram.ontology.assessment_loader import (
    load_assessments,
    save_assessment,
)


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="BioDiagramAI - Teacher Portal",
    page_icon="📋",
    layout="wide",
)


# --------------------------------------------------
# Assessment and rubric management
# --------------------------------------------------

def render_assessment_management():
    """Allow teachers to create and edit assessment rubrics."""

    st.header("Assessment & Rubric Management")

    st.write(
        "Create assessments, define grading criteria, "
        "and manage existing assessment configurations."
    )

    try:
        assessments = load_assessments()
    except (ValueError, OSError) as error:
        st.error(f"Unable to load assessment configurations: {error}")
        assessments = []

    mode = st.radio(
        "Choose an action",
        ["Create New Assessment", "Edit Existing Assessment"],
        horizontal=True,
        key="assessment_mode",
    )

    selected_assessment = None

    if mode == "Edit Existing Assessment":

        if not assessments:
            st.info(
                "No saved assessments are available. "
                "Create a new assessment first."
            )
            return

        assessment_map = {
            assessment["assessment_id"]: assessment
            for assessment in assessments
        }

        selected_id = st.selectbox(
            "Select an assessment to edit",
            options=list(assessment_map.keys()),
            format_func=lambda assessment_id: (
                assessment_map[assessment_id]["name"]
            ),
        )

        selected_assessment = assessment_map[selected_id]

    # Use a unique key for each assessment editor.
    editor_id = (
        selected_assessment["assessment_id"]
        if selected_assessment
        else "new_assessment"
    )

    default_criteria = (
        selected_assessment["rubric"]
        if selected_assessment
        else []
    )

    default_count = max(1, len(default_criteria))

    criterion_count = st.number_input(
        "Number of rubric criteria",
        min_value=1,
        max_value=20,
        value=default_count,
        step=1,
        key=f"criterion_count_{editor_id}",
    )

    # --------------------------------------------------
    # Assessment form
    # --------------------------------------------------

    with st.form(key=f"assessment_form_{editor_id}"):

        st.subheader("Assessment Details")

        assessment_id = st.text_input(
            "Assessment ID",
            value=(
                selected_assessment["assessment_id"]
                if selected_assessment
                else ""
            ),
            placeholder="Example: amoeba_binary_fission",
            disabled=selected_assessment is not None,
        )

        assessment_name = st.text_input(
            "Assessment Name",
            value=(
                selected_assessment["name"]
                if selected_assessment
                else ""
            ),
            placeholder="Example: Binary Fission in Amoeba",
        )

        description = st.text_area(
            "Assessment Description",
            value=(
                selected_assessment.get("description", "")
                if selected_assessment
                else ""
            ),
            placeholder="Enter the assessment description.",
        )

        st.divider()
        st.subheader("Rubric Criteria")

        rubric = []

        for index in range(int(criterion_count)):

            existing_criterion = (
                default_criteria[index]
                if index < len(default_criteria)
                else {}
            )

            st.markdown(f"**Criterion {index + 1}**")

            col1, col2 = st.columns(2)

            with col1:
                criterion_id = st.text_input(
                    "Criterion ID",
                    value=existing_criterion.get(
                        "criterion_id",
                        f"C{index + 1}",
                    ),
                    key=f"{editor_id}_criterion_id_{index}",
                )

                criterion_name = st.text_input(
                    "Criterion Name",
                    value=existing_criterion.get("name", ""),
                    placeholder="Example: Cell Structure",
                    key=f"{editor_id}_criterion_name_{index}",
                )

            with col2:
                max_marks = st.number_input(
                    "Maximum Marks",
                    min_value=0.5,
                    value=float(
                        existing_criterion.get("max_marks", 5)
                    ),
                    step=0.5,
                    key=f"{editor_id}_criterion_marks_{index}",
                )

                criterion_description = st.text_input(
                    "Criterion Description",
                    value=existing_criterion.get(
                        "description",
                        "",
                    ),
                    placeholder="Describe the grading requirement.",
                    key=f"{editor_id}_criterion_description_{index}",
                )

            rubric.append({
                "criterion_id": criterion_id.strip(),
                "name": criterion_name.strip(),
                "description": criterion_description.strip(),
                "max_marks": max_marks,
            })

            st.divider()

        total_marks = sum(
            criterion["max_marks"] for criterion in rubric
        )

        st.metric("Total Assessment Marks", total_marks)

        save_button = st.form_submit_button(
            "Save Assessment",
            use_container_width=True,
        )

        if save_button:

            assessment_data = {
                "assessment_id": assessment_id.strip(),
                "name": assessment_name.strip(),
                "description": description.strip(),
                "total_marks": total_marks,
                "rubric": rubric,
            }

            try:
                saved_assessment = save_assessment(
                    assessment_data
                )

                st.success(
                    f"Assessment '{saved_assessment['name']}' "
                    "saved successfully!"
                )

                st.rerun()

            except (ValueError, OSError) as error:
                st.error(f"Unable to save assessment: {error}")

            except Exception as error:
                st.error(
                    f"An unexpected error occurred while saving: {error}"
                )


# --------------------------------------------------
# Dashboard heading
# --------------------------------------------------

st.title("BioDiagramAI")
st.subheader("Teacher Dashboard")

st.write(
    "Review student biology diagram submissions "
    "and view their available evaluation results."
)

st.divider()


# --------------------------------------------------
# Assessment management section
# --------------------------------------------------

render_assessment_management()

st.divider()


# --------------------------------------------------
# Retrieve and display submissions
# --------------------------------------------------

try:
    with SessionLocal() as db:

        submissions = (
            db.query(Submission)
            .order_by(Submission.created_at.desc())
            .all()
        )

        if not submissions:
            st.info(
                "No student submissions are available yet."
            )

        else:
            st.success(
                f"Total submissions: {len(submissions)}"
            )

            submission_map = {
                submission.submission_id: submission
                for submission in submissions
            }

            selected_id = st.selectbox(
                "Select a student submission",
                options=list(submission_map.keys()),
                format_func=lambda submission_id: (
                    f"{submission_map[submission_id].student_id} "
                    f"- {submission_map[submission_id].image_filename}"
                ),
            )

            selected_submission = submission_map[selected_id]
                        # --------------------------------------------------
            # Assign assessment to selected submission
            # --------------------------------------------------

            st.header("Assign Assessment")

            try:
                assessments = load_assessments()

            except (ValueError, OSError) as error:
                st.error(
                    f"Unable to load saved assessments: {error}"
                )
                assessments = []

            if not assessments:

                st.info(
                    "No assessments are available. "
                    "Create an assessment in Assessment & Rubric Management first."
                )

            else:

                assessment_map = {
                    assessment["assessment_id"]: assessment
                    for assessment in assessments
                }

                # Check whether this submission already has an assessment.
                existing_assignment = (
                    db.query(AssessmentAssignment)
                    .filter(
                        AssessmentAssignment.submission_id == selected_id
                    )
                    .first()
                )

                current_assessment_id = (
                    existing_assignment.assessment_id
                    if existing_assignment
                    else None
                )

                assessment_ids = list(assessment_map.keys())

                # Keep the current assignment selected if it still exists.
                default_index = (
                    assessment_ids.index(current_assessment_id)
                    if current_assessment_id in assessment_ids
                    else 0
                )

                selected_assessment_id = st.selectbox(
                    "Choose an assessment for this submission",
                    options=assessment_ids,
                    index=default_index,
                    format_func=lambda assessment_id: (
                        assessment_map[assessment_id]["name"]
                    ),
                    key=f"assignment_select_{selected_id}",
                )

                
                selected_assessment = assessment_map[
                    selected_assessment_id
                ]

                st.write(
                    f"**Assessment:** {selected_assessment['name']}"
                )

                st.write(
                    f"**Total Marks:** "
                    f"{selected_assessment['total_marks']}"
                )

                # --------------------------------------------------
                # Day 15: Assessment Rules and Evaluation Criteria
                # --------------------------------------------------

                st.subheader("Assessment Rules and Evaluation Criteria")

                with st.expander("View Assessment Rules", expanded=True):

                    st.write("**Assessment Description:**")

                    st.write(
                        selected_assessment.get(
                            "description",
                            "No assessment description available."
                        ) or "No assessment description available."
                    )

                    st.write("**Evaluation Rules:**")

                    st.write(
                        "- Each criterion is evaluated separately."
                    )

                    st.write(
                        "- Marks awarded must not exceed the maximum marks "
                        "assigned to that criterion."
                    )

                    st.write(
                        "- The total assessment marks equal the sum of "
                        "all rubric criteria."
                    )

                    st.write(
                        "- Teachers should review uncertain detections "
                        "before accepting the evaluation."
                    )

                st.write("**Rubric Criteria:**")

                for index, criterion in enumerate(
                    selected_assessment["rubric"],
                    start=1
                ):

                    st.markdown(
                        f"**{index}. {criterion['name']}**"
                    )

                    st.write(
                        f"Maximum Marks: {criterion['max_marks']}"
                    )

                    st.write(
                        criterion.get(
                            "description",
                            "No criterion description available."
                        ) or "No criterion description available."
                    )

                    st.divider()


                if current_assessment_id == selected_assessment_id:
                    st.success(
                        "This assessment is already assigned "
                        "to the selected submission."
                    )

                if st.button(
                    "Assign Assessment to Submission",
                    key=f"assign_button_{selected_id}",
                    disabled=(
                        current_assessment_id == selected_assessment_id
                    ),
                ):

                    try:
                        if existing_assignment is not None:

                            # Update the existing assignment.
                            existing_assignment.assessment_id = (
                                selected_assessment_id
                            )

                        else:

                            # Create a new assignment.
                            new_assignment = AssessmentAssignment(
                                submission_id=selected_id,
                                assessment_id=selected_assessment_id,
                            )

                            db.add(new_assignment)

                        db.commit()

                        st.success(
                            f"'{selected_assessment['name']}' "
                            "assigned successfully!"
                        )

                        st.rerun()

                    except SQLAlchemyError as error:
                        db.rollback()

                        st.error(
                            f"Unable to assign assessment: {error}"
                        )

            st.divider()

            # --------------------------------------------------
            # Student and submission information
            # --------------------------------------------------

            st.header("Submission Details")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Student ID",
                selected_submission.student_id,
            )

            col2.metric(
                "Submission ID",
                selected_submission.submission_id[:8],
            )

            col3.metric(
                "Status",
                selected_submission.status.capitalize(),
            )

            st.write(
                f"**Image filename:** "
                f"{selected_submission.image_filename}"
            )

            st.write(
                f"**Submitted on:** "
                f"{selected_submission.created_at}"
            )

            st.divider()

            # --------------------------------------------------
            # Diagram preview
            # --------------------------------------------------

            st.header("Student Diagram")

            image_path = Path(selected_submission.image_path)

            if image_path.exists():
                try:
                    image = Image.open(image_path)

                    st.image(
                        image,
                        caption=selected_submission.image_filename,
                        use_container_width=True,
                    )

                except (OSError, ValueError):
                    st.error("Unable to open the submitted image.")

            else:
                st.warning(
                    "The submitted image could not be found."
                )

            st.divider()

            # --------------------------------------------------
            # Evaluation information
            # --------------------------------------------------

            st.header("Evaluation Results")

            evaluation = (
                db.query(EvaluationRecord)
                .filter(
                    EvaluationRecord.submission_id == selected_id
                )
                .order_by(
                    EvaluationRecord.created_at.desc()
                )
                .first()
            )

            if evaluation is None:

                st.info(
                    "This submission has not been evaluated yet."
                )

            else:

                st.write(
                    f"**Evaluation status:** {evaluation.status}"
                )

                if evaluation.score is not None:
                    st.metric(
                        "Evaluation Score",
                        evaluation.score,
                    )
                else:
                    st.info("Evaluation score is not available.")

                st.subheader("Feedback")

                if evaluation.feedback:
                    st.write(evaluation.feedback)
                else:
                    st.info("No feedback available.")

                st.subheader("Detected Errors")

                if evaluation.errors:
                    st.write(evaluation.errors)
                else:
                    st.info("No error information available.")

                
                # --------------------------------------------------
                # Day 16: Uncertain-Case Review and Corrections
                # --------------------------------------------------

                st.divider()

                st.header("Uncertain-Case Review")

                st.write(
                    "Review low-confidence detections and correct "
                    "incorrectly recognized diagram information."
                )

                if evaluation.scene_graph:

                    try:
                        review_graph = json.loads(
                            evaluation.scene_graph
                        )

                        if not isinstance(review_graph, dict):
                            raise ValueError(
                                "Scene graph must be a JSON object."
                            )

                        # Retrieve scene graph components.
                        graph_nodes = review_graph.get("nodes", [])
                        graph_edges = review_graph.get("edges", [])
                        graph_labels = review_graph.get("labels", [])

                        # Confidence threshold for uncertain detections.
                        confidence_threshold = st.slider(
                            "Uncertainty Confidence Threshold",
                            min_value=0.0,
                            max_value=1.0,
                            value=0.70,
                            step=0.05,
                            help=(
                                "Elements with confidence below this "
                                "threshold will be displayed for review."
                            ),
                            key=f"uncertainty_threshold_{evaluation.id}",
                        )

                        # Identify uncertain nodes, edges and labels.
                        uncertain_nodes = [
                            index
                            for index, node in enumerate(graph_nodes)
                            if (
                                isinstance(node, dict)
                                and isinstance(
                                    node.get("confidence"),
                                    (int, float),
                                )
                                and not isinstance(
                                    node.get("confidence"),
                                    bool,
                                )
                                and node["confidence"] < confidence_threshold
                            )
                        ]

                        uncertain_edges = [
                            index
                            for index, edge in enumerate(graph_edges)
                            if (
                                isinstance(edge, dict)
                                and isinstance(
                                    edge.get("confidence"),
                                    (int, float),
                                )
                                and not isinstance(
                                    edge.get("confidence"),
                                    bool,
                                )
                                and edge["confidence"] < confidence_threshold
                            )
                        ]

                        uncertain_labels = [
                            index
                            for index, label in enumerate(graph_labels)
                            if (
                                isinstance(label, dict)
                                and isinstance(
                                    label.get("confidence"),
                                    (int, float),
                                )
                                and not isinstance(
                                    label.get("confidence"),
                                    bool,
                                )
                                and label["confidence"] < confidence_threshold
                            )
                        ]

                        total_uncertain = (
                            len(uncertain_nodes)
                            + len(uncertain_edges)
                            + len(uncertain_labels)
                        )

                        st.metric(
                            "Uncertain Elements Found",
                            total_uncertain,
                        )

                        if total_uncertain == 0:

                            st.success(
                                "No low-confidence elements found "
                                "at the selected threshold."
                            )

                        else:

                            st.warning(
                                f"{total_uncertain} uncertain elements "
                                "require teacher review."
                            )

                            node_updates = {}
                            edge_updates = {}
                            label_updates = {}

                            with st.form(
                                key=f"uncertain_review_form_{evaluation.id}"
                            ):

                                # Review uncertain biological entities.
                                if uncertain_nodes:

                                    st.subheader(
                                        "Uncertain Biological Entities"
                                    )

                                    for index in uncertain_nodes:

                                        node = graph_nodes[index]

                                        st.markdown(
                                            f"**Node: "
                                            f"{node.get('node_id', index)}**"
                                        )

                                        st.caption(
                                            f"Confidence: "
                                            f"{node['confidence']:.2f}"
                                        )

                                        node_updates[index] = {
                                            "label": st.text_input(
                                                "Correct entity label",
                                                value=str(
                                                    node.get("label") or ""
                                                ),
                                                key=(
                                                    f"node_label_{evaluation.id}_"
                                                    f"{index}"
                                                ),
                                            ),
                                            "element_type": st.text_input(
                                                "Correct entity type",
                                                value=str(
                                                    node.get("element_type") or ""
                                                ),
                                                key=(
                                                    f"node_type_{evaluation.id}_"
                                                    f"{index}"
                                                ),
                                            ),
                                        }

                                        st.divider()

                                # Review uncertain relationships.
                                if uncertain_edges:

                                    st.subheader(
                                        "Uncertain Relationships"
                                    )

                                    for index in uncertain_edges:

                                        edge = graph_edges[index]

                                        st.markdown(
                                            f"**Relationship: "
                                            f"{edge.get('edge_id', index)}**"
                                        )

                                        st.caption(
                                            f"Confidence: "
                                            f"{edge['confidence']:.2f}"
                                        )

                                        st.write(
                                            f"Source: "
                                            f"{edge.get('source_node_id', 'Unknown')}"
                                        )

                                        st.write(
                                            f"Target: "
                                            f"{edge.get('target_node_id', 'Unknown')}"
                                        )

                                        edge_updates[index] = st.text_input(
                                            "Correct relationship type",
                                            value=str(
                                                edge.get("relation_type") or ""
                                            ),
                                            key=(
                                                f"edge_relation_{evaluation.id}_"
                                                f"{index}"
                                            ),
                                        )

                                        st.divider()

                                # Review uncertain recognized labels.
                                if uncertain_labels:

                                    st.subheader(
                                        "Uncertain Recognized Labels"
                                    )

                                    for index in uncertain_labels:

                                        label = graph_labels[index]

                                        st.markdown(
                                            f"**Label: "
                                            f"{label.get('label_id', index)}**"
                                        )

                                        st.caption(
                                            f"Confidence: "
                                            f"{label['confidence']:.2f}"
                                        )

                                        label_updates[index] = st.text_input(
                                            "Correct recognized text",
                                            value=str(
                                                label.get("text") or ""
                                            ),
                                            key=(
                                                f"label_text_{evaluation.id}_"
                                                f"{index}"
                                            ),
                                        )

                                        st.divider()

                                save_corrections = st.form_submit_button(
                                    "Save Teacher Corrections",
                                    use_container_width=True,
                                )

                            # Save the teacher's corrections.
                            if save_corrections:

                                corrections_made = 0

                                for index, updates in node_updates.items():

                                    corrected_label = updates["label"].strip()
                                    corrected_type = (
                                        updates["element_type"].strip()
                                    )

                                    if corrected_type:

                                        if (
                                            graph_nodes[index].get("element_type")
                                            != corrected_type
                                        ):
                                            graph_nodes[index]["element_type"] = (
                                                corrected_type
                                            )
                                            corrections_made += 1

                                    if (
                                        graph_nodes[index].get("label")
                                        != (corrected_label or None)
                                    ):
                                        graph_nodes[index]["label"] = (
                                            corrected_label or None
                                        )
                                        corrections_made += 1

                                for index, corrected_relation in (
                                    edge_updates.items()
                                ):

                                    corrected_relation = (
                                        corrected_relation.strip()
                                    )

                                    if (
                                        corrected_relation
                                        and graph_edges[index].get("relation_type")
                                        != corrected_relation
                                    ):
                                        graph_edges[index]["relation_type"] = (
                                            corrected_relation
                                        )
                                        corrections_made += 1

                                for index, corrected_text in (
                                    label_updates.items()
                                ):

                                    corrected_text = corrected_text.strip()

                                    if (
                                        corrected_text
                                        and graph_labels[index].get("text")
                                        != corrected_text
                                    ):
                                        graph_labels[index]["text"] = (
                                            corrected_text
                                        )
                                        corrections_made += 1

                                try:

                                    # Save the corrected scene graph.
                                    evaluation.scene_graph = json.dumps(
                                        review_graph,
                                        ensure_ascii=False,
                                    )

                                    # Preserve existing evaluation feedback.
                                    existing_feedback = evaluation.feedback

                                    if existing_feedback:

                                        try:
                                            feedback_data = json.loads(
                                                existing_feedback
                                            )

                                            if not isinstance(
                                                feedback_data,
                                                list,
                                            ):
                                                feedback_data = [
                                                    str(feedback_data)
                                                ]

                                        except (
                                            json.JSONDecodeError,
                                            TypeError,
                                        ):
                                            feedback_data = [
                                                existing_feedback
                                            ]

                                    else:
                                        feedback_data = []

                                    feedback_data.append(
                                        "Teacher review completed. "
                                        f"{corrections_made} field corrections saved."
                                    )

                                    evaluation.feedback = json.dumps(
                                        feedback_data,
                                        ensure_ascii=False,
                                    )

                                    db.commit()

                                    st.success(
                                        "Teacher review saved successfully! "
                                        f"Corrections made: {corrections_made}"
                                    )

                                except SQLAlchemyError as error:

                                    db.rollback()

                                    st.error(
                                        "Unable to save teacher corrections: "
                                        f"{error}"
                                    )

                    except (
                        json.JSONDecodeError,
                        TypeError,
                        ValueError,
                    ) as error:

                        st.error(
                            f"Unable to review scene graph: {error}"
                        )

                else:

                    st.info(
                        "Uncertain-case review is unavailable because "
                        "the scene graph has not been generated."
                    )

except SQLAlchemyError:
    st.error(
        "Unable to retrieve submissions from the database."
    )

    st.info(
        "Please start the FastAPI backend and ensure "
        "the database tables have been initialized."
    )

except Exception as error:
    st.error(f"An unexpected error occurred: {error}")
