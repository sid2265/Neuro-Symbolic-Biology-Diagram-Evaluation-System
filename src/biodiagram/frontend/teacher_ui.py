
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

                st.write("**Rubric Criteria:**")

                for criterion in selected_assessment["rubric"]:
                    st.write(
                        f"- {criterion['name']} "
                        f"({criterion['max_marks']} marks)"
                    )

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

                st.subheader("Scene Graph")

                if evaluation.scene_graph:
                    try:
                        graph_data = json.loads(
                            evaluation.scene_graph
                        )
                        st.json(graph_data)

                    except (json.JSONDecodeError, TypeError):
                        st.code(evaluation.scene_graph)

                else:
                    st.info("Scene graph is not available.")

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
