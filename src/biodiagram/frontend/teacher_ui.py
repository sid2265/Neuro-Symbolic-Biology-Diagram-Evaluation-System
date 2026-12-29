"""Teacher-facing user interface for reviewing student diagrams."""

import json
from pathlib import Path

import streamlit as st
from PIL import Image
from sqlalchemy.exc import SQLAlchemyError

from biodiagram.backend.database import SessionLocal
from biodiagram.backend.models import Submission, EvaluationRecord


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="BioDiagramAI - Teacher Portal",
    page_icon="📋",
    layout="wide",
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

            # Create a mapping for submission selection.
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

                # Display feedback.
                st.subheader("Feedback")

                if evaluation.feedback:
                    st.write(evaluation.feedback)
                else:
                    st.info("No feedback available.")

                # Display errors.
                st.subheader("Detected Errors")

                if evaluation.errors:
                    st.write(evaluation.errors)
                else:
                    st.info("No error information available.")

                # Display scene graph.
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
