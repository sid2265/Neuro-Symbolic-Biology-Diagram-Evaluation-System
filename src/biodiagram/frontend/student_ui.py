"""Student-facing user interface."""

from io import BytesIO

import requests
import streamlit as st
from PIL import Image

from biodiagram.frontend.results_ui import render_results_page


# --------------------------------------------------
# Configuration
# --------------------------------------------------

API_BASE_URL = "http://127.0.0.1:8000"


# --------------------------------------------------
# Streamlit page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="BioDiagramAI - Student Portal",
    layout="centered",
)

st.title("BioDiagramAI")
st.subheader("Biology Diagram Evaluation System")

st.write(
    "Upload your hand-drawn biology diagram "
    "to begin the evaluation process."
)

st.divider()


# --------------------------------------------------
# Student details and image upload
# --------------------------------------------------

student_id = st.text_input(
    "Enter your Student ID",
    placeholder="Example: STUDENT001",
)

uploaded_file = st.file_uploader(
    "Upload your biology diagram",
    type=["png", "jpg", "jpeg"],
)


# --------------------------------------------------
# Display uploaded image preview
# --------------------------------------------------

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file)
        image.verify()

        uploaded_file.seek(0)
        image = Image.open(uploaded_file).convert("RGB")

        st.success("Image uploaded successfully!")

        st.image(
            image,
            caption=uploaded_file.name,
            use_container_width=True,
        )

        st.write(f"File name: {uploaded_file.name}")
        st.write(f"Image dimensions: {image.size}")

    except Exception:
        st.error(
            "Invalid image. Please upload a valid PNG or JPG file."
        )
        uploaded_file = None

else:
    st.info("Please upload a diagram to see its preview.")


# --------------------------------------------------
# Upload and evaluate diagram
# --------------------------------------------------

if st.button(
    "Submit Diagram for Evaluation",
    type="primary",
    disabled=uploaded_file is None or not student_id.strip(),
):

    try:
        with st.spinner("Connecting to BioDiagramAI backend..."):

            # Check backend availability.
            health_response = requests.get(
                f"{API_BASE_URL}/health",
                timeout=10,
            )

            health_response.raise_for_status()

        with st.spinner("Uploading your biology diagram..."):

            image_bytes = uploaded_file.getvalue()

            upload_response = requests.post(
                f"{API_BASE_URL}/upload",
                data={
                    "student_id": student_id.strip(),
                },
                files={
                    "file": (
                        uploaded_file.name,
                        image_bytes,
                        uploaded_file.type or "application/octet-stream",
                    ),
                },
                timeout=60,
            )

            upload_response.raise_for_status()

            upload_data = upload_response.json()

            submission_id = upload_data["submission_id"]

        st.success("Diagram uploaded successfully!")

        with st.spinner(
            "Evaluating your diagram. Please wait..."
        ):

            evaluation_response = requests.post(
                f"{API_BASE_URL}/evaluate/{submission_id}",
                timeout=300,
            )

            evaluation_response.raise_for_status()

            evaluation_data = evaluation_response.json()

        # Store results so they remain visible after Streamlit reruns.
        st.session_state["evaluation_data"] = {
            "submission_id": submission_id,
            "evaluation_result": evaluation_data,
            "image_bytes": image_bytes,
        }

        st.success("Diagram evaluation completed!")

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to the BioDiagramAI backend. "
            "Please make sure the FastAPI server is running."
        )

    except requests.exceptions.Timeout:
        st.error(
            "The request took too long. "
            "Please check the backend and try again."
        )

    except requests.exceptions.HTTPError as error:
        st.error(
            f"Backend returned an error: {error}"
        )

        if error.response is not None:
            st.code(error.response.text)

    except Exception as error:
        st.error(f"An unexpected error occurred: {error}")


# --------------------------------------------------
# Display evaluation results
# --------------------------------------------------

if "evaluation_data" in st.session_state:

    stored_data = st.session_state["evaluation_data"]

    st.divider()

    st.success(
        f"Submission ID: {stored_data['submission_id']}"
    )

    result_image = Image.open(
        BytesIO(stored_data["image_bytes"])
    ).convert("RGB")

    render_results_page(
        image_source=result_image,
        evaluation_result=stored_data["evaluation_result"],
        submission_id=stored_data["submission_id"],
    )