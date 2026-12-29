
"""Student-facing user interface."""

import streamlit as st
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="BioDiagramAI - Student Portal",
    layout="centered",
)

# Application heading
st.title("BioDiagramAI")
st.subheader("Biology Diagram Evaluation System")

st.write(
    "Upload your hand-drawn biology diagram "
    "to begin the evaluation process."
)

st.divider()

# Image uploader
uploaded_file = st.file_uploader(
    "Upload your biology diagram",
    type=["png", "jpg", "jpeg"],
)

# Preview uploaded image
if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        image.verify()

        uploaded_file.seek(0)
        image = Image.open(uploaded_file)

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

else:
    st.info("Please upload a diagram to see its preview.")
