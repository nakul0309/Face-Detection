"""
Project 3 — Face Detection (Streamlit App)
================================================
Run locally with:
    streamlit run app.py

Deployed on Streamlit Community Cloud by pointing it at this file
in your GitHub repo.
"""

import os
import urllib.request

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# ------------------------------------------------------------------
# Page setup
# ------------------------------------------------------------------
st.set_page_config(page_title="Face Detection", page_icon="👤")
st.title("👤 Face Detection")
st.write(
    "This app uses **OpenCV's Haar Cascade** detector to find faces in a "
    "photo and draw a box around each one. Upload any image to try it."
)

CASCADE_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/"
    "haarcascade_frontalface_default.xml"
)
CASCADE_PATH = "haarcascade_frontalface_default.xml"


# ------------------------------------------------------------------
# Load the pretrained Haar Cascade detector once and cache it
# ------------------------------------------------------------------
@st.cache_resource
def load_detector():
    # Downloaded directly rather than relying on cv2.data.haarcascades,
    # since that bundled path is unreliable on OpenCV 5+ (Haar Cascades
    # moved into the contrib module).
    if not os.path.exists(CASCADE_PATH):
        urllib.request.urlretrieve(CASCADE_URL, CASCADE_PATH)
    detector = cv2.CascadeClassifier(CASCADE_PATH)
    return detector


face_detector = load_detector()

with st.sidebar:
    st.header("Model Info")
    st.write("**Technique:** Haar Cascade")
    st.write("**Library:** OpenCV")
    st.caption(
        "Face **detection** finds where a face is — it's different from "
        "face **recognition**, which identifies whose face it is."
    )
    scale_factor = st.slider("scaleFactor", 1.05, 1.5, 1.1, 0.05)
    min_neighbors = st.slider("minNeighbors", 1, 10, 5, 1)

# ------------------------------------------------------------------
# Image upload
# ------------------------------------------------------------------
st.subheader("Upload an image")
uploaded_file = st.file_uploader("Choose a JPG or PNG file", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Load as a PIL image, then convert to an OpenCV (BGR) array
    pil_image = Image.open(uploaded_file).convert("RGB")
    image_array = np.array(pil_image)
    bgr_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)

    gray_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray_image,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=(30, 30),
    )

    output_image = bgr_image.copy()
    for (x, y, w, h) in faces:
        cv2.rectangle(output_image, (x, y), (x + w, y + h), (255, 0, 0), 2)

    output_rgb = cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB)

    st.image(output_rgb, caption=f"Detected Faces: {len(faces)}", use_container_width=True)
    st.success(f"Found {len(faces)} face(s).")
else:
    st.info("👆 Upload an image above to detect faces.")

st.divider()
st.caption(
    "Built with OpenCV (Haar Cascade) and Streamlit. Try a group photo, "
    "an angled face, or sunglasses to see the detector's limits."
)
