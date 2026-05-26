# ============================================================
# STREAMLIT APP : ROAD DAMAGE DETECTION
# ============================================================
# FILE NAME:
# app.py
# ============================================================

# ============================================================
# IMPORT LIBRARIES
# ============================================================

import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import json

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Road Damage Detection",
    page_icon="🛣️",
    layout="centered"
)

# ============================================================
# TITLE
# ============================================================

st.title("🛣️ Road Damage Detection using CNN")

st.write("""
Upload a road image to detect:
- Pothole
- Crack
- Manhole
""")

# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        "road_damage_cnn_model.h5"
    )

    return model

model = load_model()

# ============================================================
# LOAD LABEL MAPPING
# ============================================================

with open("label_mapping.json", "r") as f:

    classes = json.load(f)

# ============================================================
# IMAGE SIZE
# ============================================================

IMG_SIZE = 128

# ============================================================
# IMAGE PREPROCESSING FUNCTION
# ============================================================

def preprocess_image(image):

    # Convert PIL -> NumPy
    img = np.array(image)

    # Convert RGB
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # Resize
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    # Normalize
    img = img / 255.0

    # Expand dimensions
    img = np.expand_dims(img, axis=0)

    return img

# ============================================================
# FILE UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Upload Road Image",
    type=["jpg", "jpeg", "png"]
)

# ============================================================
# IMAGE PREVIEW
# ============================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    # ========================================================
    # PREDICTION
    # ========================================================

    processed_image = preprocess_image(image)

    prediction = model.predict(processed_image)

    predicted_index = np.argmax(prediction)

    confidence = np.max(prediction) * 100

    predicted_class = classes[str(predicted_index)]

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    st.success(
        f"Prediction: {predicted_class}"
    )

    st.info(
        f"Confidence Score: {confidence:.2f}%"
    )

    # ========================================================
    # SHOW ALL CLASS PROBABILITIES
    # ========================================================

    st.subheader("Prediction Probabilities")

    for i in range(len(classes)):

        class_name = classes[str(i)]

        score = prediction[0][i] * 100

        st.write(
            f"{class_name}: {score:.2f}%"
        )

        st.progress(float(score / 100))

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.write("Developed using TensorFlow + Streamlit")