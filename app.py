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
import io

# Optional plotting dependencies — used if available
try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI-Based Road Damage Detection System",
    page_icon="🛣️",
    layout="wide"
)

# ============================================================
# TITLE
# ============================================================

header = st.container()
about = st.container()
upload_section = st.container()
preview_and_predict = st.container()
results_section = st.container()
visualization = st.container()
recommendations = st.container()

with header:
    st.markdown("# 🛣️ AI-Based Road Damage Detection System")
    st.markdown("### Smart City Infrastructure Monitoring using CNN")
    st.markdown("---")

# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("road_damage_cnn_model.h5")
    return model

model = load_model()

# ============================================================
# LOAD LABEL MAPPING
# ============================================================

with open("label_mapping.json", "r") as f:
    classes = json.load(f)

# Severity mapping by class name (base mapping)
SEVERITY_BY_CLASS = {
    "Pothole": "High",
    "Crack": "Medium",
    "Manhole": "Low"
}

# Recommendations by severity
RECOMMENDATION_BY_SEVERITY = {
    "High": (
        "Immediate maintenance recommended.",
        "High-risk road condition detected. Avoid this area and reduce speed."
    ),
    "Medium": (
        "Schedule maintenance soon.",
        "Moderate risk — monitor and plan repairs."
    ),
    "Low": (
        "Routine inspection recommended.",
        "Low immediate risk — keep under observation."
    )
}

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

with about:
    st.header("About the Project")
    st.write(
        "Monitoring road surfaces is crucial for public safety, asset management, and cost-efficient maintenance. "
        "Automated monitoring reduces inspection time and enables proactive repairs."
    )
    st.write(
        "Convolutional Neural Networks (CNNs) are widely used in computer vision to extract spatial features from images, "
        "making them ideal for detecting and classifying road damage types in images."
    )
    st.write(
        "Practical applications include municipal road maintenance planning, smart city monitoring, and automated surveying for infrastructure companies."
    )
    st.markdown("---")

with upload_section:
    st.header("Upload Area")
    st.write("Upload an image of a road. Drag-and-drop is supported by the uploader control.")
    uploaded_file = st.file_uploader("Upload Road Image (jpg, jpeg, png)", type=["jpg", "jpeg", "png"], accept_multiple_files=False)

    # Small helper: allow camera capture on supported devices
    capture = st.checkbox("Use camera to capture image (if supported)")
    if capture:
        camera_file = st.camera_input("Capture Road Image")
        if camera_file is not None:
            uploaded_file = camera_file

# ============================================================
# IMAGE PREVIEW
# ============================================================

def make_prediction(image_obj):
    processed_image = preprocess_image(image_obj)
    prediction = model.predict(processed_image)
    predicted_index = int(np.argmax(prediction))
    confidence = float(np.max(prediction) * 100)
    predicted_class = classes[str(predicted_index)]
    # Build readable probabilities dict
    probs = {classes[str(i)]: float(prediction[0][i] * 100) for i in range(len(classes))}
    return predicted_class, confidence, probs

with preview_and_predict:
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
        except Exception:
            st.error("Unable to open the uploaded image. Make sure it's a valid image file.")
            image = None

        if image is not None:
            col1, col2 = st.columns([1, 1])
            with col1:
                st.subheader("Uploaded Image Preview")
                st.image(image, use_column_width=True)

            with col2:
                st.subheader("Controls")
                predict_button = st.button("Run Prediction")
                st.write("Tip: Preview the image then click 'Run Prediction' to analyze.")

            if predict_button:
                with st.spinner("Running model inference..."):
                    predicted_class, confidence, probs = make_prediction(image)

                # Severity decision (base mapping then confidence tweaks)
                severity = SEVERITY_BY_CLASS.get(predicted_class, "Unknown")
                if predicted_class == "Pothole" and confidence > 85:
                    severity = "High"

                # ====================================================
                # RESULTS
                # ====================================================
                with results_section:
                    st.markdown("---")
                    st.header("Prediction Results")
                    st.success(f"Prediction: {predicted_class}")
                    st.info(f"Confidence: {confidence:.2f}%")
                    st.warning(f"Severity Level: {severity}")

                    # Show per-class confidences with progress bars
                    st.subheader("Class Confidence Breakdown")
                    for cname, score in probs.items():
                        st.write(f"{cname}: {score:.2f}%")
                        st.progress(score / 100.0)

                # ====================================================
                # VISUALIZATIONS
                # ====================================================
                with visualization:
                    st.markdown("---")
                    st.header("Visualization Area")
                    st.write("Probability chart and class confidence graph.")

                    # Bar chart using matplotlib if available
                    if plt is not None:
                        labels = list(probs.keys())
                        values = [probs[l] for l in labels]

                        fig, ax = plt.subplots(figsize=(6, 3))
                        bars = ax.bar(labels, values, color=["#d9534f", "#f0ad4e", "#5bc0de"])
                        ax.set_ylim(0, 100)
                        ax.set_ylabel("Confidence (%)")
                        ax.set_title("Class Probabilities")
                        for bar, val in zip(bars, values):
                            ax.text(bar.get_x() + bar.get_width() / 2, val + 1, f"{val:.1f}%", ha='center')
                        st.pyplot(fig)
                    else:
                        st.info("For charts install matplotlib: pip install matplotlib")

                    # Pie chart for top classes
                    if plt is not None:
                        fig2, ax2 = plt.subplots(figsize=(4, 3))
                        ax2.pie([v for v in values], labels=labels, autopct="%1.1f%%", colors=["#d9534f", "#f0ad4e", "#5bc0de"])
                        ax2.set_title("Class Confidence Distribution")
                        st.pyplot(fig2)
                    else:
                        # Fallback textual summary
                        st.write("Confidence distribution:")
                        for cname, score in probs.items():
                            st.write(f"- {cname}: {score:.2f}%")

                # ====================================================
                # RECOMMENDATIONS
                # ====================================================
                with recommendations:
                    st.markdown("---")
                    st.header("Recommendations")
                    rec_text, safety_text = RECOMMENDATION_BY_SEVERITY.get(severity, ("No recommendation available.", ""))
                    st.subheader("Repair Priority")
                    st.write(rec_text)
                    st.subheader("Safety Warning")
                    st.write(safety_text)

    else:
        st.info("Please upload a road image to get started.")

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.write("Developed using TensorFlow + Streamlit")