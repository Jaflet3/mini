import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from PIL import Image

# -----------------------------------------
# Load Model
# -----------------------------------------
MODEL_PATH = "crack_model.h5"     # <-- put your model file in same folder
model = load_model(MODEL_PATH)

st.set_page_config(page_title="Crack Detection System", layout="centered")
st.title("🧠 AI-Based Crack Detection")
st.write("Upload an image to detect crack and estimate severity")

# -----------------------------------------
# Helper Functions
# -----------------------------------------

def preprocess(img):
    img = cv2.resize(img, (150, 150))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def estimate_severity(original):
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 70, 150)
    crack_pixels = np.sum(edges > 0)

    if crack_pixels < 1500:
        return "Minor"
    elif crack_pixels < 6000:
        return "Moderate"
    else:
        return "Severe"

# -----------------------------------------
# File Upload
# -----------------------------------------
uploaded = st.file_uploader("Upload image", type=["jpg","jpeg","png"])

if uploaded:

    image = Image.open(uploaded)
    image_np = np.array(image)

    st.image(image, caption="Uploaded Image", use_column_width=True)

    processed = preprocess(image_np)
    prediction = model.predict(processed)[0][0]

    if prediction < 0.5:
        result = "🛑 Crack Detected"
        severity = estimate_severity(image_np)
        st.error(result)
        st.warning(f"Severity: {severity}")
    else:
        result = "✔ No Crack Found"
        st.success(result)
