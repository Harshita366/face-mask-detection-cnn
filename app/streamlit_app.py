"""
Streamlit web app for the Face Mask Detection system.

Two modes:
  1. Upload an image -> detect faces -> classify each -> show annotated result
  2. Camera snapshot using Streamlit camera_input (still image, not live video)

Run: streamlit run app/streamlit_app.py
"""
import sys, os
import base64
import io
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2
import streamlit as st
import tensorflow as tf
from PIL import Image

from configs import config
from inference.face_utils import padded_box, detect_faces

FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


@st.cache_resource
def load_models():
    keras_model = tf.keras.models.load_model(config.CUSTOM_MODEL_PATH)
    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    return keras_model, face_cascade


def predict_face(model, face_rgb_uint8):
    face_norm = tf.image.resize(face_rgb_uint8, config.IMG_SIZE).numpy() / 255.0
    face_batch = np.expand_dims(face_norm, axis=0)
    probs = model.predict(face_batch, verbose=0)[0]
    class_idx = int(np.argmax(probs))
    return config.CLASS_NAMES[class_idx], float(probs[class_idx])


def process_image(image_pil, model, face_cascade):
    img_rgb = np.array(image_pil.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(img_bgr, face_cascade)

    results = []
    for (x, y, w, h) in faces:
        x1,y1,x2,y2 = padded_box((x,y,w,h), img_rgb.shape)
        face_crop_rgb = img_rgb[y1:y2,x1:x2]
        label, conf = predict_face(model, face_crop_rgb)
        color = (0, 200, 0) if label == "with_mask" else (0, 0, 220)
        cv2.rectangle(img_bgr, (x, y), (x + w, y + h), color, 2)
        cv2.putText(img_bgr, f"{label} ({conf*100:.1f}%)", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        results.append({"label": label, "confidence": conf, "box": (x, y, w, h)})

    annotated_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return annotated_rgb, results


def show_result_image(image, caption):
    """Render an inline JPEG to avoid broken cloud media URLs."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    image = image.convert("RGB")
    image.thumbnail((1200, 1200))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    st.markdown(
        f'<img src="data:image/jpeg;base64,{encoded}" alt="{caption}" '
        'style="width:100%;height:auto;border-radius:8px;display:block;">',
        unsafe_allow_html=True,
    )
    st.caption(caption)


def main():
    st.set_page_config(page_title="Face Mask Detector", page_icon="😷", layout="centered")
    st.title("😷 Lightweight CNN Face Mask Detector")
    st.caption(
        "Custom depthwise-separable CNN (~46K parameters) trained from scratch. "
        "Test-set accuracy: 98.4% (recorded test set, not webcam accuracy) | Model size: 71 KB (TFLite quantized)."
    )

    model, face_cascade = load_models()

    uploaded_file = st.file_uploader("Upload an image with a face", type=["jpg", "jpeg", "png"])

    camera_photo = st.camera_input("Take a webcam photo (single image, not live video)")
    if camera_photo is not None:
        uploaded_file = camera_photo

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        with st.spinner("Detecting faces and classifying..."):
            annotated, results = process_image(image, model, face_cascade)

        col1, col2 = st.columns(2)
        with col1:
            show_result_image(image, "Original")
        with col2:
            show_result_image(annotated, "Detected & Classified")

        if not results:
            st.warning("No face detected. Try a clearer, front-facing photo.")
        else:
            for i, r in enumerate(results):
                emoji = "✅" if r["label"] == "with_mask" else "⚠️"
                st.write(f"{emoji} **Face {i+1}:** {r['label']} — confidence {r['confidence']*100:.1f}%")
    else:
        st.info("Upload an image to get started, or run the OpenCV webcam script "
                "(`inference/webcam_detector.py`) locally for live real-time detection.")

    with st.expander("About this project"):
        st.markdown(
            """
            - **Architecture:** custom CNN using depthwise-separable convolutions (MobileNet-style efficiency trick), built from scratch
            - **Params:** 45,730 (vs ~2.3M for a MobileNetV2-based baseline)
            - **Face detection:** OpenCV Haar Cascade (bundled, no extra download)
            - **Deployment format:** also available as a 71 KB quantized TensorFlow Lite model for edge/mobile use
            - **Explainability:** Grad-CAM visualizations can be generated locally using `src/gradcam.py`
            """
        )


if __name__ == "__main__":
    main()
