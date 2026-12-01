"""
Minimal Flask REST API exposing the trained model as a microservice.

Endpoints:
  POST /predict  -- multipart/form-data with an 'image' file field
                     -> {"label": "with_mask"|"without_mask", "confidence": float, "faces_found": int}
  GET  /health   -- basic liveness check

Run: python app/flask_app.py
Then: curl -X POST -F "image=@test.jpg" http://localhost:5000/predict
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2
import tensorflow as tf
from flask import Flask, request, jsonify

from configs import config

app = Flask(__name__)

FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_model = None
_face_cascade = None


def get_model():
    global _model
    if _model is None:
        _model = tf.keras.models.load_model(config.CUSTOM_MODEL_PATH)
    return _model


def get_face_cascade():
    global _face_cascade
    if _face_cascade is None:
        _face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    return _face_cascade


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No 'image' file field in request"}), 400

    file_bytes = np.frombuffer(request.files["image"].read(), np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return jsonify({"error": "Could not decode image"}), 400

    face_cascade = get_face_cascade()
    model = get_model()

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    if len(faces) == 0:
        return jsonify({"faces_found": 0, "predictions": []})

    predictions = []
    for (x, y, w, h) in faces:
        face_crop_bgr = img_bgr[y:y + h, x:x + w]
        face_rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(face_rgb, config.IMG_SIZE[::-1])
        face_norm = face_resized.astype(np.float32) / 255.0
        face_batch = np.expand_dims(face_norm, axis=0)

        probs = model.predict(face_batch, verbose=0)[0]
        class_idx = int(np.argmax(probs))
        predictions.append({
            "label": config.CLASS_NAMES[class_idx],
            "confidence": float(probs[class_idx]),
            "box": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
        })

    return jsonify({"faces_found": len(faces), "predictions": predictions})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
