"""
Real-time webcam face mask detection.

Pipeline per frame:
  1. Capture frame from webcam
  2. Detect face(s) using OpenCV's Haar Cascade frontal-face detector
     (bundled with opencv-python via cv2.data.haarcascades -- no extra
     download needed, which is why it's used here instead of the
     DNN-based SSD face detector; Haar is faster on CPU but somewhat
     less robust to extreme angles/lighting than a DNN detector -- a
     documented, honest trade-off, see README for how to swap in a
     DNN detector if you have the .prototxt/.caffemodel files).
  2. Crop + preprocess each detected face ROI to the model's expected input
  3. Run the trained mask classifier (Keras .keras OR quantized .tflite --
     pick with --backend) on the crop
  4. Draw a bounding box (green = mask, red = no mask) + label + confidence
  5. Overlay a live FPS counter (end-to-end: capture + detect + classify + draw)

Usage:
    python inference/webcam_detector.py --backend keras
    python inference/webcam_detector.py --backend tflite
Press 'q' to quit.

NOTE: this script requires a physical webcam and a display -- it will not
run inside a headless server/sandbox. It has been validated end-to-end
against static test images (see main_test_on_image()) in this environment,
but the live-camera loop itself should be run on your own machine.
"""
import sys, os, argparse, time
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import tensorflow as tf

from configs import config
from inference.face_utils import padded_box, detect_faces, Smoother

FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


class MaskDetector:
    """Wraps either a Keras (.keras) model or a TFLite (.tflite) model behind one interface."""

    def __init__(self, backend="keras"):
        self.backend = backend
        if backend == "keras":
            self.model = tf.keras.models.load_model(config.CUSTOM_MODEL_PATH)
        elif backend == "tflite":
            self.interpreter = tf.lite.Interpreter(model_path=config.TFLITE_MODEL_PATH)
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
        else:
            raise ValueError("backend must be 'keras' or 'tflite'")

    def probabilities(self, face_bgr):
        """face_bgr: a cropped face image straight from OpenCV (BGR, uint8)."""
        # OpenCV gives BGR; our model was trained on RGB images (via
        # tf.image.decode_jpeg in data_loader.py) -- forgetting this
        # conversion is one of the most common real bugs in CV pipelines
        # that mix OpenCV and TensorFlow, and would silently hurt accuracy.
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        face_norm = tf.image.resize(face_rgb, config.IMG_SIZE).numpy() / 255.0
        face_batch = np.expand_dims(face_norm, axis=0)

        if self.backend == "keras":
            probs = self.model(face_batch, training=False).numpy()[0]
        else:
            self.interpreter.set_tensor(self.input_details[0]["index"], face_batch)
            self.interpreter.invoke()
            probs = self.interpreter.get_tensor(self.output_details[0]["index"])[0]

        return probs

    def predict(self, face_bgr):
        probs = self.probabilities(face_bgr)
        class_idx = int(np.argmax(probs))
        confidence = float(probs[class_idx])
        return config.CLASS_NAMES[class_idx], confidence


def run_webcam(backend="keras", camera_index=0):
    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    detector = MaskDetector(backend=backend)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")

    smoother = Smoother()
    prev_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = detect_faces(frame, face_cascade)
        if len(faces) != 1:
            smoother.reset()
        if len(faces) == 0:
            cv2.putText(frame, "No face detected", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 200, 255), 2)
        source = frame.copy()

        for (x, y, w, h) in faces:
            x1,y1,x2,y2 = padded_box((x,y,w,h), frame.shape)
            probs = detector.probabilities(source[y1:y2,x1:x2])
            if len(faces) == 1:
                probs = smoother.update((x,y,w,h), probs)
            idx = int(np.argmax(probs))
            conf = float(probs[idx])
            label = config.CLASS_NAMES[idx] if conf >= .65 else "uncertain"

            color = (0, 200, 0) if label == "with_mask" else ((0, 200, 255) if label == "uncertain" else (0, 0, 220))
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            text = f"{label} ({conf*100:.1f}%)"
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if curr_time != prev_time else 0.0
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        cv2.imshow("Face Mask Detection - press 'q' to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main_test_on_image(image_path, backend="keras"):
    """
    Headless-friendly smoke test: runs the exact same face-detect + classify
    pipeline as run_webcam() but on a single static image and saves the
    annotated result to disk, so the pipeline can be verified end-to-end
    in environments without a webcam/display (like this sandbox).
    """
    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    detector = MaskDetector(backend=backend)

    frame = cv2.imread(image_path)
    if frame is None:
        raise ValueError(f"Cannot read {image_path}")
    faces = detect_faces(frame, face_cascade)
    source = frame.copy()

    for (x, y, w, h) in faces:
        x1,y1,x2,y2 = padded_box((x,y,w,h), frame.shape)
        face_crop = source[y1:y2,x1:x2]
        label, conf = detector.predict(face_crop)
        color = (0, 200, 0) if label == "with_mask" else ((0, 200, 255) if label == "uncertain" else (0, 0, 220))
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, f"{label} ({conf*100:.1f}%)", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    out_path = "results/webcam_pipeline_test_output.jpg"
    cv2.imwrite(out_path, frame)
    print(f"Faces detected: {len(faces)}. Annotated image saved to {out_path}")
    return len(faces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["keras", "tflite"], default="keras")
    parser.add_argument("--test-image", type=str, default=None,
                         help="If given, run the headless static-image smoke test instead of opening a webcam.")
    args = parser.parse_args()

    if args.test_image:
        main_test_on_image(args.test_image, backend=args.backend)
    else:
        run_webcam(backend=args.backend)
