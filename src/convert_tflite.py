"""
Converts the trained Keras model to TensorFlow Lite with post-training
dynamic-range quantization (weights converted from float32 to int8;
activations still computed in float, so no representative dataset is
strictly required -- a good balance of simplicity and size/speed gains
for a CPU-based real-time deployment target).

Also re-verifies accuracy on the TFLite model so we can honestly report
whether/how much accuracy was lost from quantization, rather than assuming
it's negligible.

Usage: python src/convert_tflite.py
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score

from configs import config
from src.data_loader import get_dataset


def convert():
    model = tf.keras.models.load_model(config.CUSTOM_MODEL_PATH)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]  # dynamic-range quantization
    tflite_model = converter.convert()

    os.makedirs(config.MODEL_DIR, exist_ok=True)
    with open(config.TFLITE_MODEL_PATH, "wb") as f:
        f.write(tflite_model)

    keras_size_kb = os.path.getsize(config.CUSTOM_MODEL_PATH) / 1024
    tflite_size_kb = os.path.getsize(config.TFLITE_MODEL_PATH) / 1024
    print(f"Keras model size:  {keras_size_kb:.1f} KB")
    print(f"TFLite model size: {tflite_size_kb:.1f} KB")
    print(f"Size reduction: {keras_size_kb / tflite_size_kb:.2f}x smaller")
    return tflite_size_kb, keras_size_kb


def verify_tflite_accuracy():
    """Runs the quantized TFLite model on the real test set to measure any accuracy drop."""
    interpreter = tf.lite.Interpreter(model_path=config.TFLITE_MODEL_PATH)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    test_ds, n_test = get_dataset("test", augment=False, shuffle=False, batch_size=1)

    y_true, y_pred = [], []
    for img, label in test_ds:
        interpreter.set_tensor(input_details[0]["index"], img.numpy())
        interpreter.invoke()
        pred = interpreter.get_tensor(output_details[0]["index"])
        y_pred.append(int(np.argmax(pred)))
        y_true.append(int(label.numpy()[0]))

    acc = accuracy_score(y_true, y_pred)
    print(f"TFLite (quantized) model TEST accuracy: {acc:.4f} (on the same {n_test} held-out test images)")
    return acc


if __name__ == "__main__":
    convert()
    verify_tflite_accuracy()
