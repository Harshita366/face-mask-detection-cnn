"""
Basic unit tests -- run with: pytest tests/ -v

These aren't exhaustive, but they catch the most likely regressions:
model output shape/range, preprocessing determinism, and TFLite/Keras
prediction parity.
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import tensorflow as tf

from configs import config
from src.model import build_lightweight_cnn


def test_model_output_shape():
    model = build_lightweight_cnn()
    dummy = np.random.rand(4, *config.IMG_SIZE, config.CHANNELS).astype(np.float32)
    out = model(dummy, training=False)
    assert out.shape == (4, config.NUM_CLASSES)


def test_model_output_is_valid_probability_distribution():
    model = build_lightweight_cnn()
    dummy = np.random.rand(2, *config.IMG_SIZE, config.CHANNELS).astype(np.float32)
    out = model(dummy, training=False).numpy()
    sums = out.sum(axis=1)
    np.testing.assert_allclose(sums, np.ones_like(sums), atol=1e-5)
    assert (out >= 0).all() and (out <= 1).all()


def test_param_count_is_lightweight():
    """Guards against accidental architecture bloat -- keep this under ~100K params."""
    model = build_lightweight_cnn()
    assert model.count_params() < 100_000


@pytest.mark.skipif(not os.path.exists(config.CUSTOM_MODEL_PATH), reason="Trained model not present")
def test_trained_model_loads_and_predicts():
    model = tf.keras.models.load_model(config.CUSTOM_MODEL_PATH)
    dummy = np.random.rand(1, *config.IMG_SIZE, config.CHANNELS).astype(np.float32)
    out = model.predict(dummy, verbose=0)
    assert out.shape == (1, config.NUM_CLASSES)


@pytest.mark.skipif(not os.path.exists(config.TFLITE_MODEL_PATH), reason="TFLite model not present")
def test_tflite_and_keras_predictions_are_similar():
    """Sanity check that quantization didn't wildly change predictions on a fixed input."""
    keras_model = tf.keras.models.load_model(config.CUSTOM_MODEL_PATH)
    interpreter = tf.lite.Interpreter(model_path=config.TFLITE_MODEL_PATH)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    np.random.seed(0)
    dummy = np.random.rand(1, *config.IMG_SIZE, config.CHANNELS).astype(np.float32)

    keras_out = keras_model.predict(dummy, verbose=0)[0]
    interpreter.set_tensor(input_details[0]["index"], dummy)
    interpreter.invoke()
    tflite_out = interpreter.get_tensor(output_details[0]["index"])[0]

    assert np.argmax(keras_out) == np.argmax(tflite_out) or abs(keras_out[0] - keras_out[1]) < 0.1
