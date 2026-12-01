"""
Central configuration for the Face Mask Detection project.
Kept as a plain Python module (instead of scattering magic numbers across
scripts) so every script imports the same single source of truth.
"""

# --- Data ---
DATA_DIR = "data/processed"
IMG_SIZE = (128, 128)     # (height, width) -- chosen small deliberately for real-time inference
CHANNELS = 3
CLASS_NAMES = ["with_mask", "without_mask"]
NUM_CLASSES = len(CLASS_NAMES)
BATCH_SIZE = 32
SEED = 42

# --- Training ---
EPOCHS = 30
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 6
REDUCE_LR_PATIENCE = 3
REDUCE_LR_FACTOR = 0.5

# --- Paths ---
MODEL_DIR = "models"
CUSTOM_MODEL_PATH = f"{MODEL_DIR}/custom_cnn_best.keras"
MOBILENET_MODEL_PATH = f"{MODEL_DIR}/mobilenetv2_best.keras"
TFLITE_MODEL_PATH = f"{MODEL_DIR}/custom_cnn_quant.tflite"
RESULTS_DIR = "results"
LOG_DIR = "results/tensorboard_logs"
