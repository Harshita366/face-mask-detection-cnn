"""
Training script. Works for either the custom lightweight CNN or the
MobileNetV2 baseline via --model {custom|mobilenet}, so the same,
single training/callback setup is reused for both (avoids duplicated,
drifting training logic between the two experiments).

Usage:
    python src/train.py --model custom
    python src/train.py --model mobilenet
"""
import sys, os, argparse, json, time
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tensorflow as tf
from configs import config
from src.data_loader import get_dataset
from src.model import build_lightweight_cnn, build_mobilenetv2_baseline


def get_callbacks(model_path, log_subdir):
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE, min_lr=1e-6, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(
            model_path, monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.TensorBoard(
            log_dir=os.path.join(config.LOG_DIR, log_subdir), histogram_freq=1),
    ]


def main(model_name):
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    train_ds, n_train = get_dataset("train", augment=True, shuffle=True)
    val_ds, n_val = get_dataset("val", augment=False, shuffle=False)
    print(f"Training on {n_train} images, validating on {n_val} images.")

    if model_name == "custom":
        model = build_lightweight_cnn()
        model_path = config.CUSTOM_MODEL_PATH
        log_subdir = "custom_cnn"
    elif model_name == "mobilenet":
        model = build_mobilenetv2_baseline()
        model_path = config.MOBILENET_MODEL_PATH
        log_subdir = "mobilenetv2"
    else:
        raise ValueError("model must be 'custom' or 'mobilenet'")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = get_callbacks(model_path, log_subdir)

    start = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.EPOCHS,
        callbacks=callbacks,
        verbose=2,
    )
    train_time = time.time() - start

    # Persist training history for later plotting (evaluate.py reads this).
    hist_path = os.path.join(config.RESULTS_DIR, f"history_{model_name}.json")
    with open(hist_path, "w") as f:
        json.dump({k: [float(x) for x in v] for k, v in history.history.items()}, f, indent=2)

    print(f"\nTraining complete in {train_time/60:.1f} minutes.")
    print(f"Best model saved to: {model_path}")
    print(f"History saved to: {hist_path}")
    print(f"Epochs actually run: {len(history.history['loss'])} (of max {config.EPOCHS}, early stopping may have triggered)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["custom", "mobilenet"], default="custom")
    args = parser.parse_args()
    main(args.model)
