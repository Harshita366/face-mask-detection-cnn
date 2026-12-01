"""
Full evaluation suite, run on the held-out TEST set (never touched during
training or hyperparameter tuning):
  - Accuracy, Precision, Recall, F1 (per class + macro/weighted)
  - Confusion matrix (plotted)
  - ROC curve + AUC
  - Classification report (sklearn)
  - Training/validation accuracy & loss curves (from saved history JSON)
  - A gallery of misclassified test images (for qualitative error analysis)

Usage:
    python src/evaluate.py --model custom
    python src/evaluate.py --model mobilenet
"""
import sys, os, json, argparse
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_fscore_support, accuracy_score,
)

from configs import config
from src.data_loader import get_dataset


def plot_training_curves(history_path, tag):
    with open(history_path) as f:
        hist = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(hist["accuracy"], label="train")
    axes[0].plot(hist["val_accuracy"], label="val")
    axes[0].set_title(f"{tag}: Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(hist["loss"], label="train")
    axes[1].plot(hist["val_loss"], label="val")
    axes[1].set_title(f"{tag}: Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    out_path = os.path.join(config.RESULTS_DIR, f"training_curves_{tag}.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


def evaluate(model_name):
    model_path = config.CUSTOM_MODEL_PATH if model_name == "custom" else config.MOBILENET_MODEL_PATH
    model = tf.keras.models.load_model(model_path)

    test_ds, n_test = get_dataset("test", augment=False, shuffle=False)
    print(f"Evaluating '{model_name}' model on {n_test} held-out TEST images (never used in training/tuning).")

    y_true, y_probs, images_all = [], [], []
    for imgs, labels in test_ds:
        probs = model.predict(imgs, verbose=0)
        y_probs.extend(probs)
        y_true.extend(labels.numpy().tolist())
        images_all.extend(imgs.numpy())

    y_true = np.array(y_true)
    y_probs = np.array(y_probs)
    y_pred = np.argmax(y_probs, axis=1)

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average=None)
    report = classification_report(y_true, y_pred, target_names=config.CLASS_NAMES, digits=4)

    print(f"\n=== TEST SET RESULTS ({model_name}) ===")
    print(f"Accuracy: {acc:.4f}")
    print(report)

    # --- Confusion matrix ---
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix ({model_name})")
    plt.tight_layout()
    cm_path = os.path.join(config.RESULTS_DIR, f"confusion_matrix_{model_name}.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()

    # --- ROC curve (using probability of the "without_mask" positive class, index 1) ---
    fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1])
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve ({model_name})")
    plt.legend()
    plt.tight_layout()
    roc_path = os.path.join(config.RESULTS_DIR, f"roc_curve_{model_name}.png")
    plt.savefig(roc_path, dpi=150)
    plt.close()

    # --- Misclassified gallery (qualitative error analysis) ---
    wrong_idx = np.where(y_pred != y_true)[0]
    if len(wrong_idx) > 0:
        n_show = min(8, len(wrong_idx))
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.flatten()
        for i, idx in enumerate(wrong_idx[:n_show]):
            axes[i].imshow(images_all[idx])
            true_lbl = config.CLASS_NAMES[y_true[idx]]
            pred_lbl = config.CLASS_NAMES[y_pred[idx]]
            conf = y_probs[idx][y_pred[idx]]
            axes[i].set_title(f"true:{true_lbl}\npred:{pred_lbl} ({conf:.2f})", fontsize=8)
            axes[i].axis("off")
        for j in range(n_show, len(axes)):
            axes[j].axis("off")
        plt.suptitle(f"Misclassified test examples ({model_name}) -- {len(wrong_idx)}/{n_test} total errors")
        plt.tight_layout()
        gallery_path = os.path.join(config.RESULTS_DIR, f"misclassified_{model_name}.png")
        plt.savefig(gallery_path, dpi=150)
        plt.close()
    else:
        gallery_path = None

    # --- Save all numeric results to a JSON so the README/report can quote real numbers ---
    metrics = {
        "model": model_name,
        "n_test": int(n_test),
        "accuracy": float(acc),
        "precision_per_class": {config.CLASS_NAMES[i]: float(precision[i]) for i in range(len(precision))},
        "recall_per_class": {config.CLASS_NAMES[i]: float(recall[i]) for i in range(len(recall))},
        "f1_per_class": {config.CLASS_NAMES[i]: float(f1[i]) for i in range(len(f1))},
        "roc_auc": float(roc_auc),
        "confusion_matrix": cm.tolist(),
        "num_misclassified": int(len(wrong_idx)),
        "param_count": int(model.count_params()),
    }
    metrics_path = os.path.join(config.RESULTS_DIR, f"test_metrics_{model_name}.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved: {cm_path}, {roc_path}")
    if gallery_path:
        print(f"Saved: {gallery_path}")
    print(f"Saved: {metrics_path}")

    # Training curves (if history exists for this model)
    history_path = os.path.join(config.RESULTS_DIR, f"history_{model_name}.json")
    if os.path.exists(history_path):
        plot_training_curves(history_path, model_name)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["custom", "mobilenet"], default="custom")
    args = parser.parse_args()
    evaluate(args.model)
