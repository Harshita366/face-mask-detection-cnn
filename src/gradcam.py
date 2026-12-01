"""
Grad-CAM (Gradient-weighted Class Activation Mapping) for model interpretability.

How it works, in plain language:
  1. Pick a late convolutional layer (still has spatial structure, unlike the
     final Dense layers) -- here, the last depthwise-separable block's
     pointwise output ("block5_pw").
  2. Run the image through the model, recording both that layer's feature
     maps and the final predicted class score.
  3. Compute the gradient of the predicted class score with respect to
     those feature maps -- this tells us how much each feature map
     contributed to the prediction.
  4. Average each feature map's gradient (global average) to get one
     "importance weight" per channel, then combine the channels using
     these weights -- the result is a coarse heatmap over the image
     showing where the model was "looking".

We use this to sanity-check that the model attends to the mouth/nose/mask
region rather than exploiting spurious background cues -- an important
trust/robustness check for a safety-relevant classifier.
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

from configs import config
from src.data_loader import get_dataset

LAST_CONV_LAYER = "block5_pw"  # last spatial conv layer before GAP


def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # importance weight per channel

    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)  # ReLU + normalize to [0,1]
    return heatmap.numpy(), int(pred_index), float(preds[0][pred_index])


def overlay_heatmap(img, heatmap, alpha=0.4):
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB) / 255.0
    overlaid = heatmap_colored * alpha + img * (1 - alpha)
    return np.clip(overlaid, 0, 1)


def generate_gradcam_gallery(model_path, n_samples=8):
    model = tf.keras.models.load_model(model_path)
    test_ds, n_test = get_dataset("test", augment=False, shuffle=True, batch_size=1)

    fig, axes = plt.subplots(2, n_samples, figsize=(2.2 * n_samples, 5))
    count = 0
    for img, label in test_ds:
        if count >= n_samples:
            break
        heatmap, pred_idx, conf = make_gradcam_heatmap(img, model, LAST_CONV_LAYER)
        img_np = img.numpy()[0]
        overlay = overlay_heatmap(img_np, heatmap)

        true_lbl = config.CLASS_NAMES[int(label.numpy()[0])]
        pred_lbl = config.CLASS_NAMES[pred_idx]

        axes[0, count].imshow(img_np)
        axes[0, count].set_title(f"true: {true_lbl}", fontsize=8)
        axes[0, count].axis("off")

        axes[1, count].imshow(overlay)
        axes[1, count].set_title(f"pred: {pred_lbl} ({conf:.2f})", fontsize=8)
        axes[1, count].axis("off")

        count += 1

    plt.suptitle("Grad-CAM: where the model looks when predicting")
    plt.tight_layout()
    out_path = os.path.join(config.RESULTS_DIR, "gradcam_gallery.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    generate_gradcam_gallery(config.CUSTOM_MODEL_PATH, n_samples=8)
