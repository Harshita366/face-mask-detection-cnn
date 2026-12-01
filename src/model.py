"""
Model definitions:
  1. build_lightweight_cnn()  -- our custom, from-scratch CNN using
     depthwise-separable convolutions (the MobileNet-style efficiency trick),
     designed specifically to be small and fast for real-time inference.
  2. build_mobilenetv2_baseline() -- a transfer-learning baseline using
     Keras's pretrained MobileNetV2, used purely as a comparison point to
     quantify how much smaller/faster our custom model is.
"""
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tensorflow as tf
from tensorflow.keras import layers, Model
from configs import config


def depthwise_sep_block(x, filters, strides=1, name=None):
    """
    Depthwise separable conv block = Depthwise conv (spatial filtering,
    one filter per input channel) followed by a Pointwise 1x1 conv
    (mixes channels).

    Why this matters: a standard KxK conv over C_in -> C_out channels costs
    K*K*C_in*C_out multiply-adds per output pixel. Splitting it into a
    depthwise step (K*K*C_in) plus a pointwise step (C_in*C_out) costs
    roughly K*K*C_in + C_in*C_out -- for K=3 and reasonably large channel
    counts, that's typically an 8-9x reduction in compute for that layer.
    This is the exact mechanism MobileNet uses, and building it ourselves
    (rather than only importing MobileNetV2) is what proves understanding
    of *why* the resulting model is "lightweight", not just that it is.
    """
    # NOTE on momentum=0.9: BatchNorm's moving mean/variance (used at inference)
    # update as new_avg = momentum*old_avg + (1-momentum)*batch_avg. The Keras
    # default momentum=0.99 assumes many thousands of training steps to converge.
    # On a small dataset like ours (~18 steps/epoch), 0.99 leaves the moving
    # statistics badly unconverged after early stopping, causing a real
    # train/inference mismatch (verified empirically: model(x, training=True)
    # gave sensible varying predictions per image, while training=False
    # collapsed to a near-constant output for every input). Lowering momentum
    # to 0.9 lets the running statistics adapt within the number of steps this
    # dataset size actually provides.
    x = layers.DepthwiseConv2D(3, strides=strides, padding="same", use_bias=False, name=f"{name}_dw")(x)
    x = layers.BatchNormalization(momentum=0.9, name=f"{name}_dw_bn")(x)
    x = layers.ReLU(6.0, name=f"{name}_dw_relu")(x)  # ReLU6: bounded activations, friendlier to later INT8 quantization
    x = layers.Conv2D(filters, 1, padding="same", use_bias=False, name=f"{name}_pw")(x)
    x = layers.BatchNormalization(momentum=0.9, name=f"{name}_pw_bn")(x)
    x = layers.ReLU(6.0, name=f"{name}_pw_relu")(x)
    return x


def build_lightweight_cnn(input_shape=None, num_classes=None):
    """
    Architecture summary (input 128x128x3):
      Stem conv (stride 2)            -> 64x64x16   : cheap initial feature extraction
      DW-sep block 1  (stride 1, 32)  -> 64x64x32
      DW-sep block 2  (stride 2, 64)  -> 32x32x64
      DW-sep block 3  (stride 1, 64)  -> 32x32x64
      DW-sep block 4  (stride 2, 128) -> 16x16x128
      DW-sep block 5  (stride 1, 128) -> 16x16x128
      GlobalAveragePooling2D          -> 128          : collapses spatial dims, avoids a huge Flatten+Dense
      Dense(64, relu) + Dropout        -> 64
      Dense(num_classes, softmax)      -> output
    """
    input_shape = input_shape or (*config.IMG_SIZE, config.CHANNELS)
    num_classes = num_classes or config.NUM_CLASSES

    inputs = layers.Input(shape=input_shape, name="input_image")

    x = layers.Conv2D(16, 3, strides=2, padding="same", use_bias=False, name="stem_conv")(inputs)
    x = layers.BatchNormalization(momentum=0.9, name="stem_bn")(x)
    x = layers.ReLU(6.0, name="stem_relu")(x)

    x = depthwise_sep_block(x, 32, strides=1, name="block1")
    x = depthwise_sep_block(x, 64, strides=2, name="block2")
    x = depthwise_sep_block(x, 64, strides=1, name="block3")
    x = depthwise_sep_block(x, 128, strides=2, name="block4")
    x = depthwise_sep_block(x, 128, strides=1, name="block5")

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="dropout1")(x)
    x = layers.Dense(64, activation="relu", name="dense1")(x)
    x = layers.Dropout(0.2, name="dropout2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return Model(inputs, outputs, name="lightweight_mask_cnn")


def build_mobilenetv2_baseline(input_shape=None, num_classes=None, fine_tune_at=None):
    """
    Transfer-learning baseline: pretrained MobileNetV2 (ImageNet weights) as
    a frozen (or partially fine-tuned) feature extractor + a small custom head.
    Used strictly as a comparison point against our custom CNN -- not the
    model we ship for real-time inference, since it is noticeably larger.

    fine_tune_at: if given, unfreezes layers from this index onward for
    fine-tuning (None => backbone stays fully frozen, head-only training).
    """
    input_shape = input_shape or (*config.IMG_SIZE, config.CHANNELS)
    num_classes = num_classes or config.NUM_CLASSES

    # A frozen random backbone is not a valid transfer-learning baseline.
    try:
        base = tf.keras.applications.MobileNetV2(
            input_shape=input_shape, include_top=False, weights="imagenet"
        )
    except Exception as exc:
        raise RuntimeError(
            "ImageNet weights could not be loaded. Check your internet connection "
            "and retry. Training stopped to avoid a frozen random backbone."
        ) from exc
    base.trainable = False
    if fine_tune_at is not None:
        base.trainable = True
        for layer in base.layers[:fine_tune_at]:
            layer.trainable = False

    inputs = layers.Input(shape=input_shape, name="input_image")
    # MobileNetV2 expects inputs preprocessed to [-1, 1]; our pipeline gives [0,1],
    # so rescale here to keep the shared data_loader untouched for both models.
    x = layers.Rescaling(2.0, offset=-1.0)(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return Model(inputs, outputs, name="mobilenetv2_baseline")


if __name__ == "__main__":
    custom = build_lightweight_cnn()
    custom.summary()
    custom_params = custom.count_params()

    mobilenet = build_mobilenetv2_baseline()
    mobilenet_params = mobilenet.count_params()

    print(f"\nCustom lightweight CNN params: {custom_params:,}")
    print(f"MobileNetV2 baseline params:   {mobilenet_params:,}")
    print(f"Custom model is {mobilenet_params / custom_params:.1f}x smaller (by parameter count)")
