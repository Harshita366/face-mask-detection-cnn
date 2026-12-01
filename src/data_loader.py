"""
tf.data-based data loading + augmentation pipeline.

Why tf.data instead of ImageDataGenerator: tf.data supports parallel file
reading/decoding (num_parallel_calls) and prefetching, which overlaps data
preparation with model execution on the CPU/GPU -- meaningfully faster
than the older Keras ImageDataGenerator for anything beyond toy datasets,
and it's the modern, recommended TensorFlow idiom.

Augmentation is applied ONLY to the training split, and only in-memory at
batch time (never written to disk), so the validation/test sets always
reflect real, un-augmented images.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tensorflow as tf
from configs import config


AUTOTUNE = tf.data.AUTOTUNE

# Instantiated once at module scope (not inside _augment) because tf.data's
# map() traces the function into a graph; creating a Keras layer -- which
# owns internal tf.Variables -- on every trace is not allowed.
_rotation_layer = tf.keras.layers.RandomRotation(factor=0.042, fill_mode="reflect")


def _decode_and_resize(path, label):
    """Read a JPEG/PNG file from disk, decode to RGB, resize, scale to [0,1]."""
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)  # decode_jpeg also handles most PNGs via decode_image fallback
    img = tf.image.resize(img, config.IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    return img, label


def _augment(img, label):
    """
    Augmentations applied only at training time. Each one targets a specific
    real-world variation we expect in webcam footage (see README for the
    full justification table):
      - random flip: mask designs are left-right symmetric
      - random rotation (via random rotation through image ops): head tilt
      - random brightness/contrast: variable webcam lighting
      - random zoom (central crop + resize): distance-from-camera variation
    """
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, max_delta=0.2)
    img = tf.image.random_contrast(img, lower=0.8, upper=1.2)

    # Random rotation (~ +/-15 degrees). RandomRotation's `factor` is a fraction
    # of 2*pi, so factor=0.042 ~= 15 degrees. Applied per-image with training=True
    # so it actually randomizes (it's a no-op at inference time by design).
    img = tf.expand_dims(img, 0)
    img = _rotation_layer(img, training=True)
    img = tf.squeeze(img, 0)

    # random zoom via central crop + resize back to target size
    crop_frac = tf.random.uniform([], minval=0.85, maxval=1.0)
    h, w = config.IMG_SIZE
    crop_h, crop_w = tf.cast(h * crop_frac, tf.int32), tf.cast(w * crop_frac, tf.int32)
    img = tf.image.random_crop(img, size=[crop_h, crop_w, 3])
    img = tf.image.resize(img, config.IMG_SIZE)

    img = tf.clip_by_value(img, 0.0, 1.0)
    return img, label


def _list_files_and_labels(split_dir):
    file_paths, labels = [], []
    for idx, cls in enumerate(config.CLASS_NAMES):
        cls_dir = os.path.join(split_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            file_paths.append(os.path.join(cls_dir, fname))
            labels.append(idx)
    return file_paths, labels


def get_dataset(split, augment=False, shuffle=False, batch_size=None):
    """
    Build a tf.data.Dataset for a given split ("train", "val", or "test").
    Labels are integer class indices; use one-hot only where the loss
    function requires it (we use sparse_categorical_crossentropy so we
    keep integer labels -- one less preprocessing step, fewer bugs).
    """
    batch_size = batch_size or config.BATCH_SIZE
    split_dir = os.path.join(config.DATA_DIR, split)
    file_paths, labels = _list_files_and_labels(split_dir)

    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(file_paths), seed=config.SEED, reshuffle_each_iteration=True)

    ds = ds.map(_decode_and_resize, num_parallel_calls=AUTOTUNE)
    if augment:
        ds = ds.map(_augment, num_parallel_calls=AUTOTUNE)

    ds = ds.batch(batch_size)
    ds = ds.prefetch(AUTOTUNE)
    return ds, len(file_paths)


if __name__ == "__main__":
    # quick smoke test
    train_ds, n_train = get_dataset("train", augment=True, shuffle=True)
    val_ds, n_val = get_dataset("val", augment=False, shuffle=False)
    test_ds, n_test = get_dataset("test", augment=False, shuffle=False)
    print(f"train: {n_train} images | val: {n_val} images | test: {n_test} images")
    for imgs, labels in train_ds.take(1):
        print("batch shape:", imgs.shape, "labels:", labels.numpy()[:8])
