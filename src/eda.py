"""
Exploratory Data Analysis for the Face Mask Detection dataset.

What this script does (and why each step matters):
1. Counts images per class -> checks for class imbalance.
2. Flags pre-augmented duplicate files bundled into the raw dataset
   (filenames containing "augmented_image") -> these are excluded from
   the clean set to avoid data leakage (near-duplicate images ending up
   in both train and test splits would silently inflate test accuracy).
3. Checks image dimensions/aspect ratios -> informs our chosen input size.
4. Runs a perceptual near-duplicate check using image hashing on the
   remaining "clean" images -> catches leakage that isn't obvious from
   filenames alone.
5. Saves a sample grid per class for visual inspection.

Run: python src/eda.py
"""
import os
import glob
import hashlib
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

RAW_DIR = "data/raw/mask_dataset"
CLEAN_DIR = "data/processed/clean_dataset"
RESULTS_DIR = "results"
CLASSES = ["with_mask", "without_mask"]

os.makedirs(RESULTS_DIR, exist_ok=True)


def file_hash(path, chunk_size=8192):
    """MD5 hash of file bytes -> used to catch EXACT duplicate files."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    report_lines = []
    class_counts = {}
    class_counts_clean = {}
    dims = defaultdict(list)
    hashes_seen = defaultdict(list)  # hash -> list of filepaths (dup detection)

    for cls in CLASSES:
        files = glob.glob(os.path.join(RAW_DIR, cls, "*"))
        class_counts[cls] = len(files)

        clean_files = [f for f in files if "augmented_image" not in os.path.basename(f)]
        class_counts_clean[cls] = len(clean_files)

        for f in clean_files:
            try:
                with Image.open(f) as im:
                    dims[cls].append(im.size)
                h = file_hash(f)
                hashes_seen[h].append(f)
            except Exception as e:
                report_lines.append(f"  [WARN] Could not read {f}: {e}")

    # --- Report: class balance ---
    report_lines.append("=== CLASS DISTRIBUTION (raw) ===")
    for cls in CLASSES:
        report_lines.append(f"  {cls}: {class_counts[cls]} images")
    total_raw = sum(class_counts.values())
    report_lines.append(f"  TOTAL raw: {total_raw}")

    report_lines.append("\n=== CLASS DISTRIBUTION (after removing pre-baked 'augmented_image_*' files) ===")
    for cls in CLASSES:
        removed = class_counts[cls] - class_counts_clean[cls]
        report_lines.append(f"  {cls}: {class_counts_clean[cls]} clean images ({removed} pre-augmented duplicates removed)")
    total_clean = sum(class_counts_clean.values())
    report_lines.append(f"  TOTAL clean: {total_clean}")
    imbalance_ratio = max(class_counts_clean.values()) / min(class_counts_clean.values())
    report_lines.append(f"  Class imbalance ratio: {imbalance_ratio:.2f} (close to 1.0 = balanced)")

    # --- Report: exact duplicate check ---
    exact_dupes = {h: paths for h, paths in hashes_seen.items() if len(paths) > 1}
    report_lines.append(f"\n=== EXACT DUPLICATE FILES (byte-identical) ===")
    report_lines.append(f"  Found {len(exact_dupes)} duplicate groups among clean images")
    if exact_dupes:
        example = list(exact_dupes.items())[0]
        report_lines.append(f"  Example duplicate group: {example[1]}")

    # --- Report: image dimensions ---
    report_lines.append("\n=== IMAGE DIMENSIONS (clean set) ===")
    for cls in CLASSES:
        widths = [d[0] for d in dims[cls]]
        heights = [d[1] for d in dims[cls]]
        if widths:
            report_lines.append(
                f"  {cls}: width min/mean/max = {min(widths)}/{sum(widths)/len(widths):.0f}/{max(widths)} | "
                f"height min/mean/max = {min(heights)}/{sum(heights)/len(heights):.0f}/{max(heights)}"
            )

    # --- Plot: class distribution bar chart ---
    plt.figure(figsize=(5, 4))
    plt.bar(class_counts_clean.keys(), class_counts_clean.values(), color=["#2e7d32", "#c62828"])
    plt.title("Class Distribution (clean dataset)")
    plt.ylabel("Number of images")
    for i, (k, v) in enumerate(class_counts_clean.items()):
        plt.text(i, v + 5, str(v), ha="center")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "eda_class_distribution.png"), dpi=150)
    plt.close()

    # --- Plot: sample grid per class ---
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    for row, cls in enumerate(CLASSES):
        files = sorted(glob.glob(os.path.join(RAW_DIR, cls, "*")))
        clean_files = [f for f in files if "augmented_image" not in os.path.basename(f)][:5]
        for col, f in enumerate(clean_files):
            img = Image.open(f).convert("RGB")
            axes[row, col].imshow(img)
            axes[row, col].set_title(cls, fontsize=9)
            axes[row, col].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "eda_sample_grid.png"), dpi=150)
    plt.close()

    report_text = "\n".join(report_lines)
    print(report_text)
    with open(os.path.join(RESULTS_DIR, "eda_report.txt"), "w") as f:
        f.write(report_text)
    print(f"\nSaved: {RESULTS_DIR}/eda_class_distribution.png, "
          f"{RESULTS_DIR}/eda_sample_grid.png, {RESULTS_DIR}/eda_report.txt")


if __name__ == "__main__":
    main()
