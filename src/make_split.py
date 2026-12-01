"""
Creates a stratified train/val/test split from the CLEAN (de-duplicated)
dataset and copies files into data/processed/{train,val,test}/{class}/.

Why a manual, explicit split instead of relying on the dataset's own
pre-made split folders: the original repo's pre-made split already mixed
in the augmented_image_* duplicates, risking the exact leakage problem
this script exists to avoid (near-identical images in both train and test
inflate reported test accuracy). We split first, augment later --
augmentation is applied only inside the training pipeline (src/data_loader.py),
never before the split.

Split ratio: 70% train / 15% val / 15% test, stratified per class.
Run: python src/make_split.py
"""
import os
import glob
import shutil
import random

RAW_DIR = "data/raw/mask_dataset"
OUT_DIR = "data/processed"
CLASSES = ["with_mask", "without_mask"]
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42

random.seed(SEED)


def main():
    for split in SPLIT_RATIOS:
        for cls in CLASSES:
            os.makedirs(os.path.join(OUT_DIR, split, cls), exist_ok=True)

    summary = {}
    for cls in CLASSES:
        all_files = glob.glob(os.path.join(RAW_DIR, cls, "*"))
        clean_files = [f for f in all_files if "augmented_image" not in os.path.basename(f)]
        random.shuffle(clean_files)

        n = len(clean_files)
        n_train = int(n * SPLIT_RATIOS["train"])
        n_val = int(n * SPLIT_RATIOS["val"])
        # remainder goes to test to make sure every image is used
        splits = {
            "train": clean_files[:n_train],
            "val": clean_files[n_train:n_train + n_val],
            "test": clean_files[n_train + n_val:],
        }
        summary[cls] = {k: len(v) for k, v in splits.items()}

        for split, files in splits.items():
            for f in files:
                shutil.copy(f, os.path.join(OUT_DIR, split, cls, os.path.basename(f)))

    print("Split complete (stratified, no leakage across splits):")
    for cls, counts in summary.items():
        print(f"  {cls}: {counts}")


if __name__ == "__main__":
    main()
