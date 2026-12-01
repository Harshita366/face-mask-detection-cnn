# Notebooks

This project deliberately does its exploration and production work as
scripts in `src/` rather than notebooks (see `.gitignore`/`README.md`
folder structure rationale: notebooks are for exploration, scripts are
what actually run training/evaluation/inference in a reproducible way).

If you prefer working interactively, you can freely turn any of the
following into a notebook for your own exploration:
- `src/eda.py` -> `01_eda.ipynb`
- `src/data_loader.py` (the `if __name__ == "__main__"` smoke test) -> `02_preprocessing_experiments.ipynb`
- `src/train.py` + `src/evaluate.py` -> `03_model_experiments.ipynb`
- `src/gradcam.py` -> `04_evaluation_gradcam.ipynb`
