# Lightweight CNN-Based Face Mask Detection

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://ai-face-mask-detector.streamlit.app/)

**[Launch the live Face Mask Detection app](https://ai-face-mask-detector.streamlit.app/)** — upload a photo or capture a camera snapshot directly in your browser. The cloud app uses the Custom CNN; continuous webcam detection is available locally.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)

A computer vision project that detects faces and classifies them as **With Mask** or **Without Mask** using a lightweight convolutional neural network (CNN). It supports real-time webcam inference on a local computer, photo uploads and camera snapshots through a Streamlit interface, and an experimental Flask REST API.

The custom CNN uses depthwise-separable convolutions to reduce model size and computational cost. The recorded evaluation achieved **98.40% classification accuracy on 125 test images**, with only **45,730 model parameters**. A retrained ImageNet-pretrained MobileNetV2 comparison achieved **99.20%** on the same 125-image test split.

## Highlights

| Metric | Recorded result |
|---|---:|
| Custom CNN test accuracy | **98.40%** |
| Correct predictions (Custom CNN) | 123 / 125 |
| MobileNetV2 test accuracy | **99.20%** (124 / 125) |
| Automated tests | 7 passed (local Windows run) |
| Macro F1-score | 98.40% |
| ROC-AUC | 1.000 |
| Custom CNN parameters | 45,730 |
| Keras model size | 692.4 KB |
| Quantized TensorFlow Lite model size | 71.2 KB |

These are recorded dataset-level results, not a measurement of end-to-end webcam accuracy. Model sizes use the existing benchmark report's units (1024-byte KB).

## Features

- Real-time face mask detection using a local webcam, with bounding boxes, confidence scores and FPS display.
- Browser-based photo upload (JPG, JPEG, PNG) and single-frame camera capture.
- Improved Haar Cascade detection settings and padded face crops to include more of the mask area.
- Five-frame probability smoothing for a single detected face and an uncertain state below 65% confidence in live mode.
- Lightweight custom CNN implemented with TensorFlow/Keras.
- Quantized TensorFlow Lite model for resource-efficient inference.
- Confusion matrix, ROC curve, training history and misclassification analysis.
- Grad-CAM visualizations for model interpretability.
- ImageNet-pretrained MobileNetV2 transfer-learning comparison, Flask API and automated tests.

## System architecture

```mermaid
flowchart TD
    A[Webcam / Uploaded photo / Camera snapshot] --> B[OpenCV face detection]
    B --> C[Padded face region]
    C --> D[RGB conversion and resize to 128 x 128]
    D --> E[Normalize pixel values to 0–1]
    E --> F[Lightweight CNN]
    F --> G{Inference mode}
    G -->|Live webcam| H[Single-face smoothing and confidence threshold]
    G -->|Photo or snapshot| I[Direct classification]
    H --> J[Mask / No mask / Uncertain]
    I --> K[Mask / No mask]
    J --> L[Bounding box and confidence]
    K --> L
```

### CNN architecture

| Layer / stage | Output shape |
|---|---|
| RGB input | 128 × 128 × 3 |
| Initial convolution | 64 × 64 × 16 |
| Depthwise-separable block 1 | 64 × 64 × 32 |
| Depthwise-separable block 2 | 32 × 32 × 64 |
| Depthwise-separable block 3 | 32 × 32 × 64 |
| Depthwise-separable block 4 | 16 × 16 × 128 |
| Depthwise-separable block 5 | 16 × 16 × 128 |
| Global average pooling | 128 |
| Dropout + dense + dropout | 64 |
| Softmax output | 2 classes |

Depthwise convolution extracts spatial features independently from each channel, while pointwise convolution combines channels. Global average pooling reduces the number of parameters required by the classifier. Batch normalization, ReLU6 and dropout support training and regularization.

## Technology stack

| Technology | Purpose |
|---|---|
| Python | Application and training code |
| TensorFlow / Keras | CNN development and inference |
| OpenCV | Face detection, webcam capture and annotations |
| NumPy | Image and probability operations |
| Streamlit | Interactive browser interface |
| Flask | Experimental REST API |
| TensorFlow Lite | Lightweight model inference |
| scikit-learn | Evaluation metrics |
| Matplotlib / Seaborn | Performance visualizations |
| pytest | Automated testing |

## Dataset and training

Dataset source: [Prajna Bhandary's observations repository](https://github.com/prajnasb/observations), using the two mask classes in `experiements/data`.

The recorded split contains 820 images after excluding files named `augmented_image_*`. Splitting is stratified by class, with training-only augmentation to reduce the risk of leakage. Independent duplicate and provenance auditing would be needed to establish that all test images are genuinely unseen by the saved checkpoint.

| Class | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| With mask | 288 | 61 | 63 | 412 |
| Without mask | 285 | 61 | 62 | 408 |
| **Total** | **573** | **122** | **125** | **820** |

Training configuration: Adam optimizer, sparse categorical cross-entropy, batch size 32, initial learning rate 0.001, maximum 30 epochs, early stopping and learning-rate reduction. Training augmentation includes horizontal flips, rotation, brightness/contrast changes and random crops.

## Model evaluation

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| With mask | 96.92% | 100.00% | 98.44% | 63 |
| Without mask | 100.00% | 96.77% | 98.36% | 62 |

### Confusion matrix and ROC curve

| Confusion matrix | ROC curve |
|---|---|
| ![Custom CNN confusion matrix](results/confusion_matrix_custom.png) | ![Custom CNN ROC curve](results/roc_curve_custom.png) |

The model correctly classified 63 masked images and 60 unmasked images. Two unmasked images were incorrectly classified as masked.

### Training curves

![Training and validation curves](results/training_curves_custom.png)

### Model interpretability

Grad-CAM highlights image regions that influence a prediction. The repository includes a script for generating these visual explanations.

Face-image galleries are excluded from the public package; use the Grad-CAM script locally to generate visualizations.

### Model optimization and baseline

| Model | Parameters | Model size | Recorded test accuracy |
|---|---:|---:|---:|
| Custom CNN (Keras) | 45,730 | 692.4 KB | 98.40% |
| Custom CNN (quantized TFLite) | — | 71.2 KB | Not re-evaluated on the current split |
| MobileNetV2 (retrained) | 2,340,098 | 10,370 KB (approx.) | 99.20% |

The quantized checkpoint is approximately 9.7× smaller than the Keras checkpoint. Earlier single-core CPU benchmarks recorded classifier inference latency of 56.666 ms for Keras and 0.529 ms for TFLite; these are hardware-specific historical measurements and exclude the complete webcam pipeline. MobileNetV2 was retrained using downloaded ImageNet weights and a frozen feature extractor. The previous checkpoint achieved 50.40%; the retrained checkpoint achieved 99.20%, with 124 correct classifications and one masked image classified as unmasked. The best validation-loss checkpoint was epoch 8 (100% validation accuracy); early stopping occurred at epoch 14. The historical MobileNetV2 latency in the benchmark JSON predates retraining and has not been remeasured. The custom CNN remains the model used by the Streamlit app and local webcam; MobileNetV2 is a separately evaluated comparison.

### MobileNetV2 evaluation

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| With mask | 100.00% | 98.41% | 99.20% | 63 |
| Without mask | 98.41% | 100.00% | 99.20% | 62 |

| Confusion matrix | ROC curve |
|---|---|
| ![MobileNetV2 confusion matrix](results/confusion_matrix_mobilenet.png) | ![MobileNetV2 ROC curve](results/roc_curve_mobilenet.png) |

![MobileNetV2 training curves](results/training_curves_mobilenet.png)

Raw evaluation artifacts: [Custom CNN metrics](results/test_metrics_custom.json), [MobileNetV2 metrics](results/test_metrics_mobilenet.json), [benchmark results](results/benchmark_results.json).

## Getting started

Clone this repository with `git clone https://github.com/Harshita366/face-mask-detection-cnn.git` and open a terminal in its root directory. Python 3.11 is the version used for the local Windows setup.

### 1. Install dependencies

**Windows (Command Prompt)**

```bat
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS** (dependency availability may vary by platform)

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Ensure model files are available

For inference, no training dataset is required. Place the supplied trained checkpoints at:

```text
models/custom_cnn_best.keras
models/custom_cnn_quant.tflite
models/mobilenetv2_best.keras  # for comparison/evaluation
```

If checkpoints are not included in the repository, obtain them from the project maintainer or regenerate them using the training instructions below.

### 3. Run the Streamlit web application

```bash
streamlit run app/streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501). Upload a photo or capture a camera snapshot, and view the detected faces, class labels and confidence scores. Camera capture in this interface is a still image, not continuous video.

### 4. Run continuous live webcam detection

```bash
python inference/webcam_detector.py --backend keras
```

For the lightweight TensorFlow Lite backend:

```bash
python inference/webcam_detector.py --backend tflite
```

A physical camera and desktop display are required. Press `q` in the camera window to quit.

| Display | Meaning |
|---|---|
| Green bounding box | With mask |
| Red bounding box | Without mask |
| Yellow bounding box (live mode) | Uncertain prediction |
| No face detected | No face region found in the current frame |

### 5. Experimental REST API

```bash
python app/flask_app.py
```

The API runs on port 5000. Endpoints: `GET /health` and `POST /predict` (multipart image field named `image`).

```bash
curl -X POST -F "image=@photo.jpg" http://localhost:5000/predict
```

The Flask implementation retains the original preprocessing/detection pipeline and has not been verified for parity with the improved webcam and Streamlit paths.

## Reproduce training and evaluation

Download the source dataset ZIP from the linked dataset repository. Copy images into `data/raw/mask_dataset/with_mask/` and `data/raw/mask_dataset/without_mask/`. Use a fresh processed-data directory when rebuilding the split to avoid stale files from earlier runs.

```bash
python src/eda.py
python src/make_split.py
python src/train.py --model custom
python src/evaluate.py --model custom
python src/convert_tflite.py
python src/gradcam.py
python src/benchmark.py
```

To reproduce the MobileNetV2 comparison separately, run `python src/train.py --model mobilenet` and `python src/evaluate.py --model mobilenet`. Verify that pretrained ImageNet weights actually load before interpreting the resulting accuracy. Training may overwrite existing checkpoints; back up models and metrics before running it.

Run automated tests:

```bash
python -m pytest tests/ -v
```

The latest local Windows test run reported 7 passed, 1 TensorFlow Lite interpreter deprecation warning (6.72 seconds). These tests do not establish live-camera accuracy or independently validate the MobileNetV2 checkpoint; its separate evaluation is reported above.

## Project structure

```text
face-mask-detector/
├── app/             # Streamlit interface and Flask API
├── configs/         # Model and training configuration
├── inference/       # Webcam inference and face utilities
├── models/          # Trained checkpoints (if distributed)
├── results/         # Evaluation metrics and plots
├── src/             # Dataset, CNN, training, evaluation and optimization
├── tests/           # Automated tests
├── requirements.txt
├── LICENSE
└── README.md
```

## Limitations and future work

- Haar Cascade can miss partially covered faces, unusual poses or poorly lit images. A more robust DNN face detector is a future improvement.
- Test-set classification accuracy does not establish live-camera accuracy. Representative testing with different mask styles, lighting, distances and subjects remains necessary.
- Five-frame smoothing reduces fluctuations but cannot correct consistently wrong predictions.
- The current model distinguishes two classes; incorrectly worn masks are not a separate trained class.
- Continuous browser-based webcam inference is a future addition; local webcam inference and browser snapshots are already supported. A cloud-specific dependency file is included in `app/requirements.txt`.
- MobileNetV2 has been retrained and evaluated on the recorded split; independent real-world testing and dataset duplicate auditing remain necessary.

This is an educational computer vision project, not a certified safety or medical monitoring system.

## Acknowledgements and license

Dataset credit: [Prajna Bhandary / observations](https://github.com/prajnasb/observations). Built using TensorFlow, Keras, OpenCV and Streamlit.

The project includes an [MIT license file](LICENSE). Complete the copyright-holder details before public release and verify the redistribution terms for datasets, model weights and sample images separately.
