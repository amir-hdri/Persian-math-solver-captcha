# Persian Math CAPTCHA Solver

[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C)](https://pytorch.org)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-brightgreen)](https://opencv.org)
[![Accuracy](https://img.shields.io/badge/Validation_Accuracy-97.6%25-success)]()

Deep learning solution for automatically solving **Persian math CAPTCHAs** — specifically the addition captchas used on `barname.utcms.ir`. The system downloads, segments, and classifies individual characters from CAPTCHA images using a lightweight Convolutional Neural Network (CNN), then computes the arithmetic result.

---

## Table of Contents

- [Architecture](#architecture)
- [Model](#model)
  - [Architecture Details](#architecture-details)
  - [Performance](#performance)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
  - [Download CAPTCHAs](#1-download-captchas)
  - [Label Dataset](#2-label-dataset)
  - [Train Model](#3-train-model)
  - [Solve CAPTCHAs](#4-solve-captchas)
  - [Evaluate](#5-evaluate)
- [Model Zoo](#model-zoo)
- [Pipeline](#pipeline)
- [Results](#results)

---

## Architecture

The system consists of three main stages:

```
┌─────────────┐    ┌───────────────┐    ┌──────────────────┐
│  Download   │───▶│  Segmentation │───▶│   Classification  │
│  CAPTCHAs   │    │  (CV based)   │    │   (CNN / Temp.)  │
└─────────────┘    └───────────────┘    └────────┬─────────┘
                                                 │
                                                 ▼
                                        ┌──────────────────┐
                                        │   Computation    │
                                        │  digit1 + digit2 │
                                        └──────────────────┘
```

1. **Download** — Fetches raw CAPTCHA images from the target website via HTTP requests.
2. **Segmentation** — Uses connected-component analysis (OpenCV) to split each CAPTCHA into 3 individual character regions (digit1, operator, digit2).
3. **Classification** — Each character region is normalized to 28×28 grayscale and classified by a CNN (or template matching fallback).
4. **Computation** — Parses the classified characters and computes `digit1 + digit2`.

---

## Model

### Architecture Details

The core classifier is **SimpleCNN** — a lightweight Convolutional Neural Network designed for speed and accuracy on 28×28 grayscale character images.

```
Layer                    Output Shape         Parameters
──────────────────────────────────────────────────────────
Conv2d(1→32, 3×3)       32 × 28 × 28         320
ReLU                    32 × 28 × 28         —
MaxPool2d(2)            32 × 14 × 14         —
Conv2d(32→64, 3×3)      64 × 14 × 14         18,496
ReLU                    64 × 14 × 14         —
MaxPool2d(2)            64 × 7 × 7           —
Flatten                 3,136                —
Linear(3136→128)        128                  401,536
ReLU                    128                  —
Dropout(0.5)            128                  —
Linear(128→10)          10                   1,290
──────────────────────────────────────────────────────────
Total Parameters: ~421,642
Input Size:       28 × 28 × 1 (grayscale)
Output Classes:   10 (0, 1, 2, 3, 4, 5, 6, 7, 8, plus)
```

### Performance

| Metric | Value |
|---|---|
| Validation Accuracy | **97.60%** |
| Character Classification Accuracy | **99.07%** |
| Segmentation Success Rate | **100.00%** |
| End-to-End Solve Rate | **100.00%** |
| Model Size | ~1.69 MB |

Per-class classification accuracy:

| Class | Accuracy |
|---|---|
| `0` | 99.10% |
| `1` | 99.70% |
| `2` | 99.40% |
| `3` | 99.10% |
| `4` | 98.50% |
| `5` | 100.00% |
| `6` | 98.20% |
| `7` | 99.10% |
| `8` | 99.10% |
| `plus` | 98.50% |

### Training Details

- **Framework:** PyTorch 2.0+
- **Loss Function:** CrossEntropyLoss
- **Optimizer:** Adam (lr=0.001)
- **Scheduler:** ReduceLROnPlateau (factor=0.5, patience=4)
- **Batch Size:** 32
- **Epochs:** 50 (with early stopping, patience=10)
- **Data Augmentation:**
  - Random rotation (−14° to +14°)
  - Random scaling (0.88× to 1.12×)
  - Random translation (±2px)
  - Erosion / Dilation
  - Gaussian blur
  - Gaussian noise
- **Class Balancing:** WeightedRandomSampler

---

## Project Structure

```
Persian-math-solver-captcha/
├── src/
│   ├── solver/
│   │   ├── __init__.py              # Package exports
│   │   ├── cnn_solver.py            # Core solver (segmentation + CNN)
│   │   └── experimental_cnn.py      # Alternative 12-class CNN (digits 0-9, +, -)
│   ├── pipeline/
│   │   ├── load_screenshots.py      # Load screenshots from disk
│   │   └── crop_captcha.py          # Crop captcha region from screenshot
│   └── preprocessing/
│       └── preprocess.py            # Grayscale + OTSU + median blur
├── scripts/
│   ├── download_captchas.py         # Download 600 captchas from target website
│   ├── create_dataset.py            # Interactive labeling tool (OpenCV GUI)
│   ├── train_model.py               # Full training pipeline with augmentation
│   ├── solve_captcha.py             # CLI inference: solve a single captcha
│   ├── test_solver.py               # Evaluate segmentation + classification + solve rate
│   ├── show_performance.py          # Generate visual performance report
│   ├── build_templates.py           # Build template images for fallback classifier
│   ├── augment_low_classes.py       # Data augmentation for class balancing
│   └── generate_eight_from_seven.py # Generate class 8 from class 7 via rotation
├── models/
│   ├── Persian_math_solver_captcha.pth   # Trained production model (97.6% val accuracy)
│   ├── captcha_cnn.pth                   # Symlink to production model
│   ├── model_manifest.json               # Model metadata
│   └── templates/                        # Template images for fallback classifier
├── data/
│   ├── captchas/                    # Raw captcha images (600 PNGs)
│   ├── labeled/                     # Labeled character crops (334 per class)
│   ├── raw/                         # Original raw data
│   └── processed/                   # Preprocessed images
├── config.py                        # Global configuration & paths
├── requirements.txt                 # Python dependencies
├── run_pipeline.py                  # Alternative pipeline (screenshot-based)
└── README.md                        # This file
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/amir-hdri/Persian-math-solver-captcha.git
cd Persian-math-solver-captcha

# Create a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Install Playwright browsers (for automation)
playwright install chromium
```

---

## Usage

### 1. Download CAPTCHAs

Fetch CAPTCHA images from the target website:

```bash
python scripts/download_captchas.py
```

Downloads 600 images to `data/raw/captcha_images/`.

### 2. Label Dataset

Run interactive labeling tool to create labeled character crops:

```bash
python scripts/create_dataset.py
```

- Shows each segmented character in an OpenCV window.
- Type label (`0`–`8`, `+`) to assign, or `s`/`n`/`q` to skip/quit.
- Crops saved to `data/labeled/{class_name}/`.

### 3. Train Model

Train the CNN on labeled data:

```bash
python scripts/train_model.py
```

- Splits data 80/20 train/validation (stratified).
- Applies online data augmentation.
- Saves best checkpoint to `models/Persian_math_solver_captcha.pth`.
- Supports Apple MPS, CUDA, and CPU.

### 4. Solve CAPTCHAs

Solve a single CAPTCHA image:

```bash
python scripts/solve_captcha.py data/captchas/captcha_0001.png
```

Output:
```
Expression: 5+3
Answer: 8
Confidences: [0.998, 1.0, 1.0]
```

### 5. Evaluate

Run full evaluation suite:

```bash
python scripts/test_solver.py
```

Generate visual performance report:

```bash
python scripts/show_performance.py
```

---

## Model Zoo

| Model | Classes | Input | Accuracy | File |
|---|---|---|---|---|
| **Persian math solver captcha** (Production) | 10 (0-8, plus) | 28×28 | 97.6% | `models/Persian_math_solver_captcha.pth` |
| PersianDigitCNN (Experimental) | 12 (0-9, +, -) | 32×32 | — | `src/solver/experimental_cnn.py` (architecture only) |

The experimental `PersianDigitCNN` in `experimental_cnn.py` is a deeper architecture with BatchNorm and Dropout2d, targeting 12 classes including subtraction (`-`). It is not yet trained.

---

## Pipeline

An alternative screenshot-based pipeline is available at `run_pipeline.py`:

```
Screenshots → Crop Captcha Region → Preprocess (grayscale + OTSU + median blur)
```

This pipeline uses hard-coded crop coordinates and is separate from the main solver approach.

---

## Results

The model achieves **100% end-to-end solve rate** on the 600-captcha test set:

| Test | Result |
|---|---|
| Total CAPTCHAs | 600 |
| Successful Segmentations | 600 (100%) |
| Character Accuracy | 3,309 / 3,340 (99.07%) |
| Solved (end-to-end) | 600 (100%) |

All 600 CAPTCHAs are solved without any failures. Most predictions have confidence > 0.99.

---

## License

This project is provided for **educational and research purposes only**. Use responsibly and in accordance with the target website's terms of service.

---

Built with [PyTorch](https://pytorch.org), [OpenCV](https://opencv.org), and [NumPy](https://numpy.org).
