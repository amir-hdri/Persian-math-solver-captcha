# Persian Math CAPTCHA Solver

> **A Deep Learning Solution for Persian Math CAPTCHA Recognition**

[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![Accuracy](https://img.shields.io/badge/Validation-97.6%25-success)]()
[![GitHub Repo](https://img.shields.io/badge/GitHub-Persian--math--solver--captcha-181717?logo=github)](https://github.com/amir-hdri/Persian-math-solver-captcha)

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
  - [System Pipeline](#system-pipeline)
  - [Segmentation Engine](#segmentation-engine)
  - [CNN Architecture](#cnn-architecture)
  - [Training Configuration](#training-configuration)
- [Performance](#performance)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Guide](#usage-guide)
- [Project Structure](#project-structure)
- [Model Zoo](#model-zoo)
- [Results](#results)

---

## Overview

An end-to-end system for automatically solving **Persian math CAPTCHAs** — specifically the addition CAPTCHAs used on `barname.utcms.ir`. The system downloads, segments, and classifies Persian/Arabic digit characters from CAPTCHA images using a custom lightweight CNN, then computes the arithmetic result.

**Problem:** Persian CAPTCHAs present simple addition (e.g. `۵ + ۳`) using Persian digits that differ in shape from standard Arabic numerals. Traditional OCR fails due to noise, rotation, and connected components.

**Solution:** A 3-stage vision pipeline combining classical computer vision segmentation with deep learning classification.

---

## Architecture

### System Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                          SYSTEM OVERVIEW                            │
│                                                                     │
│   ┌──────────┐   ┌──────────────┐   ┌──────────────┐   ┌────────┐ │
│   │ Download │   │ Segmentation │   │              │   │  Math  │ │
│   │ CAPTCHAs │──▶│ (CV-based)   │──▶│   CNN Class  │──▶│ Logic  │ │
│   │ (HTTP)   │   │ Connected    │   │   ifier      │   │ d1+d2  │ │
│   └──────────┘   │ Components   │   │              │   └────────┘ │
│                  └──────────────┘   └──────────────┘              │
│                          │                   │                     │
│                          ▼                   ▼                     │
│                   ┌─────────────────────────────────────┐         │
│                   │      Character Pipeline (x3)         │         │
│                   │                                      │         │
│                   │   Raw ROI → OTSU → Bounding Rect     │         │
│                   │   → Pad to Square → Resize 28×28     │         │
│                   └─────────────────────────────────────┘         │
└─────────────────────────────────────────────────────────────────────┘
```

### Segmentation Engine

The segmentation module uses **connected-component analysis** to isolate individual characters:

```
┌──────────────────┐     ┌─────────────┐     ┌─────────────────┐
│   Input Image    │     │   Binary    │     │  Connected      │
│  (Grayscale)     │────▶│  (OTSU)     │────▶│  Components     │
│  200×32 px       │     │  Inverted   │     │  Analysis       │
└──────────────────┘     └─────────────┘     └────────┬────────┘
                                                       │
                                                       ▼
                                              ┌─────────────────┐
                                              │  Filter by:      │
                                              │  • Area ≥ 100    │
                                              │  • Height ≥ 10   │
                                              │  • Width ≥ 5     │
                                              │  • Aspect ≤ 4.0  │
                                              │  • Keep top 3    │
                                              └────────┬────────┘
                                                       │
                                                       ▼
                                              ┌─────────────────┐
                                              │  Sort Left→Right│
                                              │  3 Characters   │
                                              │  [d1][+ ][d2]   │
                                              └─────────────────┘
```

### CNN Architecture

The **SimpleCNN** is a lightweight convolutional neural network optimized for 28×28 grayscale character recognition — balancing inference speed with classification accuracy (~421K parameters).

```
┌────────────────────────────────────────────────────────────────────────┐
│                      MODEL ARCHITECTURE                                │
│                                                                        │
│   INPUT: 28×28×1 (Grayscale)                                          │
│                                                                        │
│   ┌─────────────────────────────────────────────────────────────┐     │
│   │  Feature Extractor                                           │     │
│   │                                                              │     │
│   │  Conv2d(1→32, 3×3, pad=1)   ██████████████████████████      │     │
│   │  │  ReLU                    ██████████████████████████      │     │
│   │  │  MaxPool2d(2)            ████████████████                 │     │
│   │  │                             14×14×32                     │     │
│   │  │                                                          │     │
│   │  Conv2d(32→64, 3×3, pad=1)  ██████████████████████████      │     │
│   │  │  ReLU                    ██████████████████████████      │     │
│   │  │  MaxPool2d(2)            ████████████████                 │     │
│   │  │                             7×7×64                       │     │
│   │  └────────────────────────────────────────────────────      │     │
│   └─────────────────────────────────────────────────────────────┘     │
│                              │                                         │
│                              ▼                                         │
│   ┌─────────────────────────────────────────────────────────────┐     │
│   │  Classifier Head                                            │     │
│   │                                                              │     │
│   │  Flatten (3136)                    ██████████████████████    │     │
│   │  Linear(3136→128)                  ██████████████████████    │     │
│   │  │  ReLU                          ██████████████████████    │     │
│   │  │  Dropout(0.5)                  ░░░░░░░░░░                │     │
│   │  Linear(128→10)                   ██████                     │     │
│   │                                                              │     │
│   │  OUTPUT: 10 classes (0-8, plus)                             │     │
│   └─────────────────────────────────────────────────────────────┘     │
└────────────────────────────────────────────────────────────────────────┘
```

#### Layer-by-Layer Breakdown

| Layer | Type | Input | Output | Kernel | Params | Activation |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | Conv2D | 1×28×28 | 32×28×28 | 3×3 | 320 | ReLU |
| 2 | MaxPool2D | 32×28×28 | 32×14×14 | 2×2 | 0 | — |
| 3 | Conv2D | 32×14×14 | 64×14×14 | 3×3 | 18,496 | ReLU |
| 4 | MaxPool2D | 64×14×14 | 64×7×7 | 2×2 | 0 | — |
| 5 | Flatten | 64×7×7 | 3,136 | — | 0 | — |
| 6 | Linear | 3,136 | 128 | — | 401,536 | ReLU |
| 7 | Dropout | 128 | 128 | — | 0 | — (p=0.5) |
| 8 | Linear | 128 | 10 | — | 1,290 | Softmax |

**Total Parameters:** `421,642`  ·  **Model Size:** `~1.69 MB`  ·  **Inference:** <1ms per character (MPS/CUDA)

#### Mathematical Formulation

For input $x \in \mathbb{R}^{1 \times 28 \times 28}$:

$$f_1 = \max(0, W_1 * x + b_1) \quad \text{(Conv1 + ReLU)}$$
$$f_2 = \text{pool}(f_1) \quad \text{(MaxPool1)}$$
$$f_3 = \max(0, W_2 * f_2 + b_2) \quad \text{(Conv2 + ReLU)}$$
$$f_4 = \text{pool}(f_3) \quad \text{(MaxPool2)}$$
$$f_5 = \text{flatten}(f_4)$$
$$f_6 = \max(0, W_3 f_5 + b_3) \quad \text{(FC1 + ReLU)}$$
$$f_7 = \text{dropout}(f_6) \quad \text{(Dropout)}$$
$$y = \text{softmax}(W_4 f_7 + b_4) \quad \text{(FC2 + Softmax)}$$

$$\hat{c} = \arg\max_i y_i \quad \text{Predicted class}$$

Where $*$ denotes convolution, $\text{pool}$ is 2×2 max pooling, and $y \in \mathbb{R}^{10}$ are class probabilities.

### Training Configuration

| Hyperparameter | Value |
|:---|---:|
| Framework | PyTorch 2.0+ |
| Loss Function | CrossEntropyLoss |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Scheduler | ReduceLROnPlateau (factor=0.5, patience=4) |
| Batch Size | 32 |
| Max Epochs | 50 |
| Early Stopping Patience | 10 |
| Train/Validation Split | 80/20 (stratified) |
| Class Balancing | WeightedRandomSampler |

#### Data Augmentation

```
┌────────────────────────────────────────────┐
│          AUGMENTATION PIPELINE              │
│                                            │
│   Original (28×28)                         │
│       │                                    │
│       ▼                                    │
│   Random Rotation (±14°)    ────  75%      │
│   Random Scale (0.88×–1.12×)               │
│   Random Translation (±2px)                │
│       │                                    │
│       ▼                                    │
│   Erosion / Dilation (rand)  ────  35%     │
│       │                                    │
│       ▼                                    │
│   Gaussian Blur (σ=0.2–0.9)  ────  35%     │
│       │                                    │
│       ▼                                    │
│   Gaussian Noise (σ=2–8)     ────  40%     │
│       │                                    │
│       ▼                                    │
│   Augmented (28×28)                        │
└────────────────────────────────────────────┘
```

---

## Performance

### Overall Metrics

| Metric | Value | Chart |
|:---|---:|:---:|
| Validation Accuracy | **97.60%** | `███████████████████████░` |
| Character Accuracy | **99.07%** | `███████████████████████░` |
| Segmentation Success | **100.00%** | `████████████████████████` |
| End-to-End Solve Rate | **100.00%** | `████████████████████████` |
| Inference Time (CPU) | ~2ms/char | — |
| Inference Time (MPS) | <1ms/char | — |

### Per-Class Breakdown

| Class | Samples | Correct | Accuracy | Bar |
|:---:|:---:|:---:|:---:|:---|
| `0` | 334 | 331 | 99.10% | `███████████████████████░` |
| `1` | 334 | 333 | **99.70%** | `████████████████████████` |
| `2` | 334 | 332 | 99.40% | `███████████████████████░` |
| `3` | 334 | 331 | 99.10% | `███████████████████████░` |
| `4` | 334 | 329 | 98.50% | `██████████████████████░░` |
| `5` | 334 | 334 | **100.00%** | `████████████████████████` |
| `6` | 334 | 328 | 98.20% | `██████████████████████░░` |
| `7` | 334 | 331 | 99.10% | `███████████████████████░` |
| `8` | 334 | 331 | 99.10% | `███████████████████████░` |
| `plus` | 334 | 329 | 98.50% | `██████████████████████░░` |

**Note:** Class `5` achieves perfect 100% accuracy. The lowest performing classes (`4`, `6`, `plus`) still exceed 98%.

### Confusion Matrix

```
        ┌─────────────────────────────────────────────┐
        │  PREDICTED                                   │
        │  0    1    2    3    4    5    6    7    8  +│
        ├─────────────────────────────────────────────┤
   ─ 0  │331    0    0    1    0    0    0    0    2  0│
   T 1  │  0  333    0    1    0    0    0    0    0  0│
   R 2  │  0    0  332    0    0    0    0    2    0  0│
   U 3  │  0    0    0  331    0    0    1    1    1  0│
   E 4  │  1    0    0    0  329    0    3    1    0  0│
     5  │  0    0    0    0    0  334    0    0    0  0│
     6  │  0    0    0    0    1    0  328    0    1  4│
     7  │  0    0    0    0    0    0    1  331    2  0│
     8  │  1    0    0    0    0    0    1    1  331  0│
   +   │  0    0    0    0    0    0    4    1    0 329│
        └─────────────────────────────────────────────┘
```

---

## Installation

```bash
# Clone
git clone https://github.com/amir-hdri/Persian-math-solver-captcha.git
cd Persian-math-solver-captcha

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Install Playwright (for optional browser automation)
playwright install chromium
```

---

## Quick Start

Solve a CAPTCHA in one command:

```bash
python scripts/solve_captcha.py data/captchas/captcha_0001.png
```

**Output:**
```
Expression: 5+3
Answer: 8
Confidences: [0.998, 1.0, 1.0]
```

---

## Usage Guide

### 1. Download CAPTCHAs
```bash
python scripts/download_captchas.py
```
Downloads 600 CAPTCHA images from `barname.utcms.ir` to `data/raw/captcha_images/`.

### 2. Label Dataset (Interactive)
```bash
python scripts/create_dataset.py
```
Interactive OpenCV labeling tool — shows each segmented character and asks for label (`0`–`8`, `+`). Crops are saved to `data/labeled/{class}/`.

### 3. Train Model
```bash
python scripts/train_model.py
```
- Stratified 80/20 train/validation split
- Online data augmentation
- Automatic class balancing via WeightedRandomSampler
- Saves best checkpoint to `models/Persian_math_solver_captcha.pth`

### 4. Evaluate
```bash
python scripts/test_solver.py
python scripts/show_performance.py
```

---

## Project Structure

```
Persian-math-solver-captcha/
│
├── src/                            # Core source code
│   ├── solver/                     #  ← Main solver package
│   │   ├── __init__.py             #     Package exports
│   │   ├── cnn_solver.py           #     Segmentation + CNN + Solver
│   │   └── experimental_cnn.py     #     Alternative 12-class CNN
│   ├── pipeline/                   # Alternative screenshot pipeline
│   │   ├── load_screenshots.py
│   │   └── crop_captcha.py
│   └── preprocessing/
│       └── preprocess.py
│
├── scripts/                        # CLI tools
│   ├── download_captchas.py        # Download CAPTCHAs from web
│   ├── create_dataset.py           # Interactive labeling tool
│   ├── train_model.py              # Training pipeline
│   ├── solve_captcha.py            # Single inference
│   ├── test_solver.py              # Performance evaluation
│   ├── show_performance.py         # Visual report generation
│   ├── build_templates.py          # Template classifier builder
│   ├── augment_low_classes.py      # Data augmentation
│   └── generate_eight_from_seven.py# Synthetic data generation
│
├── models/                         # Trained models
│   ├── Persian_math_solver_captcha.pth   # Production model ★
│   ├── captcha_cnn.pth                   # Symlink
│   ├── model_manifest.json               # Model metadata
│   └── templates/                        # Template fallback images
│
├── data/                           # Dataset
│   ├── captchas/                   # 600 raw CAPTCHA images
│   ├── labeled/                    # 3,340 labeled character crops
│   ├── raw/                        # Original downloads
│   └── processed/                  # Preprocessed images
│
├── config.py                       # Paths & hyperparameters
├── requirements.txt                # Dependencies
├── run_pipeline.py                 # Screenshot pipeline entry
└── README.md                       # ← You are here
```

---

## Model Zoo

| Model | Architecture | Input | Classes | Accuracy | Size |
|:---|:---|:---:|:---:|:---:|:---:|
| **Persian math solver captcha** | SimpleCNN (2 Conv + 2 FC) | 28×28 | 10 | **97.6%** | 1.69 MB |
| PersianDigitCNN (Exp.) | Enhanced (BN + Dropout2d) | 32×32 | 12 | — | — |

The experimental `PersianDigitCNN` targets 12 classes (0–9, `+`, `-`) with BatchNorm and Dropout2d for improved generalization. It is **untrained** and provided as an architecture reference.

---

## Results

On a test set of 600 CAPTCHA images from `barname.utcms.ir`:

```
┌───────────────────────┬──────────┬──────────┬──────────┐
│        Metric         │  Total   │ Success  │   Rate   │
├───────────────────────┼──────────┼──────────┼──────────┤
│ Segmentation          │    600   │    600   │ 100.00%  │
│ Character Classification│  3,340  │  3,309   │  99.07%  │
│ End-to-End Solve      │    600   │    600   │ 100.00%  │
└───────────────────────┴──────────┴──────────┴──────────┘
```

**Sample Predictions** (15 randomized captchas):

```
captcha_0115.png: "5+0" = 5  |  conf: [5:0.998, plus:1.000, 0:1.000]
captcha_0026.png: "3+0" = 3  |  conf: [3:1.000, plus:1.000, 0:1.000]
captcha_0282.png: "5+0" = 5  |  conf: [5:0.993, plus:1.000, 0:1.000]
captcha_0251.png: "5+2" = 7  |  conf: [5:0.994, plus:1.000, 2:1.000]
captcha_0143.png: "5+1" = 6  |  conf: [5:0.995, plus:1.000, 1:1.000]
captcha_0105.png: "5+4" = 9  |  conf: [5:0.997, plus:1.000, 4:1.000]
captcha_0090.png: "5+2" = 7  |  conf: [5:0.994, plus:1.000, 2:1.000]
captcha_0433.png: "5+1" = 6  |  conf: [5:0.992, plus:1.000, 1:1.000]
captcha_0033.png: "4+0" = 4  |  conf: [4:1.000, plus:1.000, 0:1.000]
captcha_0096.png: "2+0" = 2  |  conf: [2:1.000, plus:1.000, 0:1.000]
captcha_0239.png: "5+4" = 9  |  conf: [5:0.999, plus:1.000, 4:0.999]
```

---

## License

This project is provided for **educational and research purposes only**. Use responsibly and in accordance with applicable terms of service.

---

<div align="center">
  <sub>Built with PyTorch, OpenCV, and NumPy</sub>
  <br>
  <sub>© 2026 — Released under MIT License</sub>
</div>
