# SA Banknote Recognition System
### Image Processing & Computer Vision — COMP Project

A robust four-stage image processing pipeline that classifies South African banknotes
(R10, R20, R50, R100, R200 — old & new series, both sides) with invariance to
**rotation**, **scale**, and **side orientation**.

---

## Table of Contents
1. [Project Structure](#project-structure)
2. [Requirements](#requirements)
3. [Installation](#installation)
4. [How to Run](#how-to-run)
5. [Dataset Structure](#dataset-structure)
6. [Pipeline Stages](#pipeline-stages)
7. [Outputs](#outputs)
8. [Extending the System](#extending-the-system)

---

## Project Structure

```
banknote_recognition/
├── main.py                    # Entry point / CLI
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── src/
│   ├── preprocessing.py       # Stage 1 – Enhancement
│   ├── segmentation.py        # Stage 2 – Segmentation
│   ├── feature_extraction.py  # Stage 3 – Features
│   ├── classification.py      # Stage 4 – Classification
│   └── augmentation.py        # Training data augmentation
├── data/
│   └── samples/               # Put your banknote images here
├── models/                    # Saved trained models (.pkl)
└── outputs/                   # All generated figures & results
```

---

## Requirements

- Python 3.9 or higher
- pip

Python packages (see `requirements.txt`):
- opencv-python-headless
- scikit-image
- scikit-learn
- numpy, matplotlib, scipy, Pillow, joblib

---

## Installation

```bash
# 1. Clone or unzip the project
cd banknote_recognition

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## How to Run

### Option A — Full Demo (no dataset required)
Generates synthetic SA banknotes, runs all pipeline stages, trains all classifiers,
and saves comparison figures to `outputs/`.

```bash
python main.py --demo
```

### Option B — Classify a Single Image
```bash
python main.py --image path/to/your/banknote.jpg
```
If no trained model exists, the system falls back to a colour-prior heuristic.

### Option C — Train on Your Own Dataset
Organise your images into labelled sub-directories (see Dataset Structure below),
then run:

> **Note:** This process may take approximately 20 minutes.
```bash
python main.py --train data/samples/ --output outputs/
```

### Optional flags
| Flag | Description |
|------|-------------|
| `--output DIR` | Change output directory (default: `outputs/`) |
| `--demo` | Run synthetic demo |
| `--image FILE` | Classify one image |
| `--train DIR` | Train on labelled directory |

---

## Dataset Structure

If supplying your own images, organise them as:

```
data/samples/
├── R10/
│   ├── img001.jpg
│   └── img002.jpg
├── R20/
├── R50/
├── R100/
...
└── R200/
```

Label format: bare denomination (`R10`, `R20`, `R50`, `R100`, `R200`).
Each sub-directory name becomes the class label used during training and inference.

---

## Pipeline Stages

### Stage 1 — Preprocessing & Enhancement
| Method | Description |
|--------|-------------|
| Histogram Equalisation | Global contrast boost |
| **CLAHE** ✓ (default) | Adaptive, noise-safe contrast enhancement |
| Bilateral Filter | Edge-preserving noise removal |
| Unsharp Masking | Sharpens micro-print and serial numbers |
| Gamma Correction | Brightness adjustment for dark/bright images |
| NLM Denoising | Strong noise suppression |

### Stage 2 — Segmentation
| Method | Strength |
|--------|----------|
| Otsu Threshold | Fast, good for uniform backgrounds |
| Adaptive Threshold | Handles uneven lighting |
| GrabCut | High-quality foreground extraction |
| Watershed | Separates touching regions |
| **Canny + Contour** ✓ (default) | Robust edge-based note boundary |

### Stage 3 — Feature Extraction
| Feature | Dimensions | Invariance |
|---------|-----------|-----------|
| HOG | ~3,780 | Illumination |
| LBP | 64 | Rotation (uniform) |
| ORB (pooled) | 64 | Rotation + Scale |
| Colour Histogram (HSV) | 96 | Illumination |
| Gabor Bank | 48 | Texture orientation |
| DCT Coefficients | 128 | Scale |

Default: HOG + LBP + Colour Histogram + Gabor concatenated and L2-normalised.

### Stage 4 — Classification
| Classifier | Notes |
|------------|-------|
| **SVM (RBF)** ✓ | Best overall; handles high-dim features |
| k-NN (k=5) | Simple; interpretable |
| Random Forest | Ensemble; handles noise well |
| Template Matching | Baseline; rotation-sensitive |
| Colour Prior | Zero-shot heuristic; no training needed |

---

## Outputs

After `--demo` or `--train`, the `outputs/` folder will contain:

| File | Contents |
|------|----------|
| `preprocessing_comparison.png` | 6-panel enhancement comparison |
| `segmentation_comparison.png` | 6-panel segmentation comparison |
| `feature_comparison.png` | 5-panel feature visualisation |
| `accuracy_comparison.png` | Bar chart of classifier accuracies |
| `results_summary.json` | Per-image inference results |
| `models/best_model.pkl` | Saved best classifier |

---

## Extending the System

- **Add new denominations**: add to `DENOMINATIONS` list in `classification.py`
  and add a colour range to `COLOUR_PRIOR`.
- **Add a classifier**: insert a new sklearn-compatible `Pipeline` into
  `BanknoteClassifier._build_models()`.
- **Add a feature extractor**: add a method to `BanknoteFeatureExtractor`
  and include it in `extract_combined()`.
- **Use a CNN**: replace `extract_combined()` with a MobileNetV2 embedding
  from `torchvision` or `tensorflow.keras.applications`.

---

## Authors
COMP Image Processing Group Project — South African Banknote Recognition

## References
- Dalal & Triggs (2005). *Histograms of Oriented Gradients for Human Detection*.
- Ojala et al. (2002). *Multiresolution gray-scale and rotation invariant texture classification with LBP*.
- Rublee et al. (2011). *ORB: An efficient alternative to SIFT or SURF*.
- Rother et al. (2004). *GrabCut: Interactive foreground extraction using iterated graph cuts*.
- OpenCV Documentation — https://docs.opencv.org
- scikit-image Documentation — https://scikit-image.org
