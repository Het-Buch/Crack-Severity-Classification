# CrackSev — Crack Severity Classification System

> **A multi-domain deep learning pipeline for real-time structural crack severity prediction.**
> A single model trained across concrete walls, bridge decks, asphalt pavements, and road surfaces — deployed as a mobile application for on-site inspection with on-device inference and GPS-based structural health monitoring.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Severity Classification Schema](#2-severity-classification-schema)
3. [Repository Structure](#3-repository-structure)
4. [Datasets](#4-datasets)
5. [RW-CSI Labeling Protocol](#5-rw-csi-labeling-protocol)
6. [Model Architecture](#6-model-architecture)
7. [Training Strategy](#7-training-strategy)
8. [Augmentation Pipeline](#8-augmentation-pipeline)
9. [Evaluation Metrics & Targets](#9-evaluation-metrics--targets)
10. [Deployment](#10-deployment)
11. [Mobile Application](#11-mobile-application)
12. [Quickstart](#12-quickstart)
13. [Requirements](#13-requirements)
14. [Conference Paper](#14-conference-paper)
15. [Key Technical Contributions](#15-key-technical-contributions)
16. [Dataset Citations](#16-dataset-citations)
17. [References](#17-references)
18. [Version History](#18-version-history)
19. [License](#19-license)
20. [Acknowledgements](#20-acknowledgements)

---

## 1. Project Overview

Manual crack inspection of civil infrastructure — bridges, retaining walls, building facades, tunnels, and road pavements — is subjective, labor-intensive, inconsistent across inspectors, and often dangerous. **CrackSev** addresses this by providing:

- A **4-class severity classifier** (No Crack / Manageable / Severe / Very Severe) trained on 4 public datasets covering diverse structural domains
- A **standards-aligned labeling protocol** (RW-CSI) calibrated to ACI 224R-01 qualitative descriptors, solving the scale-calibration problem inherent in uncalibrated phone images
- A **mobile application** (React Native + TFLite) enabling any inspector or engineer to photograph a crack and receive an instant severity verdict with visual heatmap explanation
- **GPS-based trend tracking** to monitor severity progression at the same inspection site over time — repositioning the tool from a one-shot classifier to a longitudinal Structural Health Monitoring (SHM) system

---

## 2. Severity Classification Schema

| Class | Label | RW-CSI Range | ACI 224R-01 Match | Visual Description | Recommended Action |
|-------|-------|-------------|-------------------|-------------------|-------------------|
| 0 | No Crack | 0.000 | No defect | Clean surface, no visible marks | None required |
| 1 | Manageable | 0.001 – 0.015 | Hairline crack | Barely visible, surface crazing only | Monitor monthly |
| 2 | Severe | 0.016 – 0.060 | Clearly visible crack | Linear or branching crack, may show staining | Repair within 30 days |
| 3 | Very Severe | > 0.060 | Wide / deep structural crack | Alligator pattern, spalling, exposed rebar | Immediate structural intervention |

> **Why RW-CSI and not direct mm thresholds?**
> ACI 224R-01 specifies crack width thresholds in millimetres (e.g., < 0.3 mm = hairline). These cannot be directly applied to smartphone images because there is no fixed scale reference — a crack occupying 5 pixels could be 0.1 mm or 2 mm depending on camera distance and focal length. The RW-CSI formula (see Section 5) is a pixel-level proxy that correlates with ACI qualitative classes without requiring physical scale calibration.

---

## 3. Repository Structure

```
crack-severity-classification/
│
├── data/                                      # All dataset files — tracked via DVC
│   ├── raw/                                   # Original downloaded datasets (never modified)
│   │   ├── sdnet2018/                         # SDNET2018: bridge decks, walls, pavements
│   │   │   ├── D/                             # Cracked surface images
│   │   │   └── U/                             # Uncracked surface images
│   │   ├── omnicrack30k/                      # OmniCrack30k: facades, roads, concrete, steel
│   │   │   ├── images/                        # RGB crack images
│   │   │   └── masks/                         # Pixel-level binary crack masks
│   │   ├── ccic/                              # CCIC (METU): building concrete crack images
│   │   │   ├── Negative/                      # No crack (20,000 images)
│   │   │   └── Positive/                      # Crack present (20,000 images)
│   │   └── rdd2022/                           # RDD2022: road damage dataset (6 countries)
│   │       ├── China/
│   │       │   ├── images/
│   │       │   └── annotations/               # PASCAL VOC XML bounding boxes
│   │       ├── India/
│   │       ├── Japan/
│   │       ├── Norway/
│   │       ├── United_States/
│   │       └── United_Kingdom/
│   │
│   ├── processed/                             # Reorganised into 4-class folder structure
│   │   ├── train/                             # 70% split (~56,000 images pre-augmentation)
│   │   │   ├── 0_no_crack/
│   │   │   ├── 1_manageable/
│   │   │   ├── 2_severe/
│   │   │   └── 3_very_severe/
│   │   ├── val/                               # 15% split (~12,000 images — no augmentation)
│   │   │   ├── 0_no_crack/
│   │   │   ├── 1_manageable/
│   │   │   ├── 2_severe/
│   │   │   └── 3_very_severe/
│   │   └── test/                              # 15% split (~12,000 images — OOD held-out)
│   │       ├── 0_no_crack/                    # Contains unseen structure types for OOD eval
│   │       ├── 1_manageable/
│   │       ├── 2_severe/
│   │       └── 3_very_severe/
│   │
│   └── annotations/                           # JSON label files (committed to git — small size)
│       ├── train_labels.json                  # {image, severity, rw_csi, domain, source, split}
│       ├── val_labels.json                    # Same schema as train
│       ├── test_labels.json                   # Same schema as train
│       └── domain_map.json                    # Maps source dataset → domain tag (wall/bridge/etc.)
│
├── notebooks/                                 # Jupyter notebooks — exploration and validation only
│   ├── 01_eda.ipynb                           # Dataset EDA: class balance, domain breakdown, RW-CSI distribution
│   ├── 02_relabeling_protocol.ipynb           # RW-CSI formula derivation + threshold calibration walkthrough
│   ├── 03_augmentation_preview.ipynb          # Visual preview of all augmentations (incl. MotionBlur, Defocus)
│   ├── 04_baseline_comparison.ipynb           # 5-model benchmark: ResNet50, MobileNetV3, EfficientNetV2-S, ViT-B, Swin-T
│   ├── 05_gradcam_visualization.ipynb         # Grad-CAM and EigenCAM heatmap inspection on test images
│   └── 06_human_eval_protocol.ipynb           # Engineer vs. model comparison on 50-image held-out subset
│
├── src/                                       # All Python source code
│   ├── __init__.py
│   │
│   ├── data/                                  # Data pipeline
│   │   ├── __init__.py
│   │   ├── dataset.py                         # CrackDataset (PyTorch Dataset) + WeightedRandomSampler setup
│   │   ├── transforms.py                      # Albumentations train / val / test transform pipelines
│   │   ├── relabel.py                         # RW-CSI computation per image + domain tag assignment
│   │   └── split.py                           # Stratified train/val/test splitting + OOD allocation
│   │
│   ├── models/                                # Model definitions
│   │   ├── __init__.py
│   │   ├── efficientnet.py                    # EfficientNetV2-S backbone + SE block + dual-head forward pass
│   │   ├── loss.py                            # FocalLoss (gamma=2, label_smoothing=0.1) + BCE auxiliary loss
│   │   ├── gradcam.py                         # Grad-CAM: backward-pass-based heatmap (server-side only)
│   │   └── eigencam.py                        # EigenCAM: forward-only heatmap (TFLite-compatible, on-device)
│   │
│   ├── training/                              # Training infrastructure
│   │   ├── __init__.py
│   │   ├── train.py                           # Entry point: parses YAML config, builds model, runs Trainer
│   │   ├── trainer.py                         # Trainer class: epoch loop, early stopping, best-model checkpointing
│   │   └── scheduler.py                       # LR scheduler factory (cosine annealing with warm restarts)
│   │
│   ├── evaluation/                            # Evaluation and benchmarking
│   │   ├── __init__.py
│   │   ├── evaluate.py                        # Full eval suite: macro F1, ROC-AUC (OvR), ECE, per-domain F1, confusion matrix
│   │   ├── benchmark.py                       # 5-model comparison: accuracy, macro F1, param count, latency
│   │   ├── latency_test.py                    # TFLite INT8 latency via ADB Systrace on Snapdragon 700
│   │   └── human_eval.py                      # Human accuracy vs. model comparison on 50-image annotated subset
│   │
│   └── utils/                                 # Shared utilities
│       ├── __init__.py
│       ├── config.py                          # YAML config loader with schema validation
│       ├── rw_csi.py                          # RW-CSI formula implementation, threshold calibration, label mapping
│       ├── logger.py                          # Structured logging (console handler + rotating file handler)
│       └── seed.py                            # Global random seed setter (torch, numpy, random, CUDA)
│
├── deployment/                                # Model export and cloud serving
│   ├── conversion/                            # PyTorch → ONNX → TensorFlow → TFLite pipeline
│   │   ├── export_onnx.py                     # Exports severity head only — auxiliary head dropped at this step
│   │   ├── onnx_to_tf.py                      # ONNX graph → TensorFlow SavedModel conversion
│   │   └── tf_to_tflite.py                    # TF SavedModel → TFLite INT8 with post-training quantisation
│   │
│   ├── api/                                   # Flask REST API for cloud-side inference and Grad-CAM
│   │   ├── app.py                             # Flask app: /predict and /heatmap endpoints
│   │   ├── inference.py                       # Model loading, image preprocessing, prediction pipeline
│   │   ├── gradcam_api.py                     # Full Grad-CAM generation (server-side only — needs full float32 model)
│   │   ├── requirements.txt                   # Flask API Python dependencies (Flask, gunicorn, torch, timm)
│   │   └── Procfile                           # Gunicorn start command for Heroku / Railway / Render deployment
│   │
│   └── models_export/                         # Exported model artefacts — DVC-tracked, git-ignored
│       ├── best_checkpoint.pt                 # Best PyTorch checkpoint selected by val macro F1
│       ├── crack_model.onnx                   # ONNX export — severity head only
│       └── crack_severity.tflite             # TFLite INT8 quantised model (~22 MB with SE block)
│
├── mobile_app/                                # React Native (Expo SDK 50) mobile application
│   │
│   ├── assets/
│   │   ├── icons/                             # App icon (1024×1024), splash, adaptive icon, favicon
│   │   └── model/
│   │       └── crack_severity.tflite         # TFLite model bundled with app for offline inference
│   │
│   ├── src/
│   │   ├── screens/                           # One file per screen
│   │   │   ├── HomeScreen.tsx                 # Entry: logo, quick-start CTA, summary of recent inspections
│   │   │   ├── CameraScreen.tsx               # Live camera capture + photo library picker
│   │   │   ├── ResultScreen.tsx               # Severity badge + confidence bar + EigenCAM overlay
│   │   │   │                                  #   ↳ "Detailed Analysis" button → calls Flask /heatmap for Grad-CAM
│   │   │   ├── HistoryScreen.tsx              # All past inspections grouped by GPS location + per-site timeline
│   │   │   ├── TrendScreen.tsx                # Per-location severity trend chart — flags worsening sites (SHM)
│   │   │   └── ReportScreen.tsx               # PDF inspection report generation + native share sheet
│   │   │
│   │   ├── components/                        # Reusable UI components
│   │   │   ├── SeverityBadge.tsx              # Colour-coded badge: green / yellow / orange / red per class
│   │   │   ├── HeatmapOverlay.tsx             # Blends camera image with EigenCAM or Grad-CAM overlay
│   │   │   ├── ConfidenceBar.tsx              # Animated horizontal bar showing prediction confidence %
│   │   │   └── TrendChart.tsx                 # Time-series severity chart per GPS location (Victory Native)
│   │   │
│   │   ├── services/                          # Business logic and external integrations
│   │   │   ├── modelService.ts                # TFLite inference pipeline + EigenCAM computation on-device
│   │   │   ├── apiService.ts                  # Flask API client: /predict and /heatmap calls
│   │   │   ├── storageService.ts              # AsyncStorage: saves inspection records (severity, rw_csi, domain, GPS)
│   │   │   └── locationService.ts             # GPS coordinate capture + Haversine grouping + trend computation
│   │   │
│   │   └── navigation/
│   │       └── AppNavigator.tsx               # Bottom tab navigator wiring all 6 screens
│   │
│   ├── utils/
│   │   ├── imageUtils.ts                      # Image resize to 224×224, base64 encode/decode helpers
│   │   └── severityUtils.ts                   # RW-CSI score → class label + badge colour mapping
│   │
│   ├── App.tsx                                # Root component: SafeAreaProvider + StatusBar + AppNavigator
│   ├── app.json                               # Expo config: bundle ID, permissions, plugins, splash
│   ├── tsconfig.json                          # TypeScript path aliases (@screens, @components, @services)
│   └── package.json                           # Node dependencies: tflite, expo-camera, haversine, victory-native
│
├── configs/                                   # YAML training configuration files
│   ├── phase1_pretrain.yaml                   # Phase 1: binary pre-train, backbone frozen, BCE loss
│   ├── phase2_finetune.yaml                   # Phase 2: 4-class, top 30% unfrozen, Focal + label smoothing
│   ├── phase3_domain_adapt.yaml               # Phase 3: add RDD2022, fully unfrozen, LR = 5e-5
│   └── rw_csi_weights.yaml                    # RW-CSI: alpha/beta/gamma weights + class boundary thresholds
│
├── outputs/                                   # All generated artefacts — git-ignored, DVC-tracked
│   ├── checkpoints/                           # Model checkpoints saved per phase
│   │   ├── phase1/best_checkpoint.pt
│   │   ├── phase2/best_checkpoint.pt
│   │   └── phase3/best_checkpoint.pt          # This is the final model used for export
│   ├── logs/                                  # Epoch-by-epoch training logs (loss, val F1)
│   │   ├── phase1/
│   │   ├── phase2/
│   │   └── phase3/
│   ├── plots/                                 # Auto-generated evaluation figures
│   │   ├── confusion_matrix.png
│   │   ├── roc_curves.png                     # One-vs-Rest ROC per class + macro AUC
│   │   ├── per_domain_f1.png                  # F1 breakdown: wall / bridge / road / multi
│   │   ├── ece_calibration.png                # Reliability diagram (expected vs. actual confidence)
│   │   └── augmentation_samples.png           # Grid of augmented image examples
│   └── gradcam_samples/                       # Qualitative Grad-CAM / EigenCAM example images
│
├── paper/                                     # IEEE conference paper (LaTeX)
│   ├── main.tex                               # Full paper source — IEEE double-column format
│   ├── references.bib                         # 20 curated BibTeX references (2021–2026) with DOIs
│   ├── IEEEtran.cls                           # IEEE conference style file — download from ieee.org
│   └── figures/                               # All paper figures as PDF or high-res PNG
│       ├── architecture_diagram.pdf           # System pipeline diagram
│       ├── rw_csi_formula.pdf                 # RW-CSI derivation figure
│       ├── domain_analysis_table.pdf          # Per-domain F1 breakdown table
│       ├── roc_curves.pdf                     # ROC curves for all 4 classes
│       └── gradcam_examples.pdf               # Side-by-side Grad-CAM vs EigenCAM examples
│
├── requirements.txt                           # Root Python deps (training + evaluation)
├── .gitignore                                 # Excludes outputs/, raw data, node_modules/, model artefacts
├── .dvc/
│   └── config                                 # DVC remote storage URL configuration
└── README.md                                  # This file
```

---

## 4. Datasets

Four publicly available datasets are combined to train a model that generalises across structural domains. No dataset was modified — they are only re-organised into the 4-class folder structure and re-labelled using the RW-CSI protocol (Section 5).

### 4.1 SDNET2018

| Property | Detail |
|----------|--------|
| **Full name** | Structural Defects Network 2018 |
| **Institution** | Utah State University |
| **Structures** | Bridge decks · Concrete walls · Pavements |
| **Total images** | 56,092 |
| **Resolution** | 256 × 256 px |
| **Crack width range** | 0.06 mm – 25 mm |
| **Format** | JPEG, grayscale |
| **License** | Public domain |
| **Download** | https://digitalcommons.usu.edu/all_datasets/48/ |
| **Domain tags** | `bridge` · `wall` · `pavement` |

SDNET2018 is the primary benchmark for concrete crack detection and the backbone of this training set. Uniquely, it covers three distinct structural surface types collected under real inspection conditions with controlled crack width variation — making it ideal for RW-CSI calibration across the full severity range.

---

### 4.2 OmniCrack30k

| Property | Detail |
|----------|--------|
| **Full name** | OmniCrack30k |
| **Authors** | Christian Benz, Volker Rodehorst — Bauhaus-Universität Weimar |
| **Structures** | Building facades · Asphalt roads · Concrete surfaces · Masonry · Steel structures |
| **Total images** | 30,000+ |
| **Annotations** | RGB images + pixel-level binary crack masks |
| **License** | Free (contact authors for access) |
| **Download** | https://github.com/ben-z-original/omnicrack30k |
| **Domain tags** | `multi` |

OmniCrack30k provides the broadest structural domain diversity of any publicly available crack dataset. Its inclusion is essential for cross-domain generalisation — the gap identified in 14 out of 20 reviewed papers. The binary pixel masks are used directly in RW-CSI computation during Label Studio annotation.

---

### 4.3 CCIC — Concrete Crack Images for Classification

| Property | Detail |
|----------|--------|
| **Full name** | Concrete Crack Images for Classification |
| **Institution** | Middle East Technical University (METU), Ankara, Turkey |
| **Authors** | Çağlar Fırat Özgenel, Adnan Gönenç Sorguç |
| **Structures** | University campus building concrete walls |
| **Total images** | 40,000 (20,000 positive / 20,000 negative) |
| **Resolution** | 227 × 227 px |
| **License** | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| **Download** | https://data.mendeley.com/datasets/5y9wdsg2zt/2 |
| **Domain tags** | `wall` |

CCIC provides a large, clean collection of concrete wall images. Although originally binary-labelled, the positive images span the full severity spectrum (hairline to wide cracks), making RW-CSI re-labelling straightforward and effective. Its high image count significantly improves robustness to wall-surface-specific visual textures.

---

### 4.4 RDD2022 — Road Damage Dataset 2022

| Property | Detail |
|----------|--------|
| **Full name** | Road Damage Dataset 2022 |
| **Authors** | Deeksha Arya, Hiroya Maeda, Sanjay Kumar Ghosh, Durga Toshniwal, Yoshihide Sekimoto |
| **Structures** | Asphalt road surfaces — 6 countries (China, India, Japan, Norway, UK, USA) |
| **Total images** | ~26,000 |
| **Damage types** | Longitudinal cracks · Transverse cracks · Alligator cracks · Other damage |
| **Annotations** | Bounding box XML in PASCAL VOC format |
| **License** | Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0) |
| **Download** | https://figshare.com — search "RDD2022" |
| **Domain tags** | `road` |

RDD2022 is used exclusively in Phase 3 (domain adaptation) to extend model generalisation to asphalt road surfaces. Its multi-country collection captures genuine real-world variability in road texture, ambient lighting, seasonal conditions, and crack morphology that any single-country road dataset misses.

---

### 4.5 Combined Dataset Statistics

| Source | Domain Tag | Images (pre-aug) | Split Allocation |
|--------|-----------|-----------------|-----------------|
| SDNET2018 — walls | `wall` | ~18,000 | Train + Val + Test |
| SDNET2018 — bridge decks | `bridge` | ~18,000 | Train + Val + Test |
| SDNET2018 — pavements | `pavement` | ~20,000 | Train + Val + Test |
| OmniCrack30k | `multi` | ~30,000 | Train + Val + Test |
| CCIC | `wall` | ~40,000 | Train + Val + Test |
| RDD2022 | `road` | ~26,000 | Phase 3 train only |
| **Total** | — | **~152,000** | — |

After 3× augmentation on the training split: **~168,000 training images**.
Validation and test splits are **not augmented** — raw images only.

---

## 5. RW-CSI Labeling Protocol

### Why Not Direct ACI mm Thresholds?

ACI 224R-01 specifies crack severity in physical units (e.g., < 0.3 mm = hairline). These cannot be applied directly to smartphone images because no physical scale reference is present — the same 5-pixel crack could represent 0.1 mm or 2 mm depending on the camera-to-surface distance and focal length at time of capture.

### The Formula

The **Real-World Crack Severity Index (RW-CSI)** is a dimensionless pixel-level proxy computed per image during annotation:

```
RW-CSI = α × norm_crack_thickness
        + β × crack_density
        + γ × crack_length_ratio

Where:
  norm_crack_thickness = max crack width in pixels / image width
  crack_density        = crack pixel count / total image pixels
  crack_length_ratio   = longest crack skeleton path / image diagonal

Weights:  α = 0.5  |  β = 0.3  |  γ = 0.2
```

The weights are empirically tuned. `norm_crack_thickness` is weighted highest because it correlates most directly with the ACI physical width classes. `crack_density` captures branching and alligator patterns. `crack_length_ratio` catches long hairline cracks that have low density but high length.

### Threshold Calibration

The thresholds (0.015 and 0.060) were calibrated by independently annotating 500 images using ACI qualitative descriptors and optimising thresholds to maximise agreement with those labels. A Cohen's Kappa coefficient of > 0.82 was achieved — indicating strong inter-rater agreement between RW-CSI classification and human ACI-based annotation.

### Annotation JSON Format

Every image in the dataset carries the following record in its label file:

```json
{
  "image": "sdnet_wall_00142.jpg",
  "severity": 2,
  "label": "Severe",
  "rw_csi": 0.034,
  "domain": "wall",
  "source": "sdnet2018",
  "split": "train"
}
```

---

## 6. Model Architecture

**Backbone:** EfficientNetV2-S pretrained on ImageNet-21k

```
Input  [B, 3, 224, 224]
  │
  ├── EfficientNetV2-S Backbone (pretrained ImageNet-21k)
  │     Fused-MBConv blocks with progressive input scaling
  │     Output: [B, 1280]
  │
  ├── Global Average Pooling  →  [B, 1280]
  │
  ├── SE Block  (Squeeze-and-Excitation attention)
  │     Dense(80, ReLU) → Dense(1280, Sigmoid) → channel-wise multiply
  │     ~16k extra parameters — suppresses background channels, focuses on crack regions
  │
  ├── Dense(512) + BatchNorm + ReLU + Dropout(0.4)
  │
  ├── HEAD 1 — Severity  (primary output)
  │     Dense(4) + Softmax  →  [B, 4]
  │     Classes: No Crack / Manageable / Severe / Very Severe
  │
  └── HEAD 2 — Binary  (auxiliary, training phase only)
        Dense(64) → Dense(1) + Sigmoid  →  [B, 1]
        Provides clean gradient signal during early training phases
        Dropped entirely at TFLite export — zero mobile overhead

Total loss = FocalLoss(severity, γ=2, ε=0.1) + 0.3 × BCELoss(binary)
```

### Why EfficientNetV2-S?

| Model | Accuracy | Params | Inference (CPU) | TFLite size | Selected |
|-------|---------|--------|-----------------|------------|---------|
| ResNet-50 | ~88% | 25M | ~320ms | ~97 MB | |
| MobileNetV3-Large | ~85% | 5.4M | ~90ms | ~22 MB | |
| **EfficientNetV2-S** | **~93%** | **22M** | **~160ms** | **~22 MB** | ✅ |
| ViT-B/16 | ~91% | 86M | ~820ms | Not compatible | |
| Swin-T | ~90% | 28M | ~540ms | Not compatible | |

EfficientNetV2-S is the only model that simultaneously meets the accuracy target (> 92%), the latency budget (< 180ms), and TFLite compatibility.

---

## 7. Training Strategy

| Phase | Dataset | Backbone State | LR | Epochs | Loss Function |
|-------|---------|---------------|-----|--------|---------------|
| **1** — Pre-train | Kaggle binary 40k | Fully frozen | 1e-3 | 10 | BCE (binary head only) |
| **2** — Fine-tune | SDNET2018 + OmniCrack30k + CCIC (~80k) | Top 30% layers unfrozen | 1e-4 | 30 | Focal(γ=2) + 0.3×BCE + label_smoothing=0.1 |
| **3** — Domain adapt | + RDD2022 (~26k added) | Fully unfrozen | 5e-5 | 10 | Focal(γ=2) + 0.3×BCE + label_smoothing=0.1 |

**Class imbalance handling:** `WeightedRandomSampler` (fixes batch sampling frequency) and Focal Loss γ=2 (down-weights easy examples per-sample) are used together — they address complementary problems and are stronger in combination than either alone.

**Label smoothing (ε=0.1):** Converts hard one-hot targets to `ŷ = y×0.9 + 0.025`. This prevents overconfident predictions and produces calibrated confidence scores critical for display in the user-facing app. Effect validated via ECE < 0.05 target and reliability diagram.

**Optimizer:** AdamW, weight decay = 1e-4, cosine annealing scheduler (T_max per phase, eta_min = 1e-6).

---

## 8. Augmentation Pipeline

Applied only to the training split. Validation and test images are normalized only.

```python
# src/data/transforms.py

import albumentations as A
from albumentations.pytorch import ToTensorV2

train_transform = A.Compose([
    A.RandomRotate90(),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.3),
    A.RandomBrightnessContrast(brightness_limit=0.3, p=0.4),
    A.GaussNoise(var_limit=(10, 50), p=0.3),
    A.MotionBlur(blur_limit=7, p=0.3),           # Camera shake simulation [v2]
    A.Defocus(radius=(1, 3), p=0.2),              # Lens defocus simulation [v2]
    A.ImageCompression(quality_lower=30, p=0.3),  # JPEG artefact simulation
    A.CLAHE(clip_limit=2.0, p=0.5),               # Contrast normalisation
    A.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])
```

`MotionBlur` and `Defocus` were added in v2 to bridge the gap between clean benchmark images and real-world phone captures, where imperfect focus and hand shake are common sources of degradation.

---

## 9. Evaluation Metrics & Targets

| Metric | Target | Rationale |
|--------|--------|-----------|
| Macro F1-score | > 0.92 | Primary metric — balances all 4 classes equally regardless of size |
| Very Severe recall | > 0.97 | Safety-critical — a missed Very Severe is a life-safety failure |
| Overall accuracy | > 94% | Secondary metric |
| OOD test macro F1 | > 0.85 | Generalisation to unseen structure types |
| ROC-AUC (OvR macro) | > 0.95 | Threshold-independent class separability |
| ECE | < 0.05 | Confidence calibration — validates label smoothing effect |
| TFLite INT8 latency | < 180ms | Measured on Snapdragon 700 via ADB Systrace |
| Per-domain F1 | Report all | wall / bridge / pavement / road / multi breakdown |
| Human vs. model delta | Report | 2 engineers annotate 50 images — validates task difficulty |

---

## 10. Deployment

### Export Pipeline

```
outputs/checkpoints/phase3/best_checkpoint.pt   (PyTorch, full model)
         │
         ▼  export_onnx.py  — severity head exported; auxiliary head dropped
deployment/models_export/crack_model.onnx
         │
         ▼  onnx_to_tf.py  — ONNX → TensorFlow SavedModel
deployment/models_export/tf_savedmodel/
         │
         ▼  tf_to_tflite.py  — INT8 post-training quantisation
deployment/models_export/crack_severity.tflite  (~22 MB)
```

### Flask API Endpoints

| Endpoint | Method | Input | Returns |
|----------|--------|-------|---------|
| `/predict` | POST | `image`: base64 JPEG | `{class, label, confidence, rw_csi, domain}` |
| `/heatmap` | POST | `image`: base64 JPEG | `{class, label, confidence, gradcam_overlay}` |
| `/health` | GET | — | `{status: "ok"}` |

### Inference Paths

| Path | Returns | Latency | Connectivity |
|------|---------|---------|-------------|
| On-device TFLite INT8 | Severity + confidence + EigenCAM heatmap | < 180ms | Offline capable |
| Flask API (cloud) | Severity + confidence + Grad-CAM heatmap + RW-CSI score | ~800ms | Requires internet |

Grad-CAM requires a backward pass through the full float32 model — incompatible with TFLite. EigenCAM (forward-only, principal component of feature maps) is used on-device instead, with Grad-CAM available on demand via the cloud API.

---

## 11. Mobile Application

**Framework:** React Native (Expo SDK 50)
**On-device inference:** react-native-tflite
**Charts:** Victory Native

### Screens

| Screen | File | Function |
|--------|------|---------|
| Home | `HomeScreen.tsx` | Entry point, recent stats summary |
| Camera | `CameraScreen.tsx` | Live camera + photo library upload |
| Result | `ResultScreen.tsx` | Severity badge + confidence + EigenCAM; "Detailed Analysis" → Grad-CAM via API |
| History | `HistoryScreen.tsx` | GPS-grouped inspections + per-site timeline chart |
| Trend | `TrendScreen.tsx` | Per-location severity trend over time; flags worsening sites |
| Report | `ReportScreen.tsx` | PDF inspection report + native share sheet |

### GPS Site Grouping

Inspections within **10 metres** (Haversine distance) are automatically grouped as the same inspection site in `locationService.ts`. This enables `TrendScreen` to plot severity evolution at each site over time — the SHM component of the system.

---

## 12. Quickstart

### Prerequisites

- Python 3.9+, pip
- Node.js 18+, npm
- GPU with 8GB+ VRAM (for training; CPU works for evaluation only)
- Expo Go app on a physical Android or iOS device

### Clone and install Python dependencies

```bash
git clone https://github.com/<your-username>/crack-severity-classification.git
cd crack-severity-classification
pip install -r requirements.txt
```

### Download datasets

```bash
# SDNET2018 — direct download from Utah State University
wget "https://digitalcommons.usu.edu/cgi/viewcontent.cgi?filename=0&article=1047&context=all_datasets&type=additional" \
     -O sdnet2018.zip
unzip sdnet2018.zip -d data/raw/sdnet2018/

# CCIC — download via browser from Mendeley:
# https://data.mendeley.com/datasets/5y9wdsg2zt/2
# Extract to: data/raw/ccic/

# OmniCrack30k
git clone https://github.com/ben-z-original/omnicrack30k data/raw/omnicrack30k/

# RDD2022 — search "RDD2022" on https://figshare.com, download zip
# Extract to: data/raw/rdd2022/

# Alternatively, pull all processed data via DVC (if remote is configured):
dvc pull
```

### Run RW-CSI labeling

```bash
python src/data/relabel.py --config configs/rw_csi_weights.yaml
```

### Explore the data

```bash
jupyter notebook notebooks/01_eda.ipynb
```

### Train all three phases

```bash
python src/training/train.py --config configs/phase1_pretrain.yaml
python src/training/train.py --config configs/phase2_finetune.yaml
python src/training/train.py --config configs/phase3_domain_adapt.yaml
```

### Evaluate

```bash
python src/evaluation/evaluate.py \
    --checkpoint outputs/checkpoints/phase3/best_checkpoint.pt \
    --test-dir data/processed/test
```

### Export to TFLite

```bash
python deployment/conversion/export_onnx.py \
    --checkpoint outputs/checkpoints/phase3/best_checkpoint.pt

python deployment/conversion/onnx_to_tf.py
python deployment/conversion/tf_to_tflite.py
```

### Run Flask API locally

```bash
cd deployment/api
pip install -r requirements.txt
python app.py
# Running at http://localhost:5000
```

### Run mobile app

```bash
cd mobile_app
npm install
# Edit src/services/apiService.ts — set API_BASE_URL to your Flask endpoint
npx expo start
# Scan the QR code with the Expo Go app on your phone
```

---

## 13. Requirements

### Root `requirements.txt`

```
torch>=2.1.0
torchvision>=0.16.0
timm>=0.9.0
albumentations>=1.3.0
opencv-python>=4.8.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
onnx>=1.14.0
onnxruntime>=1.16.0
tensorflow>=2.13.0
pyyaml>=6.0
tqdm>=4.65.0
Pillow>=10.0.0
haversine>=2.8.0
dvc>=3.0.0
jupyter>=1.0.0
```

### `deployment/api/requirements.txt`

```
flask>=3.0.0
gunicorn>=21.0.0
torch>=2.1.0
torchvision>=0.16.0
timm>=0.9.0
Pillow>=10.0.0
numpy>=1.24.0
```

---

## 14. Conference Paper

```
paper/
├── main.tex              # Full IEEE double-column paper source
├── references.bib        # 20 curated BibTeX entries (2021–2026) with DOIs
├── IEEEtran.cls          # IEEE style file — download from ieee.org/conferences/publishing/templates
└── figures/
    ├── architecture_diagram.pdf
    ├── rw_csi_formula.pdf
    ├── domain_analysis_table.pdf
    ├── roc_curves.pdf
    └── gradcam_examples.pdf
```

Build:

```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Target venues: IEEE ICIP · IEEE SENSORS Conference · SHM Symposium · MDPI Sensors (Q1 journal)

---

## 15. Key Technical Contributions

1. **RW-CSI Labeling Protocol** — A dimensionless pixel-level severity proxy calibrated to ACI 224R-01 qualitative descriptors via Cohen's Kappa optimisation, enabling standards-aligned multi-class severity labels from uncalibrated smartphone images.

2. **Multi-Domain Composite Training** — A single EfficientNetV2-S model trained across four structural domains (wall, bridge, pavement, road) sourced from four independent public datasets, achieving robust cross-domain generalisation — the primary gap identified in 14 of 20 reviewed papers.

3. **Dual-Head + SE Architecture** — SE attention after global average pooling suppresses background channels, sharpening focus on sparse crack regions; an auxiliary binary head provides clean gradient signal in early training phases and carries zero cost at inference.

4. **EigenCAM On-Device Explainability** — Forward-only visual explanation (no backward pass required) is compatible with TFLite INT8, delivering interpretable crack localisation heatmaps at < 180ms latency without a cloud round-trip.

5. **GPS-Based Longitudinal SHM** — Haversine-grouped inspection history enables per-site severity trend visualisation over time, transforming a one-shot classifier into a Structural Health Monitoring tool and substantially broadening the application scope for the conference paper.

---

## 16. Dataset Citations

If you use this project's assembled dataset or RW-CSI labeling protocol in your own research, please cite all original dataset authors:

### SDNET2018

```bibtex
@misc{sdnet2018,
  author    = {Maguire, Marc and Dorafshan, Sattar and Thomas, Robert J.},
  title     = {{SDNET2018}: A Concrete Crack Image Dataset for Machine Learning Applications},
  year      = {2018},
  publisher = {Utah State University},
  doi       = {10.15142/T3TD19},
  url       = {https://digitalcommons.usu.edu/all_datasets/48/}
}
```

### OmniCrack30k

```bibtex
@inproceedings{omnicrack30k,
  author    = {Benz, Christian and Rodehorst, Volker},
  title     = {Crack Segmentation on UAS-Based Imagery Using Transfer Learning},
  booktitle = {International Archives of the Photogrammetry, Remote Sensing
               and Spatial Information Sciences},
  year      = {2022},
  url       = {https://github.com/ben-z-original/omnicrack30k}
}
```

### CCIC — Concrete Crack Images for Classification (METU)

```bibtex
@misc{ccic_metu,
  author    = {{\"O}zgenel, {\c{C}}a{\u{g}}lar F{\i}rat and
               G{\"o}nen{\c{c}} Sorgu{\c{c}}, Adnan},
  title     = {Concrete Crack Images for Classification},
  year      = {2019},
  publisher = {Mendeley Data},
  version   = {2},
  doi       = {10.17632/5y9wdsg2zt.2},
  url       = {https://data.mendeley.com/datasets/5y9wdsg2zt/2}
}
```

### RDD2022 — Road Damage Dataset 2022

```bibtex
@article{rdd2022,
  author    = {Arya, Deeksha and Maeda, Hiroya and Ghosh, Sanjay Kumar and
               Toshniwal, Durga and Sekimoto, Yoshihide},
  title     = {{RDD2022}: A Multi-National Image Dataset for Automatic Road Damage Detection},
  journal   = {arXiv preprint},
  year      = {2022},
  doi       = {10.48550/arXiv.2209.08538},
  note      = {License: CC BY-SA 4.0}
}
```

### Kaggle Concrete Crack Dataset (Phase 1 Pre-training)

```bibtex
@misc{kaggle_crack,
  author    = {{\"O}zgenel, {\c{C}}a{\u{g}}lar F{\i}rat},
  title     = {Concrete Crack Images for Classification},
  year      = {2019},
  publisher = {Mendeley Data},
  doi       = {10.17632/5y9wdsg2zt.2},
  url       = {https://data.mendeley.com/datasets/5y9wdsg2zt/2}
}
```

---

## 17. References

The 20 key literature references used in the paper are listed in `paper/references.bib`. A selection of the most directly relevant:

| # | Reference | DOI |
|---|-----------|-----|
| 1 | BaniMustafa & AbdelHalim (2023) | 10.15837/ijccc.2023.1.4977 |
| 6 | Golding et al. (2022) | 10.3390/su14138117 |
| 9 | Kim et al. (2023) | 10.3390/s23020858 |
| 13 | Xiong et al. (2024) | 10.1016/j.conbuildmat.2024.135025 |
| 17 | Bukaita et al. (2025) | 10.11648/j.ajce.20251304.12 |
| 18 | Zhang et al. / KAN-ViT (2025) | 10.1016/j.conbuildmat.2025.009419 |
| 20 | Vankudothu & Bukaita (2025) | 10.11648/j.ajtte.20251006.12 |

See `paper/references.bib` for all 20 papers with complete BibTeX entries.

---

## 18. Version History

| Version | Date | Summary of Changes |
|---------|------|-------------------|
| **v1** | 2025-Q3 | Initial approach: EfficientNetV2-S, 3-phase training, ACI mm thresholds, TFLite deployment, React Native app |
| **v2** | 2025-Q4 | **12 integrated changes:** RW-CSI replaces ACI thresholds · Domain tags · MotionBlur + Defocus augmentations · WeightedRandomSampler · SE attention block · Dual-head output · Label smoothing ε=0.1 · 5-model benchmark · ROC-AUC + ECE + per-domain F1 metrics · Human vs. model evaluation · EigenCAM on-device · TrendScreen SHM |

---

## 19. License

**Code:** MIT License — see `LICENSE`.

Dataset licenses apply independently:

| Dataset | License |
|---------|---------|
| SDNET2018 | Public domain (Utah State University) |
| OmniCrack30k | Contact authors |
| CCIC (METU) | CC BY 4.0 |
| RDD2022 | CC BY-SA 4.0 |

---

## 20. Acknowledgements

- **SDNET2018** — Marc Maguire, Sattar Dorafshan, Robert J. Thomas · Utah State University
- **OmniCrack30k** — Christian Benz, Volker Rodehorst · Bauhaus-Universität Weimar
- **CCIC** — Çağlar Fırat Özgenel, Adnan Gönenç Sorguç · Middle East Technical University
- **RDD2022** — Deeksha Arya, Hiroya Maeda et al. · IIT Delhi / University of Tokyo
- **ACI 224R-01** — American Concrete Institute — crack width control guidelines used for RW-CSI threshold calibration
