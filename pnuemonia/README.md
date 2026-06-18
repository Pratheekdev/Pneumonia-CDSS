# 🩺 Multi-Modal Explainable CDSS for Pneumonia

A research-grade **Clinical Decision Support System** that integrates thoracic X-rays with patient clinical telemetry to predict pneumonia severity using a Late-Fusion Neural Network and Grad-CAM++ explainability.

---

## 🏗️ Architecture Overview

```
X-Ray Image ──► [ ResNet-50 CNN ] ──► Visual Features (2048-D)
                                             │
                                   [ Concatenation Layer ]  ──► [ Classifier ] ──► Severity (Mild/Moderate/Severe)
                                             │
Clinical Data ──► [ MLP ]         ──► Clinical Features (32-D)

                  Grad-CAM++ ──► Heatmap Overlay (Explainability)
```

## 📁 Project Structure

```
pnuemonia/
├── app.py                         # Streamlit clinical UI
├── requirements.txt
├── src/
│   ├── data/
│   │   ├── dataset.py             # Multimodal PyTorch Dataset
│   │   └── synthetics.py         # Synthetic clinical data generator
│   ├── models/
│   │   ├── cnn.py                 # ResNet-50 visual feature extractor
│   │   ├── mlp.py                 # Clinical MLP encoder
│   │   └── fusion.py             # Late-Fusion network + classifier
│   ├── explainability/
│   │   └── gradcam.py            # Grad-CAM++ via Captum
│   ├── train.py                  # Training loop (AdamW, CrossEntropy, LR Scheduler)
│   └── evaluate.py               # Accuracy, Precision, Recall, F1 per class
├── data/
│   └── (X-ray images go here + auto-generated CSVs)
└── checkpoints/
    └── best_model.pth            # Saved on best validation accuracy
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
# Activate the virtual environment first
.\venv\Scripts\activate     # Windows

pip install -r requirements.txt
```

### 2. Generate Synthetic Clinical Data
```bash
python -m src.data.synthetics --num_samples 1000 --output data/clinical_data.csv
```

### 3. Train on Dummy Data (no real X-rays needed for pipeline testing)
```bash
python -m src.train --dummy --epochs 5 --batch_size 16
```

### 4. Train on Real Data (Chest X-Ray Dataset from Kaggle)
Download from: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

```bash
python -m src.train --train_csv data/train_clinical.csv \
                    --val_csv data/val_clinical.csv \
                    --img_dir data/images/ \
                    --epochs 20
```

### 5. Launch the Clinical Interface
```bash
streamlit run app.py
```

---

## 🔬 Key Technical Innovations

| Feature | Implementation |
|---|---|
| **Visual Feature Extraction** | ResNet-50 (pretrained ImageNet), head removed |
| **Clinical Data Path** | 3-layer MLP with BatchNorm + Dropout |
| **Fusion Strategy** | Late-Fusion via concatenation (2048 + 32 = 2080-D) |
| **Output** | 3-class severity: **Mild** / **Moderate** / **Severe** |
| **Explainability** | Grad-CAM++ via `captum.attr.LayerGradCam` |
| **Augmentation** | `albumentations`: Flip, Brightness/Contrast, Normalize |
| **Optimizer** | AdamW with ReduceLROnPlateau scheduler |

## 📊 Clinical Features & Baselines

| Parameter | Normal Range | Mild (Target) | Moderate | Severe |
|---|---|---|---|---|
| **SpO₂** | 95–100% | 94–96% | 90–94% | < 90% |
| **Temperature** | 36.5–37.5 °C | 37.2–38.2 °C | 38.0–39.5 °C | > 39.0 °C |
| **Leukocyte Count** | 4000–11000 | 9000–12000 | 12000–18000 | > 18000 |

## ⚠️ Disclaimer
This system is for **research and portfolio demonstration purposes only**. It is **not** a certified medical device and should not be used for clinical decision-making without proper validation and regulatory approval.
