# 🌿 Plant Disease Detection System

An AI-powered **Plant Disease Detection System** using **Deep Learning (CNN)** to classify plant leaf diseases from images. Built with TensorFlow/Keras, trained on the [PlantVillage dataset](https://www.kaggle.com/datasets/emmarex/plantdisease), and packaged for production use with CLI, evaluation reports, visualizations, and a modern **Streamlit** web UI.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Training](#training)
- [Evaluation](#evaluation)
- [Prediction](#prediction)
- [Web UI](#web-ui)
- [Graphs & Reports](#graphs--reports)
- [Example Output](#example-output)
- [GitHub Push](#github-push)
- [Future Improvements](#future-improvements)

---

## Overview

This system helps farmers, agronomists, and researchers **identify plant diseases** from leaf photographs. It supports **38+ disease classes** across crops such as tomato, potato, apple, corn, and grape.

**Pipeline:**
1. Download & organize PlantVillage dataset  
2. Preprocess images (resize, normalize, augment)  
3. Train CNN or transfer-learning model  
4. Evaluate accuracy, precision, recall, F1  
5. Predict disease from new images via CLI or web UI  

---

## Features

| Feature | Description |
|--------|-------------|
| **Custom CNN** | Conv2D, MaxPooling, Dropout, Softmax |
| **Transfer Learning** | MobileNetV2, ResNet50, EfficientNetB0 |
| **Data Augmentation** | Rotation, zoom, flip, rescale |
| **Callbacks** | EarlyStopping, ModelCheckpoint, ReduceLROnPlateau |
| **GPU Support** | Auto-detects GPU with memory growth |
| **Evaluation** | Confusion matrix, classification report |
| **Visualizations** | Training curves, confusion matrix heatmap |
| **Streamlit UI** | Upload image → disease + confidence |
| **Flask API** | Alternative REST-style web app |

---

## Project Structure

```
PlantDiseaseDetection/
│
├── dataset/              # Raw & organized images (not in git)
│   ├── raw/
│   └── organized/
│       ├── train/
│       └── val/
│
├── notebooks/            # Jupyter exploration
├── saved_models/         # Trained .keras models
├── graphs/               # Training plots & confusion matrix
├── predictions/          # Prediction & evaluation reports
│
├── app/
│   ├── streamlit_app.py  # Streamlit UI (recommended)
│   ├── app.py            # Flask web app
│   ├── templates/
│   └── static/
│
├── src/
│   ├── preprocess.py     # Data loading & augmentation
│   ├── train.py          # Model build & training
│   ├── evaluate.py       # Metrics & graphs
│   ├── predict.py        # Inference
│   └── utils.py          # Paths, GPU, helpers
│
├── scripts/
│   ├── download_dataset.py
│   └── create_sample_dataset.py
│
├── main.py               # CLI entry point
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/PlantDiseaseDetection.git
cd PlantDiseaseDetection
```

### 2. Create virtual environment

```bash
python3 -m venv venv
source venv/bin/activate   # Linux/macOS
# venv\Scripts\activate    # Windows
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify installation

```bash
python -c "import tensorflow as tf; print('TensorFlow', tf.__version__)"
```

---

## Dataset Setup

### Option A — Kaggle CLI (recommended)

1. Create a [Kaggle](https://www.kaggle.com) account  
2. Download API token → save as `~/.kaggle/kaggle.json`  
3. `chmod 600 ~/.kaggle/kaggle.json`  
4. Run:

```bash
python main.py download
python main.py setup --raw-dir dataset/raw
```

### Option B — Manual download

1. Download from: https://www.kaggle.com/datasets/emmarex/plantdisease  
2. Extract to `dataset/raw/`  
3. Organize into train/val:

```bash
python main.py setup --raw-dir dataset/raw/PlantVillage
```

### Option C — Quick smoke test (tiny synthetic dataset)

```bash
python scripts/create_sample_dataset.py
python main.py train --epochs 2 --model cnn
```

---

## Training

### Basic CNN training

```bash
python main.py train --epochs 25 --model cnn --batch-size 32
```

### Transfer learning

```bash
# MobileNetV2 (faster, good for mobile)
python main.py train --epochs 15 --model mobilenetv2

# ResNet50 (higher accuracy potential)
python main.py train --epochs 20 --model resnet50

# EfficientNet
python main.py train --epochs 20 --model efficientnet --fine-tune
```

**Hyperparameters (defaults):**
- Image size: `128×128`
- Batch size: `32`
- Optimizer: Adam
- Loss: categorical_crossentropy
- Validation split: `20%`

**Outputs:**
- `saved_models/plant_disease_model.keras` (best checkpoint)
- `saved_models/plant_disease_model_final.keras`
- `saved_models/class_indices.json`
- `saved_models/training_history.json`

---

## Evaluation

```bash
python main.py evaluate
```

**Generates:**
- `predictions/evaluation_report.txt` — accuracy, precision, recall, F1  
- `graphs/training_history.png` — accuracy & loss curves  
- `graphs/confusion_matrix.png` — heatmap  

Regenerate plots only:

```bash
python main.py graphs
```

---

## Prediction

### CLI

```bash
python main.py predict --image path/to/leaf.jpg --save
```

**Example output:**

```
Disease: Tomato — Early Blight
Confidence: 95.2%
```

### Python API

```python
from src.predict import predict_image

result = predict_image("leaf.jpg")
print(result.disease, result.confidence)
```

---

## Web UI

### Streamlit (recommended)

```bash
python main.py app
# or
streamlit run app/streamlit_app.py
```

Open **http://localhost:8501** → upload leaf image → view disease & confidence.

### Flask

```bash
python app/app.py
```

Open **http://localhost:5000**

---

## Graphs & Reports

| File | Description |
|------|-------------|
| `graphs/training_history.png` | Train/val accuracy & loss |
| `graphs/confusion_matrix.png` | Confusion matrix heatmap |
| `predictions/evaluation_report.txt` | Full sklearn classification report |

---

## Example Output

**Training log (excerpt):**
```
Epoch 10/25 - accuracy: 0.92 - val_accuracy: 0.88 - val_loss: 0.35
Epoch 15/25 - accuracy: 0.95 - val_accuracy: 0.91
Early stopping triggered — restoring best weights
Model saved to saved_models/plant_disease_model_final.keras
```

**Prediction:**
```
Disease: Potato — Late Blight
Confidence: 93.7%

Top predictions:
  Potato — Late Blight: 93.7%
  Potato — Early Blight: 4.1%
  Tomato — Late Blight: 1.2%
```

---

## GitHub Push

```bash
cd PlantDiseaseDetection
git init
git add .
git commit -m "Initial commit: Plant Disease Detection System"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/PlantDiseaseDetection.git
git push -u origin main
```

> **Note:** Dataset and model files are in `.gitignore`. Document dataset download in README (done). Optionally attach a release with a pre-trained model.

---

## Screenshots

_Add screenshots after running the app:_

| Streamlit UI | Confusion Matrix |
|-------------|------------------|
| `docs/screenshots/streamlit_ui.png` | `graphs/confusion_matrix.png` |

---

## Future Improvements

- [ ] Deploy model with TensorFlow Serving or ONNX  
- [ ] Add Grad-CAM explainability heatmaps  
- [ ] Mobile app (TensorFlow Lite export)  
- [ ] Multi-language UI  
- [ ] Real-time camera inference  
- [ ] Active learning from user corrections  
- [ ] Integration with agricultural IoT sensors  
- [ ] Docker & CI/CD pipeline  

---

## Tech Stack

- **Python** · **TensorFlow/Keras** · **NumPy** · **Pandas**  
- **OpenCV** · **Scikit-learn** · **Matplotlib** · **Seaborn**  
- **Streamlit** · **Flask**  

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE).

---

## Acknowledgments

- [PlantVillage Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) — Emma Rex et al.  
- TensorFlow & Keras documentation  

---

**Made with ❤️ for sustainable agriculture and open-source AI.**
