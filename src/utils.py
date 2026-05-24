"""
Utility functions for Plant Disease Detection System.

Provides path management, logging, GPU configuration, and shared constants.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any


def _import_numpy():
    import numpy as np
    return np


def _import_tf():
    import tensorflow as tf
    return tf

# ---------------------------------------------------------------------------
# Project paths (resolved relative to project root — no hardcoded user paths)
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DATA_DIR = DATASET_DIR / "raw"
ORGANIZED_DIR = DATASET_DIR / "organized"
TRAIN_DIR = ORGANIZED_DIR / "train"
VAL_DIR = ORGANIZED_DIR / "val"
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
GRAPHS_DIR = PROJECT_ROOT / "graphs"
PREDICTIONS_DIR = PROJECT_ROOT / "predictions"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Default model / training hyperparameters
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
DEFAULT_EPOCHS = 25
VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42

# Supported transfer-learning backbones
TRANSFER_MODELS = ("mobilenetv2", "resnet50", "efficientnet")


def get_project_root() -> Path:
    """Return absolute path to project root."""
    return PROJECT_ROOT


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in (
        DATASET_DIR,
        RAW_DATA_DIR,
        ORGANIZED_DIR,
        TRAIN_DIR,
        VAL_DIR,
        SAVED_MODELS_DIR,
        GRAPHS_DIR,
        PREDICTIONS_DIR,
        NOTEBOOKS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging(name: str = "plant_disease", level: int = logging.INFO) -> logging.Logger:
    """Configure and return a logger with console output."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def configure_gpu() -> None:
    """
    Enable GPU memory growth when a GPU is available.
    Falls back gracefully to CPU when no GPU is present.
    """
    tf = _import_tf()
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logging.getLogger("plant_disease").info("GPU detected: %s", [g.name for g in gpus])
        except RuntimeError as exc:
            logging.getLogger("plant_disease").warning("GPU configuration failed: %s", exc)
    else:
        logging.getLogger("plant_disease").info("No GPU found — using CPU.")


def set_random_seeds(seed: int = RANDOM_SEED) -> None:
    """Set random seeds for reproducibility."""
    np = _import_numpy()
    tf = _import_tf()
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def save_class_indices(class_indices: dict[str, int], filename: str = "class_indices.json") -> Path:
    """Persist class name → index mapping for inference."""
    path = SAVED_MODELS_DIR / filename
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(class_indices, f, indent=2)
    return path


def load_class_indices(filename: str = "class_indices.json") -> dict[str, int]:
    """Load class indices; raises FileNotFoundError if missing."""
    path = SAVED_MODELS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Class indices not found at {path}. Train the model first or place class_indices.json "
            "in saved_models/."
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def indices_to_labels(class_indices: dict[str, int]) -> dict[int, str]:
    """Convert class_indices (name → idx) to idx → human-readable label."""
    return {idx: name.replace("__", " ").replace("_", " ").title() for name, idx in class_indices.items()}


def format_class_name(raw_name: str) -> str:
    """Convert folder-style class names to readable labels."""
    return raw_name.replace("__", " — ").replace("_", " ").title()


def get_latest_model_path() -> Path | None:
    """Return path to the most recently modified .keras model in saved_models/."""
    models = list(SAVED_MODELS_DIR.glob("*.keras")) + list(SAVED_MODELS_DIR.glob("*.h5"))
    if not models:
        return None
    return max(models, key=lambda p: p.stat().st_mtime)


def save_training_history(history: Any, filename: str = "training_history.json") -> Path:
    """Serialize Keras History object to JSON."""
    path = SAVED_MODELS_DIR / filename
    data = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return path


def load_training_history(filename: str = "training_history.json") -> dict[str, list[float]]:
    """Load training history from JSON."""
    path = SAVED_MODELS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Training history not found: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_training_state(
    epoch: int,
    total_epochs: int,
    model_name: str,
    model_type: str = "cnn",
) -> Path:
    """Save checkpoint metadata so training can resume later."""
    path = SAVED_MODELS_DIR / "training_state.json"
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "last_completed_epoch": epoch,
                "total_epochs": total_epochs,
                "model_name": model_name,
                "model_type": model_type,
            },
            f,
            indent=2,
        )
    return path


def load_training_state() -> dict | None:
    """Load resume metadata if present."""
    path = SAVED_MODELS_DIR / "training_state.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)
