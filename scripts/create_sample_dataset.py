#!/usr/bin/env python3
"""
Create a minimal synthetic dataset for smoke-testing the pipeline.

Generates colored noise images in 3 classes under dataset/organized/train and val.
Not for real accuracy — only verifies train/evaluate/predict flow works.

Usage:
    python scripts/create_sample_dataset.py
    python main.py train --epochs 2
    python main.py evaluate
    python main.py predict --image dataset/organized/val/Tomato_healthy/sample_0.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import ORGANIZED_DIR, setup_logging

logger = setup_logging("sample_data")

CLASSES = ["Tomato___Early_Blight", "Tomato___healthy", "Potato___Late_blight"]
IMAGES_PER_CLASS = 30
IMAGE_SIZE = (128, 128)


def _make_image(class_idx: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    base_colors = [(180, 60, 40), (40, 160, 50), (80, 40, 120)]
    color = base_colors[class_idx % 3]
    arr = rng.integers(0, 60, (*IMAGE_SIZE, 3), dtype=np.uint8) + np.array(color, dtype=np.uint8)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def create_sample_dataset() -> Path:
    """Build tiny train/val folders with synthetic PNG images."""
    train_root = ORGANIZED_DIR / "train"
    val_root = ORGANIZED_DIR / "val"

    for root in (train_root, val_root):
        if root.exists():
            import shutil
            shutil.rmtree(root)

    for split_root, count in ((train_root, 24), (val_root, 6)):
        for ci, class_name in enumerate(CLASSES):
            class_dir = split_root / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                img = _make_image(ci, seed=ci * 1000 + i)
                img.save(class_dir / f"sample_{i}.png")

    logger.info("Sample dataset created at %s (3 classes, train+val)", ORGANIZED_DIR)
    logger.info("Run: python main.py train --epochs 2")
    return ORGANIZED_DIR


if __name__ == "__main__":
    create_sample_dataset()
