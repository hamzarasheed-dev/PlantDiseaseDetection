"""
Data preprocessing and loading for Plant Disease Detection.

Handles dataset organization, ImageDataGenerator augmentation,
and flow_from_directory for train/validation splits.
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import Any

from src.utils import (
    BATCH_SIZE,
    IMAGE_SIZE,
    ORGANIZED_DIR,
    RAW_DATA_DIR,
    TRAIN_DIR,
    VAL_DIR,
    VALIDATION_SPLIT,
    ensure_directories,
    setup_logging,
)

logger = setup_logging(__name__)


def create_data_generators(
    train_dir: Path | None = None,
    val_dir: Path | None = None,
    batch_size: int = BATCH_SIZE,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> tuple[ImageDataGenerator, ImageDataGenerator, Any, Any]:
    """
    Create training and validation ImageDataGenerators with augmentation.

    Training generator applies:
        - rescale (1/255)
        - rotation, zoom, horizontal flip

    Validation generator applies rescale only.

    Returns:
        train_datagen, val_datagen, train_generator, val_generator
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    train_directory = train_dir or TRAIN_DIR
    val_directory = val_dir or VAL_DIR

    if not train_directory.exists():
        raise FileNotFoundError(
            f"Training directory not found: {train_directory}\n"
            "Run dataset setup first: python main.py setup --raw-dir <path>"
        )

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=30,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_generator = train_datagen.flow_from_directory(
        str(train_directory),
        target_size=image_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
        seed=42,
    )

    # Use dedicated val folder if it exists and has classes; else split from train
    if val_directory.exists() and any(val_directory.iterdir()):
        val_generator = val_datagen.flow_from_directory(
            str(val_directory),
            target_size=image_size,
            batch_size=batch_size,
            class_mode="categorical",
            shuffle=False,
        )
    else:
        logger.warning("Validation folder empty or missing — using subset of training data.")
        val_generator = val_datagen.flow_from_directory(
            str(train_directory),
            target_size=image_size,
            batch_size=batch_size,
            class_mode="categorical",
            subset="validation",
            validation_split=VALIDATION_SPLIT,
            shuffle=False,
            seed=42,
        )
        # Re-create train generator with subset split
        train_generator = train_datagen.flow_from_directory(
            str(train_directory),
            target_size=image_size,
            batch_size=batch_size,
            class_mode="categorical",
            subset="training",
            validation_split=VALIDATION_SPLIT,
            shuffle=True,
            seed=42,
        )

    logger.info("Classes: %d | Train samples: %d | Val samples: %d",
                train_generator.num_classes,
                train_generator.samples,
                val_generator.samples)

    return train_datagen, val_datagen, train_generator, val_generator


def organize_dataset(
    raw_dir: Path | None = None,
    output_dir: Path | None = None,
    val_split: float = VALIDATION_SPLIT,
    seed: int = 42,
) -> Path:
    """
    Organize raw PlantVillage-style dataset into train/val folder structure.

    Expected raw layout (any of these):
        raw/PlantVillage/ClassName/*.jpg
        raw/ClassName/*.jpg

    Creates:
        organized/train/<class>/
        organized/val/<class>/

    Args:
        raw_dir: Path to extracted dataset root.
        output_dir: Destination organized root (default: dataset/organized).
        val_split: Fraction of images per class for validation.
        seed: Random seed for reproducible splits.

    Returns:
        Path to organized directory.
    """
    ensure_directories()
    source = Path(raw_dir) if raw_dir else RAW_DATA_DIR
    dest = Path(output_dir) if output_dir else ORGANIZED_DIR

    if not source.exists():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {source}\n"
            "Download from Kaggle and extract, then run:\n"
            "  python main.py setup --raw-dir path/to/extracted/folder"
        )

    # Find class folders (directories containing images)
    class_dirs = _find_class_directories(source)
    if not class_dirs:
        raise ValueError(f"No class folders with images found under {source}")

    train_root = dest / "train"
    val_root = dest / "val"

    # Clean previous organization
    if dest.exists():
        shutil.rmtree(dest)
    train_root.mkdir(parents=True)
    val_root.mkdir(parents=True)

    random.seed(seed)
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".JPG", ".JPEG", ".PNG"}

    total_train, total_val = 0, 0
    for class_path in class_dirs:
        class_name = class_path.name
        images = [f for f in class_path.iterdir() if f.suffix in image_extensions and f.is_file()]
        if not images:
            continue

        random.shuffle(images)
        split_idx = max(1, int(len(images) * (1 - val_split)))
        train_images = images[:split_idx]
        val_images = images[split_idx:] or images[-1:]  # ensure at least one val image

        for img_list, root in ((train_images, train_root), (val_images, val_root)):
            class_dest = root / class_name
            class_dest.mkdir(parents=True, exist_ok=True)
            for img_path in img_list:
                shutil.copy2(img_path, class_dest / img_path.name)

        total_train += len(train_images)
        total_val += len(val_images)
        logger.info("  %s: %d train, %d val", class_name, len(train_images), len(val_images))

    logger.info("Dataset organized: %d train, %d val images across %d classes.",
                total_train, total_val, len(class_dirs))
    return dest


def _find_class_directories(root: Path) -> list[Path]:
    """Recursively find directories that directly contain image files (class folders)."""
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".JPG", ".JPEG", ".PNG"}
    class_dirs: list[Path] = []

    for path in sorted(root.rglob("*")):
        if not path.is_dir():
            continue
        has_images = any(
            f.suffix in image_extensions and f.is_file() for f in path.iterdir()
        )
        if has_images:
            # Avoid parent dirs that also contain subdirs with images
            child_has_images = any(
                c.is_dir() and any(
                    g.suffix in image_extensions for g in c.iterdir() if g.is_file()
                )
                for c in path.iterdir()
            )
            if not child_has_images:
                class_dirs.append(path)

    # Deduplicate: keep deepest paths only
    class_dirs.sort(key=lambda p: len(p.parts), reverse=True)
    unique: list[Path] = []
    seen_names: set[str] = set()
    for p in class_dirs:
        if p.name not in seen_names:
            unique.append(p)
            seen_names.add(p.name)
    return sorted(unique, key=lambda p: p.name)


def preprocess_single_image(
    image_path: str | Path,
    target_size: tuple[int, int] = IMAGE_SIZE,
) -> "np.ndarray":
    """
    Load and preprocess a single image for prediction.

    Applies resize, BGR→RGB conversion, and normalization to [0, 1].
    """
    import cv2
    import numpy as np

    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Could not read image: {path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)
