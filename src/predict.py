"""
Prediction module: classify plant leaf images and return disease label with confidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.preprocess import preprocess_single_image
from src.utils import (
    PREDICTIONS_DIR,
    format_class_name,
    get_latest_model_path,
    indices_to_labels,
    load_class_indices,
    setup_logging,
)

logger = setup_logging(__name__)


@dataclass
class PredictionResult:
    """Structured prediction output."""

    disease: str
    confidence: float
    class_index: int
    all_probabilities: dict[str, float]

    def __str__(self) -> str:
        return f"Disease: {self.disease}\nConfidence: {self.confidence:.1%}"

    def to_dict(self) -> dict:
        return {
            "disease": self.disease,
            "confidence": round(self.confidence * 100, 2),
            "confidence_percent": f"{self.confidence * 100:.1f}%",
            "class_index": self.class_index,
            "top_predictions": self.all_probabilities,
        }


class PlantDiseasePredictor:
    """Load model once and run predictions on image paths or arrays."""

    def __init__(self, model_path: Path | str | None = None):
        path = Path(model_path) if model_path else get_latest_model_path()
        if path is None or not path.exists():
            raise FileNotFoundError(
                "No trained model found. Train first with: python main.py train"
            )
        self.model = tf.keras.models.load_model(path)
        self.class_indices = load_class_indices()
        self.labels = indices_to_labels(self.class_indices)
        logger.info("Predictor ready — %d classes, model: %s", len(self.labels), path.name)

    def predict(self, image_path: str | Path, top_k: int = 5) -> PredictionResult:
        """
        Predict plant disease from an image file.

        Args:
            image_path: Path to leaf image.
            top_k: Number of top classes to include in all_probabilities.

        Returns:
            PredictionResult with disease name and confidence.
        """
        img_array = preprocess_single_image(image_path)
        return self.predict_from_array(img_array, top_k=top_k)

    def predict_from_array(self, img_array: np.ndarray, top_k: int = 5) -> PredictionResult:
        """Predict from preprocessed numpy array (batch dimension included)."""
        probs = self.model.predict(img_array, verbose=0)[0]
        class_idx = int(np.argmax(probs))
        confidence = float(probs[class_idx])

        raw_name = [k for k, v in self.class_indices.items() if v == class_idx][0]
        disease = format_class_name(raw_name)

        top_indices = np.argsort(probs)[::-1][:top_k]
        all_probs = {
            format_class_name([k for k, v in self.class_indices.items() if v == i][0]): float(probs[i])
            for i in top_indices
        }

        return PredictionResult(
            disease=disease,
            confidence=confidence,
            class_index=class_idx,
            all_probabilities=all_probs,
        )


def predict_image(
    image_path: str | Path,
    model_path: Path | str | None = None,
    save_output: bool = False,
) -> PredictionResult:
    """
    Convenience function: predict disease from image path.

    Example output:
        Disease: Tomato Early Blight
        Confidence: 95.2%
    """
    predictor = PlantDiseasePredictor(model_path=model_path)
    result = predictor.predict(image_path)

    print(result)
    print(f"Confidence: {result.confidence * 100:.1f}%")

    if save_output:
        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = PREDICTIONS_DIR / f"prediction_{Path(image_path).stem}.txt"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(str(result) + "\n")
            f.write("\nTop predictions:\n")
            for name, prob in result.all_probabilities.items():
                f.write(f"  {name}: {prob * 100:.1f}%\n")
        logger.info("Prediction saved to %s", out_path)

    return result
