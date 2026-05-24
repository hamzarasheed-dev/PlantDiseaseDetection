"""
Model evaluation: metrics, confusion matrix, classification report, and visualizations.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.utils import (
    GRAPHS_DIR,
    PREDICTIONS_DIR,
    SAVED_MODELS_DIR,
    get_latest_model_path,
    indices_to_labels,
    load_class_indices,
    load_training_history,
    setup_logging,
)

logger = setup_logging(__name__)


def load_model(model_path: Path | str | None = None) -> tf.keras.Model:
    """Load a saved Keras model."""
    path = Path(model_path) if model_path else get_latest_model_path()
    if path is None or not path.exists():
        raise FileNotFoundError(
            "No trained model found in saved_models/. Run training first:\n"
            "  python main.py train"
        )
    logger.info("Loading model from %s", path)
    return tf.keras.models.load_model(path)


def evaluate_model(
    model: tf.keras.Model,
    val_generator,
    save_report: bool = True,
) -> dict:
    """
    Evaluate model on validation data.

    Returns dict with loss, accuracy, precision, recall, f1, and paths to saved artifacts.
    """
    logger.info("Evaluating on validation set (%d samples)...", val_generator.samples)

    # Keras evaluate
    loss, accuracy = model.evaluate(val_generator, verbose=1)
    logger.info("Validation Loss: %.4f | Accuracy: %.4f (%.2f%%)", loss, accuracy, accuracy * 100)

    # Collect predictions for sklearn metrics
    val_generator.reset()
    y_true, y_pred = _collect_predictions(model, val_generator)

    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    acc_sklearn = accuracy_score(y_true, y_pred)

    class_indices = load_class_indices()
    label_names = [indices_to_labels(class_indices)[i] for i in range(len(class_indices))]

    report = classification_report(y_true, y_pred, target_names=label_names, zero_division=0)
    logger.info("\nClassification Report:\n%s", report)

    cm = confusion_matrix(y_true, y_pred)
    results = {
        "loss": float(loss),
        "accuracy": float(accuracy),
        "accuracy_sklearn": float(acc_sklearn),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_pred": y_pred,
        "label_names": label_names,
    }

    if save_report:
        _save_evaluation_report(results, report)
        plot_confusion_matrix(cm, label_names)

    return results


def _collect_predictions(model, generator) -> tuple[list[int], list[int]]:
    """Run inference on full generator and return true/predicted class indices."""
    generator.reset()
    y_true: list[int] = []
    y_pred: list[int] = []

    steps = int(np.ceil(generator.samples / generator.batch_size))
    for _ in range(steps):
        x_batch, y_batch = next(generator)
        preds = model.predict(x_batch, verbose=0)
        y_true.extend(np.argmax(y_batch, axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    return y_true[: generator.samples], y_pred[: generator.samples]


def _save_evaluation_report(results: dict, classification_report_text: str) -> Path:
    """Write evaluation metrics and classification report to predictions/."""
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = PREDICTIONS_DIR / "evaluation_report.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write("Plant Disease Detection — Evaluation Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Loss:       {results['loss']:.4f}\n")
        f.write(f"Accuracy:   {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)\n")
        f.write(f"Precision:  {results['precision']:.4f}\n")
        f.write(f"Recall:     {results['recall']:.4f}\n")
        f.write(f"F1-Score:   {results['f1_score']:.4f}\n\n")
        f.write("Classification Report\n")
        f.write("-" * 50 + "\n")
        f.write(classification_report_text)
    logger.info("Evaluation report saved to %s", path)
    return path


def plot_training_history(history: dict | None = None, save: bool = True) -> None:
    """Plot training/validation accuracy and loss curves."""
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    if history is None:
        try:
            history = load_training_history()
        except FileNotFoundError:
            logger.warning(
                "No training_history.json — skipping accuracy/loss curves. "
                "Use graphs/confusion_matrix.png for your report, or resume training to save history."
            )
            return

    epochs = range(1, len(history["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(epochs, history["accuracy"], "b-o", label="Training Accuracy", markersize=4)
    if "val_accuracy" in history:
        axes[0].plot(epochs, history["val_accuracy"], "r-o", label="Validation Accuracy", markersize=4)
    axes[0].set_title("Model Accuracy", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(epochs, history["loss"], "b-o", label="Training Loss", markersize=4)
    if "val_loss" in history:
        axes[1].plot(epochs, history["val_loss"], "r-o", label="Validation Loss", markersize=4)
    axes[1].set_title("Model Loss", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save:
        path = GRAPHS_DIR / "training_history.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Training history plot saved to %s", path)
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    save: bool = True,
    max_labels: int = 20,
) -> None:
    """Plot and save confusion matrix heatmap."""
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    # For many classes, show subset or aggregated view
    if len(class_names) > max_labels:
        figsize = (16, 14)
        fontsize = 6
    else:
        figsize = (12, 10)
        fontsize = 8

    plt.figure(figsize=figsize)
    sns.heatmap(
        cm,
        annot=len(class_names) <= 15,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Count"},
    )
    plt.title("Confusion Matrix — Plant Disease Classification", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted", fontsize=11)
    plt.ylabel("Actual", fontsize=11)
    plt.xticks(rotation=90, fontsize=fontsize)
    plt.yticks(rotation=0, fontsize=fontsize)
    plt.tight_layout()

    if save:
        path = GRAPHS_DIR / "confusion_matrix.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Confusion matrix saved to %s", path)
    plt.close()


def run_full_evaluation(model_path: Path | str | None = None) -> dict:
    """Load model, evaluate on validation set, and generate all graphs."""
    from src.preprocess import create_data_generators

    model = load_model(model_path)
    _, _, _, val_gen = create_data_generators()
    results = evaluate_model(model, val_gen)

    plot_training_history()
    plot_evaluation_summary(results)

    return results


def plot_evaluation_summary(results: dict, save: bool = True) -> None:
    """Bar chart of key metrics when per-epoch training history is unavailable."""
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {
        "Accuracy": results["accuracy"],
        "Precision": results["precision"],
        "Recall": results["recall"],
        "F1-Score": results["f1_score"],
    }
    plt.figure(figsize=(8, 5))
    bars = plt.bar(metrics.keys(), metrics.values(), color=["#2e7d32", "#43a047", "#66bb6a", "#81c784"])
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Model Evaluation Summary", fontsize=14, fontweight="bold")
    for bar, val in zip(bars, metrics.values()):
        plt.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.2%}", ha="center", fontsize=11)
    plt.tight_layout()
    if save:
        path = GRAPHS_DIR / "evaluation_summary.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("Evaluation summary chart saved to %s", path)
    plt.close()
