#!/usr/bin/env python3
"""
Plant Disease Detection System — Main CLI entry point.

Usage:
    python main.py setup --raw-dir dataset/raw/PlantVillage
    python main.py train --epochs 25 --model cnn
    python main.py evaluate
    python main.py predict --image path/to/leaf.jpg
    python main.py graphs
    python main.py app
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import configure_gpu, ensure_directories, set_random_seeds, setup_logging

logger = setup_logging("main")


def cmd_setup(args: argparse.Namespace) -> None:
    """Organize raw dataset into train/val folders."""
    from src.preprocess import organize_dataset

    raw_dir = Path(args.raw_dir) if args.raw_dir else None
    organize_dataset(raw_dir=raw_dir, val_split=args.val_split)
    logger.info("Dataset setup complete. Ready for training.")


def cmd_train(args: argparse.Namespace) -> None:
    """Train classification model."""
    from src.preprocess import create_data_generators
    from src.train import train_model

    _, _, train_gen, val_gen = create_data_generators(batch_size=args.batch_size)
    train_model(
        train_gen,
        val_gen,
        model_type=args.model,
        epochs=args.epochs,
        model_name=args.model_name,
        fine_tune=args.fine_tune,
        resume=args.resume,
        initial_epoch=args.initial_epoch,
    )
    logger.info("Training complete. Run 'python main.py evaluate' for metrics.")


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Evaluate model and generate reports."""
    from src.evaluate import plot_training_history, run_full_evaluation

    run_full_evaluation(model_path=args.model_path)
    logger.info("Evaluation complete. See graphs/ and predictions/evaluation_report.txt")


def cmd_predict(args: argparse.Namespace) -> None:
    """Predict disease from a single image."""
    from src.predict import predict_image

    if not args.image:
        logger.error("Provide --image path/to/leaf.jpg")
        sys.exit(1)
    predict_image(args.image, model_path=args.model_path, save_output=args.save)


def cmd_graphs(args: argparse.Namespace) -> None:
    """Regenerate training history plots from saved history."""
    from src.evaluate import plot_training_history

    plot_training_history()
    logger.info("Graphs saved to graphs/")


def cmd_app(args: argparse.Namespace) -> None:
    """Launch Streamlit web UI."""
    import subprocess

    app_path = PROJECT_ROOT / "app" / "streamlit_app.py"
    if not app_path.exists():
        logger.error("Streamlit app not found at %s", app_path)
        sys.exit(1)
    logger.info("Starting Streamlit app...")
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.headless", "true"],
        cwd=str(PROJECT_ROOT),
    )


def cmd_download(args: argparse.Namespace) -> None:
    """Download PlantVillage dataset from Kaggle."""
    from scripts.download_dataset import download_plantvillage

    download_plantvillage(output_dir=args.output_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plant Disease Detection System — Deep Learning CNN Classifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", help="Available commands")

    # setup
    p_setup = sub.add_parser("setup", help="Organize raw dataset into train/val folders")
    p_setup.add_argument(
        "--raw-dir",
        type=str,
        default=None,
        help="Path to extracted PlantVillage dataset (default: dataset/raw)",
    )
    p_setup.add_argument("--val-split", type=float, default=0.2, help="Validation split ratio")
    p_setup.set_defaults(func=cmd_setup)

    # download
    p_dl = sub.add_parser("download", help="Download dataset from Kaggle (requires API key)")
    p_dl.add_argument("--output-dir", type=str, default=None, help="Download destination")
    p_dl.set_defaults(func=cmd_download)

    # train
    p_train = sub.add_parser("train", help="Train the CNN / transfer learning model")
    p_train.add_argument("--epochs", type=int, default=25, help="Training epochs")
    p_train.add_argument(
        "--model",
        type=str,
        default="cnn",
        choices=["cnn", "mobilenetv2", "resnet50", "efficientnet"],
        help="Model architecture",
    )
    p_train.add_argument("--batch-size", type=int, default=32, help="Batch size")
    p_train.add_argument("--model-name", type=str, default="plant_disease_model", help="Saved model name")
    p_train.add_argument("--fine-tune", action="store_true", help="Unfreeze backbone for transfer models")
    p_train.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from saved_models/<model-name>.keras",
    )
    p_train.add_argument(
        "--initial-epoch",
        type=int,
        default=None,
        help="Epoch to resume from (default: read from training_state.json)",
    )
    p_train.set_defaults(func=cmd_train)

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate model and generate confusion matrix")
    p_eval.add_argument("--model-path", type=str, default=None, help="Path to .keras model file")
    p_eval.set_defaults(func=cmd_evaluate)

    # predict
    p_pred = sub.add_parser("predict", help="Predict disease from an image")
    p_pred.add_argument("--image", "-i", type=str, required=True, help="Path to leaf image")
    p_pred.add_argument("--model-path", type=str, default=None, help="Path to model file")
    p_pred.add_argument("--save", action="store_true", help="Save prediction to predictions/")
    p_pred.set_defaults(func=cmd_predict)

    # graphs
    p_graphs = sub.add_parser("graphs", help="Regenerate training history plots")
    p_graphs.set_defaults(func=cmd_graphs)

    # app
    p_app = sub.add_parser("app", help="Launch Streamlit web interface")
    p_app.set_defaults(func=cmd_app)

    return parser


def main() -> None:
    ensure_directories()

    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    # GPU/seeds only needed for ML commands (not setup/download)
    if args.command in ("train", "evaluate", "predict", "graphs", "app"):
        configure_gpu()
        set_random_seeds()

    args.func(args)


if __name__ == "__main__":
    main()
