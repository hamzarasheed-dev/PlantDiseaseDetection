"""
Download PlantVillage dataset from Kaggle.

Prerequisites:
    1. Create a Kaggle account: https://www.kaggle.com
    2. API token: Account → Settings → Create New API Token → kaggle.json
    3. Place kaggle.json at ~/.kaggle/kaggle.json
    4. chmod 600 ~/.kaggle/kaggle.json
    5. pip install kaggle

Dataset: https://www.kaggle.com/datasets/emmarex/plantdisease
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

# Add project root for imports when run as script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import RAW_DATA_DIR, setup_logging

logger = setup_logging("download")
KAGGLE_DATASET = "emmarex/plantdisease"


def _check_kaggle_cli() -> bool:
    """Verify kaggle CLI is installed and configured."""
    try:
        result = subprocess.run(
            ["kaggle", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.returncode == 0
    except FileNotFoundError:
        return False


def download_plantvillage(output_dir: str | Path | None = None) -> Path:
    """
    Download and extract PlantVillage dataset from Kaggle.

    Args:
        output_dir: Destination for extracted data (default: dataset/raw).

    Returns:
        Path to extracted dataset root.
    """
    dest = Path(output_dir) if output_dir else RAW_DATA_DIR
    dest.mkdir(parents=True, exist_ok=True)

    if not _check_kaggle_cli():
        logger.error(
            "Kaggle CLI not found or not configured.\n"
            "Install: pip install kaggle\n"
            "Setup: place kaggle.json in ~/.kaggle/ and run chmod 600 ~/.kaggle/kaggle.json\n"
            "Manual download: https://www.kaggle.com/datasets/emmarex/plantdisease\n"
            "Extract to: %s",
            dest,
        )
        sys.exit(1)

    logger.info("Downloading %s to %s ...", KAGGLE_DATASET, dest)
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(dest), "--unzip"],
        check=True,
    )

    # Handle zip if --unzip did not run
    for zf in dest.glob("*.zip"):
        logger.info("Extracting %s ...", zf.name)
        with zipfile.ZipFile(zf, "r") as z:
            z.extractall(dest)
        zf.unlink(missing_ok=True)

    # Find PlantVillage root
    candidates = list(dest.rglob("PlantVillage")) + list(dest.rglob("plantvillage"))
    if candidates:
        root = candidates[0]
    else:
        root = dest

    logger.info("Dataset ready at: %s", root)
    logger.info("Next step: python main.py setup --raw-dir %s", root)
    return root


if __name__ == "__main__":
    download_plantvillage()
