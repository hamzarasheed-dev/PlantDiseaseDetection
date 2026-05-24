#!/usr/bin/env bash
# Install all project dependencies into the active venv.
# Usage:
#   cd PlantDiseaseDetection
#   source venv/bin/activate
#   bash scripts/install_deps.sh

set -e
cd "$(dirname "$0")/.."

echo "=== Upgrading pip ==="
python -m pip install --upgrade pip

echo "=== Installing requirements (this may take 10–20 min; TensorFlow is large) ==="
pip install -r requirements.txt

echo "=== Verifying imports ==="
python -c "
import numpy; print('numpy', numpy.__version__)
import tensorflow as tf; print('tensorflow', tf.__version__)
import cv2; print('opencv', cv2.__version__)
print('All core packages OK.')
"

echo "Done. Next: python main.py download"
