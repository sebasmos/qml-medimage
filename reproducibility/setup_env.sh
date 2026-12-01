#!/usr/bin/env bash
# (a) Environment: Python 3.11 with the pinned versions that produced the results
# (results/ENVIRONMENT_qml-medimage.txt). Run from the repository root.
set -euo pipefail
ENV="${QML_ENV:-qml-medimage}"
conda create -y -n "$ENV" python=3.11
conda run -n "$ENV" pip install -r requirements.txt
conda run -n "$ENV" pip install -e .
conda run -n "$ENV" python -m pytest tests -q   # CPU; the GPU-only tests skip without a GPU
echo "activate with: conda activate $ENV"
