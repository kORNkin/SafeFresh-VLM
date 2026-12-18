#!/usr/bin/env bash
# Run the whole pilot from the extracted originals to the final outputs.
# Works offline once the ResNet-50 weights are in ~/.cache/torch.
# Usage (from the project root):  bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python

$PY scripts/01_inspect_archive.py
$PY scripts/02_build_manifest.py
$PY scripts/03_extract_features.py
$PY scripts/04_train_eval.py --select
$PY scripts/04_train_eval.py --test
$PY scripts/05_error_analysis.py

echo
echo "SHA-256 of the key outputs:"
shasum -a 256 splits/manifest.csv outputs/features/resnet50_features.npy \
  outputs/selection.json outputs/predictions.csv outputs/metrics.json \
  outputs/error_analysis.json
