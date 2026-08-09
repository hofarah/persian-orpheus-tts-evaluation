#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python src/generate_audio.py --config configs/evaluation.yaml \
  --model "${MODELS:-all}" --dataset "${DATASETS:-all}" --resume
