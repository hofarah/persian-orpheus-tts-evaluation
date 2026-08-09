#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python src/run_metrics.py --config configs/evaluation.yaml --resume
python src/evaluate_speaker.py --config configs/evaluation.yaml
