#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python src/statistics.py --config configs/evaluation.yaml
python src/create_figures.py
python src/create_tables.py
