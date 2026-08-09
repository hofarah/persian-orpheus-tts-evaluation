#!/usr/bin/env bash
# Reduced execution: 5 sentences per system, validated by ASR.
set -euo pipefail
cd "$(dirname "$0")/.."
python src/run_smoke.py --models ours_orpheus_finglish,orpheus_base,ours_orpheus_persian_script
python src/smoke_asr.py
