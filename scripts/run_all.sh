#!/usr/bin/env bash
# Full pipeline. Every stage is resumable; re-running skips completed work.
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=configs/evaluation.yaml

echo "== Stage 2: datasets + leakage audit =="
python src/prepare_datasets.py --decode-audio
python src/challenge_set.py
python src/fill_finglish.py --manifest data/in_domain_manifest.csv --policy "${TRANSLIT_POLICY:-llm}"
python src/fill_finglish.py --manifest data/challenge_manifest.csv --policy "${TRANSLIT_POLICY:-llm}"
python src/check_leakage.py

echo "== Stage 3: smoke test (gate) =="
python src/run_smoke.py
python src/smoke_asr.py

echo "== Stage 4: generation =="
python src/generate_audio.py --config $CFG --model all --dataset all --resume

echo "== Stage 5: metrics =="
python src/run_metrics.py --config $CFG --resume
python src/evaluate_speaker.py --config $CFG

echo "== Stage 6: statistics =="
python src/statistics.py --config $CFG

echo "== Stage 7-8: figures, tables =="
python src/create_figures.py
python src/create_tables.py
echo "done."
