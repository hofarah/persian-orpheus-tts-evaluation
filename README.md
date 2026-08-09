# Persian Orpheus TTS — Evaluation Framework

Reproducible evaluation of a Persian-adapted English Orpheus TTS model.

**Model:** [`hofarah/orpheus-3b-persian-tts-lora`](https://huggingface.co/hofarah/orpheus-3b-persian-tts-lora) ·
**Data:** [`hofarah/Persian-tts-finglish-orpheus`](https://huggingface.co/datasets/hofarah/Persian-tts-finglish-orpheus) ·
**Report:** [`results/evaluation_report.md`](results/evaluation_report.md)

## Headline results

1,219 held-out sentences, Whisper-based ASR error rates. Lower is better.

| System | CER ↓ | WER ↓ | Persian LID ↑ | RTF ↓ |
|---|---:|---:|---:|---:|
| `ours_orpheus_finglish` | **0.129** | **0.367** | 0.967 | 1.50 |
| `REFERENCE_codec` *(ceiling)* | 0.144 | — | — | — |
| `mms_tts_fas` | 0.152 | 0.449 | 0.980 | 0.01 |
| `ours_qwen3_tts_1.7b` | 0.230 | 0.610 | 0.576 | 0.51 |
| `orpheus_base` | 0.421 | 0.816 | 0.030 | 1.09 |

Scoring *below* `REFERENCE_codec` does not mean beating ground truth — it means
Whisper finds clean synthetic speech easier to transcribe than SNAC's
reconstruction of the reference. Treat 0.144 as this token protocol's practical
ceiling. Failure rate was 0.0% across all 1,219 prompts.

## Status

| Stage | State |
|---|---|
| 1. Repository inspection | done — [`docs/project_inspection.md`](docs/project_inspection.md) |
| 2. Datasets + leakage audit | done — 400 in-domain, 320 challenge, 0 in-domain overlap |
| 3. Smoke test (gate) | **passed** — 15/15 valid, ASR-verified |
| 4. Full generation | done — `results/generation_records.jsonl` |
| 5. Automatic metrics | done — `results/per_sample_results.csv` |
| 6. Statistics | done — `results/statistical_tests.{json,csv}` |
| 7. Final report | done — [`results/evaluation_report.md`](results/evaluation_report.md) |

No human listening study was run, so **no human MOS is reported anywhere**. The
`MOS` column in the results is *predicted* MOS from an automatic estimator and
is labelled as such throughout.

## Quick start

```bash
pip install -r requirements.txt

# credentials -- never commit these
export HF_TOKEN=...                       # only if using gated datasets
export OPENAI_API_KEY=...                 # only for --policy llm
export OPENAI_BASE_URL=https://.../v1     # optional, any compatible endpoint
export EVALUATION_DEVICE=cuda

bash scripts/run_smoke.sh    # 5 sentences/system -- run this first
bash scripts/run_all.sh      # full pipeline (resumable)
```

Individual stages:

```bash
python -m evaluation.src.prepare_datasets --decode-audio
python -m evaluation.src.check_leakage
python -m evaluation.src.generate_audio --config evaluation/configs/evaluation.yaml \
       --model all --dataset all --resume
python -m evaluation.src.run_metrics --config evaluation/configs/evaluation.yaml --resume
python -m evaluation.src.statistics --config evaluation/configs/evaluation.yaml
python -m evaluation.src.create_figures
python -m evaluation.src.create_tables
```

Every stage is **resumable**: completed samples are skipped, ASR transcripts and
transliterations are cached on disk.

## What is evaluated

| System | Base | LoRA | Input |
|---|---|---|---|
| `ours_orpheus_finglish` (S1) | Orpheus-3B | step 4865 | Finglish |
| `orpheus_base` (S2) | Orpheus-3B | none | Finglish |
| `ours_orpheus_persian_script` (S3) | Orpheus-3B | step 4865 | Persian script |
| `mms_tts_fas` (S4) | VITS | — | Persian script |
| `ours_qwen3_tts_1.7b` (S5) | Qwen3-TTS 12Hz | full FT | Persian script |
| `REFERENCE_codec` | — | — | ASR floor anchor (SNAC reconstruction, **not** natural speech) |

`ours_qwen3_tts_1.7b` is **not method-matched** to the Orpheus systems: it uses
full fine-tuning (1.93B trainable params) because the official Qwen trainer has
no LoRA path, versus ≈60M for the Orpheus LoRA. Read it as a reference point,
not a controlled comparison.

## Datasets

| Set | n | Reference audio | Purpose |
|---|---|---|---|
| **A — in-domain** | 400 | yes (codec) | same-speaker held-out; speaker/prosody valid |
| **C — challenge** | 320 | no | 15-category robustness, text-only |
| **B — external** | 500 | no (text-only) | independent news prose; generalization |

Dataset A is a **source-level** split: training consumed a contiguous 55% prefix
of the corpus, evaluation is drawn from the remainder with a 300-row boundary
buffer. Leakage audit: **0/400 overlap**, 0 source-level violations.

## Three things to know before reading any number

1. **Verified corpus: 19,458 utterances, ≈50.79 h total, ≈43.44 h clean-Finglish.**
   The 29 h figure is not reproducible from the released artifacts and is not
   reported anywhere here. See [`docs/limitations.md`](docs/limitations.md).
2. **13.3% of the training text is corrupted** — 10.5% is raw Persian script in
   the Finglish column. S3 is therefore a confounded ablation, not zero-shot.
3. **Generation truncates at 14.6 s.** Long-sentence CER partly measures
   truncation. The `hit_token_cap` column flags it per sample.

## Layout

```
configs/     evaluation.yaml, models.yaml
data/        manifests + reference audio
src/         all pipeline modules
adapters/    one class per TTS system (base.py defines the interface)
tests/       unit tests (26 for normalization)
results/     per_sample_results.csv, statistical_tests.*, leakage reports
figures/     PDF + PNG
tables/      LaTeX
```

## Scientific cautions honoured in the code

- CER is the primary Persian metric; WER is secondary because half-space
  convention distorts tokenization (§28.3, see `docs/persian_normalization.md`).
- The ASR floor on real speech is reported beside every system, so Whisper's own
  error is visible (§28.1–2).
- Speaker similarity is computed **only** for the single-speaker in-domain set;
  cross-speaker comparisons emit `NaN`, never 0 (§28.6, §28.8).
- Predicted MOS is never presented as human MOS (§28.4).
- Failed generations stay in the failure rate and are not quietly dropped
  (§28.11–12).
- Leaked samples are excluded from primary results and listed separately (§5).

## Tests

```bash
python -m pytest tests/ -q
```

## Credentials

No token is stored in this tree; all credentials are read from the environment
(see [Quick start](#quick-start)). The training script in the original project
root contained a plaintext Hugging Face token; that file is not part of this
repository and the token has been revoked — see `docs/project_inspection.md` §6.

## Audio samples

`demo_best/` holds the best-of side-by-side samples used in the write-up, and
`demo_output/` the raw synthesis output. Regenerate either with
`python src/demo_synthesize.py`.
