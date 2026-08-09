# Evaluation Protocol

The frozen procedure. Change this file only before a run, never after seeing
results (spec §18.12).

## Research questions and how each is answered

| RQ | Question | Evidence |
|---|---|---|
| RQ1 | Persian intelligibility | CER/WER vs Whisper large-v3, reported against the ASR floor on the codec-reconstructed reference |
| RQ2 | Naturalness | UTMOS predicted MOS + the (not yet run) listening study |
| RQ3 | Native accent / prosody | Speech language-ID rate, F0/energy/pause statistics, H3 listening scale |
| RQ4 | Effect of Finglish input | S1 vs S3 — **confounded**, see below |
| RQ5 | Effect of LoRA adaptation | S1 vs S2, identical input string, LoRA the only difference |
| RQ6 | Low-resource effectiveness | S1 vs S4 (MMS) — the **only** qualifying independent baseline; reframed for the verified ≈50.79 h / ≈43.44 h clean corpus, never 29 h |
| RQ7 | Robustness | Challenge set, 15 categories, per-category CER/LID/failure |
| RQ8 | Efficiency | RTF, latency, peak GPU memory, failure rate |

**RQ4 carries a standing caveat.** 10.46% of training rows contained fully
Persian-script text (plus 2.04% mixed) because of a bare `except:` in the data
pipeline. S3 therefore measures *what the shipped model does with Persian
input*, not a zero-shot romanization ablation. Any RQ4 claim must state this.

## Fairness rules (spec §18)

1. Every system receives the same semantic Persian sentence.
2. The exact string handed to each model is stored per sample in
   `actual_model_input` and is auditable in `per_sample_results.csv`.
3. No system receives manually corrected text while others receive raw text.
4. Shared Persian normalization runs before any model-specific processing.
5. Model-specific transformations are declared in `configs/models.yaml`
   (`input_form`) and documented in `baseline_notes.md`.
6. Generation hyperparameters are **not** tuned on the test sets. The values are
   the project's own shipped defaults.
7. No output is cherry-picked. Failures stay in the failure rate.
8. The full predetermined benchmark is used for primary results.
9. Leaked samples are excluded from primary results and listed separately.

## Sampling and determinism

`temperature=0.6`, `top_p=0.95`, `repetition_penalty=1.1`,
`max_new_tokens=1200`, `eos_token_id=128258`, bf16, batch size 1.

Sampling is stochastic, so each sample is seeded `3407 + hash(sample_id) % 100000` —
deterministic per sentence, independent across sentences. The project's notebook
sets no seed at all; this is an addition, recorded as such.

**Single-sample caveat:** one sample is drawn per sentence per system. With
temperature 0.6 the per-sentence variance is real, but it averages out over
400–720 sentences and the pairing (same sentences for all systems) removes it
from between-system comparisons.

## Audio handling (spec §7)

- Raw waveform saved at each system's native rate (Orpheus 24 kHz, MMS 16 kHz).
- An evaluation copy resampled to a common 24 kHz.
- **No loudness normalization before metrics.** Amplitude-dependent measures
  (clipping, energy) need the original. Loudness normalization is applied only
  to human-listening copies, at −23 LUFS, and recorded.
- Every output validated: exists, non-empty, finite, valid rate, duration in
  [0.15 s, 60 s], not silent, clipping < 1%.
- Retries bounded at 2 and counted; failures recorded, never silently retried.

## Metrics

**Aggregation.** Corpus-level CER (total edits / total reference characters) is
the primary aggregate. Macro means over utterances are reported alongside but
are not the headline: challenge references span ~2-200 characters, and
`edits/len(ref)` on a two-character reference can exceed 100. The challenge set
additionally reports median, a sentence-resampled 95% bootstrap CI, and the
share of utterances with CER > 1, each with and without the `short_ambiguous`
category (`src/challenge_report.py`).

**Per-dataset reporting.** All paired tests are run separately for `in_domain`,
`challenge`, and `external`. A pooled figure is retained only as
`ALL_pooled_secondary` and is not used for claims, because the datasets differ
in reference length, domain, and reference availability.

**Primary: CER.** Persian half-space convention distorts word tokenization, so
WER partly measures the ASR system's spacing habits (spec §28.3). Both strict
and relaxed variants are reported; the gap quantifies the orthographic
component. See `persian_normalization.md`.

**ASR floor.** The same Whisper pipeline is run over the `REFERENCE_codec`
recordings — SNAC reconstructions of held-out audio, **not** original natural
speech. It bounds what the evaluator achieves on this material, and every
reported CER must be read against it. It is *not* a naturalness ceiling for
human speech.

**Speaker similarity.** ECAPA-TDNN cosine against a centroid of 20 reference
utterances, in-domain only. The distribution of held-out `REFERENCE_codec`
utterances against the same centroid gives the (codec) ceiling. Systems that do
not target this speaker — and datasets with no reference — emit NaN, never 0;
`models.yaml` declares this per system via `targets_training_speaker`.

**Prosody.** Paired measures (MCD-DTW, F0 RMSE in semitones, F0 correlation,
V/UV error, duration ratio) only for the in-domain set, where text and speaker
match. Descriptive measures everywhere.

**Predicted MOS.** UTMOS, reported in its own column, never presented as human
MOS. DNSMOS, if enabled, is flagged as not designed for TTS naturalness.

## Statistics (spec §16)

All systems synthesize the same sentences, so all tests are paired:
Friedman omnibus → Wilcoxon signed-rank post-hoc → Holm correction. Effect sizes
(matched-pairs rank-biserial; Kendall's W) reported alongside every p-value.
Sentence-level percentile bootstrap (10,000 resamples) for CIs, resampling
sentences so pairing across systems is preserved. Corpus-level is the primary
rate; macro-average and median are reported alongside.

For human MOS: individual ratings preserved, bootstrap clustered by listener,
crossed mixed-effects model (system fixed; listener and sentence random).

## Execution order

```
1  inspect        docs/project_inspection.md
2  datasets       prepare_datasets -> challenge_set -> fill_finglish -> check_leakage
3  smoke  (GATE)  run_smoke -> smoke_asr        # must pass before stage 4
4  generate       generate_audio --resume
5  metrics        run_metrics, evaluate_speaker, evaluate_prosody, evaluate_mos
6  statistics     statistics
7  report         results/evaluation_report.md
```

Stage 3 is a hard gate: full generation does not start until smoke outputs are
validated both structurally and by ASR.

## What would invalidate these results

- Discovering the held-out split is not source-disjoint (checked: 0 violations).
- Whisper systematically mis-transcribing one system's voice quality more than
  another's — mitigated by the ASR floor but not eliminated without a second ASR.
- Transliteration mismatch dominating S1's CER (bounded at ~0.084 character
  deviation from the training transliterator, biasing *against* S1).
- Truncation being read as pronunciation failure on long sentences — flagged
  per sample via `hit_token_cap`.
