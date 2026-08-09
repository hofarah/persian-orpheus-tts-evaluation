# Persian Orpheus TTS — Evaluation Report

Auto-generated from computed artifacts. Sections whose inputs are missing say so explicitly; no placeholder numbers appear.

## 1. Experimental setup

- **Hardware:** NVIDIA GeForce RTX 3090 Ti (23.68 GB), 28 CPU cores, 67.2 GB RAM
- **OS / Python:** Linux-5.15.0-171-generic-x86_64-with-glibc2.35 / 3.11.10
- **Stack:** torch 2.5.1+cu124, transformers 4.55.4, peft 0.17.1, snac 1.2.1
- **Git commit:** n/a (project is not a git repository)
- **Precision:** bf16 (the LoRA was trained against an unquantized base, so bf16 is closer to the training condition than the project's 4-bit inference notebook)
- **Seeding:** per sample, `3407 + hash(sample_id) % 100000`

## 2. Datasets

**A — in-domain held-out:** 400 utterances, 49.9 min reference audio, 1 speaker.
  Split rule: contiguous 55% prefix used for training; evaluation drawn from the remainder (source-level, not random utterance)
  Reference audio: `snac_codec_reconstruction` — codec reconstruction, **not** original waveform.

**B — external:** 500 sentences from `RohanAiLab/persian_daily_news` (Persian news articles), mean 112.328 characters. Reference audio: none (text-only).
  Common Voice was attempted first and could not be used: mozilla-foundation/common_voice_17_0 reports zero splits via the datasets server; fsicoli/common_voice_17_0 is script-based and not served. Neither yields transcripts without a large scripted download.
  Supports intelligibility_generalization; does **not** support asr_floor, speaker_similarity, paired_prosody.

**C — challenge:** 320 authored sentences, 15 categories, text-only.

### Leakage audit

| Set | Rows | Clean | Overlap | Rate |
|---|---:|---:|---:|---:|
| in_domain_manifest | 400 | 400 | 0 | 0.0000% |
| external_manifest | 500 | 500 | 0 | 0.0000% |
| challenge_manifest | 320 | 319 | 1 | 0.3130% |

Source-level violations: **0** (held-out row index must be >= 19458).

**1 overlapping sentence(s) (`challenge_0126`) are excluded from every number in this report**, and from the LaTeX tables, statistics and challenge analysis. The challenge set therefore contributes 319 scored sentences, not 320.

## 3. Training corpus — measured

**Verified statistics** (reproducible via `src/inspect_project.py`):

| Quantity | Verified value |
|---|---|
| Utterances | **19458** |
| Total audio | **≈ 50.795 hours** |
| Audio on clean-Finglish rows | **≈ 43.443 hours** |

The project brief states ~29 hours and the README "over 20 hours"; neither is reproducible from the released artifacts, so **29 hours is not reported anywhere in this evaluation**. Only the verified figures above are used. RQ6 must be framed as a ≈43–51 h result.

**Training-text composition:**

| Category | Share |
|---|---:|
| Clean Finglish | **86.73%** |
| Fully Persian script | **10.46%** |
| Mixed Persian/Finglish | **2.04%** |
| Empty or single character | **0.77%** |

Cause: bare `except:` in dataset_finglish_generator.ipynb wrote raw Persian text into the Finglish column on API failure.

**Therefore Persian-script input (S3) is a confounded ablation, not a purely zero-shot condition.** The model was trained on ~2,400 Persian-script examples, so any Persian-script capability has a direct training-data explanation. Every RQ4 statement carries this qualification.

- **Generation cap:** 14.592 s (1200 tokens); 15.89% of training utterances are longer.

## 4. Main results

**Primary comparison.** `ours_orpheus_persian_script` is an input-representation *ablation* and is excluded from this table; it appears in the ablation section only. `facebook/mms-tts-fas` is the only qualifying independent baseline.

Error rates are **corpus-level** (total edits / total reference units) -- the length-weighted definition. A macro average is not reported as the headline because challenge references span 2-200 characters, and `edits/len(ref)` on a two-character sentence can exceed 100, letting a handful of one-word items dominate the mean. Median and stable-macro are given alongside for transparency.

| System | CER↓ | CER relaxed↓ | WER↓ | median CER | Persian LID↑ | RTF↓ | Fail% | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ours_orpheus_finglish` | 0.1293 | 0.1156 | 0.3666 | 0.1027 | 0.967 | 1.50 | 0.0 | 1219 |
| `REFERENCE_codec` | 0.1443 | — | — | 0.1294 | — | — | — | 400 |
| `mms_tts_fas` | 0.1515 | 0.1388 | 0.4491 | 0.1508 | 0.980 | 0.01 | 0.0 | 1219 |
| `ours_qwen3_tts_1.7b` | 0.2298 | 0.2121 | 0.6097 | 0.2203 | 0.576 | 0.51 | 0.0 | 1219 |
| `orpheus_base` | 0.4205 | 0.4144 | 0.8162 | 0.3562 | 0.030 | 1.09 | 0.0 | 1219 |

### Per dataset

| System | in-domain CER | external CER | challenge CER |
|---|---:|---:|---:|
| `ours_orpheus_finglish` | 0.1031 | 0.1158 | 0.2672 |
| `REFERENCE_codec` | 0.1443 | — | — |
| `mms_tts_fas` | 0.1361 | 0.1501 | 0.2027 |
| `ours_qwen3_tts_1.7b` | 0.2219 | 0.2305 | 0.2498 |
| `orpheus_base` | 0.4180 | 0.4393 | 0.3410 |

`REFERENCE_codec` exists only for the in-domain set, which is the only dataset with reference audio of the training speaker; its row is not comparable across columns.

### ASR floor (Whisper on real reference speech)

- **in_domain**: CER 0.1580 (95% CI [0.1472, 0.1695], n=400)

Every system CER above must be read against this floor: part of the measured error belongs to the ASR evaluator, not the synthesizer.

## 5. Statistical significance

Tests are run **separately per dataset**. The datasets differ in speaker, domain, reference-audio availability and sentence-length distribution, so pooling them would average over incomparable populations; the pooled row is retained only as a secondary summary.

### challenge

Friedman across systems on CER (strict): χ²=581.11, p=1.898e-124, Kendall's W=0.441, n=319 paired sentences.

| A | B | mean A | mean B | Δ | p (Holm) | effect size | sig |
|---|---|---:|---:|---:|---:|---:|:--:|
| `ours_orpheus_finglish` | `ours_orpheus_persian_script` | 1.9209 | 1.6644 | +0.2565 | 1.595e-42 | -0.905 | yes |
| `ours_orpheus_persian_script` | `ours_qwen3_tts_1.7b` | 1.6644 | 0.2881 | +1.3763 | 1.412e-41 | +0.897 | yes |
| `mms_tts_fas` | `ours_orpheus_persian_script` | 0.3142 | 1.6644 | -1.3502 | 2.022e-41 | -0.886 | yes |
| `orpheus_base` | `ours_orpheus_persian_script` | 0.3852 | 1.6644 | -1.2792 | 1.167e-27 | -0.727 | yes |
| `orpheus_base` | `ours_orpheus_finglish` | 0.3852 | 1.9209 | -1.5357 | 1.265e-25 | +0.702 | yes |
| `ours_orpheus_finglish` | `ours_qwen3_tts_1.7b` | 1.9209 | 0.2881 | +1.6328 | 3.327e-17 | -0.591 | yes |
| `mms_tts_fas` | `orpheus_base` | 0.3142 | 0.3852 | -0.0710 | 2.389e-14 | -0.520 | yes |
| `orpheus_base` | `ours_qwen3_tts_1.7b` | 0.3852 | 0.2881 | +0.0971 | 5.823e-12 | +0.478 | yes |
| `mms_tts_fas` | `ours_orpheus_finglish` | 0.3142 | 1.9209 | -1.6067 | 1.309e-10 | +0.441 | yes |
| `mms_tts_fas` | `ours_qwen3_tts_1.7b` | 0.3142 | 0.2881 | +0.0261 | 4.834e-04 | -0.236 | yes |

### external

Friedman across systems on CER (strict): χ²=1541.52, p=0.000e+00, Kendall's W=0.764, n=500 paired sentences.

| A | B | mean A | mean B | Δ | p (Holm) | effect size | sig |
|---|---|---:|---:|---:|---:|---:|:--:|
| `mms_tts_fas` | `ours_orpheus_persian_script` | 0.1524 | 0.4452 | -0.2928 | 1.853e-82 | -1.000 | yes |
| `ours_orpheus_finglish` | `ours_orpheus_persian_script` | 0.1176 | 0.4452 | -0.3276 | 6.010e-82 | -0.996 | yes |
| `mms_tts_fas` | `orpheus_base` | 0.1524 | 0.4207 | -0.2683 | 1.430e-81 | -0.994 | yes |
| `orpheus_base` | `ours_orpheus_finglish` | 0.4207 | 0.1176 | +0.3031 | 1.566e-81 | +0.994 | yes |
| `ours_orpheus_persian_script` | `ours_qwen3_tts_1.7b` | 0.4452 | 0.2308 | +0.2144 | 2.582e-79 | +0.981 | yes |
| `orpheus_base` | `ours_qwen3_tts_1.7b` | 0.4207 | 0.2308 | +0.1899 | 1.033e-70 | +0.933 | yes |
| `ours_orpheus_finglish` | `ours_qwen3_tts_1.7b` | 0.1176 | 0.2308 | -0.1132 | 8.234e-68 | -0.915 | yes |
| `mms_tts_fas` | `ours_qwen3_tts_1.7b` | 0.1524 | 0.2308 | -0.0784 | 8.363e-44 | -0.731 | yes |
| `mms_tts_fas` | `ours_orpheus_finglish` | 0.1524 | 0.1176 | +0.0349 | 1.155e-27 | +0.579 | yes |
| `orpheus_base` | `ours_orpheus_persian_script` | 0.4207 | 0.4452 | -0.0245 | 9.362e-05 | -0.204 | yes |

### in_domain

Friedman across systems on CER (strict): χ²=1100.51, p=5.857e-237, Kendall's W=0.679, n=400 paired sentences.

| A | B | mean A | mean B | Δ | p (Holm) | effect size | sig |
|---|---|---:|---:|---:|---:|---:|:--:|
| `ours_orpheus_finglish` | `ours_orpheus_persian_script` | 0.1076 | 0.3562 | -0.2485 | 5.505e-64 | -0.987 | yes |
| `mms_tts_fas` | `ours_orpheus_persian_script` | 0.1410 | 0.3562 | -0.2151 | 2.742e-63 | -0.980 | yes |
| `orpheus_base` | `ours_orpheus_finglish` | 0.3820 | 0.1076 | +0.2744 | 3.356e-62 | +0.970 | yes |
| `mms_tts_fas` | `orpheus_base` | 0.1410 | 0.3820 | -0.2410 | 2.056e-61 | -0.963 | yes |
| `ours_orpheus_finglish` | `ours_qwen3_tts_1.7b` | 0.1076 | 0.2255 | -0.1178 | 2.143e-54 | -0.912 | yes |
| `orpheus_base` | `ours_qwen3_tts_1.7b` | 0.3820 | 0.2255 | +0.1565 | 6.286e-48 | +0.855 | yes |
| `ours_orpheus_persian_script` | `ours_qwen3_tts_1.7b` | 0.3562 | 0.2255 | +0.1307 | 1.502e-46 | +0.846 | yes |
| `mms_tts_fas` | `ours_qwen3_tts_1.7b` | 0.1410 | 0.2255 | -0.0844 | 1.091e-40 | -0.795 | yes |
| `mms_tts_fas` | `ours_orpheus_finglish` | 0.1410 | 0.1076 | +0.0334 | 2.945e-20 | +0.557 | yes |
| `orpheus_base` | `ours_orpheus_persian_script` | 0.3820 | 0.3562 | +0.0258 | 2.879e-01 | +0.062 | no |

### ALL_pooled_secondary (secondary, pooled)

Friedman across systems on CER (strict): χ²=3123.25, p=0.000e+00, Kendall's W=0.630, n=1219 paired sentences.

| A | B | mean A | mean B | Δ | p (Holm) | effect size | sig |
|---|---|---:|---:|---:|---:|---:|:--:|
| `ours_orpheus_finglish` | `ours_orpheus_persian_script` | 0.5862 | 0.7350 | -0.1488 | 2.720e-185 | -0.967 | yes |
| `mms_tts_fas` | `ours_orpheus_persian_script` | 0.1910 | 0.7350 | -0.5440 | 8.439e-185 | -0.964 | yes |
| `orpheus_base` | `ours_orpheus_finglish` | 0.3987 | 0.5862 | -0.1875 | 1.378e-166 | +0.919 | yes |
| `ours_orpheus_persian_script` | `ours_qwen3_tts_1.7b` | 0.7350 | 0.2440 | +0.4910 | 3.927e-166 | +0.921 | yes |
| `mms_tts_fas` | `orpheus_base` | 0.1910 | 0.3987 | -0.2077 | 1.311e-152 | -0.880 | yes |
| `ours_orpheus_finglish` | `ours_qwen3_tts_1.7b` | 0.5862 | 0.2440 | +0.3422 | 2.209e-131 | -0.829 | yes |
| `orpheus_base` | `ours_qwen3_tts_1.7b` | 0.3987 | 0.2440 | +0.1547 | 9.037e-124 | +0.801 | yes |
| `mms_tts_fas` | `ours_qwen3_tts_1.7b` | 0.1910 | 0.2440 | -0.0530 | 4.141e-72 | -0.612 | yes |
| `mms_tts_fas` | `ours_orpheus_finglish` | 0.1910 | 0.5862 | -0.3952 | 1.326e-53 | +0.528 | yes |
| `orpheus_base` | `ours_orpheus_persian_script` | 0.3987 | 0.7350 | -0.3363 | 8.694e-18 | -0.288 | yes |

Paired Wilcoxon signed-rank, Holm-corrected within each dataset. Effect size is matched-pairs rank-biserial correlation.

## 6. Naturalness, speaker, prosody

### Predicted MOS (UTMOS)

> **Read this table with the LID and CER columns above.** On this data UTMOS is *anti-correlated* with Persian quality: the unadapted base model, whose output Whisper labels English 100% of the time, scores highest; real reference speech scores lowest (the codec reconstruction is penalized). UTMOS rates acoustic naturalness, not linguistic correctness. Do not rank systems by it — see `docs/limitations.md` §9.

| System | MOS_p | 95% CI | n |
|---|---:|---|---:|
| `orpheus_base` | 4.242 | [4.222, 4.260] | 1220 |
| `ours_qwen3_tts_1.7b` | 3.885 | [3.870, 3.901] | 1220 |
| `ours_orpheus_finglish` | 3.423 | [3.404, 3.443] | 1220 |
| `ours_orpheus_persian_script` | 3.403 | [3.383, 3.423] | 1220 |
| `mms_tts_fas` | 3.395 | [3.374, 3.415] | 1220 |
| `REFERENCE_codec` | 2.700 | [2.665, 2.735] | 400 |

### Speaker similarity (ECAPA, in-domain only)

Real held-out speech vs the same centroid: **0.7217** (n=380) — the ceiling.

| System | mean | median | 95% CI | n |
|---|---:|---:|---|---:|
| `ours_orpheus_finglish` | 0.7631 | 0.7773 | [0.7569, 0.7690] | 461 |
| `ours_orpheus_persian_script` | 0.7484 | 0.7602 | [0.7418, 0.7548] | 400 |
| `ours_qwen3_tts_1.7b` | 0.6137 | 0.6196 | [0.6091, 0.6182] | 400 |
| `orpheus_base` | 0.2836 | 0.2859 | [0.2769, 0.2903] | 400 |

Computed only for the single-speaker in-domain set; other datasets are NaN by design (spec §28.8).

### Prosody

| System | mean F0 (Hz) | MCD-DTW (dB) | F0 corr | dur. ratio |
|---|---:|---:|---:|---:|
| `mms_tts_fas` | 135.90 | 11.48 | 0.02 | 1.12 |
| `orpheus_base` | 210.73 | 9.11 | 0.08 | 1.57 |
| `ours_orpheus_finglish` | 241.19 | 6.76 | 0.17 | 1.01 |
| `ours_orpheus_persian_script` | 240.64 | 7.61 | 0.15 | 1.06 |
| `ours_qwen3_tts_1.7b` | 235.61 | 8.03 | 0.07 | 1.33 |

Paired measures (MCD, F0 correlation, duration ratio) are defined only for the in-domain set.

## 6b. Challenge set — five aggregations

A single mean utterance CER is **not** the challenge-set headline: references span ~2-200 characters and CER is `edits/len(ref)`, so a hallucinated transcription against a two-character reference can exceed 100 and move the mean of 320 by more than a point. Corpus-level is primary; the macro mean is shown so the distortion is visible rather than hidden. Repetition failures are retained here and counted in the failure analysis.

| System | corpus | median | macro | 95% CI (macro) | %CER>1 | corpus* | median* | %CER>1* |
|---|---:|---:|---:|:--:|---:|---:|---:|---:|
| `mms_tts_fas` | 0.2027 | 0.2174 | 0.3142 | [0.260, 0.380] | 2.2% | 0.1969 | 0.2113 | 0.0% |
| `ours_qwen3_tts_1.7b` | 0.2498 | 0.2400 | 0.2881 | [0.265, 0.314] | 0.9% | 0.2486 | 0.2375 | 0.0% |
| `ours_orpheus_finglish` | 0.2672 | 0.1316 | 1.9209 | [0.293, 4.311] | 2.8% | 0.1568 | 0.1304 | 1.0% |
| `orpheus_base` | 0.3410 | 0.3333 | 0.3852 | [0.325, 0.493] | 0.6% | 0.3387 | 0.3333 | 0.0% |
| `ours_orpheus_persian_script` | 0.5747 | 0.4839 | 1.6644 | [0.900, 2.617] | 6.6% | 0.5055 | 0.4739 | 3.0% |

\* excluding the `short_ambiguous` category, whose one- and two-word references are the source of the instability. The difference between the two halves of the table is itself a result.

## 7. Robustness by challenge category

Pooled over 5 systems: `mms_tts_fas`, `orpheus_base`, `ours_orpheus_finglish`, `ours_orpheus_persian_script`, `ours_qwen3_tts_1.7b`.

| Category | CER (corpus-level) | CER (macro) | n |
|---|---:|---:|---:|
| short_ambiguous | 8.2552 | 10.4250 | 95 |
| numbers | 0.4636 | 0.4648 | 100 |
| currency_units | 0.4290 | 0.4307 | 75 |
| dates_times | 0.4086 | 0.4227 | 100 |
| loanwords_codeswitch | 0.4050 | 0.4036 | 75 |
| difficult_phonemes | 0.3499 | 0.3567 | 100 |
| arabic_origin | 0.3242 | 0.3276 | 75 |
| ezafe | 0.3033 | 0.3001 | 100 |
| names_places | 0.2891 | 0.2891 | 100 |
| exclamation_command | 0.2755 | 0.2881 | 100 |
| halfspace | 0.2602 | 0.2581 | 100 |
| emotion_style | 0.2568 | 0.2612 | 100 |
| everyday_news | 0.2556 | 0.2557 | 200 |
| question | 0.2481 | 0.2503 | 125 |
| long_multiclause | 0.2324 | 0.2312 | 150 |

Corpus-level = total edit distance / total reference length. `short_ambiguous` exceeds 1.0 under both definitions because its one- and two-word references are shorter than the hallucinated output they are compared against; the gap between the two columns is the short-reference distortion itself.

## 8. Human evaluation

**No listener data collected.** No human ratings exist. This table is deliberately empty rather than populated with invented numbers.

## 8b. Qwen3-TTS (`ours_qwen3_tts_1.7b`)

- **Requested checkpoint:** `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`
- **Actual initialization:** `Qwen/Qwen3-TTS-12Hz-1.7B-Base`
  - Reason: CustomVoice is the OUTPUT format of this SFT script (it sets tts_model_type=custom_voice and populates spk_id); Base is the officially documented FT target.
- **Official code commit:** `022e286b98fbec7e1e916cb940cdf532cd9f488e`
- **Tuning:** full fine-tuning (official trainer has no LoRA path) — **1,928,677,440 trainable parameters**
- **Text representation:** finglish (identical strings to `ours_orpheus_finglish`)
- **Hyperparameters:** lr 2e-06, effective batch 4, 2 epochs, grad-clip 1.0, seed 3407, bf16, attn `sdpa`
  - Attention deviation: official script hard-codes flash_attention_2; unavailable in this environment, sdpa is exact

### Training-exposure difference (NOT identical to Orpheus)

| | Orpheus | Qwen |
|---|---:|---:|
| Train samples | 19,458 | 19,108 |
| Audio hours | 51.7239 | 50.6776 |

Qwen saw **350 fewer** samples (1.799%): 200 held out for checkpoint selection and 150 excluded for unusable transcripts.

**Root cause of the excluded rows:** HF datasets map(batched=True, batch_size=20) character-scattering an API error string. Concatenating their transcripts in corpus order reconstructs `"An error occurred: l"` across 6 contiguous runs of 20 rows + 4 isolated rows. Their audio and Persian text are intact; only the Finglish column was destroyed.

> Do not describe the Qwen and Orpheus training sets as identical. They share 19,108 of 19,458 rows byte-for-byte; Orpheus saw an additional 350 rows (200 later held out by Qwen for checkpoint selection + 150 with unusable transcripts).

### Checkpoint selection

Rule (pre-registered, docs/qwen3_tts_audit.md §8): lowest validation CER; tie-break highest ECAPA speaker similarity within 0.005 CER.

Orpheus saw **19,458** sample presentations in its single epoch. Qwen epoch 0 saw **19,108** — **350 fewer (1.80%)**. Epoch 0 is therefore the *closest available* checkpoint to Orpheus's one-epoch data exposure, **not exact parity**.

| Checkpoint | presentations | vs Orpheus | val loss | CER | spk sim | fail | abnormal dur |
|---|---:|---:|---:|---:|---:|---:|---:|
| `checkpoint-epoch-0` | 19,108 | -350 | 7.54971 | 0.2196 | 0.62739 | 0.0 | 0.0 |
| `checkpoint-epoch-1` | 38,216 | +18,758 | 7.4973 | 0.20955 | 0.62963 | 0.0 | 0.0 |

**Selected: `checkpoint-epoch-1`** — lowest validation CER (0.20955).
- Checkpoint path: `/work/checkpoints/qwen3_tts/checkpoint-epoch-1`
- `model.safetensors` SHA-256: `01b5d06a237d4857a965d9a0fa2abaacf920a1901ed5429eaf25a95a031c4566` (3,833,402,520 bytes)
- `config.json` SHA-256: `325b9a83568605629b4c692d37c3c37c258e931652676c56ff1ba56af4b1fa01`
  Every Qwen number in this report was produced by these exact weights.
The selection split is the corpus tail, disjoint from all three evaluation datasets, and no test result was consulted.

> **Exposure caveat.** The selected checkpoint saw **38,216 sample presentations against Orpheus's 19,458** — +18,758 (+96%). The pre-registered rule optimizes validation CER, not exposure comparability, so the winner is **not** the exposure-comparable checkpoint. `checkpoint-epoch-0` (19,108 presentations, 350 fewer than Orpheus) is the closest available on that axis and its full metrics are in the table above, so both readings are available.

### Comparability caveats

1. **Not method-matched.** Full fine-tuning (~1.93B trainable) vs the Orpheus LoRA (~60M) — about 32x more trainable parameters. The official Qwen trainer has no LoRA path.
2. **Training sets differ slightly** — 19,108 vs 19,458 rows.
3. **Persian is not in Qwen's supported language list** (zh/en/ja/ko/de/fr/ru/pt/es/it), so like Orpheus it is being adapted outside its language set.
4. **Different speaker mechanism** — a dedicated embedding slot plus `ref_audio`, versus Orpheus's `female1:` prompt tag.
5. **Different codec** — Qwen3-TTS-Tokenizer-12Hz vs SNAC 24 kHz, so the `REFERENCE_codec` anchor is a SNAC ceiling and is not a Qwen codec ceiling.
6. **Model size** — 1.7B vs 3.2B.

A Qwen win is therefore **not attributable to architecture alone**.

## 9. Limitations

See [`../docs/limitations.md`](../docs/limitations.md) in full. The three that most affect interpretation:

1. **The corpus is ~50.8 h, not 29 h** — RQ6's low-resource framing must be restated.
2. **13.3% of training text is corrupted**, 10.5% of it raw Persian script — so the Persian-script condition is a *confounded* ablation, not a zero-shot test.
3. **Generation truncates at 14.6 s** while 15.9% of training utterances are longer — long-sentence CER partly measures truncation. The `hit_token_cap` column flags affected samples.

**Baseline scope.** `facebook/mms-tts-fas` is the **only qualifying independent baseline** in this study: XTTS-v2 does not support Persian, and no public Persian VITS/Glow-TTS/Tacotron checkpoint was confirmed to meet the reproducibility bar. No claim of the form "competitive with Persian TTS systems" is supportable. The supportable claim is narrower: *compared against MMS-TTS Persian on identical sentences under an identical protocol.*

Also: a single ASR evaluator, codec-reconstructed rather than original reference audio, and a transliterator ~0.084 CER away from the one used in training (a bias *against* the proposed system).

## 10. Reproduction

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=... OPENAI_BASE_URL=... EVALUATION_DEVICE=cuda
bash scripts/run_smoke.sh     # gate
bash scripts/run_all.sh       # full pipeline, resumable
```

## 11. Artifacts

- `results/per_sample_results.csv` — per-sample long-form table
- `results/statistical_tests.{json,csv}` — paired tests, effect sizes
- `results/data_leakage_{report.csv,summary.json}` — overlap audit
- `results/project_inspection.json` — reproduced corpus measurements
- `results/{speaker_similarity,mos_summary,prosody_summary}.json` — metric summaries
- `results/environment.json` — hardware/software capture
- `figures/*.{pdf,png}` — publication figures
- `tables/*.tex` — LaTeX tables
- `logs/generation.log` — generation log
