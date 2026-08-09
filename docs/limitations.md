# Limitations and Threats to Validity

Written to be quotable directly in the paper's limitations section. Every item
here is a measured or structural fact, not a hedge.

## 1. Verified training-data statistics (the 29-hour figure is not supported)

Measured directly from the released training tokens and reproducible with
`python src/inspect_project.py` (output: `results/project_inspection.json`):

| Quantity | Verified value |
|---|---|
| Utterances | **19,458** |
| Total audio | **≈ 50.79 hours** |
| Audio on clean-Finglish rows | **≈ 43.44 hours** |
| Mean / median / max utterance | 9.40 s / 8.36 s / 29.78 s |

Method: the released set is pre-tokenized with no audio column, but the SNAC
codes are recoverable from `input_ids`. SNAC 24 kHz has `encoder_rates`
[2,4,8,8] (=512) and coarsest `vq_stride` 4, so one 7-token group spans
2048 samples; `duration = n_groups × 2048 / 24000`. Cross-checked against
Orpheus's ~82 tokens/s rate (483 tokens ↔ 5.888 s = 82.0 tok/s ✓).

The project brief states ~29 h and the README "over 20 hours". **Neither is
reproducible from the released artifacts.** Per instruction, 29 hours is not
reported anywhere in this evaluation; only the verified figures above are used.
If an independent explanation reconciles the discrepancy — for example if a
subset was used for a different run, or if 29 h refers to a pre-filtering or
pre-deduplication count — it should be documented and the numbers revisited.

**Consequence:** RQ6 must be framed as a **≈43–51 h** result, not ~29 h. Still
low-resource for a 3B model, but not the original claim.

## 1b. Training-text composition

| Category | Rows | Share |
|---|---:|---:|
| Clean Finglish | 16,875 | **86.73%** |
| Fully Persian script | 2,036 | **10.46%** |
| Mixed Persian/Finglish | 396 | **2.04%** |
| Empty or single character | 150 | **0.77%** |

**Therefore Persian-script input (S3) is a confounded ablation, not a purely
zero-shot condition.** The model was trained on roughly 2,400 Persian-script
examples, so any Persian-script capability it shows has a direct training-data
explanation. Every statement about RQ4 must carry this qualification.

## 2. Cause of the text corruption

A bare `except:` in `dataset_finglish_generator.ipynb` wrote the **raw Persian
text** into the Finglish column whenever the transliteration API call failed;
`persian_sentences_to_finglish` also returns `[]` on error. This produced the
composition in §1b. A clean answer to RQ4 requires retraining on the 16,875
uncontaminated rows — which is the single most valuable follow-up experiment.

## 3. Reference audio is codec-reconstructed, not original

Held-out reference audio is produced by SNAC-decoding the stored codes, because
the original waveforms live only in the gated `saeedzou/PersianVox_NM`.

**Consequence:** the reference is a **codec ceiling**, not natural speech. This
is arguably the correct comparison for a codec-based synthesizer (it removes
the codec as a confound in MCD/F0/duration), but it is *not* a natural-speech
anchor and must not be presented as one in listening tests. Predicted-MOS and
naturalness numbers for the reference are upper bounds for *this codec*, not for
human speech. Obtaining gated access would fix this.

## 4. Generation is capped at 14.6 seconds

`max_new_tokens=1200` = 171 SNAC groups = **14.59 s**. But 15.89% of training
utterances (3,092) are longer, up to 29.8 s.

**Consequence:** long sentences truncate mid-utterance, and the resulting CER
measures truncation rather than pronunciation quality. Confirmed in the smoke
test: a 23.6 s reference produced exactly 14.592 s of audio and CER jumped to
0.453 while comparable shorter sentences scored 0.074–0.122. The `hit_token_cap`
flag is recorded per sample; long-sentence results must be read with it.

## 5. The transliterator is not the one used in training

The model was trained with `gpt-5-mini`. The configured endpoint does not serve
that model, so `gpt-4.1-mini` was selected by measuring reproduction of the
actual training transliteration on held-out training sentences:

| Policy | CER vs training Finglish |
|---|---|
| gpt-4.1-mini + few-shot | **0.084** (selected) |
| gpt-4.1 + few-shot | 0.094 |
| gpt-5.4-mini + few-shot | 0.108 |
| gpt-4.1-mini zero-shot | 0.104 |
| gpt-5.4-nano zero-shot | 0.265 |

**Consequence:** roughly 8% of characters in S1's input differ from what the
original pipeline would have produced. Part of the residual is the training
data's own inconsistency (`een`/`in`, `chaapkhane`/`chaapkhaaneh`), so 0.084 is
close to the intrinsic variance of the process rather than pure error. Still, a
small unknown share of S1's CER is transliteration mismatch, not model quality —
which biases *against* the proposed system.

## 6. Single ASR evaluator

Only Whisper large-v3 is used. Spec §8 asks for a second, Persian-specific ASR
system; no qualifying checkpoint has been confirmed, and substituting another
Whisper wrapper would not be independent.

**Consequence:** CER/WER measure the *pair* (TTS, Whisper). The ASR floor on
real reference speech is reported alongside every system so the evaluator's own
error is visible, but a second decoder would be needed to show the ranking is
not Whisper-specific.

## 7. Single speaker, single domain

All training and in-domain evaluation audio is one female speaker reading
magazine articles for the visually impaired. Results do not transfer to
multi-speaker synthesis, conversational speech, or other domains. The challenge
set partly addresses domain narrowness but is still text-only.

## 8. Baselines not evaluated

* **XTTS-v2** — Persian is not in its supported-language list. Spec §3.S7
  forbids silently mapping Persian to another language, so it is reported as
  unsupported rather than run.
* **Persian VITS / Glow-TTS / Tacotron** — no public checkpoint confirmed to
  meet the bar (valid model card, clear license, reproducible inference, no
  overlap with evaluation sentences).
* **ParsVoice** — no public checkpoint located.

**Consequence — scope every competitiveness claim accordingly.** `facebook/mms-tts-fas`
is the **only qualifying independent baseline** in this study. No claim of the
form "competitive with Persian TTS systems" is supportable; the supportable
claim is narrower: *"compared against MMS-TTS Persian, the only public Persian
checkpoint meeting our reproducibility bar, on identical sentences under an
identical protocol."* Adding a second independent baseline is the highest-value
way to strengthen the comparison.

## 9. Predicted MOS is not human MOS — and here it is actively misleading

This is not a hypothetical caution. Measured UTMOS on this data:

| System | UTMOS | Whisper LID = Persian | CER (in-domain) |
|---|---:|---:|---:|
| `orpheus_base` (no Persian adaptation) | **4.28** | **0%** | 0.41 |
| `ours_orpheus_finglish` | 3.51 | 94.6% | 0.102 |
| `mms_tts_fas` | 3.49 | 96.7% | 0.136 |
| `REFERENCE_codec` | **2.70** | 94.8% | 0.144 |

The **worst** system linguistically scores **highest**, and **real speech scores
lowest**. Two mechanisms:

1. UTMOS rates acoustic naturalness, not linguistic correctness. The unadapted
   base model emits fluent-sounding English-accented phonation, which the
   predictor likes; it has no way to know the speech is not Persian.
2. The reference is SNAC codec reconstruction (§3), and UTMOS penalizes codec
   artifacts — so the "natural speech" anchor is depressed by the codec, not by
   the speaker.

**Consequence:** predicted MOS must not be used to rank these systems, and any
naturalness claim requires the human listening study. Reporting UTMOS without
this table beside it would actively mislead. This is the strongest argument in
the study for running the listening evaluation.

## 9b. No human listening data

No listening study has been run. The human-evaluation package is complete and
ready, but **no listener data exists**, and the human results table is
deliberately empty rather than populated with plausible numbers. Predicted MOS
(UTMOS) is reported separately and never presented as a substitute (spec §28.4).

## 9c. Dataset B is text-only, and is not Common Voice

Spec §4.B prefers Mozilla Common Voice Persian. It could not be used:
`mozilla-foundation/common_voice_17_0` reports **zero splits** through the HF
datasets server ("The dataset is empty"), and the community mirror
`fsicoli/common_voice_17_0` is script-based and refused by the server. Neither
yields transcripts without a large scripted or gated download.

Dataset B is instead built from **`RohanAiLab/persian_daily_news`** — 500
sentences of Persian news text, a domain entirely distinct from the training
corpus, verified disjoint from the recovered training text.

**Limitation:** it is **text-only**. There is no reference audio, therefore
**no ASR floor, no speaker similarity, and no paired prosody** for Dataset B.
Those columns are NaN by construction. It answers exactly one question —
whether intelligibility generalizes to independent Persian content — and the
absence of an audio-bearing external corpus with an official test split remains
a real gap.

## 10. No git provenance

The project is not a git repository, so no commit hash can be recorded in the
reproducibility manifest. Model and dataset revision SHAs are recorded instead.

## 11. Training-run caveats

* One epoch only (4,865 steps), loss still falling (4.876 → 3.949) — the model
  is plausibly under-trained, which *strengthens* the low-resource claim but
  means the scale ablation should include a longer-training arm.
* `labels` is byte-identical to `input_ids` with **zero `-100` masking**, so the
  training loss covered the text prompt as well as the audio tokens. Whether
  this was intended is unclear; it should be stated in the method section.
* The LoRA adapts attention/MLP projections only (`modules_to_save: null`), so
  `embed_tokens` and `lm_head` remain **frozen English**. All Persian behaviour
  rides rank-64 updates over an English embedding table — a genuinely notable
  result, and the mechanistic core of RQ5.
