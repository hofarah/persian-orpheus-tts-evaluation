# Qwen3-TTS — Implementation Audit and Execution Plan

Audit date: 2026-07-31. Sources: the official HF model cards, the official
GitHub repo `QwenLM/Qwen3-TTS` (12,707 stars), and the actual training code.
Nothing below is inferred from the model name.

---

## 1. The requested checkpoint is NOT a fine-tuning initialization

**Requested:** `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`
**Verdict:** technically unsuitable as an SFT starting point. Use
`Qwen/Qwen3-TTS-12Hz-1.7B-Base`.

### Evidence (four independent sources, all agreeing)

**(a) Official model card, released-models table**

| Model | Card text |
|---|---|
| `…1.7B-Base` | "Base model capable of 3-second rapid voice clone from user audio input; **can be used for fine-tuning (FT) other models**." |
| `…1.7B-CustomVoice` | "Provides style control over target timbres via user instructions; supports 9 premium timbres…" — **no fine-tuning statement** |

**(b) Official fine-tuning README title**

> `## Fine Tuning Qwen3-TTS-12Hz-1.7B/0.6B-Base`

The document is scoped to Base. Its worked example passes
`--init_model_path Qwen/Qwen3-TTS-12Hz-1.7B-Base`.

**(c) `finetuning/sft_12hz.py:35` — the default**

```python
parser.add_argument("--init_model_path", type=str,
                    default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
```

**(d) Decisive: fine-tuning Base *produces* a CustomVoice model.**

`sft_12hz.py` at checkpoint-save time does:

```python
config_dict["tts_model_type"] = "custom_voice"          # <- sets the OUTPUT type
talker_config["spk_id"] = {args.speaker_name: 3000}     # <- registers new speaker
talker_config["spk_is_dialect"] = {args.speaker_name: False}
...
state_dict['talker.model.codec_embedding.weight'][3000] = target_speaker_embedding
```

And the two configs confirm the direction of travel:

| | `tts_model_type` | `talker_config.spk_id` |
|---|---|---|
| **Base** | `"base"` | `{}` — **empty** |
| **CustomVoice** | `"custom_voice"` | `{serena: 3066, vivian: 3065, uncle_fu: 3010, ryan: 3061, aiden: 2861, ono_anna: 2873, sohee: 2864, eric: 2875, dylan: 2878}` |

**CustomVoice is the output format of this exact training script, not an input
to it.** Initializing from CustomVoice would:

1. **Destroy the 9 shipped timbres** — the script *replaces* the whole `spk_id`
   dict with `{speaker_name: 3000}`, leaving those speakers' embedding rows
   present in the weight matrix but unreachable by name.
2. **Fight the instruction conditioning** — CustomVoice is tuned for
   instruction-driven style control; the Base SFT recipe has no instruction
   channel, so training would push against that conditioning with no mechanism
   to preserve it.
3. **Write into an occupied region** of `codec_embedding.weight`. Slot 3000 sits
   inside CustomVoice's allocated speaker band (2861–3066); the script assumes
   the unallocated Base layout.

### Decision (recorded in every artifact)

| Field | Value |
|---|---|
| Experiment / model ID | **`ours_qwen3_tts_1.7b`** |
| Requested checkpoint | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` |
| **Actual initialization** | **`Qwen/Qwen3-TTS-12Hz-1.7B-Base`** |
| Reason | official FT target; CustomVoice is the SFT *output* format |
| Audio tokenizer | `Qwen/Qwen3-TTS-Tokenizer-12Hz` |
| Resulting model type | `custom_voice` (produced by SFT), speaker `fa_female1` |

---

## 2. Persian is not a supported language

The official language list is **Chinese, English, Japanese, Korean, German,
French, Russian, Portuguese, Spanish, Italian** — ten languages, **Persian is
absent**.

This is *not* a reason to skip the experiment, and it differs from the XTTS-v2
exclusion: XTTS-v2 was excluded because we would have had to *infer* Persian at
inference from a model with no Persian training. Here we are **training on
Persian**, which is precisely the same adaptation question the Orpheus
experiment asks (English-centric base → Persian). It makes Qwen a genuinely
apt second data point for RQ5/RQ6.

It must nonetheless be reported: both systems under comparison are being adapted
*out of their supported language set*.

---

## 3. Method mapping — Orpheus vs Qwen (a material difference)

| | Orpheus (existing) | Qwen3-TTS (official trainer) |
|---|---|---|
| Tuning | **LoRA** r=64, α=64, 7 proj modules | **Full fine-tuning** — `AdamW(qwen3tts.model.parameters())` |
| Trainable params | ~60 M of 3.2 B | ~1.7 B of 1.7 B |
| Precision | bf16 | bf16 (`Accelerator(mixed_precision="bf16")`) |
| Grad accumulation | 4 | 4 (hard-coded in the script) |
| Grad clipping | — | 1.0 |
| LR | 2e-4 | 2e-6 (README) / 2e-5 (script default) |
| Loss | causal LM over all tokens | `outputs.loss + 0.3 * sub_talker_loss` |
| Codec | SNAC 24 kHz, 7 tokens/frame | Qwen3-TTS-Tokenizer-12Hz, 16 codebooks |
| Speaker | prompt tag `female1:` | dedicated embedding slot 3000 + `ref_audio` |

**The official Qwen trainer has no LoRA path.** Per the instruction not to blindly
copy Orpheus-specific LoRA settings into a different architecture, and not to
implement an unrelated trainer when the official one works, we use the official
full-FT trainer and **report the difference explicitly** rather than claiming
parity.

**Data exposure is close but not identical.** Orpheus saw 19,458 sample
presentations in its single epoch; Qwen epoch 0 sees 19,108 -- **350 fewer
(1.80%)**, comprising 200 rows held out for checkpoint selection and 150 rows
whose Finglish transcripts were destroyed upstream. Epoch 0 is described
throughout as the **closest available checkpoint to Orpheus's one-epoch data
exposure**, never as exact parity.

**This asymmetry must appear in every comparative claim:** Qwen updates ~28×
more parameters than the Orpheus LoRA. A Qwen win would not be attributable to
architecture alone.

---

## 4. Data requirements and the parity problem

Official JSONL schema (`finetuning/README.md`):

```jsonl
{"audio": "./data/utt0001.wav", "text": "...", "ref_audio": "./data/ref.wav"}
```

then `prepare_data.py` adds `audio_codes` via the 12 Hz tokenizer.

**Constraint discovered:** the Orpheus training set
(`David-ger/Persian-tts-finglish-orpheus`) is **pre-tokenized SNAC codes with no
audio column**. Qwen needs actual WAV files. Source of parity:
**`David-ger/Persian-tts-finglish`** (3.77 GB) — the same 19,458 rows *with*
`audio`, `text` (Persian), `mannual` and `text_gpt5_mini` (Finglish). Row order
is identical, so sample membership can be matched exactly and audited.

`ref_audio`: the README strongly recommends one identical reference for all
samples. Our corpus is single-speaker (`female1`), so this is satisfied
naturally — one clean held-in utterance will be chosen and its checksum recorded.

**Single-speaker FT is the only supported mode** ("Multi-speaker fine-tuning …
will be supported in future releases"), which matches our corpus exactly.

---

## 5. Text representation — to be decided by measurement, not assumption

Qwen tokenizes text with its own processor (`dataset.py:97`). Unlike Orpheus it
has no Finglish-specific training. Three candidates will be measured on the full
training text before the primary is chosen:

1. original Persian script
2. normalized Persian (`normalize_persian.normalize_strict`)
3. the existing Finglish

Metrics: unknown/fallback token rate, tokens per character, tokens per sentence,
extreme lengths, round-trip fidelity (decode→compare), ZWNJ survival, Persian
vs Arabic ی/ک handling, digit handling. **The representation that round-trips
Persian correctly wins**, and the decision is documented. Orpheus's choice is
not inherited by default.

---

## 6. Hardware feasibility — the current blocker

Measured GPU state:

| GPU | Total | Free | Status |
|---|---|---|---|
| 0 — RTX 3090 | 24,576 MiB | **4,417 MiB** | 3 foreign processes (19.7 GB) — **not usable** |
| 1 — RTX 3090 Ti | 23,028 MiB | 15,085 MiB | **97% busy** with the Orpheus run (~7 h left) |

VRAM estimate, full FT of 1.7 B, all-bf16 (weights + grads + AdamW m,v):

```
weights 3.4 GB + grads 3.4 GB + optimizer states 6.8 GB ≈ 13.6 GB + activations
```

That fits GPU 1's 15 GB **only at small batch size** — the README's
`--batch_size 32` will OOM; the script's own default of 2 is realistic, possibly
with gradient checkpointing.

**GPU 0 at 4.4 GB free cannot train this model**, so the instruction "run it on
GPU 0 if needed" cannot be satisfied as stated while those foreign processes
hold 19.7 GB. Training is therefore sequenced **after** the Orpheus pipeline
releases GPU 1 — which also guarantees the existing experiment is not disturbed.

---

## 7. Execution plan

| # | Stage | GPU | Notes |
|---|---|---|---|
| 1 | Audit (this document) | — | done |
| 2 | Download audio corpus (3.77 GB) | — | **running now** |
| 3 | Dataset audit + WAV extraction, checksums | — | CPU |
| 4 | Tokenizer study, pick text representation | — | CPU |
| 5 | Build JSONL + `ref_audio`, freeze manifest hash | — | CPU |
| 6 | Extract `audio_codes` (`prepare_data.py`) | GPU | after Orpheus |
| 7 | Smoke train on ~200 samples; verify loss ↓, save/reload, audible output | GPU | gate |
| 8 | Full SFT, periodic checkpoints | GPU | |
| 9 | Checkpoint selection on validation split | GPU | criteria pre-registered |
| 10 | Register `ours_qwen3_tts_1.7b` adapter; input-parity audit | — | |
| 11 | Generate all 3 datasets (400+320+500 = 1,220) | GPU | |
| 12 | All metrics, statistics, figures, tables, report | GPU+CPU | |

**Isolation guarantees:** new paths only —
`work/qwen3_tts/`, `work/checkpoints/qwen3_tts/`,
`work/generated/ours_qwen3_tts_1.7b/`, `work/logs/qwen3_tts_*.log`.
No existing Orpheus/MMS audio, manifest, cache, or result file is written.
Qwen enters the shared results only additively, after its own generation.

---

## 8. Pre-registered checkpoint-selection rule (set before any test-set look)

Selection uses the **validation split only**, never Dataset A/B/C test results:

1. Hard filters: generation failure rate ≤ 5%, no NaN/Inf, ≥95% non-empty audio.
2. Primary: lowest **validation CER** (Whisper large-v3, same config as Orpheus).
3. Tie-break (within 0.005 CER): highest ECAPA speaker similarity to centroid.
4. Second tie-break: lowest abnormal-duration rate.

All candidate scores are recorded in `results/qwen3_checkpoint_selection.csv`
whether or not they win.

---

## 8b. Selection outcome and its exposure consequence

The pre-registered rule selected **`checkpoint-epoch-1`** on lowest validation
CER (0.2096 vs 0.2196; the 0.0101 gap exceeds the 0.005 tie threshold, so the
primary criterion decided it outright and no tie-break was invoked). Both CER
and speaker similarity favoured epoch 1, so the candidates did not disagree.

**Consequence to report.** The winner saw **38,216 sample presentations against
Orpheus's 19,458 — roughly 96% more data exposure.** The rule optimizes
validation CER, not comparability, and was applied without consulting any test
result. Both checkpoints' full metrics are reported so the exposure-comparable
reading (`checkpoint-epoch-0`, 19,108 presentations) remains available to the
reader.

| Checkpoint | Presentations | vs Orpheus | val loss | CER | Spk sim | Fail | Abn dur |
|---|---:|---:|---:|---:|---:|---:|---:|
| epoch-0 | 19,108 | −350 (−1.8%) | 7.5497 | 0.2196 | 0.6274 | 0.0 | 0.0 |
| **epoch-1 (selected)** | 38,216 | +18,758 (+96%) | 7.4973 | **0.2096** | 0.6296 | 0.0 | 0.0 |

---

## 9. Known threats to validity for this arm

1. **Full FT vs LoRA** — ~28× more trainable parameters than the Orpheus arm.
2. **Persian unsupported** by the base model's language set.
3. **Different codec** (12 Hz multi-codebook vs SNAC 24 kHz 7-token) — output
   sample rate and codec ceiling differ, so the `REFERENCE_codec` anchor is a
   *SNAC* ceiling and is not a Qwen-specific ceiling.
4. **Different speaker mechanism** — dedicated embedding + `ref_audio` vs a
   prompt tag.
5. **Model size** — 1.7 B vs 3.2 B.
6. Training-time/cost asymmetry to be recorded, not hidden.
7. **Selected-checkpoint exposure** -- the chosen checkpoint (epoch 1) saw ~96%
   more sample presentations than Orpheus's single epoch. Epoch 0 is the
   exposure-comparable alternative and is reported alongside.
