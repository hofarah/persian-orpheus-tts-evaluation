# Project Inspection Report (Stage 1)

**Inspection date:** 2026-07-31
**Inspected tree:** `/home/farahmand/Documents/persian_orpheus_tts-main`
**Status:** Inspection complete. **Execution blocked** — see §7.

All facts below were read from repository files or the public Hugging Face API on the
inspection date. Nothing here is inferred from the paper draft or assumed. Items that
could not be verified are marked **UNVERIFIED** with the exact command needed to resolve them.

---

## 1. Repository contents

The repository is **flat, 7 files, no package structure, no tests, not a git repository**
(`git rev-parse` fails; there is no `.git/`). Consequence: **no commit hash is available for
the reproducibility manifest** (requirement §21). See §7.6.

| File | Role |
|---|---|
| `README.md` | Project description. **Its usage snippet is wrong** — see §5.1. |
| `pretrain.py` | Full-finetune / continued-pretrain script (FSDP). **Not** the script that produced the released model. Reads `config.yaml`, **which is absent**. |
| `finetune-orpheus.py` | The LoRA fine-tune script that produced the released adapter. |
| `inference_Orpheus_(3B)_TTS.ipynb` | 25 cells. **The authoritative inference implementation.** |
| `dataset_finglish_generator.ipynb` | Persian→Finglish conversion + training-set construction. |
| `example.wav` | Single demo output, 73 KB. |
| `kiosk_voice_assistant_ieee_revised.tex` | IEEE paper draft (not yet cross-checked against measurements). |

---

## 2. Model stack (confirmed)

### 2.1 Base model
- **Checkpoint:** `unsloth/orpheus-3b-0.1-ft`
- **Architecture:** `LlamaForCausalLM` (confirmed via adapter's `auto_mapping.base_model_class`)
- Loaded in the notebook via `FastLanguageModel.from_pretrained(..., max_seq_length=3000, load_in_4bit=True)`

### 2.2 LoRA adapter (the proposed model)
- **Checkpoint:** `David-ger/Orpheus-llama3b-fa-finetuned-gpt5-mini-4865`
- **Public, not gated.** Revision `9fc672aba5f764a6ed15cce147ef7bcbfd1124e8`, last modified 2025-10-24.
- Loaded via `PeftModel.from_pretrained(base_model, <adapter>)`

From `adapter_config.json`:

| Field | Value |
|---|---|
| `peft_type` | LORA |
| `r` | 64 |
| `lora_alpha` | 64 |
| `lora_dropout` | 0 |
| `target_modules` | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| `use_rslora` / `use_dora` | false / false |
| `modules_to_save` | **null** |
| `trainable_token_indices` | **null** |

Adapter repo files: `adapter_model.safetensors` (389.07 MB), `optimizer.pt` (198.01 MB),
`tokenizer.json` (22.85 MB), `trainer_state.json`, `training_args.bin`.

> **Finding F1 — the adapter is attention/MLP-only.** `modules_to_save` is null, so
> `embed_tokens` and `lm_head` are **not** adapted or saved. All Persian behaviour is carried
> by rank-64 updates on the projection matrices over the **frozen English embedding table**.
> This is a genuinely interesting scientific result and is the mechanistic core of RQ5 — it
> should be stated explicitly in the paper.

> **Finding F2 — `optimizer.pt` is published.** The repo ships a 198 MB optimizer state. This
> is a raw `save_steps` checkpoint dump, not a curated release. Harmless scientifically but
> it doubles download size and should be removed from a public release.

### 2.3 Audio codec
- **Checkpoint:** `hubertsiuzdak/snac_24khz` (SNAC), loaded on **CPU** in the notebook.
- **Sample rate: 24 000 Hz. Mono.** This is the native output rate — the README's `22050`
  (§5.1) is wrong.

### 2.4 Token protocol (read from notebook cells 4, 10, 12)

| Constant | Value | Meaning |
|---|---|---|
| 128259 | start-of-human / sequence prefix |
| 128009, 128260 | end-of-text + end-of-human suffix |
| 128257 | START_OF_SPEECH |
| 128258 | END_OF_SPEECH (also `eos_token_id` at generation) |
| 128263 | padding token (**left**-padded) |
| 128266 | AUDIO_BASE — offset subtracted from audio tokens |
| 4096 | SNAC codebook size |

**Frame layout:** audio tokens come in **groups of 7**, de-interleaved into 3 SNAC layers with
per-slot offsets of `i*4096`:

```
L1 (coarse) : g0
L2          : g1 - 1*4096 , g4 - 4*4096
L3 (fine)   : g2 - 2*4096 , g3 - 3*4096 , g5 - 5*4096 , g6 - 6*4096
```

Any group containing an index outside `[0, 4096)` is invalid — the notebook clamps
(`_clamp`) or drops (`drop_invalid_groups`) it. **The invalid-group count is a directly
usable codec-failure signal and will be recorded per utterance** (requirement §13).

### 2.5 Prompt format
```
f"female1: {finglish_text}"
```
tokenized, then wrapped: `[128259] + input_ids + [128009, 128260]`, left-padded with 128263.

> **Finding F3 — the speaker tag `female1` is hard-coded** in `generate_audio()`. It is not a
> parameter. The model is effectively **single-speaker**, which is consistent with the source
> corpus (§4.1) and **makes speaker-similarity evaluation (§11) scientifically valid** against
> a single target-speaker centroid.

### 2.6 Generation hyperparameters (as shipped)
`max_new_tokens=1200`, `do_sample=True`, `temperature=0.6`, `top_p=0.95`,
`repetition_penalty=1.1`, `num_return_sequences=1`, `eos_token_id=128258`, `use_cache=True`.

> **Finding F4 — generation is stochastic and no seed is set.** `do_sample=True` with no
> `torch.manual_seed`. Requirement §7.1 (deterministic seeds) is **not currently met by the
> repository**; the evaluation harness must set and record seeds itself. Additionally,
> `max_new_tokens=1200` caps output at **1200/7 ≈ 171 SNAC frames**. At SNAC 24 kHz this is a
> hard ceiling of roughly **8 seconds** of audio. Long sentences in the challenge set (§RQ7)
> **will truncate**, and this must be measured as truncation, not misread as a modelling failure.

---

## 3. Finglish conversion (two distinct systems)

From `dataset_finglish_generator.ipynb`:

1. **`persian_to_finglish()`** — deterministic char-by-char map, stored in dataset column
   `mannual` [sic]. **Lossy:** drops all short vowels (`ا`→`a`, `ی`→`i`, `و`→`v`), collapses
   `س/ص/ث`→`s`, `ز/ذ/ض/ظ`→`z`, `ق/غ`→`gh`, `ت/ط`→`t`.
2. **GPT-5-mini** (`persian_sentences_to_finglish`, `reasoning_effort="minimal"`), prompted to
   *"distinguish between short and long vowels"*. Stored in column `text_gpt5_mini`.
   **This is the transliteration the released model was trained on** — hence
   `...-finetuned-gpt5-mini-...` in the checkpoint name.

Cached to `partial_results.jsonl` — **this file is not in the repository.**

> **Finding F5 — Ablation E (§17) is directly supported and is the most valuable ablation
> available.** Both transliterations are recoverable, they differ precisely in short-vowel
> explicitness, and short vowels are exactly what Persian orthography omits. This is a clean,
> publishable test of *why* Finglish works.

> **Finding F6 — silent failure in the training-data pipeline.** In `proc()`, a bare
> `except:` falls back to `t = ex["text"]` — i.e. on any API error the **raw Persian text** was
> written into the Finglish column. `persian_sentences_to_finglish` also returns `[]` on
> exception. Some unknown fraction of training pairs may therefore be Persian-script, not
> Finglish. **This must be quantified** (§6, command given below) — it directly conditions
> RQ4, and it may explain any partial Persian-script capability found in S3.

---

## 4. Datasets

### 4.1 Source corpus
- **`saeedzou/PersianVox_NM`** — Persian, CC-BY-4.0, ASR-aligned, **single female speaker**,
  article readings from *Nasle Mana* magazine (accessible content for the visually impaired).
- **GATED: `"gated": "manual"`** — requires manual approval. Anonymous fetch of the dataset
  card returns *"Access to dataset ... is restricted."*
- Training consumed **`split="train[:55%]"`**.

> **Finding F7 — the remaining 45% is a natural, unused in-domain pool for Dataset A**, from
> the same speaker and domain. This is the correct basis for the held-out set. Requirement §4.A
> demands splitting by source unit (article / magazine issue), **not** random utterances —
> whether that is possible depends on whether the corpus exposes an article/issue/`id` field.
> **UNVERIFIED — gated.** Resolve with:
> ```
> huggingface-cli login && \
> python -c "from datasets import load_dataset; d=load_dataset('saeedzou/PersianVox_NM',split='train[:1]'); print(d.features)"
> ```
> (after requesting access at https://huggingface.co/datasets/saeedzou/PersianVox_NM)

### 4.2 Training dataset as released
- **`David-ger/Persian-tts-finglish-orpheus`** — public, **19 458 examples**, 211.8 MB,
  66.3 MB download.
- **Schema: `input_ids` (int32), `labels` (int64), `attention_mask` (int8). Nothing else.**

> **Finding F8 — the released training set is pre-tokenized and contains NO text and NO audio
> columns.** There is no `text`, no `finglish`, no `audio`. Naive leakage checking (§5) is
> therefore impossible against this artifact as-is.
>
> **However, it is fully recoverable.** `input_ids` contains the prompt tokens *and* the SNAC
> audio tokens. Applying the adapter repo's `tokenizer.json` to the sub-sequence between
> 128259 and 128257 **reconstructs the exact Finglish training string**; the tokens after
> 128257 **reconstruct the training audio** through SNAC. This makes text-level leakage
> analysis (§5.1–5.6), Finglish-corruption measurement (F6), and training-duration measurement
> (§4.3) all executable **without** gated access, from a 90 MB download. This is the single
> highest-value action available right now and is the first thing the harness will do.

- **Note:** the intermediate `David-ger/Persian-tts-finglish` (pushed by the generator notebook,
  with `audio`/`text`/`mannual`/`text_gpt5_mini`) is referenced in the notebook but the README
  points at `Persian-tts-finglish-orpheus`. **UNVERIFIED** whether the intermediate repo is
  public; if it is, it gives Persian text + audio directly and is preferable to detokenisation.
  Check: `curl -s https://huggingface.co/api/datasets/David-ger/Persian-tts-finglish`

### 4.3 Training-duration discrepancy

| Source | Claim |
|---|---|
| User brief | ~29 hours |
| `README.md` | "Over 20 hours" |
| Measurable | 19 458 utts × mean SNAC frames ÷ 24 kHz |

> **Finding F9 — the headline data figure is unverified and internally inconsistent (29 h vs
> "over 20 h").** A paper cannot report an unverified corpus size. Exact duration is
> **computable** from the token stream: total audio frames = (count of tokens ≥ 128266) / 7,
> and SNAC 24 kHz L1 runs at 12.5 Hz, so `duration_s = n_groups / 12.5`. The harness computes
> this exactly. **Do not publish 29 h until this returns.**

### 4.4 Training run (from `trainer_state.json`)
- `global_step` = `max_steps` = **4865**, `num_train_epochs` = **1.0** (completed)
- `train_batch_size` = 1, `gradient_accumulation_steps` = 4 → 19 458/4 ≈ 4865 ✓ consistent
- loss **4.8764 → 3.9487**, LR 2e-4 linear decay, `seed=3407`, `total_flos` = 2.85e17

> **Finding F10 — only ~1 epoch, and the loss was still falling.** No eval split, no
> early stopping, `best_metric: null`. The model is plausibly **under-trained**, which
> strengthens rather than weakens the low-resource claim (RQ6) — but it also means the
> training-scale ablation (§17.C) should include a *longer-training* arm, not only
> less-data arms.

> **Finding F11 — possible label-masking bug in `finetune-orpheus.py`.** The dataset ships an
> explicit `labels` column (presumably `-100`-masked over the prompt), but the script passes
> `DataCollatorForLanguageModeling(tokenizer, mlm=False)`, which constructs labels from
> `input_ids` and may **discard the provided masking** — training loss would then include the
> text-prompt tokens, not only audio tokens. **UNVERIFIED** (depends on the `transformers`
> version's `torch_call` path). Cheap to check by comparing `labels` vs `input_ids` in the
> parquet: if they differ, the intended masking exists and the collator likely overrode it.
> Worth resolving before the paper describes the training objective.

---

## 5. Errors found in existing repository documentation

### 5.1 `README.md` usage snippet is non-functional
```python
model = AutoModelForSpeechSeq2Seq.from_pretrained("David-ger/Orpheus-llama3b-fa-...")
processor = AutoProcessor.from_pretrained(...)
audio = model.generate(**inputs); sf.write("output.wav", ..., 22050)
```
Every line is wrong for this model: it is a **causal LM + LoRA adapter**, not a
`SpeechSeq2Seq`; there is **no processor**; `generate()` returns **token ids, not a waveform**
(SNAC decoding is required); and the rate is **24000, not 22050**. It also passes **Persian
script**, whereas the model was trained on **Finglish**. Anyone following the README gets a
crash or noise. This should be replaced with the notebook's real path.

---

## 6. Security finding — committed credential

**`pretrain.py`, line 3** contains a hard-coded Hugging Face access token in plaintext:

```python
login("hf_RVoj…oMXR")     # 37 chars, redacted here
```

**This token is live in the working tree.** Two further placeholders exist in
`dataset_finglish_generator.ipynb` (`login("your huggingface token here")`,
`OpenAI(api_key='your token here')`) which are harmless.

**Required actions, in order:**
1. **Revoke/rotate now** at https://huggingface.co/settings/tokens — treat as compromised.
   The repo is not a git repository, so there is no history to purge, but the file may already
   have been copied or shared.
2. Replace with an environment lookup (the evaluation framework will use `HF_TOKEN` per §20).
3. Do not commit the file until rotated.

I have **not** printed the full token and will not; it is redacted in every artifact I produce.
I have not modified `pretrain.py` — rotation is yours to perform first.

---

## 7. Execution blockers in this environment

Stage 3 (smoke test) and everything downstream **cannot run here.** Measured, not assumed:

| # | Blocker | Measured value | Needed |
|---|---|---|---|
| 7.1 | **No GPU** | `nvidia-smi`: command not found | CUDA device |
| 7.2 | **No ML stack** | torch, transformers, peft, unsloth, snac, datasets, librosa, soundfile, jiwer, speechbrain, numpy, scipy, pandas — **all MISSING** from system Python 3.13.5 | full install |
| 7.3 | **Disk full** | **5.3 GB free**, `/home` at 94% | ≈ **16–18 GB** (see below) |
| 7.4 | **RAM** | 15 GB total, ~10 GB available | 3B fp32 on CPU ≈ 13 GB |
| 7.5 | **Gated corpus** | `PersianVox_NM` = `gated: manual` | access approval |
| 7.6 | **Not a git repo** | no `.git/` | commit hash for §21 manifest unavailable |

**Download budget vs. 5.3 GB available:**

| Asset | Size |
|---|---|
| torch + CUDA wheels | ~3.0 GB |
| Orpheus-3B base (fp16) | ~6.5 GB |
| LoRA adapter | 0.39 GB |
| SNAC 24 kHz | ~0.1 GB |
| Whisper large-v3 | ~3.1 GB |
| `facebook/mms-tts-fas` | ~0.15 GB |
| ECAPA-TDNN + UTMOS | ~0.2 GB |
| **Total** | **≈ 13.5 GB** (before any generated audio) |

**Deficit ≈ 8–12 GB.** Generated audio adds more: 7 systems × ~800 utts × ~6 s × 24 kHz mono
16-bit ≈ **1.6 GB**, plus raw+normalized copies.

**7.7 — Even with disk and packages, CPU inference is not viable.** Orpheus-3B is
autoregressive at 7 tokens per 80 ms frame; a 6-second utterance needs ~525 forward passes
through a 3B model. On 16 CPU cores that is on the order of **3–8 minutes per utterance**.
The full protocol (7 systems × ~800 utterances) would take **weeks**. The notebook's
`load_in_4bit=True` path additionally requires **bitsandbytes + CUDA** and cannot run on CPU
at all; unsloth likewise requires a GPU. A CPU-only run would need a rewritten
plain-`transformers` adapter and is only defensible for a handful of smoke-test sentences.

---

## 8. What IS executable in this environment

No GPU required, fits in remaining disk:

| Task | Requirement | Cost |
|---|---|---|
| Detokenize training set → recover Finglish text (F8) | 66 MB parquet + 23 MB tokenizer | ~90 MB |
| **Exact training duration** from token counts (F9) | same download | free |
| **Quantify Finglish corruption** (F6) | same download | free |
| Check `labels` vs `input_ids` (F11) | same download | free |
| Full text-level leakage analysis (§5.1–5.6) | pandas only | free |
| Persian normalization module + unit tests (§6) | pure Python | free |
| Transliteration module + Ablation E variants (§17.E) | pure Python | free |
| **Dataset C — 300-sentence challenge set (§4.C)** | authored text | free |
| Human-eval web package (§15) | static HTML/JS | free |
| Config, adapters, all metric code, figures/tables scaffolding | code only, unrunnable here | free |

---

## 9. Confirmed inference command (for the target GPU machine)

Reconstructed from notebook cells 6, 7, 12 — **this, not the README, is the real interface**:

```python
from unsloth import FastLanguageModel
from peft import PeftModel
from snac import SNAC
import torch

base, tok = FastLanguageModel.from_pretrained(
    "unsloth/orpheus-3b-0.1-ft", max_seq_length=3000, dtype=None, load_in_4bit=True)
model = PeftModel.from_pretrained(base, "David-ger/Orpheus-llama3b-fa-finetuned-gpt5-mini-4865").eval()
snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to("cpu").eval()

ids = tok(f"female1: {finglish_text}", return_tensors="pt").input_ids
ids = torch.cat([torch.tensor([[128259]]), ids, torch.tensor([[128009, 128260]])], 1).to(model.device)
out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                     max_new_tokens=1200, do_sample=True, temperature=0.6, top_p=0.95,
                     repetition_penalty=1.1, eos_token_id=128258, use_cache=True)
# crop after last 128257, drop 128258, trim to multiple of 7, subtract 128266,
# de-interleave to 3 SNAC layers (§2.4), snac.decode(...) -> 24 kHz mono
```

Pinned versions from the notebook: `transformers==4.55.4`, `trl==0.22.2`, plus
`unsloth`, `snac`, `bitsandbytes`, `librosa`.

> The harness will **reuse this exact path** (requirement §1.4/1.5) rather than reimplement it,
> wrapping it in the `adapters/ours_orpheus.py` interface with a seed and metadata capture added.

---

## 10. Assumptions carried forward

1. Output audio is **24 000 Hz mono**; all systems will be resampled to a common evaluation
   rate, recorded explicitly, with raw waveforms preserved (§7.5–7.7).
2. The model is **single-speaker** (`female1`), so §11 same-speaker centroid similarity is
   valid, and cross-speaker similarity against external corpora will be reported as **NaN**,
   not as a quality score (§28.8).
3. S3 (`ours_orpheus_persian_script`) is expected to **degrade or fail** — the frozen English
   embedding table (F1) never received Persian-script gradient. This is a legitimate
   experimental outcome and will be recorded as such, not hidden (§3.S3). F6 is a confound to
   check first: if Persian script leaked into training, S3 may partially work.
4. `example.wav` is a **single cherry-picked demo** and will not enter any metric (§18.7).
5. The paper draft has **not** been cross-checked against measurements; any number in it is
   unverified until this framework produces it.

---

## 11. Open items requiring the user

| Item | Blocking |
|---|---|
| Rotate the leaked HF token (§6) | security — do first |
| Provide GPU compute, or approve CPU-limited scope | Stages 3–6 |
| Free ≥ 15 GB disk, or specify another target path | any download beyond 90 MB |
| Request access to `saeedzou/PersianVox_NM` | Dataset A, source-level split, speaker similarity, all paired prosody |
| Confirm whether `David-ger/Persian-tts-finglish` (intermediate, with audio+text) is public | would replace detokenisation and supply Persian text directly |
| Confirm ~29 h vs README "over 20 h" | Table 1, RQ6 |
