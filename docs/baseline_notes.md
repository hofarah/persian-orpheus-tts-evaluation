# Baseline and System Notes

Every deliberate deviation from the project's shipped code, and every baseline
decision, with its reason.

## Systems evaluated

| ID | Role | Base | LoRA | Input | Status |
|---|---|---|---|---|---|
| `ours_orpheus_finglish` | proposed (S1) | Orpheus-3B | 4865 | Finglish | evaluated |
| `orpheus_base` | control (S2) | Orpheus-3B | none | Finglish | evaluated |
| `ours_orpheus_persian_script` | ablation (S3) | Orpheus-3B | 4865 | Persian script | evaluated |
| `mms_tts_fas` | baseline (S4) | VITS | — | Persian script | evaluated |
| `REFERENCE_codec` | anchor | — | — | — | ASR floor |

## Deviations from the project's inference notebook

The notebook (`inference_Orpheus_(3B)_TTS.ipynb`) is the authoritative interface,
and its **token protocol is reused verbatim** — prompt construction, the
`[128259] … [128009, 128260]` wrapper, the `female1:` voice tag, the 7-token
SNAC grouping with per-slot `i*4096` offsets, and the crop-after-last-`128257`
decode path. Three things were changed on purpose:

**1. `transformers` + `peft` instead of `unsloth`.** Unsloth swaps CUDA kernels;
it does not change the computation. Plain `transformers` removes a fragile
version-pinned dependency and makes the run reproducible on any CUDA box. The
base repo `unsloth/orpheus-3b-0.1-ft` is a standard `LlamaForCausalLM`
checkpoint and loads directly.

**2. bf16 instead of `load_in_4bit=True`.** This is the notable one: the
notebook does inference in 4-bit, but `finetune-orpheus.py` **trained** the LoRA
against an unquantized base (`load_in_4bit=False`). bf16 inference is therefore
*closer to the training condition* than the notebook's own path. It also removes
bitsandbytes quantization noise as a confound between systems. Memory is not a
constraint (3B bf16 ≈ 6.5 GB on a 23 GB card).

**3. An explicit per-sample seed.** The notebook sets `do_sample=True` with no
seed, so its output is irreproducible. Each sample here is seeded with
`3407 + hash(sample_id) % 100000`: deterministic per sentence, but not identical
across sentences.

Sampling hyperparameters are otherwise unchanged: `temperature=0.6`,
`top_p=0.95`, `repetition_penalty=1.1`, `max_new_tokens=1200`,
`eos_token_id=128258`.

## S2 — how Persian was given to an English model

Spec §3.S2 requires documenting exactly how the Persian sentence was presented
to the unadapted base model. **S2 receives the identical Finglish string as S1.**
This is the fair comparison: the only difference between S1 and S2 is the LoRA,
so the contrast isolates Persian adaptation (Ablation A) rather than confounding
it with a change of input representation.

Feeding S2 Persian script instead would have tested two changes at once.

## S3 — a confounded ablation, reported as such

S3 is *not* a clean zero-shot Persian-script test. Inspection finding F6: 10.46%
of training rows contained fully Persian-script text and 2.04% were mixed,
because a bare `except:` in the data pipeline wrote raw Persian into the Finglish
column on API failure. The model has seen ~2,400 Persian-script examples.

S3 is still worth running — it measures what the shipped model does with Persian
input — but it cannot answer "does romanization matter?" cleanly. That needs a
retrain on the 16,875 clean rows.

## S4 — MMS-TTS Persian

`facebook/mms-tts-fas`, VITS, 16 kHz native, consumes Persian script directly.
Chosen because it is the one Persian baseline that is unambiguously official,
public, reproducible, and licensed (CC-BY-NC-4.0). The `is_uroman` flag is read
from the tokenizer at load and recorded rather than assumed, since feeding the
wrong script would silently destroy quality.

Its 16 kHz output is resampled to the common 24 kHz evaluation rate; the raw
16 kHz waveform is preserved alongside.

## Baselines deliberately NOT run

**XTTS-v2.** Persian (`fa`) is absent from its supported-language list
(en es fr de it pt pl tr ru nl cs ar zh-cn ja hu ko hi). Spec §3.S7 explicitly
forbids silently mapping Persian onto another language, so forcing it would
produce a number that looks like a comparison but is not one. Reported as
unsupported.

**Persian VITS / Glow-TTS / Tacotron.** The bar is a public checkpoint with a
valid model card, reproducible inference, a clear license, and no overlap with
the evaluation sentences. None has been confirmed to meet it. Reported as "no
qualifying public checkpoint found" rather than silently omitted.

**ParsVoice.** No public checkpoint located.

Consequence: MMS-TTS is the single independent comparison point. Any claim of
competitiveness must be scoped accordingly.

## Transliteration policy

See [limitations.md §5](limitations.md). Summary: trained with `gpt-5-mini`,
which the configured endpoint does not serve; `gpt-4.1-mini` with 12 few-shot
anchors drawn from real training pairs was selected by measuring reproduction of
the actual training transliteration (CER 0.084). Two offline policies
(`lexicon`, `rule`) are implemented for Ablation E and need no API.

## Not compared against published numbers

No score from any paper is compared against these results. All numbers come from
audio generated locally on the same sentences with the same protocol
(spec §3, §28.9).
