# Dataset Cards

Provenance, licence, and usage restrictions for every dataset in this evaluation
(spec §18.15).

---

## Dataset A — In-domain, same-speaker held-out

**File:** `data/in_domain_manifest.csv` · **n = 400** · **49.9 min** reference audio

### Provenance chain

```
saeedzou/PersianVox_NM            (gated, CC-BY-4.0, single female speaker,
        │                          Nasle Mana magazine readings for the
        │                          visually impaired)
        ├─► David-ger/tts-orpheus-persian     35,378 rows, FULL corpus,
        │                                     Gemma-3 text tokens + SNAC audio
        │                                     └─► rows ≥ 19458  =  Dataset A pool
        └─► David-ger/Persian-tts-finglish-orpheus
                                              19,458 rows = contiguous first 55%
                                              = THE TRAINING SET
```

`19458 / 35378 = 0.5500` exactly, and the two datasets' SNAC frame counts agree
utterance-by-utterance for the overlapping prefix — confirming
`tts-orpheus-persian` is the full corpus of which training took `train[:55%]`.

### Split rule

Training consumed a **contiguous 55% prefix**. Evaluation is drawn from the
remainder with a **300-row boundary buffer** so an article straddling the cut
cannot leak. Because the corpus is sequential magazine-article readings, this is
a **source-level split** (later articles), which is what spec §4.A.3 requires —
not a random utterance split.

Selection is duration-stratified across the eligible pool (12,436 candidates
after filtering to 1.5–14.5 s), seed 3407.

### Leakage audit

0/400 overlap at every level tested (exact Persian, exact Finglish, normalized,
relaxed, collapsed, char 4-gram near-duplicate, token near-duplicate) and
**0 source-level violations**. See `results/data_leakage_summary.json`.

### ⚠ Reference audio is codec-reconstructed

The original waveforms exist only in the gated upstream corpus. Reference audio
here is produced by **SNAC-decoding the stored codes**.

- ✅ Valid as a **codec ceiling** anchor, and arguably the *right* reference for
  a codec-based synthesizer since it removes the codec as a confound in
  MCD/F0/duration.
- ❌ **Not** a natural-speech anchor. Do not present it as human speech in
  listening tests, and read reference UTMOS as "ceiling for this codec", not
  "ceiling for human speech".

### Licence

Upstream **CC-BY-4.0** (attribution required to *PersianVox_NM* / Nasle Mana
Magazine). Access to the upstream repo is **gated: manual approval**. The
derived tokenized copies used here are public under the project owner's account.

---

## Dataset C — Persian TTS challenge set

**File:** `data/challenge_manifest.csv` · **n = 320** · text-only

Newly authored for this benchmark, so it cannot appear in any system's training
data. 320 sentences across 15 categories, matching the spec §4.C table.

| Category | n | Category | n |
|---|--:|---|--:|
| everyday_news | 40 | dates_times | 20 |
| long_multiclause | 30 | names_places | 20 |
| question | 25 | difficult_phonemes | 20 |
| exclamation_command | 20 | emotion_style | 20 |
| short_ambiguous | 20 | currency_units | 15 |
| ezafe | 20 | arabic_origin | 15 |
| halfspace | 20 | loanwords_codeswitch | 15 |
| numbers | 20 | | |

Difficulty: 148 hard, 127 medium, 45 easy.

**Phenomena covered:** short-vowel ambiguity, homographs (`شیر` lion/milk/tap),
ezafe chains, ZWNJ/half-space (including deliberate spaced and joined *control*
variants of the same word), Persian vs Arabic ی/ک forms, Persian/Arabic/Latin
digits, decimals, phone numbers, dates, times, currency, percentages, acronyms,
English brand and technical terms, person and city names, long-distance
syntactic dependencies, and punctuation-driven prosody.

**Exclusion:** `challenge_0126` (`نه`) exactly matches a training row and is
excluded from primary results per spec §5. A single-word sentence unavoidably
collides with a 19k-utterance corpus.

**Usage restriction:** evaluation only. Never train, fine-tune, or tune
inference hyperparameters on this set (spec §4.C, §18.10).

**Licence:** authored for this project; released with the evaluation framework.

---

## Dataset B — Independent external Persian text

**File:** `data/external_manifest.csv` · **n = 500** · **text-only**

### Why this is not Common Voice

Spec §4.B prefers Mozilla Common Voice Persian. Both routes were attempted and
both failed on the inspection date:

| Repo | Result |
|---|---|
| `mozilla-foundation/common_voice_17_0` | datasets server returns **zero splits** — *"The dataset is empty"* |
| `fsicoli/common_voice_17_0` (mirror) | script-based; server refuses — *"runs arbitrary Python code"* |

Neither yields transcripts without a large scripted or gated download. Recorded
in `results/external_stats.json` rather than silently skipped.

### What was used

**`RohanAiLab/persian_daily_news`** — Persian news articles. Sentences drawn
from article bodies, then filtered:

* length 40–180 characters;
* ≥60% Persian characters, **no Latin characters** (keeps the set unambiguously Persian);
* news boilerplate removed (`به گزارش`, `خبرگزاری`, `به نقل از`, `کد خبر`, …);
* deduplicated on the collapsed-matching form;
* checked against the **recovered training text** (both Persian and Finglish sides).

Result: 500 sentences, mean 112 characters, `training_overlap_status =
verified_disjoint` for every row. Sampled from 40 random pages of a 1.98M-row
corpus, seed 3407.

### Domain independence

The training corpus is single-speaker magazine readings for the visually
impaired; Dataset B is news prose. Different domain, different register,
different source organisation — which is exactly the generalization test §4.B
asks for.

### ⚠ Limitation: text-only

There is **no reference audio**. Therefore for Dataset B there is:

* **no ASR floor** — Whisper's own error on this material is unknown;
* **no speaker similarity** — no target-speaker reference exists;
* **no paired prosody** — no aligned reference to compare against.

`configs/evaluation.yaml` marks it `has_reference_audio: false`,
`speaker_similarity_valid: false`, `paired_prosody_valid: false`, so those
columns are NaN by construction rather than misleadingly zero (spec §28.8).

Dataset B answers exactly one question: **does intelligibility generalize to
independent Persian content?** The absence of an audio-bearing external corpus
with an official test split remains a genuine gap in this evaluation.

### Licence

`RohanAiLab/persian_daily_news` — verify licence terms before redistributing the
derived manifest. Only the sentence text is reproduced here, for evaluation.

---

## Training set (for reference, not evaluated on)

**`David-ger/Persian-tts-finglish-orpheus`** — 19,458 rows, pre-tokenized
(`input_ids`, `labels`, `attention_mask`; no text or audio columns).

Measured contents (see `project_inspection.md`):

| Property | Value |
|---|---|
| Total audio | **≈ 50.79 h** (verified; the 29 h and "over 20 h" figures are not reproducible) |
| Clean-rows audio | **≈ 43.44 h** over 16,875 utterances (86.73%) |
| Fully Persian-script rows | 2,036 (10.46%) |
| Mixed Finglish+Persian | 396 (2.04%) |
| Empty / 1-char | 150 (0.77%) |
| Duplicate texts | 203 rows (1.04%) |
| Speakers | 1 (`female1`) |
| Longer than the 14.6 s generation cap | 3,092 (15.89%) |

A companion public repo, `David-ger/Persian-tts-finglish` (3.77 GB), holds the
same 19,458 rows *with* audio, Persian text, and both transliterations
(`mannual` rule-based and `text_gpt5_mini`). It is the source for the
transliteration few-shot anchors and for Ablation E.
