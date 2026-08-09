# Persian Text Normalization

Implemented in [`src/normalize_persian.py`](../src/normalize_persian.py).
Version `1.0.0`, recorded into every results file. 26 unit tests in
[`tests/test_normalize_persian.py`](../tests/test_normalize_persian.py).

## Governing rule

> Normalization must never change lexical content in order to improve a score
> (spec §6).

Nothing here inserts, deletes, or substitutes a **word**. The relaxed mode only
collapses orthographic variation that Persian readers treat as free variation.

## The two modes

### Strict — used for the primary reported metrics

Folds only variation that is an **encoding artifact**: the same Persian letter
sitting at different Unicode codepoints. These folds cannot change pronunciation.

| Input | Output | Rationale |
|---|---|---|
| `ي` `ى` `ے` `ۍ` | `ی` | Arabic yeh / alef maksura → Persian ye |
| `ك` `ڪ` `ڬ` `ڭ` | `ک` | Arabic kaf → Persian ke |
| `ة` `ۀ` `ە` `ھ` | `ه` | heh variants |
| `أ` `إ` `ٱ` | `ا` | hamza-carrying alef; Persian writes plain alef (`إسلام`→`اسلام`) |
| `ۆ` `ۋ` | `و` | waw variants |
| `۰-۹`, `٠-٩` | `0-9` | Persian and Arabic-Indic digits |
| `ً ٌ ٍ َ ُ ِ ّ` | *(removed)* | harakat are optional in Persian |
| `ـ` (tatweel) | *(removed)* | purely typographic |
| `،` `؛` `؟` `٪` `٫` | `,` `;` `?` `%` `.` | punctuation canonicalization |
| ZWNJ | *(space)* | preserves the word boundary for WER token counts |

Punctuation is **kept** in strict mode: it drives prosody and is part of the
model's input.

### Relaxed — used to isolate orthographic cost

Everything strict does, **plus** genuine spelling variation:

| Input | Output | Note |
|---|---|---|
| `آ` | `ا` | **strict-only contrast, see below** |
| `ئ` | `ی` | `مسئول` / `مسیول` |
| `ؤ` | `و` | `مؤثر` / `موثر` |
| `ء` | *(removed)* | bare hamza |
| ZWNJ | *(joined)* | `می‌رود` → `میرود` |
| all punctuation | *(removed)* | |

## The one contrast strict must preserve

`آ` (alef madda, long /ɒː/) is **phonemically distinct** from `ا`. Folding it in
strict mode would make `آب` ("water") compare equal to `اب`, silently lowering
CER by erasing a real pronunciation difference. It is therefore confined to
relaxed mode, and a unit test guards this:

```python
assert normalize_strict("آب") != normalize_strict("اب")   # phonemic
assert normalize_relaxed("آب") == normalize_relaxed("اب")  # orthographic
```

This is exactly the boundary the spec's "do not change lexical content" rule
draws, and it is easy to get wrong — most off-the-shelf Persian normalizers fold
`آ` unconditionally.

## Why CER, not WER, is the headline metric

Persian writes compounds three ways, all correct in practice:

```
می‌رود   (ZWNJ / half-space)
می رود   (space)
میرود    (joined)
```

Word-level normalization cannot reconcile the spaced spelling with the other
two: one is two tokens, the others are one. Any WER figure therefore partly
measures the ASR system's spacing convention rather than the synthesizer's
pronunciation — the distortion spec §28.3 warns about.

`normalize_for_cer(text, "relaxed")` removes **all** whitespace, so all three
spellings compare equal. Strict CER keeps spaces. Reporting both isolates how
much error is spacing convention alone:

| Function | Whitespace | Used for |
|---|---|---|
| `normalize_for_cer(t, "strict")` | kept | `cer_strict` |
| `normalize_for_cer(t, "relaxed")` | **removed** | `cer_relaxed` |
| `normalize_for_wer(t, "strict")` | kept | `wer_strict` |
| `normalize_for_wer(t, "relaxed")` | kept | `wer_relaxed` |
| `collapse_for_matching(t)` | removed | leakage detection only |

## Worked examples

```python
normalize_strict("مُحَمَّد")           # 'محمد'
normalize_strict("كــتــاب")          # 'کتاب'
normalize_strict("۳٫۵")               # '3.5'
normalize_strict("۲۵٪")               # '25%'
normalize_strict("خوبی؟")             # 'خوبی?'
normalize_relaxed("خوبی؟")            # 'خوبی'
normalize_strict("علي")               # 'علی'
normalize_for_cer("می رود", "relaxed")  # 'میرود'
```

`collapse_for_matching` is used **only** by the leakage auditor and never by any
reported metric.
