"""Deterministic Persian text normalization for reproducible TTS evaluation.

Two modes are provided (evaluation spec §6):

``strict``
    Canonicalizes Unicode confusables (Arabic vs Persian ye/kaf), digits, and
    whitespace, but **preserves word boundaries and lexical content**. Used for
    the primary reported CER/WER.

``relaxed``
    Additionally removes punctuation, ZWNJ, and inter-word spacing effects that
    Persian orthography treats as free variation (half-space vs space vs
    nothing). Used to report how much of the measured error is attributable to
    orthographic convention rather than to pronunciation.

Design rule (spec §6): normalization never changes lexical content in order to
improve a score. Nothing here substitutes, inserts, or deletes a *word*; the
relaxed mode only collapses orthographic variation that Persian readers treat
as equivalent.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Final

__all__ = [
    "normalize_strict",
    "normalize_relaxed",
    "normalize",
    "NORMALIZATION_VERSION",
]

# Bump when any rule below changes; recorded in results for reproducibility.
NORMALIZATION_VERSION: Final[str] = "1.0.0"

ZWNJ: Final[str] = "‌"  # half-space / zero-width non-joiner
ZWJ: Final[str] = "‍"
TATWEEL: Final[str] = "ـ"

# --- character-level confusable folding -------------------------------------
# STRICT folding: pairs that are the *same Persian letter* encoded at different
# Unicode codepoints (an encoding artifact, not a spelling choice). Folding
# these cannot change how a word is pronounced.
_CHAR_MAP: Final[dict[str, str]] = {
    # ye: Arabic yeh / alef maksura -> Persian ye
    "ي": "ی",  # ARABIC YEH
    "ى": "ی",  # ALEF MAKSURA
    "ے": "ی",  # YEH BARREE
    "ۍ": "ی",
    # kaf: Arabic kaf and variants -> Persian ke
    "ك": "ک",  # ARABIC KAF
    "ڪ": "ک",
    "ڬ": "ک",
    "ڭ": "ک",
    # heh variants -> Persian he
    "ۀ": "ه",  # heh with yeh above
    "ە": "ه",
    "ة": "ه",  # teh marbuta -> he (Persian reading)
    "ھ": "ه",
    # alef carrying hamza/wasla: Persian conventionally writes plain alef
    # (إسلام -> اسلام). Vowel quality is unchanged.
    "أ": "ا",
    "إ": "ا",
    "ٱ": "ا",
    # waw/te variants that are pure codepoint duplicates
    "ۆ": "و",
    "ۋ": "و",
    "ټ": "ت",
}

# RELAXED-ONLY folding: genuine orthographic variation that a Persian reader
# treats as the same word but which is *not* codepoint-identical. Applying
# these in strict mode would erase real lexical/phonemic contrasts -- notably
# آ (alef madda, long /ɒː/) vs ا, so آب "water" would collapse into اب.
# They are therefore confined to the relaxed metric, whose purpose is exactly
# to quantify how much error is orthographic convention (spec §6).
_RELAXED_CHAR_MAP: Final[dict[str, str]] = {
    "آ": "ا",  # alef madda -> alef   (phonemic in strict!)
    "ئ": "ی",  # yeh with hamza (مسئول / مسیول)
    "ؤ": "و",  # waw with hamza  (مؤثر / موثر)
    "ء": "",   # bare hamza
}

# Digits: Persian (۰-۹, U+06F0) and Arabic-Indic (٠-٩, U+0660) -> ASCII.
_DIGIT_MAP: Final[dict[str, str]] = {
    **{chr(0x06F0 + i): str(i) for i in range(10)},
    **{chr(0x0660 + i): str(i) for i in range(10)},
}

# Punctuation: Persian/Arabic forms -> ASCII equivalents (strict keeps them).
_PUNCT_MAP: Final[dict[str, str]] = {
    "،": ",",   # Arabic comma
    "؛": ";",   # Arabic semicolon
    "؟": "?",   # Arabic question mark
    "٪": "%",   # Arabic percent
    "٫": ".",   # Arabic decimal separator
    "٬": ",",   # Arabic thousands separator
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-",
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "«": '"', "»": '"',
    "…": "...",
    "ـ": "",
}

# Arabic diacritics (harakat), tanwin, shadda, sukun, superscript alef.
_DIACRITICS: Final[re.Pattern[str]] = re.compile(
    r"[ً-ٰٟۖ-ۜ۟-۪ۨ-ۭﹰ-ﹿ]"
)

_TRANS_BASE: Final[dict[int, str]] = str.maketrans(
    {**_CHAR_MAP, **_DIGIT_MAP, **_PUNCT_MAP}
)
_TRANS_RELAXED: Final[dict[int, str]] = str.maketrans(_RELAXED_CHAR_MAP)

# Anything that is not a Persian/Latin letter, digit, or whitespace.
_PUNCT_STRIP: Final[re.Pattern[str]] = re.compile(
    r"[^\w\s؀-ۿ]", flags=re.UNICODE
)
_MULTISPACE: Final[re.Pattern[str]] = re.compile(r"\s+")


def _fold_common(text: str) -> str:
    """Shared first pass: Unicode NFC, confusables, digits, diacritics, tatweel."""
    if not text:
        return ""
    # NFC keeps composed forms stable across sources (dataset vs ASR output).
    text = unicodedata.normalize("NFC", text)
    text = text.replace(TATWEEL, "").replace(ZWJ, "")
    text = _DIACRITICS.sub("", text)
    text = text.translate(_TRANS_BASE)
    return text


def normalize_strict(text: str) -> str:
    """Canonicalize confusables/digits/whitespace, preserving word boundaries.

    ZWNJ is converted to a normal space so that half-space compounds tokenize
    into the same number of words regardless of which spelling the writer used.
    Punctuation is preserved (it drives prosody and is part of the input).
    """
    text = _fold_common(text)
    # Half-space is a word separator for tokenization purposes.
    text = text.replace(ZWNJ, " ")
    text = _MULTISPACE.sub(" ", text)
    return text.strip()


def normalize_relaxed(text: str) -> str:
    """Strict, plus punctuation removal and half-space/space unification.

    Intended to quantify how much measured error is pure orthographic
    convention. Compound words written with ZWNJ, a space, or joined are all
    mapped to the *joined* form so that ``می‌رود`` / ``می رود`` / ``میرود``
    compare equal.
    """
    text = _fold_common(text)
    text = text.translate(_TRANS_RELAXED)
    # Join across ZWNJ so half-space compounds become a single token.
    text = text.replace(ZWNJ, "")
    text = _PUNCT_STRIP.sub(" ", text)
    text = _MULTISPACE.sub(" ", text)
    return text.strip().lower()


def normalize_for_cer(text: str, mode: str = "strict") -> str:
    """Text prepared for **character** error rate.

    Persian writers use a space, a ZWNJ, or nothing at all for the same
    compound (``می رود`` / ``می‌رود`` / ``میرود``). Word-level normalization
    cannot reconcile the first spelling with the other two, so in ``relaxed``
    mode all whitespace is removed before CER is computed. Otherwise a purely
    orthographic choice by the ASR system would dominate the score -- the exact
    distortion warned about in spec §28.3.

    ``strict`` mode keeps spaces, so strict CER still charges for segmentation.
    Reporting both isolates how much error is spacing convention alone.
    """
    if mode == "strict":
        return normalize_strict(text)
    if mode == "relaxed":
        return _MULTISPACE.sub("", normalize_relaxed(text))
    raise ValueError(f"unknown normalization mode: {mode!r}")


def normalize_for_wer(text: str, mode: str = "strict") -> str:
    """Text prepared for **word** error rate (whitespace is the tokenizer).

    Whitespace must survive here, so relaxed WER still reflects segmentation
    differences. This is why CER is the primary Persian intelligibility metric
    (spec §28.3) and WER is reported as secondary.
    """
    return normalize(text, mode)


def normalize(text: str, mode: str = "strict") -> str:
    """Dispatch to :func:`normalize_strict` or :func:`normalize_relaxed`."""
    if mode == "strict":
        return normalize_strict(text)
    if mode == "relaxed":
        return normalize_relaxed(text)
    raise ValueError(f"unknown normalization mode: {mode!r}")


def collapse_for_matching(text: str) -> str:
    """Aggressive form used only for leakage/duplicate detection (spec §5.4).

    Removes *all* whitespace on top of relaxed normalization so that differing
    word-segmentation cannot hide an exact duplicate. Never used for CER/WER.
    """
    return _MULTISPACE.sub("", normalize_relaxed(text))
