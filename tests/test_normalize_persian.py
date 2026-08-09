"""Unit tests for Persian normalization (spec §21)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from normalize_persian import (  # noqa: E402
    ZWNJ,
    collapse_for_matching,
    normalize_for_cer,
    normalize_relaxed,
    normalize_strict,
)


# --- codepoint confusables: must fold in BOTH modes -------------------------

def test_arabic_yeh_folds_to_persian_ye():
    assert normalize_strict("علي") == "علی"
    assert normalize_strict("موسى") == "موسی"


def test_arabic_kaf_folds_to_persian_kaf():
    assert normalize_strict("كتاب") == "کتاب"


def test_teh_marbuta_folds_to_he():
    assert normalize_strict("ملكة") == "ملکه"


def test_hamza_carrying_alef_folds():
    assert normalize_strict("إسلام") == "اسلام"
    assert normalize_strict("أحمد") == "احمد"


# --- the phonemic contrast strict MUST preserve -----------------------------

def test_alef_madda_preserved_in_strict():
    """آب (water) must not collapse into اب in the primary metric."""
    assert normalize_strict("آب") == "آب"
    assert normalize_strict("آب") != normalize_strict("اب")


def test_alef_madda_folded_in_relaxed_only():
    assert normalize_relaxed("آب") == normalize_relaxed("اب")


def test_hamza_yeh_folded_in_relaxed_only():
    assert normalize_strict("مسئول") != normalize_strict("مسیول")
    assert normalize_relaxed("مسئول") == normalize_relaxed("مسیول")


# --- digits ------------------------------------------------------------------

def test_persian_digits_to_ascii():
    assert normalize_strict("۱۲۳۴۵۶۷۸۹۰") == "1234567890"


def test_arabic_indic_digits_to_ascii():
    assert normalize_strict("٤٥٦") == "456"


def test_all_three_digit_forms_agree():
    assert normalize_strict("۴۲") == normalize_strict("٤٢") == normalize_strict("42")


# --- diacritics, tatweel, ZWNJ ----------------------------------------------

def test_diacritics_removed():
    assert normalize_strict("مُحَمَّد") == "محمد"


def test_tatweel_removed():
    assert normalize_strict("كــتــاب") == "کتاب"


def test_zwnj_becomes_space_in_strict():
    """Strict preserves the word boundary so WER token counts stay comparable."""
    assert normalize_strict(f"می{ZWNJ}رود") == "می رود"


def test_zwnj_joined_in_relaxed():
    """ZWNJ and joined spellings unify; a real space stays a word boundary."""
    assert normalize_relaxed(f"می{ZWNJ}رود") == normalize_relaxed("میرود") == "میرود"
    # Word-level normalization cannot reconcile the spaced spelling -- that is
    # precisely why CER (not WER) is the primary Persian metric.
    assert normalize_relaxed("می رود") == "می رود"


def test_relaxed_cer_unifies_all_three_spellings():
    """The CER path removes whitespace, so all half-space variants agree."""
    forms = [f"می{ZWNJ}رود", "می رود", "میرود"]
    assert len({normalize_for_cer(f, "relaxed") for f in forms}) == 1


def test_strict_cer_keeps_spacing_penalty():
    """Strict CER still charges for segmentation, isolating the convention cost."""
    assert normalize_for_cer("می رود", "strict") != normalize_for_cer("میرود", "strict")


# --- punctuation -------------------------------------------------------------

def test_persian_punctuation_mapped_in_strict():
    assert normalize_strict("خوبی؟") == "خوبی?"
    assert normalize_strict("سلام، خوبی") == "سلام, خوبی"


def test_punctuation_stripped_in_relaxed():
    assert normalize_relaxed("خوبی؟") == "خوبی"
    assert normalize_relaxed("سلام، خوبی!") == "سلام خوبی"


def test_arabic_decimal_separator():
    assert normalize_strict("۳٫۵") == "3.5"


def test_arabic_percent():
    assert normalize_strict("۲۵٪") == "25%"


# --- whitespace / idempotence ------------------------------------------------

def test_multispace_collapsed_and_trimmed():
    assert normalize_strict("  سلام    دنیا  ") == "سلام دنیا"


def test_empty_and_none_like():
    assert normalize_strict("") == ""
    assert normalize_relaxed("") == ""


def test_idempotent():
    for s in ["سلام، خوبی؟", f"می{ZWNJ}رود", "۱۲۳", "مُحَمَّد", "آب"]:
        assert normalize_strict(normalize_strict(s)) == normalize_strict(s)
        assert normalize_relaxed(normalize_relaxed(s)) == normalize_relaxed(s)


# --- matching form (leakage detection only) ---------------------------------

def test_collapse_ignores_all_spacing():
    assert collapse_for_matching("سلام دنیا") == collapse_for_matching("سلامدنیا")


def test_collapse_detects_true_duplicate_across_spelling():
    a = "می‌رود به خانه"
    b = "میرود  به  خانه!"
    assert collapse_for_matching(a) == collapse_for_matching(b)


# --- guard: normalization must not delete words ------------------------------

def test_strict_preserves_word_count():
    s = "امیر سرمدی فعال رسانه ای صحبت از آغاز یک راه است"
    assert len(normalize_strict(s).split()) == len(s.split())
