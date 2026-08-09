"""Challenge-set error reporting with the full set of robust statistics.

A single mean utterance CER is **not** reported as the challenge-set headline.
Reference lengths on this set span roughly 2-200 characters, and CER is
``edits / len(reference)``; a hallucinated ASR output against a two-character
reference can therefore yield a CER in the hundreds. One such sample can move
the mean of 320 by more than a point. Five views are reported instead:

* **corpus-level** -- total edit distance / total reference characters. The
  standard length-weighted definition and the primary number.
* **median** utterance CER -- robust central tendency.
* **macro mean** -- the unweighted mean, reported for completeness and so the
  distortion is visible rather than hidden.
* **95% bootstrap CI** on the macro mean, resampled by sentence so the pairing
  across systems is preserved.
* **% of samples with CER > 1** -- the rate at which output diverges from the
  target badly enough that more than one edit per reference character is
  needed. This is the honest way to surface catastrophic cases that the
  corpus-level number smooths over.

Everything is reported twice: over the whole challenge set, and excluding the
``short_ambiguous`` category, whose one- and two-word references are the source
of the instability. Neither view is privileged; the difference between them is
itself the result.

Repetition failures are **not** removed here -- they remain in the robustness
and failure analysis (``detect_failures``) and in the failure-rate column.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import corpus_error_rate  # noqa: E402

UNSTABLE_CATEGORY = "short_ambiguous"


def _f(r: dict, k: str) -> float:
    try:
        return float(r[k])
    except (TypeError, ValueError, KeyError):
        return float("nan")


def paired_bootstrap_ci(
    per_sentence: dict[str, float], n: int = 10000, seed: int = 3407
) -> tuple[float, float]:
    """Percentile CI for the macro mean, resampling *sentences*.

    Sentences are the unit of resampling (not system-sentence cells) so that a
    resample draws the same sentence for every system, preserving the pairing
    that makes cross-system comparison valid.
    """
    keys = sorted(per_sentence)
    vals = np.array([per_sentence[k] for k in keys], dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = vals[rng.integers(0, vals.size, (n, vals.size))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(rows: list[dict], metric: str = "cer_strict") -> dict[str, Any]:
    """All five views for one system on one slice of the data."""
    vals = np.array([_f(r, metric) for r in rows], dtype=float)
    vals = vals[np.isfinite(vals)]
    if not vals.size:
        return {"n": 0}
    per_sentence = {r["sample_id"]: _f(r, metric) for r in rows}
    lo, hi = paired_bootstrap_ci(per_sentence)
    return {
        "n": int(vals.size),
        "corpus_level": corpus_error_rate(rows, metric),
        "median": float(np.median(vals)),
        "macro_mean": float(vals.mean()),
        "macro_ci95_low": lo,
        "macro_ci95_high": hi,
        "pct_cer_gt_1": float((vals > 1.0).mean() * 100),
        "n_cer_gt_1": int((vals > 1.0).sum()),
        "max": float(vals.max()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-sample", default="results/per_sample_results.csv")
    ap.add_argument("--exclusions", default="results/leakage_exclusions.json")
    ap.add_argument("--out-json", default="results/challenge_analysis.json")
    ap.add_argument("--out-csv", default="results/challenge_summary.csv")
    ap.add_argument("--out-tex", default="tables/challenge_results.tex")
    ap.add_argument("--metric", default="cer_strict")
    args = ap.parse_args()

    excl: set[str] = set()
    if Path(args.exclusions).exists():
        excl = set(json.loads(Path(args.exclusions).read_text()))

    rows = [r for r in csv.DictReader(open(args.per_sample, encoding="utf-8"))
            if r["dataset"] == "challenge" and r["sample_id"] not in excl]
    if not rows:
        print("no challenge rows in per_sample_results.csv")
        return 1

    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)

    out: dict[str, Any] = {
        "metric": args.metric,
        "n_leakage_excluded": len(excl),
        "unstable_category": UNSTABLE_CATEGORY,
        "note": ("Corpus-level is the primary number. The macro mean is shown so "
                 "its distortion by very short references is visible, not hidden. "
                 "Repetition failures are retained here and in the failure "
                 "analysis; nothing is filtered out to improve a score."),
        "all_categories": {},
        "excluding_short_ambiguous": {},
        "per_category": {},
    }

    flat: list[dict] = []
    for m, rs in sorted(by_model.items()):
        keep = [r for r in rs if r.get("category") != UNSTABLE_CATEGORY]
        a = summarize(rs, args.metric)
        b = summarize(keep, args.metric)
        out["all_categories"][m] = a
        out["excluding_short_ambiguous"][m] = b
        flat.append({
            "model": m,
            "n_all": a.get("n"), "corpus_all": a.get("corpus_level"),
            "median_all": a.get("median"), "macro_all": a.get("macro_mean"),
            "ci95_low_all": a.get("macro_ci95_low"),
            "ci95_high_all": a.get("macro_ci95_high"),
            "pct_cer_gt_1_all": a.get("pct_cer_gt_1"),
            "n_excl": b.get("n"), "corpus_excl": b.get("corpus_level"),
            "median_excl": b.get("median"), "macro_excl": b.get("macro_mean"),
            "ci95_low_excl": b.get("macro_ci95_low"),
            "ci95_high_excl": b.get("macro_ci95_high"),
            "pct_cer_gt_1_excl": b.get("pct_cer_gt_1"),
        })

    for cat in sorted({r.get("category", "") for r in rows if r.get("category")}):
        out["per_category"][cat] = {
            m: summarize([r for r in rs if r.get("category") == cat], args.metric)
            for m, rs in by_model.items()
        }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2, default=float))
    with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)

    # LaTeX
    def f(v, nd=3):
        return "--" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"

    lines = []
    for rec in sorted(flat, key=lambda r: r["corpus_all"] if np.isfinite(r["corpus_all"]) else 9):
        lines.append(" & ".join([
            rec["model"].replace("_", r"\_"),
            f(rec["corpus_all"]), f(rec["median_all"]), f(rec["macro_all"]),
            f"[{f(rec['ci95_low_all'])}, {f(rec['ci95_high_all'])}]",
            f(rec["pct_cer_gt_1_all"], 1),
            f(rec["corpus_excl"]), f(rec["median_excl"]),
            f(rec["pct_cer_gt_1_excl"], 1),
        ]) + r" \\")
    tex = (
        "% Auto-generated -- do not edit by hand.\n"
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Challenge-set character error rate under five aggregations, "
        "with and without the \\texttt{short\\_ambiguous} category.}\n"
        "\\label{tab:challenge}\n\\begin{threeparttable}\n"
        "\\begin{tabular}{lrrrcrrrr}\n\\toprule\n"
        " & \\multicolumn{5}{c}{all categories} & \\multicolumn{3}{c}{excl.\\ short\\_ambiguous} \\\\\n"
        "\\cmidrule(lr){2-6}\\cmidrule(lr){7-9}\n"
        "System & corpus & median & macro & 95\\% CI (macro) & \\%$>$1 & corpus & median & \\%$>$1 \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
        "\\begin{tablenotes}\\footnotesize\n"
        "\\item Corpus-level CER (total edits / total reference characters) is the "
        "primary figure. The macro mean is included so that its distortion is "
        "visible: challenge references span 2--200 characters, and a hallucinated "
        "transcription against a two-character reference can produce a CER above "
        "100. \\%$>$1 is the fraction of utterances needing more than one edit per "
        "reference character. Bootstrap CIs resample sentences, preserving pairing "
        "across systems. Repetition failures are retained here and counted in the "
        "failure analysis.\n"
        "\\end{tablenotes}\n\\end{threeparttable}\n\\end{table}\n")
    Path(args.out_tex).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_tex).write_text(tex)

    print(f"{'system':32s} {'corpus':>8s} {'median':>8s} {'macro':>9s} "
          f"{'%>1':>6s} | {'corpus*':>8s} {'median*':>8s} {'%>1*':>6s}")
    print("-" * 96)
    for rec in sorted(flat, key=lambda r: r["corpus_all"] if np.isfinite(r["corpus_all"]) else 9):
        print(f"{rec['model']:32s} {rec['corpus_all']:8.4f} {rec['median_all']:8.4f} "
              f"{rec['macro_all']:9.4f} {rec['pct_cer_gt_1_all']:5.1f}% | "
              f"{rec['corpus_excl']:8.4f} {rec['median_excl']:8.4f} "
              f"{rec['pct_cer_gt_1_excl']:5.1f}%")
    print("\n* = excluding the short_ambiguous category")
    print(f"\n-> {args.out_json}\n-> {args.out_csv}\n-> {args.out_tex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
