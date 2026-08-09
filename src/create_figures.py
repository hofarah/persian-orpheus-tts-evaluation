"""Publication figures (spec §23).

Conventions applied throughout:
* colour-blind-safe palette (Okabe-Ito derived), never colour alone as the only
  encoding;
* axes start at zero for rate metrics, so no visual exaggeration;
* 95 % bootstrap CIs drawn wherever a mean is shown;
* both PDF (vector, for LaTeX) and PNG exported.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# Okabe-Ito: distinguishable under the common forms of colour vision deficiency.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import corpus_error_rate  # noqa: E402

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
           "#E69F00", "#56B4E9", "#F0E442", "#999999"]
REF_COLOR = "#444444"


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 300, "font.size": 10,
        "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    return plt


#: Which systems each figure actually renders. Matplotlib PDFs subset their
#: fonts, so ``pdftotext`` cannot recover the series names and an auditor has no
#: way to confirm a given system was plotted. Recorded here at draw time instead.
PROVENANCE: dict[str, list[str]] = {}


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    labels: set[str] = set()
    for ax in fig.get_axes():
        for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            s = t.get_text().replace("\n", "_").strip()
            if s:
                labels.add(s)
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                s = t.get_text().replace("\n", "_").strip()
                if s:
                    labels.add(s)
    PROVENANCE[name] = sorted(labels)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    print(f"  -> {name}.pdf/.png")


def write_provenance(out: Path) -> None:
    p = out / "figure_provenance.json"
    p.write_text(json.dumps(
        {"purpose": "series/tick labels rendered in each figure, recorded at "
                    "draw time so figure contents are auditable without OCR",
         "figures": PROVENANCE}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n-> {p}")


def boot_ci(v: np.ndarray, n=4000, seed=3407):
    v = v[np.isfinite(v)]
    if v.size < 2:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, v.size, (n, v.size))].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return v.mean() - lo, hi - v.mean()


def load(path: str, exclusions: set[str]) -> list[dict]:
    return [r for r in csv.DictReader(open(path, encoding="utf-8"))
            if r["sample_id"] not in exclusions]


def fnum(r: dict, k: str) -> float:
    try:
        v = float(r[k])
        return v
    except (TypeError, ValueError, KeyError):
        return float("nan")


def grouped(rows, metric, key="model"):
    d = defaultdict(list)
    for r in rows:
        v = fnum(r, metric)
        if np.isfinite(v):
            d[r[key]].append(v)
    return {k: np.array(v) for k, v in d.items()}


def bar_by_model(plt, data: dict[str, np.ndarray], title: str, ylab: str,
                 floor: float | None = None, lower_better=True):
    order = sorted(data, key=lambda m: np.mean(data[m]), reverse=not lower_better)
    means = [np.mean(data[m]) for m in order]
    errs = np.array([boot_ci(data[m]) for m in order]).T
    fig, ax = plt.subplots(figsize=(max(6, 1.35 * len(order)), 4.2))
    colors = [REF_COLOR if m.startswith("REFERENCE") else PALETTE[i % len(PALETTE)]
              for i, m in enumerate(order)]
    ax.bar(range(len(order)), means, yerr=errs, capsize=4, color=colors)
    if floor is not None and np.isfinite(floor):
        ax.axhline(floor, ls="--", lw=1.4, color=REF_COLOR,
                   label=f"ASR floor (real speech) = {floor:.3f}")
        ax.legend(fontsize=8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([m.replace("_", "\n") for m in order], fontsize=8)
    ax.set_ylabel(ylab)
    ax.set_title(title)
    ax.set_ylim(bottom=0)
    for i, v in enumerate(means):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    return fig


def bar_corpus(plt, rows, metric, title, ylab, floor=None):
    """Bar chart of corpus-level (length-weighted) error rate per system.

    A macro average is not used here: challenge references span 2-200
    characters, and edits/len(ref) on a 2-character reference can exceed 100,
    which would let a handful of one-word sentences dominate every bar.
    """
    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    vals = {m: corpus_error_rate(rs, metric) for m, rs in by_model.items()}
    vals = {m: v for m, v in vals.items() if np.isfinite(v)}
    order = sorted(vals, key=lambda m: vals[m])
    fig, ax = plt.subplots(figsize=(max(6, 1.35 * len(order)), 4.2))
    colors = [REF_COLOR if m.startswith("REFERENCE") else PALETTE[i % len(PALETTE)]
              for i, m in enumerate(order)]
    ax.bar(range(len(order)), [vals[m] for m in order], color=colors)
    if floor is not None and np.isfinite(floor):
        ax.axhline(floor, ls="--", lw=1.4, color=REF_COLOR,
                   label=f"ASR floor (real speech) = {floor:.3f}")
        ax.legend(fontsize=8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([m.replace("_", "\n") for m in order], fontsize=8)
    ax.set_ylabel(ylab); ax.set_title(title); ax.set_ylim(bottom=0)
    for i, m in enumerate(order):
        ax.text(i, vals[m], f"{vals[m]:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    return fig


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-sample", default="results/per_sample_results.csv")
    ap.add_argument("--stats", default="results/statistical_tests.json")
    ap.add_argument("--speaker", default="results/speaker_similarity.json")
    ap.add_argument("--exclusions", default="results/leakage_exclusions.json")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()

    plt = setup()
    out = Path(args.out)
    excl = set(json.loads(Path(args.exclusions).read_text())) if Path(args.exclusions).exists() else set()
    rows = load(args.per_sample, excl)
    gen = [r for r in rows if r["model"] != "REFERENCE_codec"]
    ref = [r for r in rows if r["model"] == "REFERENCE_codec"]
    floor = corpus_error_rate(ref, "cer_strict") if ref else float("nan")
    print(f"{len(rows)} rows | ASR floor CER={floor:.4f}")

    # 1-3: CER / WER / strict-vs-relaxed
    save(bar_corpus(plt, rows, "cer_strict",
                    "Character Error Rate (corpus-level, strict)", "CER", floor),
         out, "01_cer_by_model")
    save(bar_corpus(plt, rows, "wer_strict",
                    "Word Error Rate (corpus-level, strict)", "WER"),
         out, "02_wer_by_model")

    bym = defaultdict(list)
    for r in gen:
        bym[r["model"]].append(r)
    gs = {m: corpus_error_rate(rs, "cer_strict") for m, rs in bym.items()}
    gr = {m: corpus_error_rate(rs, "cer_relaxed") for m, rs in bym.items()}
    order = sorted([m for m in gs if np.isfinite(gs[m])], key=lambda m: gs[m])
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(order)), 4.2))
    ax.bar(x - 0.2, [gs[m] for m in order], 0.4, label="strict", color=PALETTE[0])
    ax.bar(x + 0.2, [gr[m] for m in order], 0.4, label="relaxed", color=PALETTE[1])
    ax.set_xticks(x); ax.set_xticklabels([m.replace("_", "\n") for m in order], fontsize=8)
    ax.set_ylabel("CER"); ax.set_ylim(bottom=0)
    ax.set_title("Strict vs relaxed CER\n(gap = error attributable to Persian orthographic convention)")
    ax.legend(); fig.tight_layout()
    save(fig, out, "03_cer_strict_vs_relaxed")

    # 5: Persian language identification
    lid = defaultdict(list)
    for r in rows:
        if r.get("predicted_language"):
            lid[r["model"]].append(1.0 if r["predicted_language"] == "fa" else 0.0)
    if lid:
        save(bar_by_model(plt, {k: np.array(v) for k, v in lid.items()},
                          "Persian language-identification rate (Whisper)",
                          "fraction identified as Persian", lower_better=False),
             out, "05_persian_lid")

    # 6: speaker similarity distribution
    if Path(args.speaker).exists():
        sp = json.loads(Path(args.speaker).read_text())
        per = Path("results/speaker_per_sample.csv")
        if per.exists():
            d = defaultdict(list)
            for r in csv.DictReader(per.open(encoding="utf-8")):
                v = fnum(r, "similarity_ecapa")
                if np.isfinite(v):
                    d[r["model"]].append(v)
            if d:
                order = sorted(d, key=lambda m: -np.mean(d[m]))
                fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(order)), 4.2))
                ax.violinplot([d[m] for m in order], showmeans=True)
                ax.set_xticks(range(1, len(order) + 1))
                ax.set_xticklabels([m.replace("_", "\n") for m in order], fontsize=8)
                ax.set_ylabel("cosine similarity to speaker centroid (ECAPA)")
                ax.set_title("Speaker similarity, in-domain only\n"
                             "(single-speaker model; cross-speaker sets are NaN by design)")
                fig.tight_layout()
                save(fig, out, "06_speaker_similarity")

    # 7: real-time factor
    rtf = grouped(gen, "real_time_factor")
    if rtf:
        save(bar_by_model(plt, rtf, "Real-time factor (lower is faster)",
                          "RTF = generation time / audio duration"),
             out, "07_rtf")

    # 8: failure rate
    fail = defaultdict(lambda: [0, 0])
    for r in gen:
        fail[r["model"]][1] += 1
        if str(r.get("generation_success")).lower() != "true":
            fail[r["model"]][0] += 1
    if fail:
        order = sorted(fail, key=lambda m: fail[m][0] / max(fail[m][1], 1))
        fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(order)), 4))
        ax.bar(range(len(order)), [fail[m][0] / max(fail[m][1], 1) * 100 for m in order],
               color=[PALETTE[i % len(PALETTE)] for i in range(len(order))])
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([m.replace("_", "\n") for m in order], fontsize=8)
        ax.set_ylabel("failure rate (%)"); ax.set_title("Generation failure rate")
        ax.set_ylim(bottom=0); fig.tight_layout()
        save(fig, out, "08_failure_rate")

    # 9: per challenge category
    cat = defaultdict(lambda: defaultdict(list))
    for r in gen:
        if r["dataset"] == "challenge" and r.get("category"):
            cat[r["category"]][r["model"]].append(r)
    if cat:
        def _cm(c):
            allr = [r for v in cat[c].values() for r in v]
            v = corpus_error_rate(allr, "cer_strict")
            return -v if np.isfinite(v) else 0.0
        cats = sorted(cat, key=_cm)
        models = sorted({m for c in cat.values() for m in c})
        fig, ax = plt.subplots(figsize=(11, 5.5))
        w = 0.8 / max(len(models), 1)
        for i, m in enumerate(models):
            ax.bar(np.arange(len(cats)) + i * w - 0.4,
                   [corpus_error_rate(cat[c][m], "cer_strict") if cat[c].get(m) else 0
                    for c in cats],
                   w, label=m, color=PALETTE[i % len(PALETTE)])
        ax.set_xticks(np.arange(len(cats)))
        ax.set_xticklabels(cats, rotation=42, ha="right", fontsize=8)
        ax.set_ylabel("CER (corpus-level, strict)"); ax.set_ylim(bottom=0)
        ax.set_title("Performance by challenge category\n"
                     "(short_ambiguous references are 2-4 chars: CER unstable there)")
        ax.legend(fontsize=8); fig.tight_layout()
        save(fig, out, "09_challenge_categories")

    # 10: CER vs sentence length
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for i, m in enumerate(sorted({r["model"] for r in gen})):
        pts = [(len(r["persian_text"]), fnum(r, "cer_strict")) for r in gen
               if r["model"] == m and np.isfinite(fnum(r, "cer_strict")) and r["persian_text"]]
        if len(pts) < 10:
            continue
        L = np.array([p[0] for p in pts]); C = np.array([p[1] for p in pts])
        edges = np.percentile(L, [0, 20, 40, 60, 80, 100])
        xs, ys, es = [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            sel = (L >= a) & (L <= b)
            if sel.sum() >= 3:
                xs.append((a + b) / 2); ys.append(C[sel].mean())
                es.append(C[sel].std(ddof=1) / np.sqrt(sel.sum()))
        ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=m,
                    color=PALETTE[i % len(PALETTE)])
    ax.set_xlabel("sentence length (characters)"); ax.set_ylabel("CER (strict)")
    ax.set_ylim(bottom=0)
    ax.set_title("CER vs sentence length\n(note: Orpheus truncates above ~14.6 s of audio)")
    ax.legend(fontsize=8); fig.tight_layout()
    save(fig, out, "10_cer_vs_length")

    # 13: duration ratio (generated / reference)
    dr = defaultdict(list)
    ref_dur = {r["sample_id"]: fnum(r, "audio_duration_seconds") for r in ref}
    for r in gen:
        d0, d1 = ref_dur.get(r["sample_id"], float("nan")), fnum(r, "audio_duration_seconds")
        if np.isfinite(d0) and np.isfinite(d1) and d0 > 0:
            dr[r["model"]].append(d1 / d0)
    if dr:
        order = sorted(dr)
        fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(order)), 4.2))
        ax.boxplot([dr[m] for m in order],
                   tick_labels=[m.replace("_", "\n") for m in order])
        ax.axhline(1.0, ls="--", color=REF_COLOR, label="reference duration")
        ax.set_ylabel("generated / reference duration")
        ax.set_title("Duration ratio (in-domain)")
        ax.legend(fontsize=8); fig.tight_layout()
        save(fig, out, "13_duration_ratio")

    write_provenance(out)
    print(f"\nfigures written to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
