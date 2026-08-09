"""Stage 6 -- paired statistical analysis (spec §16).

All systems synthesize the *same* sentences, so comparisons are paired and the
tests here are paired throughout. Design choices:

* **Friedman** omnibus across systems (non-parametric repeated measures), since
  CER/WER are bounded, skewed, and heavily zero-inflated at the easy end.
* **Wilcoxon signed-rank** for post-hoc pairs, with **Holm** correction.
* **Effect sizes always reported** alongside p-values (spec §16): matched-pairs
  rank-biserial correlation for Wilcoxon, Kendall's W for Friedman.
* **Paired bootstrap at the utterance level** for CER/WER confidence intervals,
  resampling *sentences* (not system-sentence cells) so the pairing is kept.
* Both **macro-average** (mean of per-utterance rates) and **corpus-level**
  (total edits / total reference units) are reported, because they answer
  different questions and can disagree when utterance lengths vary.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def bootstrap_ci_paired(
    values: np.ndarray, n_resamples: int = 10000, level: float = 0.95, seed: int = 3407
) -> tuple[float, float]:
    """Percentile bootstrap CI for a mean over utterances."""
    values = values[np.isfinite(values)]
    if values.size < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_resamples, values.size))
    means = values[idx].mean(axis=1)
    a = (1 - level) / 2 * 100
    return float(np.percentile(means, a)), float(np.percentile(means, 100 - a))


def rank_biserial(x: np.ndarray, y: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation, the Wilcoxon effect size.

    +1 means x > y on every pair; -1 the reverse; 0 no consistent direction.
    """
    d = x - y
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    from scipy.stats import rankdata

    r = rankdata(np.abs(d))
    total = r.sum()
    return float((r[d > 0].sum() - r[d < 0].sum()) / total) if total else 0.0


def kendalls_w(matrix: np.ndarray) -> float:
    """Kendall's W (Friedman effect size). matrix: (n_subjects, k_systems)."""
    from scipy.stats import rankdata

    n, k = matrix.shape
    if n < 2 or k < 2:
        return float("nan")
    ranks = np.apply_along_axis(rankdata, 1, matrix)
    rank_sums = ranks.sum(axis=0)
    s = ((rank_sums - rank_sums.mean()) ** 2).sum()
    denom = n ** 2 * (k ** 3 - k) / 12.0
    return float(s / denom) if denom else float("nan")


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * pvals[idx])
        adj[idx] = min(running, 1.0)
    return adj.tolist()


def build_matrix(
    rows: list[dict], metric: str, models: list[str], dataset: str | None
) -> tuple[np.ndarray, list[str]]:
    """(n_sentences, n_models) matrix over sentences ALL models completed."""
    table: dict[str, dict[str, float]] = defaultdict(dict)
    for r in rows:
        if dataset and r["dataset"] != dataset:
            continue
        try:
            v = float(r[metric])
        except (TypeError, ValueError):
            continue
        if not np.isfinite(v):
            continue
        table[f"{r['dataset']}|{r['sample_id']}"][r["model"]] = v
    keys = [k for k, d in table.items() if all(m in d for m in models)]
    keys.sort()
    mat = np.array([[table[k][m] for m in models] for k in keys], dtype=float)
    return mat, keys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-sample", default="results/per_sample_results.csv")
    ap.add_argument("--config", default="configs/evaluation.yaml")
    ap.add_argument("--exclusions", default="results/leakage_exclusions.json")
    ap.add_argument("--out-json", default="results/statistical_tests.json")
    ap.add_argument("--out-csv", default="results/statistical_tests.csv")
    ap.add_argument("--metrics", default="cer_strict,cer_relaxed,wer_strict,wer_relaxed")
    args = ap.parse_args()

    from scipy.stats import friedmanchisquare, wilcoxon

    import yaml

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    n_boot = int(cfg["statistics"]["bootstrap_resamples"])
    level = float(cfg["statistics"]["confidence_level"])

    excl: set[str] = set()
    if Path(args.exclusions).exists():
        excl = set(json.loads(Path(args.exclusions).read_text()))
        print(f"excluding {len(excl)} leaked sample(s) from primary analysis")

    rows = [r for r in csv.DictReader(open(args.per_sample, encoding="utf-8"))
            if r["sample_id"] not in excl]
    datasets = sorted({r["dataset"] for r in rows})
    # The codec-reconstruction row is an ASR-floor anchor, not a competing system.
    models = sorted({r["model"] for r in rows if r["model"] != "REFERENCE_codec"})
    print(f"{len(rows)} rows | models={models} | datasets={datasets}")

    out: dict[str, Any] = {"models": models, "datasets": datasets,
                           "n_bootstrap": n_boot, "descriptive": {},
                           "omnibus": {}, "pairwise": {}, "asr_floor": {}}
    flat: list[dict] = []

    # --- ASR floor -----------------------------------------------------------
    for ds in datasets:
        ref = [float(r["cer_strict"]) for r in rows
               if r["model"] == "REFERENCE_codec" and r["dataset"] == ds
               and r["cer_strict"] not in ("", None)
               and np.isfinite(float(r["cer_strict"]))]
        if ref:
            a = np.array(ref)
            out["asr_floor"][ds] = {
                "n": int(a.size), "mean_cer_strict": float(a.mean()),
                "median": float(np.median(a)),
                "ci95": bootstrap_ci_paired(a, n_boot, level),
                "note": "Whisper's error on SNAC codec-reconstructed reference "
                        "audio (NOT original natural speech). It bounds what "
                        "the ASR evaluator achieves on this material.",
            }

    for metric in args.metrics.split(","):
        out["descriptive"][metric] = {}
        out["omnibus"][metric] = {}
        out["pairwise"][metric] = {}

        # Per-dataset is the primary reporting unit (in-domain and challenge
        # differ in reference length, domain, and reference availability, so a
        # pooled number is not interpretable). "ALL" is retained only as a
        # secondary, explicitly-labelled aggregate.
        for ds in datasets + [None]:
            key = ds or "ALL_pooled_secondary"

            # descriptive, per model
            desc = {}
            for m in models + ["REFERENCE_codec"]:
                vals = []
                edits = 0.0
                units = 0.0
                for r in rows:
                    if r["model"] != m or (ds and r["dataset"] != ds):
                        continue
                    try:
                        v = float(r[metric])
                    except (TypeError, ValueError):
                        continue
                    if not np.isfinite(v):
                        continue
                    vals.append(v)
                    # corpus-level accumulation
                    try:
                        u = float(r["ref_chars"] if "cer" in metric else r["ref_words"])
                        edits += v * u
                        units += u
                    except (TypeError, ValueError, KeyError):
                        pass
                if not vals:
                    continue
                a = np.array(vals)
                lo, hi = bootstrap_ci_paired(a, n_boot, level)
                desc[m] = {
                    "n": int(a.size),
                    "macro_mean": float(a.mean()),
                    "median": float(np.median(a)),
                    "std": float(a.std(ddof=1)) if a.size > 1 else float("nan"),
                    "ci95_low": lo, "ci95_high": hi,
                    "corpus_level": float(edits / units) if units else float("nan"),
                }
            out["descriptive"][metric][key] = desc

            mat, keys = build_matrix(rows, metric, models, ds)
            if mat.shape[0] < 5 or mat.shape[1] < 2:
                continue

            if mat.shape[1] >= 3:
                try:
                    stat, p = friedmanchisquare(*[mat[:, i] for i in range(mat.shape[1])])
                    out["omnibus"][metric][key] = {
                        "test": "friedman", "statistic": float(stat), "p_value": float(p),
                        "kendalls_w": kendalls_w(mat), "n_paired_sentences": int(mat.shape[0]),
                    }
                except ValueError as exc:
                    out["omnibus"][metric][key] = {"error": str(exc)}

            pairs = list(itertools.combinations(range(len(models)), 2))
            raw_p, recs = [], []
            for i, j in pairs:
                x, y = mat[:, i], mat[:, j]
                if np.allclose(x, y):
                    p = 1.0
                    stat = 0.0
                else:
                    try:
                        stat, p = wilcoxon(x, y)
                    except ValueError:
                        p, stat = 1.0, 0.0
                raw_p.append(float(p))
                recs.append({
                    "metric": metric, "dataset": key,
                    "model_a": models[i], "model_b": models[j],
                    "mean_a": float(x.mean()), "mean_b": float(y.mean()),
                    "mean_difference": float(x.mean() - y.mean()),
                    "statistic": float(stat), "p_value": float(p),
                    "effect_size_rank_biserial": rank_biserial(x, y),
                    "n_paired": int(mat.shape[0]),
                })
            for rec, padj in zip(recs, holm(raw_p)):
                rec["p_value_holm"] = padj
                rec["significant_holm_0.05"] = bool(padj < 0.05)
            out["pairwise"][metric][key] = recs
            flat += recs

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2, default=float))
    if flat:
        with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(flat[0]))
            w.writeheader()
            w.writerows(flat)

    print(f"\n-> {args.out_json}\n-> {args.out_csv}")
    for ds, v in out["asr_floor"].items():
        print(f"ASR floor [{ds}]: CER_strict={v['mean_cer_strict']:.4f} (n={v['n']})")
    for ds in datasets:
        dd = out["descriptive"].get("cer_strict", {}).get(ds, {})
        if not dd:
            continue
        print(f"\nCER_strict [{ds}] (corpus-level | median | macro):")
        for m, sv in sorted(dd.items(), key=lambda kv: kv[1]["corpus_level"]):
            print(f"  {m:34s} corpus={sv['corpus_level']:.4f}  "
                  f"median={sv['median']:.4f}  macro={sv['macro_mean']:.4f}  n={sv['n']}")
        pw = out["pairwise"].get("cer_strict", {}).get(ds, [])
        if pw:
            print(f"  -- paired Wilcoxon (Holm-corrected), {ds}:")
            for r in sorted(pw, key=lambda x: x["p_value_holm"]):
                mark = "*" if r["significant_holm_0.05"] else " "
                print(f"   {mark} {r['model_a'][:26]:26s} vs {r['model_b'][:26]:26s} "
                      f"d={r['mean_difference']:+.4f} p={r['p_value_holm']:.2e} "
                      f"rb={r['effect_size_rank_biserial']:+.3f}")
    d = out["descriptive"].get("cer_strict", {}).get("ALL_pooled_secondary", {})
    if False:
        # Corpus-level leads: it is the length-weighted definition and is not
        # distorted by very short references (see utils.corpus_error_rate).
        print("\nCER_strict by system (corpus-level | median | macro):")
        for m, s in sorted(d.items(), key=lambda kv: kv[1]["corpus_level"]):
            print(f"  {m:34s} corpus={s['corpus_level']:.4f}  "
                  f"median={s['median']:.4f}  macro={s['macro_mean']:.4f}  n={s['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
