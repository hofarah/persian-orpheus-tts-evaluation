"""Data-leakage and overlap audit (spec §5).

Checks every evaluation sentence against the *actual recovered training text*
(both the Persian source and the Finglish the model was trained on) at nine
levels of strictness, from byte-identical to near-duplicate.

Any evaluation sample that overlaps training must be excluded from the primary
results and listed separately -- this module produces that exclusion list.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize_persian import (  # noqa: E402
    collapse_for_matching,
    normalize_relaxed,
    normalize_strict,
)

PERSIAN = re.compile(r"[؀-ۿ]")
TRAIN_ROWS = 19458
#: Jaccard/char-ratio at or above this is treated as a near-duplicate.
NEAR_DUP_THRESHOLD = 0.85


def char_ngrams(s: str, n: int = 4) -> set[str]:
    s = s.replace(" ", "")
    return {s[i:i + n] for i in range(max(len(s) - n + 1, 0))} or {s}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def recover_training_text(cache_dir: str) -> tuple[list[str], list[str]]:
    """Return (persian_texts, finglish_texts) for all training rows."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, snapshot_download
    from tokenizers import Tokenizer

    gem = Tokenizer.from_file(
        hf_hub_download("unsloth/gemma-3-1b-it", "tokenizer.json", cache_dir=cache_dir))
    orph = Tokenizer.from_file(hf_hub_download(
        "David-ger/Orpheus-llama3b-fa-finetuned-gpt5-mini-4865",
        "tokenizer.json", cache_dir=cache_dir))
    full = snapshot_download("David-ger/tts-orpheus-persian",
                             repo_type="dataset", cache_dir=cache_dir)
    tr = snapshot_download("David-ger/Persian-tts-finglish-orpheus",
                           repo_type="dataset", cache_dir=cache_dir)
    fb = pq.read_table(sorted(glob.glob(f"{full}/data/*.parquet"))[0]).column("input_ids").to_pylist()
    ta = pq.read_table(sorted(glob.glob(f"{tr}/data/*.parquet"))[0]).column("input_ids").to_pylist()

    def between(ids, tok, lo=128259, hi=128009, mask_specials=False):
        a = np.asarray(ids)
        s = np.where(a == lo)[0]
        e = np.where(a == hi)[0]
        if not len(s) or not len(e):
            return ""
        span = a[int(s[0]) + 1:int(e[0])]
        if mask_specials:
            span = span[span < 128000]
        return tok.decode([int(x) for x in span]).strip()

    persian = [between(r, gem) for r in fb[:TRAIN_ROWS]]
    finglish = [between(r, orph, mask_specials=True).split(":", 1)[-1].strip() for r in ta]
    return persian, finglish


def audio_hashes(paths: Iterable[Path]) -> dict[str, list[str]]:
    """md5 of raw PCM bytes -> list of files (spec §5.7)."""
    import soundfile as sf

    out: dict[str, list[str]] = defaultdict(list)
    for p in paths:
        try:
            data, _ = sf.read(str(p), dtype="int16")
            out[hashlib.md5(np.ascontiguousarray(data).tobytes()).hexdigest()].append(str(p))
        except Exception:
            continue
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=".cache")
    ap.add_argument("--manifests", nargs="+",
                    default=["data/in_domain_manifest.csv", "data/challenge_manifest.csv"])
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--figures-dir", default="figures")
    args = ap.parse_args()

    print("recovering training text ...", flush=True)
    tr_persian, tr_finglish = recover_training_text(args.cache_dir)
    print(f"  training rows: persian={len(tr_persian)} finglish={len(tr_finglish)}", flush=True)

    # Index the training side at every strictness level (spec §5.1-§5.4).
    idx_exact_fa = {t for t in tr_persian if t}
    idx_exact_fi = {t for t in tr_finglish if t}
    idx_norm_fa = {normalize_strict(t) for t in tr_persian if t}
    idx_relax_fa = {normalize_relaxed(t) for t in tr_persian if t}
    idx_collapse_fa = {collapse_for_matching(t) for t in tr_persian if t}
    idx_collapse_fi = {collapse_for_matching(t) for t in tr_finglish if t}

    # Bucket training n-grams by length so near-duplicate search stays tractable.
    tr_grams: list[tuple[int, set[str], str]] = []
    for t in tr_persian:
        if len(t) >= 10:
            tr_grams.append((len(t), char_ngrams(normalize_relaxed(t)), t))
    by_len: dict[int, list[tuple[int, set[str], str]]] = defaultdict(list)
    for item in tr_grams:
        by_len[item[0] // 20].append(item)

    tr_tokens = [set(normalize_relaxed(t).split()) for t in tr_persian if len(t) >= 10]

    rows_out: list[dict] = []
    summary: dict[str, dict] = {}

    for mpath in args.manifests:
        p = Path(mpath)
        if not p.exists():
            print(f"[skip] {mpath} not found")
            continue
        rows = list(csv.DictReader(p.open(encoding="utf-8")))
        name = p.stem
        counts = defaultdict(int)
        print(f"\nchecking {name} ({len(rows)} rows) ...", flush=True)

        for r in rows:
            fa = r.get("persian_text", "")
            fi = r.get("finglish_text", "")
            flags: list[str] = []
            best_sim = 0.0
            best_match = ""

            if fa and fa in idx_exact_fa:
                flags.append("exact_persian")
            if fi and fi in idx_exact_fi:
                flags.append("exact_finglish")
            if fa and normalize_strict(fa) in idx_norm_fa:
                flags.append("normalized_persian")
            if fa and normalize_relaxed(fa) in idx_relax_fa:
                flags.append("relaxed_persian")
            if fa and collapse_for_matching(fa) in idx_collapse_fa:
                flags.append("collapsed_persian")
            if fi and collapse_for_matching(fi) in idx_collapse_fi:
                flags.append("collapsed_finglish")

            if len(fa) >= 10:
                g = char_ngrams(normalize_relaxed(fa))
                bucket = len(fa) // 20
                cands = (by_len.get(bucket, []) + by_len.get(bucket - 1, [])
                         + by_len.get(bucket + 1, []))
                for _, tg, ttext in cands:
                    s = jaccard(g, tg)
                    if s > best_sim:
                        best_sim, best_match = s, ttext
                if best_sim >= NEAR_DUP_THRESHOLD:
                    flags.append("near_duplicate_char")

                toks = set(normalize_relaxed(fa).split())
                tok_sim = max((len(toks & t) / len(toks | t) for t in tr_tokens if t),
                              default=0.0)
                if tok_sim >= NEAR_DUP_THRESHOLD:
                    flags.append("near_duplicate_token")
            else:
                tok_sim = 0.0

            status = "overlap" if flags else "clean"
            counts[status] += 1
            for f in flags:
                counts[f] += 1
            rows_out.append({
                "dataset": name,
                "sample_id": r["sample_id"],
                "persian_text": fa[:200],
                "overlap_status": status,
                "flags": ";".join(flags),
                "max_char_similarity": round(best_sim, 4),
                "max_token_similarity": round(tok_sim, 4),
                "closest_training_text": best_match[:200],
                "source_id": r.get("source_id", ""),
            })

        summary[name] = {
            "n_rows": len(rows),
            "clean": counts["clean"],
            "overlap": counts["overlap"],
            "overlap_rate": round(counts["overlap"] / max(len(rows), 1), 5),
            **{k: v for k, v in counts.items() if k not in ("clean", "overlap")},
        }
        print(f"  clean={counts['clean']}  overlap={counts['overlap']}", flush=True)

    # Source-level check (spec §5.9): training used a contiguous corpus prefix,
    # so held-out row indices must not fall inside it.
    src_violations = [
        r["sample_id"] for r in rows_out
        if r["source_id"].startswith("persianvox_nm_row_")
        and int(r["source_id"].rsplit("_", 1)[-1]) < TRAIN_ROWS
    ]
    summary["source_level"] = {
        "rule": f"held-out row index must be >= {TRAIN_ROWS}",
        "violations": len(src_violations),
        "violating_sample_ids": src_violations[:50],
    }

    res = Path(args.results_dir)
    res.mkdir(parents=True, exist_ok=True)
    with (res / "data_leakage_report.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    (res / "data_leakage_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))

    excl = [r["sample_id"] for r in rows_out if r["overlap_status"] == "overlap"]
    (res / "leakage_exclusions.json").write_text(json.dumps(excl, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        names = [k for k in summary if k != "source_level"]
        clean = [summary[n]["clean"] for n in names]
        over = [summary[n]["overlap"] for n in names]
        ax[0].bar(names, clean, label="clean", color="#4C78A8")
        ax[0].bar(names, over, bottom=clean, label="overlap", color="#E45756")
        ax[0].set_ylabel("utterances")
        ax[0].set_title("Training overlap by evaluation set")
        ax[0].legend()
        sims = [r["max_char_similarity"] for r in rows_out]
        ax[1].hist(sims, bins=40, color="#4C78A8")
        ax[1].axvline(NEAR_DUP_THRESHOLD, color="#E45756", ls="--",
                      label=f"near-dup threshold {NEAR_DUP_THRESHOLD}")
        ax[1].set_xlabel("max char 4-gram Jaccard vs training")
        ax[1].set_ylabel("count")
        ax[1].set_title("Similarity to nearest training sentence")
        ax[1].legend()
        fig.tight_layout()
        figs = Path(args.figures_dir)
        figs.mkdir(parents=True, exist_ok=True)
        fig.savefig(figs / "leakage_summary.png", dpi=200)
        fig.savefig(figs / "leakage_summary.pdf")
    except Exception as exc:
        print(f"[warn] figure not written: {exc}")

    print("\n" + json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
