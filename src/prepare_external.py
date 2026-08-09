"""Build Dataset B -- an independent, out-of-domain Persian text benchmark.

**Why not Common Voice.** Spec §4.B prefers Mozilla Common Voice Persian. It is
not usable here: `mozilla-foundation/common_voice_17_0` reports zero splits
through the datasets server ("The dataset is empty"), and the community mirror
`fsicoli/common_voice_17_0` is a script-based dataset the server refuses to
serve. Neither yields transcripts without a large gated/scripted download. The
attempt and its failure are recorded rather than quietly skipped.

**What is used instead.** `RohanAiLab/persian_daily_news` -- Persian news
articles, a domain entirely distinct from the training corpus (magazine
readings for the visually impaired). Sentences are drawn from article bodies,
filtered for length and script purity, deduplicated, and checked against the
recovered training text.

**Limitation carried by this set.** It is **text-only**: no reference audio, so
there is no ASR floor, no speaker similarity, and no paired prosody for
Dataset B. Those columns are NaN by design via `configs/evaluation.yaml`
(`has_reference_audio: false`). It supports exactly one thing -- whether
intelligibility generalizes to independent Persian content.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize_persian import collapse_for_matching, normalize_strict  # noqa: E402

DATASET = "RohanAiLab/persian_daily_news"
CONFIG = "default"
SPLIT = "train"
ROWS_API = "https://datasets-server.huggingface.co/rows"

PERSIAN = re.compile(r"[؀-ۿ]")
LATIN = re.compile(r"[A-Za-z]")
SENT_SPLIT = re.compile(r"(?<=[.!?؟।])\s+|\n+")
# Article boilerplate that is not natural read-aloud text.
BOILERPLATE = re.compile(r"(به گزارش|خبرگزاری|گفت‌وگو با خبرنگار|به نقل از|کد خبر)")


def fetch_rows(offset: int, length: int = 100, retries: int = 3) -> list[dict]:
    q = urllib.parse.urlencode({
        "dataset": DATASET, "config": CONFIG, "split": SPLIT,
        "offset": offset, "length": length})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(f"{ROWS_API}?{q}", timeout=60) as r:
                return [x["row"] for x in json.loads(r.read())["rows"]]
        except Exception as exc:
            if attempt == retries - 1:
                print(f"  [warn] offset {offset} failed: {exc}")
                return []
            time.sleep(2 * (attempt + 1))
    return []


def sentences_from(text: str) -> list[str]:
    out = []
    for s in SENT_SPLIT.split(text or ""):
        s = re.sub(r"\s+", " ", s).strip(" ‌-–—•*")
        if not s:
            continue
        out.append(s)
    return out


def acceptable(s: str, min_chars: int, max_chars: int) -> bool:
    if not (min_chars <= len(s) <= max_chars):
        return False
    n_fa = len(PERSIAN.findall(s))
    if n_fa < 0.6 * len(s.replace(" ", "")):
        return False
    if LATIN.search(s):                      # keep the set unambiguously Persian
        return False
    if BOILERPLATE.search(s):
        return False
    if s.count("،") > 4 or s.count('"') > 2:
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="spec §4.B asks for 300-1000")
    ap.add_argument("--pages", type=int, default=60)
    ap.add_argument("--page-size", type=int, default=100)
    ap.add_argument("--total-rows", type=int, default=1_975_940)
    ap.add_argument("--min-chars", type=int, default=40)
    ap.add_argument("--max-chars", type=int, default=180)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--cache-dir", default=".cache")
    ap.add_argument("--out", default="data/external_manifest.csv")
    args = ap.parse_args()

    rng = random.Random(args.seed)

    print(f"sampling {args.pages} pages from {DATASET} ...", flush=True)
    seen_texts: set[str] = set()
    cands: list[str] = []
    for i in range(args.pages):
        off = rng.randrange(0, max(args.total_rows - args.page_size, 1))
        for row in fetch_rows(off, args.page_size):
            for s in sentences_from(row.get("text", "")):
                if acceptable(s, args.min_chars, args.max_chars):
                    key = collapse_for_matching(s)
                    if key and key not in seen_texts:
                        seen_texts.add(key)
                        cands.append(s)
        if (i + 1) % 10 == 0:
            print(f"  page {i+1}/{args.pages}: {len(cands)} candidates", flush=True)
    print(f"  {len(cands)} unique candidate sentences", flush=True)
    if not cands:
        print("[FATAL] no candidates retrieved; dataset server may be unavailable")
        return 1

    # --- leakage guard against the recovered training text -------------------
    print("checking against training text ...", flush=True)
    train_keys: set[str] = set()
    try:
        from check_leakage import recover_training_text

        tr_fa, tr_fi = recover_training_text(args.cache_dir)
        train_keys = {collapse_for_matching(t) for t in tr_fa if t}
        train_keys |= {collapse_for_matching(t) for t in tr_fi if t}
        print(f"  training keys: {len(train_keys)}", flush=True)
    except Exception as exc:
        print(f"  [warn] could not load training text ({exc}); "
              "run check_leakage.py separately")

    clean = [s for s in cands if collapse_for_matching(s) not in train_keys]
    print(f"  {len(cands) - len(clean)} removed as training overlap")

    rng.shuffle(clean)
    chosen = clean[:args.n]
    if len(chosen) < args.n:
        print(f"[warn] only {len(chosen)} sentences available (target {args.n})")

    rows = []
    for i, s in enumerate(sorted(chosen, key=len)):
        rows.append({
            "sample_id": f"external_{i:04d}",
            "persian_text": s,
            "finglish_text": "",                 # filled by fill_finglish.py
            "normalized_persian_text": normalize_strict(s),
            "reference_audio_path": "",          # text-only set
            "reference_audio_kind": "none",
            "speaker_id": "",
            "source_id": DATASET,
            "source_type": "news_article_text",
            "duration_seconds": "",
            "split": "external_text_only",
            "training_overlap_status": "verified_disjoint" if train_keys else "unchecked",
            "n_chars": len(s),
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    stats = {
        "n_utterances": len(rows),
        "source": DATASET,
        "domain": "Persian news articles",
        "reference_audio": "none (text-only)",
        "common_voice_attempted": True,
        "common_voice_failure": (
            "mozilla-foundation/common_voice_17_0 reports zero splits via the "
            "datasets server; fsicoli/common_voice_17_0 is script-based and not "
            "served. Neither yields transcripts without a large scripted download."),
        "supports": ["intelligibility_generalization"],
        "does_not_support": ["asr_floor", "speaker_similarity", "paired_prosody"],
        "mean_chars": sum(r["n_chars"] for r in rows) / max(len(rows), 1),
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/external_stats.json").write_text(json.dumps(stats, indent=2,
                                                              ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    for r in rows[:3]:
        print("  ", r["persian_text"][:100])
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
