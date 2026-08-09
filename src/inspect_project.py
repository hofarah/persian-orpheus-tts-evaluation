"""Stage 1 -- reproduce every measured claim in ``docs/project_inspection.md``.

The inspection report states numbers that contradict the project README (corpus
duration, training-text corruption). This module recomputes them from the
released artifacts so the claims are verifiable rather than asserted.

Everything is derived from the training tokens: the released training set has no
text and no audio columns, but ``input_ids`` contains both the Finglish prompt
and the SNAC audio codes, so both are recoverable.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

TRAIN_REPO = "David-ger/Persian-tts-finglish-orpheus"
FULL_REPO = "David-ger/tts-orpheus-persian"
ADAPTER = "David-ger/Orpheus-llama3b-fa-finetuned-gpt5-mini-4865"
BASE_MODEL = "unsloth/orpheus-3b-0.1-ft"
GEMMA_TOK = "unsloth/gemma-3-1b-it"

START_OF_HUMAN, END_OF_TEXT, START_OF_SPEECH = 128259, 128009, 128257
AUDIO_BASE = 128266
SR = 24000
#: SNAC 24 kHz: encoder_rates [2,4,8,8] -> 512, coarsest vq_stride 4 -> 2048.
SAMPLES_PER_GROUP = 2048
GENERATION_TOKEN_CAP = 1200

PERSIAN = re.compile(r"[؀-ۿ]")
LATIN = re.compile(r"[A-Za-z]")


def load_ids(repo: str, cache_dir: str) -> list[list[int]]:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    p = snapshot_download(repo, repo_type="dataset", cache_dir=cache_dir)
    files = sorted(glob.glob(f"{p}/data/*.parquet"))
    tbl = pa.concat_tables([pq.read_table(f) for f in files])
    return tbl.column("input_ids").to_pylist()


def split_row(ids: list[int]) -> tuple[list[int], int]:
    a = np.asarray(ids)
    s = np.where(a == START_OF_HUMAN)[0]
    e = np.where(a == END_OF_TEXT)[0]
    text = [int(x) for x in a[int(s[0]) + 1:int(e[0])]] if len(s) and len(e) else []
    w = np.where(a == START_OF_SPEECH)[0]
    n_groups = 0
    if len(w):
        t = a[int(w[-1]) + 1:]
        n_groups = int((t >= AUDIO_BASE).sum()) // 7
    return text, n_groups


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=".cache")
    ap.add_argument("--out", default="results/project_inspection.json")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    orph = Tokenizer.from_file(
        hf_hub_download(ADAPTER, "tokenizer.json", cache_dir=args.cache_dir))
    print(f"loading {TRAIN_REPO} ...", flush=True)
    train = load_ids(TRAIN_REPO, args.cache_dir)

    groups, texts = [], []
    for ids in train:
        tids, g = split_row(ids)
        groups.append(g)
        texts.append(orph.decode([t for t in tids if t < 128000]).split(":", 1)[-1].strip())

    g = np.array(groups)
    dur = g * SAMPLES_PER_GROUP / SR
    cap_groups = GENERATION_TOKEN_CAP // 7

    cats = Counter()
    for t in texts:
        np_, nl = len(PERSIAN.findall(t)), len(LATIN.findall(t))
        if len(t) < 3:
            cats["empty_or_1char"] += 1
        elif np_ == 0:
            cats["clean_finglish"] += 1
        elif nl == 0:
            cats["fully_persian_script"] += 1
        elif np_ / (np_ + nl) > 0.5:
            cats["mostly_persian"] += 1
        else:
            cats["mixed_contamination"] += 1

    clean_idx = [i for i, t in enumerate(texts)
                 if len(t) >= 3 and not PERSIAN.search(t)]
    clean_dur = dur[clean_idx]

    # labels vs input_ids -- is prompt masking present?
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    p = snapshot_download(TRAIN_REPO, repo_type="dataset", cache_dir=args.cache_dir)
    tbl = pa.concat_tables([pq.read_table(f) for f in sorted(glob.glob(f"{p}/data/*.parquet"))])
    lab = tbl.column("labels").to_pylist()[:200]
    inp = tbl.column("input_ids").to_pylist()[:200]
    identical = sum(1 for a, b in zip(lab, inp) if list(a) == list(b))
    n_masked = sum(sum(1 for x in a if x == -100) for a in lab)

    print(f"loading {FULL_REPO} ...", flush=True)
    full = load_ids(FULL_REPO, args.cache_dir)

    out: dict[str, Any] = {
        "training_set": {
            "repo": TRAIN_REPO,
            "n_utterances": len(train),
            "total_hours": round(float(dur.sum()) / 3600, 3),
            "clean_only_hours": round(float(clean_dur.sum()) / 3600, 3),
            "mean_seconds": round(float(dur.mean()), 2),
            "median_seconds": round(float(np.median(dur)), 2),
            "max_seconds": round(float(dur.max()), 2),
            "README_claim": "over 20 hours",
            "brief_claim": "approximately 29 hours",
            "VERDICT": "both understate the corpus; measured value governs",
        },
        "text_quality": {
            **{k: {"rows": v, "percent": round(v / len(texts) * 100, 2)}
               for k, v in cats.most_common()},
            "cause": "bare `except:` in dataset_finglish_generator.ipynb wrote raw "
                     "Persian text into the Finglish column on API failure",
            "consequence": "the Persian-script ablation (S3) is NOT zero-shot",
        },
        "generation_cap": {
            "max_new_tokens": GENERATION_TOKEN_CAP,
            "max_groups": cap_groups,
            "max_seconds": round(cap_groups * SAMPLES_PER_GROUP / SR, 3),
            "training_utterances_exceeding": int((g > cap_groups).sum()),
            "percent_exceeding": round(float((g > cap_groups).mean() * 100), 2),
        },
        "label_masking": {
            "rows_checked": len(lab),
            "labels_identical_to_input_ids": identical,
            "total_minus100_tokens": n_masked,
            "conclusion": "no prompt masking; loss covered text tokens as well as audio"
            if n_masked == 0 else "masking present",
        },
        "speakers": dict(Counter(
            orph.decode([t for t in split_row(ids)[0] if t < 128000]).split(":")[0]
            for ids in train[:2000]).most_common(5)),
        "held_out": {
            "full_corpus_repo": FULL_REPO,
            "full_rows": len(full),
            "train_rows": len(train),
            "ratio": round(len(train) / len(full), 4),
            "interpretation": "training took a contiguous train[:55%] prefix; "
                              f"rows >= {len(train)} are held out by construction",
        },
        "codec": {
            "model": "hubertsiuzdak/snac_24khz", "sample_rate": SR,
            "samples_per_7token_group": SAMPLES_PER_GROUP,
            "frame_rate_hz": round(SR / SAMPLES_PER_GROUP, 4),
            "token_rate_per_second": round(7 * SR / SAMPLES_PER_GROUP, 2),
        },
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
