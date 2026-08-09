"""Validate that Qwen's text processor represents our Finglish faithfully.

This is a **validation gate, not a representation-selection study**. The primary
(and only) Qwen training arm uses the same Finglish strings as
``ours_orpheus_finglish``; the question here is narrower:

    does Qwen's tokenizer round-trip those exact strings, or does it silently
    normalize, drop, or substitute characters?

A silent change would break the "identical input" premise of the Qwen vs
Orpheus comparison, so any lossy row is reported by id.

Persian script is measured only because 12.51% of the training rows contain it
(a known upstream data fault that Orpheus also trained on, kept here to keep
the exposure difference as small as possible) -- not because Persian script is
a candidate representation.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

PERSIAN = re.compile(r"[؀-ۿ]")
ZWNJ = "‌"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="qwen3_tts/dataset_rows.csv")
    ap.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    ap.add_argument("--out", default="qwen3_tts/tokenizer_validation.json")
    ap.add_argument("--bad-out", default="qwen3_tts/tokenizer_lossy_rows.csv")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    tok = getattr(proc, "tokenizer", proc)

    rows = list(csv.DictReader(open(args.rows, encoding="utf-8")))
    if args.limit:
        rows = rows[:args.limit]
    print(f"checking {len(rows)} training strings against {args.model}", flush=True)

    stats = Counter()
    tok_per_char: list[float] = []
    tok_counts: list[int] = []
    lossy: list[dict[str, Any]] = []
    unk_id = getattr(tok, "unk_token_id", None)

    for i, r in enumerate(rows):
        text = r["text"]
        if not text:
            stats["empty_text"] += 1
            continue
        ids = tok(text, add_special_tokens=False)["input_ids"]
        back = tok.decode(ids, skip_special_tokens=True)

        tok_counts.append(len(ids))
        tok_per_char.append(len(ids) / max(len(text), 1))
        if unk_id is not None and unk_id in ids:
            stats["contains_unk_token"] += 1

        # Round-trip fidelity. NFC-normalize both sides: a pure Unicode
        # normalization difference is not a content change.
        a = unicodedata.normalize("NFC", text)
        b = unicodedata.normalize("NFC", back)
        if a == b:
            stats["roundtrip_exact"] += 1
        elif a.strip() == b.strip():
            stats["roundtrip_whitespace_only"] += 1
        else:
            stats["roundtrip_LOSSY"] += 1
            if len(lossy) < 500:
                lossy.append({
                    "sample_id": r["sample_id"], "original": text[:180],
                    "decoded": back[:180],
                    "orig_len": len(text), "decoded_len": len(back),
                    "has_persian": bool(PERSIAN.search(text)),
                    "has_zwnj": ZWNJ in text,
                })

        if PERSIAN.search(text):
            stats["rows_with_persian_script"] += 1
        if ZWNJ in text:
            stats["rows_with_zwnj"] += 1
            if ZWNJ not in back:
                stats["zwnj_dropped"] += 1
        if (i + 1) % 4000 == 0:
            print(f"  {i+1}/{len(rows)}", flush=True)

    import numpy as np

    tc = np.array(tok_counts) if tok_counts else np.zeros(0)
    tpc = np.array(tok_per_char) if tok_per_char else np.zeros(0)
    n = len(rows)
    lossy_rate = stats["roundtrip_LOSSY"] / max(n, 1)

    out: dict[str, Any] = {
        "model": args.model,
        "n_rows": n,
        "purpose": "validation gate only; Finglish is the fixed primary "
                   "representation per experiment design",
        "counts": dict(stats),
        "roundtrip_exact_rate": round(stats["roundtrip_exact"] / max(n, 1), 6),
        "roundtrip_lossy_rate": round(lossy_rate, 6),
        "tokens_per_sentence": {
            "mean": round(float(tc.mean()), 2) if tc.size else None,
            "median": round(float(np.median(tc)), 2) if tc.size else None,
            "p95": round(float(np.percentile(tc, 95)), 2) if tc.size else None,
            "max": int(tc.max()) if tc.size else None,
        },
        "tokens_per_character": {
            "mean": round(float(tpc.mean()), 4) if tpc.size else None,
            "p95": round(float(np.percentile(tpc, 95)), 4) if tpc.size else None,
        },
        # A high lossy rate would invalidate the "identical input" premise of
        # the Qwen vs Orpheus comparison.
        "verdict": "PASS" if lossy_rate < 0.01 else "FAIL",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    if lossy:
        with open(args.bad_out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(lossy[0]))
            w.writeheader()
            w.writerows(lossy)
        print(f"  lossy examples -> {args.bad_out}")

    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
