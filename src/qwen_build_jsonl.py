"""Emit the official Qwen3-TTS training JSONL and freeze it with a checksum.

Schema required by ``finetuning/README.md``:

    {"audio": "<wav>", "text": "<transcript>", "ref_audio": "<wav>"}

``ref_audio`` policy: the official README states *"Strongly recommended: use the
same ref_audio for all samples"*, because a constant reference improves speaker
consistency. Our corpus is single-speaker, so one reference is chosen
deterministically and reused for every row. Its checksum is recorded.

A held-out validation split is carved off for checkpoint selection. It is taken
from the **end** of the corpus (a contiguous tail), mirroring how the Orpheus
in-domain evaluation split was constructed, so that selection never sees the
utterances training optimizes on.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

PERSIAN = re.compile(r"[؀-ۿ]")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while blk := f.read(1 << 20):
            h.update(blk)
    return h.hexdigest()


def sha256_text(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="qwen3_tts/dataset_rows.csv")
    ap.add_argument("--out-dir", default="qwen3_tts")
    ap.add_argument("--val-size", type=int, default=200)
    ap.add_argument("--min-text-chars", type=int, default=3,
                    help="rows shorter than this cannot train a text->speech map")
    args = ap.parse_args()

    out = Path(args.out_dir)
    rows = list(csv.DictReader(open(args.rows, encoding="utf-8")))
    print(f"{len(rows)} candidate rows")

    # --- reference audio: deterministic, clean, mid-length -------------------
    def ref_score(r):
        d = float(r["duration_seconds"])
        t = r["text"]
        ok = (4.0 <= d <= 9.0) and not PERSIAN.search(t) and len(t) > 40
        # prefer closest to 6 s among clean rows
        return (0 if ok else 1, abs(d - 6.0))

    ref_row = sorted(rows, key=ref_score)[0]
    ref_path = Path(ref_row["audio"])
    ref_sha = sha256_file(ref_path)
    print(f"ref_audio: {ref_row['sample_id']} "
          f"({ref_row['duration_seconds']}s)  sha256={ref_sha[:16]}...")

    # --- usable rows ---------------------------------------------------------
    usable, skipped = [], []
    for r in rows:
        if len(r["text"]) < args.min_text_chars:
            skipped.append({"sample_id": r["sample_id"],
                            "reason": f"text shorter than {args.min_text_chars} chars",
                            "text": r["text"]})
            continue
        if float(r["duration_seconds"]) < 0.3:
            skipped.append({"sample_id": r["sample_id"],
                            "reason": "audio shorter than 0.3 s",
                            "duration": r["duration_seconds"]})
            continue
        usable.append(r)
    print(f"usable={len(usable)}  skipped={len(skipped)}")

    # contiguous tail as validation, so selection never sees trained utterances
    val = usable[-args.val_size:]
    train = usable[:-args.val_size]
    print(f"train={len(train)}  val={len(val)}")

    def write_jsonl(path: Path, subset):
        with path.open("w", encoding="utf-8") as f:
            for r in subset:
                f.write(json.dumps({
                    "audio": r["audio"],
                    "text": r["text"],
                    "ref_audio": str(ref_path),
                    # extra keys are ignored by the official loader but keep
                    # every record traceable back to an Orpheus sample id
                    "sample_id": r["sample_id"],
                }, ensure_ascii=False) + "\n")

    train_p, val_p = out / "train_raw.jsonl", out / "val_raw.jsonl"
    write_jsonl(train_p, train)
    write_jsonl(val_p, val)

    train_hours = sum(float(r["duration_seconds"]) for r in train) / 3600
    val_hours = sum(float(r["duration_seconds"]) for r in val) / 3600

    frozen = {
        "frozen_at_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "train_jsonl": str(train_p),
        "train_jsonl_sha256": sha256_text(train_p),
        "train_samples": len(train),
        "train_audio_hours": round(train_hours, 4),
        "val_jsonl": str(val_p),
        "val_jsonl_sha256": sha256_text(val_p),
        "val_samples": len(val),
        "val_audio_hours": round(val_hours, 4),
        "ref_audio": str(ref_path),
        "ref_audio_sample_id": ref_row["sample_id"],
        "ref_audio_sha256": ref_sha,
        "ref_audio_duration_s": float(ref_row["duration_seconds"]),
        "ref_audio_policy": "single constant reference for all rows, per the "
                            "official README recommendation; corpus is single-speaker",
        "skipped_rows": len(skipped),
        "skipped_detail": skipped[:100],
        "text_representation": "finglish",
        "text_authority": "David-ger/Persian-tts-finglish-orpheus (detokenized) "
                          "-- byte-for-byte identical to what ours_orpheus_finglish trained on",
        "orpheus_exposure_comparison": {
            "orpheus_train_samples": 19458,
            "orpheus_sample_presentations_1_epoch": 19458,
            "qwen_sample_presentations_1_epoch": len(train),
            "difference_presentations": 19458 - len(train),
            "difference_pct": round((19458 - len(train)) / 19458 * 100, 3),
            "note": "NOT exact parity. Qwen epoch 0 is the CLOSEST AVAILABLE "
                    "checkpoint to Orpheus's one-epoch data exposure, seeing "
                    f"{len(train)} presentations against Orpheus's 19458 -- "
                    f"{19458 - len(train)} fewer "
                    f"({round((19458 - len(train)) / 19458 * 100, 2)}%). "
                    "Do not describe it as exact exposure parity.",
        },
    }
    (out / "frozen_manifest.json").write_text(
        json.dumps(frozen, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({k: v for k, v in frozen.items() if k != "skipped_detail"},
                     indent=2, ensure_ascii=False))
    print(f"\n-> {train_p}\n-> {val_p}\n-> {out}/frozen_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
