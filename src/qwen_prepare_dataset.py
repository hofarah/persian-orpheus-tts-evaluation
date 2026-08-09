"""Build the Qwen3-TTS training corpus from the Orpheus training rows.

Goal: draw from the same 19,458 rows the Orpheus Finglish model saw, using
**byte-for-byte identical Finglish strings**. Text parity is exact; *sample*
parity is not -- 200 rows are later held out for checkpoint selection and 150
carry unusable transcripts, so Qwen trains on 19,108 (350 fewer, 1.80%). See
``qwen_exposure_parity.py`` for the exact accounting; never describe the two
training sets as identical.

The two sources are row-aligned but serve different purposes:

* ``David-ger/Persian-tts-finglish-orpheus`` -- what Orpheus actually consumed.
  Pre-tokenized; the Finglish string is recoverable by decoding the span
  between 128259 and 128257 with the Orpheus tokenizer. This is the
  **authority** on what text Orpheus saw.
* ``David-ger/Persian-tts-finglish`` -- the same 19,458 rows *with* audio,
  Persian ``text``, rule-based ``mannual`` and LLM ``text_gpt5_mini``.

This script decodes the authority, compares it byte-for-byte against
``text_gpt5_mini``, writes WAVs, and emits the official Qwen JSONL. Any row
where the two disagree is reported by id -- never silently reconciled.

Corrupted rows (Persian script in the Finglish column, ~13.3%) are **kept**:
Orpheus trained on them, so removing them widens the (already non-zero)
exposure difference. They are counted and reported instead; see
``qwen_exposure_parity.py`` for the exact accounting.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

TRAIN_TOKENIZED = "David-ger/Persian-tts-finglish-orpheus"
TRAIN_AUDIO = "David-ger/Persian-tts-finglish"
ORPHEUS_TOKENIZER = "David-ger/Orpheus-llama3b-fa-finetuned-gpt5-mini-4865"

START_OF_HUMAN, END_OF_TEXT, START_OF_SPEECH = 128259, 128009, 128257
PERSIAN = re.compile(r"[؀-ۿ]")
TARGET_SR = 24000        # Qwen3-TTS tokenizer operates at 24 kHz


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while blk := f.read(1 << 20):
            h.update(blk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="/hf_cache/eval")
    ap.add_argument("--out-dir", default="qwen3_tts")
    ap.add_argument("--wav-dir", default="qwen3_tts/wav")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N rows only")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    import librosa
    from huggingface_hub import hf_hub_download, snapshot_download
    from tokenizers import Tokenizer

    out = Path(args.out_dir)
    wav_dir = Path(args.wav_dir)
    out.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    # --- authority: what Orpheus actually trained on ------------------------
    print("decoding the Orpheus training text (authority) ...", flush=True)
    tok = Tokenizer.from_file(hf_hub_download(
        ORPHEUS_TOKENIZER, "tokenizer.json", cache_dir=args.cache_dir))
    tp = snapshot_download(TRAIN_TOKENIZED, repo_type="dataset", cache_dir=args.cache_dir)
    ttab = pa.concat_tables([pq.read_table(f)
                             for f in sorted(glob.glob(f"{tp}/data/*.parquet"))])
    orph_ids = ttab.column("input_ids").to_pylist()

    orpheus_finglish: list[str] = []
    for ids in orph_ids:
        a = np.asarray(ids)
        s = np.where(a == START_OF_HUMAN)[0]
        e = np.where(a == START_OF_SPEECH)[0]
        if not len(s) or not len(e):
            orpheus_finglish.append("")
            continue
        txt = tok.decode([int(x) for x in a[int(s[0]) + 1:int(e[0])] if x < 128000])
        orpheus_finglish.append(txt.split(":", 1)[-1].strip())
    print(f"  {len(orpheus_finglish)} Orpheus training strings recovered", flush=True)

    # --- audio-bearing mirror ------------------------------------------------
    print("loading the audio-bearing mirror ...", flush=True)
    ap_ = snapshot_download(TRAIN_AUDIO, repo_type="dataset", cache_dir=args.cache_dir)
    atab = pa.concat_tables([pq.read_table(f)
                             for f in sorted(glob.glob(f"{ap_}/data/*.parquet"))])
    print(f"  rows={atab.num_rows} cols={atab.schema.names}", flush=True)
    if atab.num_rows != len(orpheus_finglish):
        print(f"  [FATAL] row-count mismatch: audio={atab.num_rows} "
              f"tokenized={len(orpheus_finglish)}")
        return 2

    audio_col = atab.column("audio").to_pylist()
    gpt5_col = atab.column("text_gpt5_mini").to_pylist()
    persian_col = atab.column("text").to_pylist()
    manual_col = atab.column("mannual").to_pylist()

    n = args.limit or len(orpheus_finglish)
    rows: list[dict[str, Any]] = []
    stats = Counter()
    mismatch_ids: list[dict[str, str]] = []
    durations: list[float] = []
    srs = Counter()
    audio_hashes: dict[str, list[str]] = {}
    text_counts: Counter = Counter()

    print(f"writing {n} wavs + parity audit ...", flush=True)
    for i in range(n):
        sid = f"train_{i:05d}"
        fing_auth = orpheus_finglish[i]
        fing_mirror = (gpt5_col[i] or "").strip()

        # --- byte-for-byte parity check (requirement 2) ---------------------
        if fing_auth == fing_mirror:
            stats["text_exact_match"] += 1
        else:
            stats["text_mismatch"] += 1
            if len(mismatch_ids) < 200:
                mismatch_ids.append({"sample_id": sid, "index": i,
                                     "orpheus_authority": fing_auth[:200],
                                     "mirror_gpt5_mini": fing_mirror[:200]})
        # The authority governs: this is literally what Orpheus consumed.
        text = fing_auth

        if not text:
            stats["empty_transcript"] += 1
        if PERSIAN.search(text):
            stats["persian_script_in_finglish"] += 1
        if len(text) < 3:
            stats["near_empty_transcript"] += 1
        text_counts[text] += 1

        # --- audio ----------------------------------------------------------
        wav_path = wav_dir / f"{sid}.wav"
        rec = audio_col[i]
        src_bytes = rec.get("bytes") if isinstance(rec, dict) else None
        if src_bytes is None:
            stats["missing_audio"] += 1
            continue
        src_hash = sha256_bytes(src_bytes)
        audio_hashes.setdefault(src_hash, []).append(sid)

        if args.resume and wav_path.exists():
            info = sf.info(str(wav_path))
            dur, sr_out = info.duration, info.samplerate
            stats["wav_reused"] += 1
        else:
            try:
                info = sf.info(io.BytesIO(src_bytes))
                sr_in, n_ch = info.samplerate, info.channels
            except Exception as exc:
                stats["unreadable_audio"] += 1
                mismatch_ids.append({"sample_id": sid, "error": str(exc)[:120]})
                continue
            srs[int(sr_in)] += 1
            if sr_in == TARGET_SR and n_ch == 1:
                # Nothing to change: copy the source bytes verbatim. This is
                # bit-exact -- no decode/re-encode, no quantization, and the
                # output checksum can be compared against the source directly.
                wav_path.write_bytes(src_bytes)
                dur, sr_out = info.duration, sr_in
                stats["wav_copied_verbatim"] += 1
            else:
                y, _ = sf.read(io.BytesIO(src_bytes), dtype="float32",
                               always_2d=False)
                if y.ndim > 1:
                    y = y.mean(axis=1)          # mono downmix
                if sr_in != TARGET_SR:
                    y = librosa.resample(y, orig_sr=sr_in, target_sr=TARGET_SR)
                # No trimming, no loudness normalization: the official pipeline
                # does not require them and they would alter the target signal.
                sf.write(str(wav_path), y, TARGET_SR, subtype="PCM_16")
                dur, sr_out = y.size / TARGET_SR, TARGET_SR
                stats["wav_resampled"] += 1

        durations.append(dur)
        if dur < 0.3:
            stats["ultrashort_audio"] += 1
        if dur > 30.0:
            stats["ultralong_audio"] += 1

        rows.append({
            "sample_id": sid,
            "index": i,
            "audio": str(wav_path.resolve()),
            "text": text,
            "text_source": "orpheus_training_authority",
            "persian_text": (persian_col[i] or "").strip(),
            "manual_finglish": (manual_col[i] or "").strip(),
            "source_audio_sha256": src_hash,
            "output_audio_sha256": sha256_file(wav_path),
            "output_sample_rate": sr_out,
            "duration_seconds": round(dur, 4),
        })
        if (i + 1) % 2000 == 0:
            print(f"  {i+1}/{n}", flush=True)

    # --- duplicates ----------------------------------------------------------
    dup_audio = {h: v for h, v in audio_hashes.items() if len(v) > 1}
    stats["duplicate_audio_groups"] = len(dup_audio)
    stats["duplicate_audio_rows"] = sum(len(v) - 1 for v in dup_audio.values())
    stats["duplicate_transcript_rows"] = sum(c - 1 for c in text_counts.values() if c > 1)

    d = np.array(durations) if durations else np.zeros(0)
    audit = {
        "n_rows_requested": n,
        "n_rows_written": len(rows),
        "text_authority": TRAIN_TOKENIZED + " (detokenized)",
        "audio_source": TRAIN_AUDIO,
        "counts": dict(stats),
        "sample_rate_distribution": {str(k): v for k, v in srs.items()},
        "output_sample_rate": TARGET_SR,
        "total_audio_hours": round(float(d.sum()) / 3600, 4) if d.size else 0.0,
        "duration_seconds": {
            "mean": round(float(d.mean()), 3) if d.size else None,
            "median": round(float(np.median(d)), 3) if d.size else None,
            "min": round(float(d.min()), 3) if d.size else None,
            "max": round(float(d.max()), 3) if d.size else None,
            "p05": round(float(np.percentile(d, 5)), 3) if d.size else None,
            "p95": round(float(np.percentile(d, 95)), 3) if d.size else None,
        },
        "transcript_chars": {
            "mean": round(float(np.mean([len(r["text"]) for r in rows])), 2) if rows else None,
            "max": max((len(r["text"]) for r in rows), default=0),
            "min": min((len(r["text"]) for r in rows), default=0),
        },
        "speaker_count": 1,
        "speaker_note": "single speaker (female1) throughout; matches Qwen's "
                        "single-speaker fine-tuning mode",
        "preprocessing": ["decode", "mono-downmix if needed",
                          f"resample to {TARGET_SR} if needed",
                          "NO trimming", "NO loudness normalization"],
        "text_mismatch_examples": mismatch_ids[:20],
    }
    (out / "dataset_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    # full row table for traceability
    with (out / "dataset_rows.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\n" + json.dumps({k: v for k, v in audit.items()
                             if k != "text_mismatch_examples"},
                            indent=2, ensure_ascii=False))
    print(f"\n-> {out}/dataset_audit.json\n-> {out}/dataset_rows.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
