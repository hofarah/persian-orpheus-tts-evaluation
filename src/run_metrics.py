"""Stage 5 -- run ASR/CER/WER, language ID, and failure detection over all
generated audio, and assemble ``results/per_sample_results.csv`` (spec §22).

Also transcribes the reference recordings so the **ASR floor** is known. Without
it, a CER of 0.19 is uninterpretable: part of it belongs to Whisper, not to the
synthesizer (spec §28.1/§28.2).

The reference is ``REFERENCE_codec`` -- SNAC codec reconstruction of held-out
recordings, **not** original natural speech (the originals are in the gated
upstream corpus). It bounds the ASR evaluator on this material; it is not a
naturalness ceiling for human speech.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transcribe_asr import WhisperAsr  # noqa: E402
from detect_failures import analyze_waveform  # noqa: E402

COLUMNS = [
    "run_id", "sample_id", "dataset", "category", "model",
    "persian_text", "finglish_text", "actual_model_input",
    "reference_audio_path", "generated_audio_path",
    "generation_success", "failure_type", "generation_time_seconds",
    "audio_duration_seconds", "real_time_factor", "peak_gpu_memory_mb",
    "asr_model", "asr_transcript_raw", "asr_transcript_normalized",
    "cer_strict", "cer_relaxed", "wer_strict", "wer_relaxed",
    "substitutions", "deletions", "insertions", "ref_words", "ref_chars",
    "predicted_language", "persian_language_confidence",
    "predicted_mos", "speaker_similarity_ecapa", "speaker_similarity_wavlm",
    "mean_f0", "f0_std", "energy_mean", "duration_ratio", "mcd_dtw",
    "clipping_ratio", "leading_silence_seconds", "trailing_silence_seconds",
    "hit_token_cap", "invalid_codec_groups", "retry_count",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/evaluation.yaml")
    ap.add_argument("--records", default="results/generation_records.jsonl")
    ap.add_argument("--out", default="results/per_sample_results.csv")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-reference", action="store_true")
    args = ap.parse_args()

    import yaml

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    run_id = cfg["run"]["run_id"]

    recs: list[dict[str, Any]] = []
    for line in Path(args.records).open(encoding="utf-8"):
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    # Later records win, so a resumed run supersedes an earlier attempt.
    dedup: dict[tuple[str, str, str], dict] = {}
    for r in recs:
        dedup[(r["model"], r["dataset"], r["sample_id"])] = r
    recs = list(dedup.values())
    print(f"{len(recs)} generation records", flush=True)

    asr = WhisperAsr(
        model_name=cfg["asr"]["primary"]["name"],
        device=args.device,
        dtype=cfg["asr"]["primary"].get("precision", "float16"),
        language=cfg["asr"]["primary"].get("language", "fa"),
        num_beams=int(cfg["asr"]["primary"].get("num_beams", 5)),
        cache_dir=".cache/asr",
    )
    print(f"loading {asr.model_name} ...", flush=True)
    asr.load()

    out_rows: list[dict[str, Any]] = []

    # --- ASR floor on codec-reconstructed reference ---------------------------
    if not args.skip_reference:
        for ds, dcfg in cfg["datasets"].items():
            if not dcfg.get("has_reference_audio"):
                continue
            mpath = Path(dcfg["manifest"])
            if not mpath.exists():
                continue
            # NOT natural speech: these waveforms are reconstructed by
            # SNAC-decoding the stored codes of held-out recordings. The
            # originals exist only in the gated upstream corpus. The identifier
            # is REFERENCE_codec so no reader can mistake this for an
            # original-audio anchor (see docs/limitations.md §3).
            print(f"\nASR floor on {ds} codec-reconstructed reference ...", flush=True)
            man = list(csv.DictReader(mpath.open(encoding="utf-8")))
            for i, r in enumerate(man):
                p = r.get("reference_audio_path", "")
                if not p or not Path(p).exists():
                    continue
                res = asr.run_file(r["sample_id"], p, r["persian_text"])
                w = analyze_waveform(p)
                out_rows.append({
                    "run_id": run_id, "sample_id": r["sample_id"], "dataset": ds,
                    "category": r.get("category", ""),
                    "model": "REFERENCE_codec",
                    "persian_text": r["persian_text"],
                    "finglish_text": r.get("finglish_text", ""),
                    "actual_model_input": "", "reference_audio_path": p,
                    "generated_audio_path": p, "generation_success": True,
                    "failure_type": "", "asr_model": asr.model_name,
                    "asr_transcript_raw": res.transcript_raw,
                    "asr_transcript_normalized": res.transcript_normalized,
                    "cer_strict": res.cer_strict, "cer_relaxed": res.cer_relaxed,
                    "wer_strict": res.wer_strict, "wer_relaxed": res.wer_relaxed,
                    "substitutions": res.substitutions, "deletions": res.deletions,
                    "insertions": res.insertions, "ref_words": res.ref_words,
                    "ref_chars": res.ref_chars,
                    "predicted_language": res.predicted_language,
                    "persian_language_confidence": res.language_confidence,
                    "audio_duration_seconds": w.get("duration_seconds"),
                    **{k: w[k] for k in ("clipping_ratio", "leading_silence_seconds",
                                         "trailing_silence_seconds") if k in w},
                })
                if (i + 1) % 50 == 0:
                    print(f"  {i+1}/{len(man)}", flush=True)

    # --- generated audio ------------------------------------------------------
    n = len(recs)
    for i, rec in enumerate(recs):
        row: dict[str, Any] = {
            "run_id": rec.get("run_id", run_id),
            "sample_id": rec["sample_id"], "dataset": rec["dataset"],
            "category": rec.get("category", ""), "model": rec["model"],
            "persian_text": rec.get("persian_text", ""),
            "finglish_text": rec.get("finglish_text", ""),
            "actual_model_input": rec.get("actual_model_input", ""),
            "reference_audio_path": rec.get("reference_audio_path", ""),
            "generated_audio_path": rec.get("generated_audio_path", ""),
            "generation_success": rec.get("generation_success", False),
            "failure_type": rec.get("failure_type") or "",
            "generation_time_seconds": rec.get("generation_time_seconds"),
            "audio_duration_seconds": rec.get("audio_duration_seconds"),
            "real_time_factor": rec.get("real_time_factor"),
            "peak_gpu_memory_mb": rec.get("peak_gpu_memory_mb"),
            "hit_token_cap": rec.get("hit_token_cap"),
            "invalid_codec_groups": rec.get("invalid_groups"),
            "retry_count": rec.get("retry_count", 0),
            "asr_model": asr.model_name,
        }
        p = rec.get("generated_audio_path", "")
        if rec.get("generation_success") and p and Path(p).exists():
            res = asr.run_file(rec["sample_id"], p, rec.get("persian_text", ""))
            row.update({
                "asr_transcript_raw": res.transcript_raw,
                "asr_transcript_normalized": res.transcript_normalized,
                "cer_strict": res.cer_strict, "cer_relaxed": res.cer_relaxed,
                "wer_strict": res.wer_strict, "wer_relaxed": res.wer_relaxed,
                "substitutions": res.substitutions, "deletions": res.deletions,
                "insertions": res.insertions, "ref_words": res.ref_words,
                "ref_chars": res.ref_chars,
                "predicted_language": res.predicted_language,
                "persian_language_confidence": res.language_confidence,
            })
            row.update(analyze_waveform(p))
        else:
            # Failed generations keep NaN metrics but still appear, so they
            # count toward failure rate (spec §28.11/§28.12).
            for k in ("cer_strict", "cer_relaxed", "wer_strict", "wer_relaxed"):
                row[k] = float("nan")
        out_rows.append(row)
        if (i + 1) % 50 == 0 or i + 1 == n:
            print(f"  ASR {i+1}/{n}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in out_rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})
    print(f"\nwrote {len(out_rows)} rows -> {args.out}")

    # Quick console summary so a long run is interpretable immediately.
    import collections
    agg = collections.defaultdict(list)
    for r in out_rows:
        v = r.get("cer_strict")
        if isinstance(v, float) and np.isfinite(v):
            agg[r["model"]].append(v)
    print("\nmean CER_strict by system:")
    for m, vals in sorted(agg.items(), key=lambda kv: np.mean(kv[1])):
        print(f"  {m:34s} {np.mean(vals):.4f}  (n={len(vals)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
