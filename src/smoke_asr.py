"""Validate smoke-test audio with ASR (the real Stage-3 gate).

Waveform validity only proves the codec ran. This checks the audio actually
contains the intended Persian, and establishes the ASR floor on genuine
reference recordings so systems are not charged for the evaluator's own errors
(spec §8, §28.1/§28.2).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from transcribe_asr import WhisperAsr, score_pair  # noqa: E402


def main() -> int:
    rows = list(csv.DictReader(open("data/smoke_manifest.csv", encoding="utf-8")))
    ref_dir = Path("data/reference_audio/smoke")
    systems = ["ours_orpheus_finglish", "orpheus_base", "ours_orpheus_persian_script"]

    asr = WhisperAsr(cache_dir=".cache/asr")
    print("loading whisper-large-v3 ...", flush=True)
    asr.load()
    print(json.dumps(asr.describe(), indent=2), flush=True)

    out: list[dict] = []
    for sys_name in systems + ["REFERENCE_codec"]:
        d = Path("generated_smoke") / sys_name if sys_name != "REFERENCE_codec" else ref_dir
        if not d.exists():
            print(f"\n[skip] {sys_name}: {d} not found")
            continue
        print(f"\n{'='*78}\n{sys_name}\n{'='*78}", flush=True)
        for r in rows:
            wav = d / f"{r['sample_id']}.wav"
            if not wav.exists():
                continue
            res = asr.run_file(r["sample_id"], wav, r["persian_text"])
            rec = {
                "model": sys_name,
                "sample_id": r["sample_id"],
                "reference": r["persian_text"],
                "transcript": res.transcript_raw,
                "cer_strict": res.cer_strict,
                "cer_relaxed": res.cer_relaxed,
                "wer_strict": res.wer_strict,
                "predicted_language": res.predicted_language,
                "fa_confidence": res.language_confidence,
                "is_empty": res.is_empty,
                "error": res.error,
            }
            out.append(rec)
            print(f"  {r['sample_id']}  CER={res.cer_strict:.3f}/{res.cer_relaxed:.3f} "
                  f"lang={res.predicted_language}({res.language_confidence:.2f})", flush=True)
            print(f"     REF: {r['persian_text'][:95]}")
            print(f"     ASR: {res.transcript_raw[:95]}")

    Path("results").mkdir(exist_ok=True)
    Path("results/smoke_asr.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))

    print(f"\n{'='*78}\nSUMMARY (mean CER over smoke sentences)\n{'='*78}")
    import statistics as st
    for s in {r["model"] for r in out}:
        sub = [r for r in out if r["model"] == s and r["cer_strict"] == r["cer_strict"]]
        if not sub:
            continue
        fa = sum(r["predicted_language"] == "fa" for r in sub) / len(sub)
        print(f"  {s:30s} CER_strict={st.mean(r['cer_strict'] for r in sub):.3f} "
              f"CER_relaxed={st.mean(r['cer_relaxed'] for r in sub):.3f} "
              f"fa_rate={fa:.0%}  n={len(sub)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
