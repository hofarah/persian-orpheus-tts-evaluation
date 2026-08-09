"""Synthesize an ad-hoc list of Finglish sentences with one or more systems.

Unlike ``generate_audio.py`` this takes sentences on the command line instead of
a frozen manifest, so it cannot disturb the evaluation corpus: it writes to its
own directory, appends nothing to ``generation_records.jsonl``, and uses a
separate ASR cache.

Each sentence is also transcribed with the same Whisper configuration used
throughout the study, so the output can be read rather than only listened to.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "adapters"))
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-config", default="configs/models.yaml")
    ap.add_argument("--config", default="configs/evaluation.yaml")
    ap.add_argument("--model", required=True, help="system name from models.yaml")
    ap.add_argument("--out", default="demo_output")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-asr", action="store_true")
    ap.add_argument("--n-samples", type=int, default=1,
                    help="draws per sentence. The adapter seeds on the sample "
                         "id, so distinct ids give distinct seeds -- this "
                         "measures how much run-to-run sampling variance there "
                         "is, which a notebook hides by letting you re-roll.")
    ap.add_argument("--references", default="",
                    help="'||'-separated Persian references, one per sentence. "
                         "With --n-samples>1 the draw with the lowest CER is "
                         "copied to best_<i>.wav -- an explicit, documented "
                         "best-of-N, the automated form of re-rolling a "
                         "notebook cell until it sounds right. NEVER used for "
                         "the evaluation numbers, which take one fixed draw.")
    ap.add_argument("sentences", nargs="+")
    args = ap.parse_args()

    import yaml
    from generate_audio import build_adapter, validate_audio

    mcfg = yaml.safe_load(open(args.models_config, encoding="utf-8"))["systems"]
    if args.model not in mcfg:
        print(f"[FATAL] {args.model} not in models.yaml")
        return 2
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))

    out = Path(args.out) / args.model
    out.mkdir(parents=True, exist_ok=True)

    adapter = build_adapter(args.model, mcfg[args.model], args.device)
    print(f"loading {args.model} ...", flush=True)
    adapter.load()
    print(f"  loaded in {adapter.load_time_seconds:.1f}s", flush=True)
    print(f"  {json.dumps(adapter.describe(), default=str)[:300]}", flush=True)

    asr = None
    if not args.no_asr:
        from transcribe_asr import WhisperAsr
        acfg = cfg["asr"]["primary"]
        asr = WhisperAsr(device=args.device.split(":")[0],
                         cache_dir=".cache/asr_demo")
        print("loading Whisper ...", flush=True)
        asr.load()

    refs = args.references.split("||") if args.references else []
    if refs and len(refs) != len(args.sentences):
        print(f"[FATAL] {len(refs)} references for {len(args.sentences)} sentences")
        return 2

    records = []
    jobs = [(f"demo_{i:02d}" + (f"_s{k}" if args.n_samples > 1 else ""), text, i)
            for i, text in enumerate(args.sentences)
            for k in range(args.n_samples)]
    for sid, text, sent_idx in jobs:
        t0 = time.perf_counter()
        res = adapter.synthesize(sid, text)
        el = time.perf_counter() - t0
        rec = {"sample_id": sid, "input_text": text, "sentence_index": sent_idx,
               "reference": refs[sent_idx] if refs else None,
               "model": args.model,
               "checkpoint": mcfg[args.model].get("checkpoint",
                                                  mcfg[args.model].get("lora_path")),
               "generation_seconds": round(el, 2)}
        if not res.success or res.audio is None:
            rec.update(success=False, failure=res.failure_type or "unknown",
                       error=res.error_message)
            print(f"\n[{sid}] {text!r}\n  FAILED: {rec['failure']}", flush=True)
            records.append(rec)
            continue
        ok, reason = validate_audio(res.audio, res.sample_rate)
        wav = out / f"{sid}.wav"
        sf.write(str(wav), res.audio, res.sample_rate)
        rec.update(success=True, audio_path=str(wav),
                   sample_rate=res.sample_rate,
                   duration_seconds=round(res.audio_duration_seconds, 3),
                   real_time_factor=round(res.real_time_factor, 3),
                   validation_ok=ok, validation_reason=reason or None)
        print(f"\n[{sid}] {text!r}", flush=True)
        print(f"  -> {wav}  {rec['duration_seconds']}s  RTF {rec['real_time_factor']}"
              + ("" if ok else f"  [VALIDATION: {reason}]"), flush=True)
        if asr is not None:
            ref = refs[sent_idx] if refs else ""
            a = asr.run_file(sid, wav, ref)
            rec["asr_transcript"] = a.transcript_raw
            rec["asr_language"] = a.predicted_language
            rec["asr_language_confidence"] = round(float(a.language_confidence), 4)
            # CER is meaningful only against a reference the caller supplied.
            rec["cer_strict"] = (round(float(a.cer_strict), 4) if ref else None)
            print(f"  Whisper hears : {a.transcript_raw!r}")
            print(f"  language      : {a.predicted_language} "
                  f"(p_fa={rec['asr_language_confidence']})"
                  + (f"  CER={rec['cer_strict']}" if ref else ""), flush=True)
        records.append(rec)

    adapter.unload()

    if refs and args.n_samples > 1:
        import shutil
        print(f"\n{'=' * 62}\nbest-of-{args.n_samples} per sentence "
              f"(lowest CER; explicitly cherry-picked)\n{'=' * 62}")
        for i, text in enumerate(args.sentences):
            cands = [r for r in records if r.get("sentence_index") == i
                     and r.get("success")
                     and isinstance(r.get("cer_strict"), float)]
            if not cands:
                print(f"[{i}] {text!r}: no scorable draw")
                continue
            best = min(cands, key=lambda r: r["cer_strict"])
            dst = out / f"best_{i:02d}.wav"
            shutil.copyfile(best["audio_path"], dst)
            cers = sorted(r["cer_strict"] for r in cands)
            print(f"[{i}] {text!r}")
            print(f"    best  : {best['sample_id']}  CER={best['cer_strict']}  "
                  f"{best['asr_transcript']!r}")
            print(f"    spread: {cers}  -> {dst}")
            best["selected_as_best_of_n"] = True

    manifest = out / "demo_records.json"
    manifest.write_text(json.dumps(records, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\n-> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
