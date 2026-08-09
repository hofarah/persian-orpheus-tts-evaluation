"""Checkpoint selection for ``ours_qwen3_tts_1.7b`` on the held-out validation
split, using the rule pre-registered in ``docs/qwen3_tts_audit.md`` §8 **before**
any test-set result was seen.

Rule (in order):

1. Hard filters -- generation failure rate <= 5%, no NaN/Inf, >= 95% non-empty.
2. Primary -- lowest validation **CER** (Whisper large-v3, same config as every
   other system in this study).
3. Tie-break within 0.005 CER -- highest ECAPA speaker similarity to the
   training-speaker centroid.
4. Second tie-break -- lowest abnormal-duration rate.

Every candidate's scores are recorded whether it wins or not.

The validation split is the corpus tail and is **disjoint from all three
evaluation datasets** (in-domain / challenge / external), so selection never
touches test material.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "adapters"))
sys.path.insert(0, str(ROOT / "src"))

MAX_CER_TIE = 0.005
MAX_FAILURE_RATE = 0.05
MIN_NONEMPTY = 0.95


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints-dir", default="/work/checkpoints/qwen3_tts")
    ap.add_argument("--val-jsonl", default="qwen3_tts/val_with_codes.jsonl")
    ap.add_argument("--rows", default="qwen3_tts/dataset_rows.csv")
    ap.add_argument("--audio-out", default="qwen3_tts/checkpoint_selection_audio")
    ap.add_argument("--out-csv", default="results/qwen3_checkpoint_selection.csv")
    ap.add_argument("--out-json", default="results/qwen3_checkpoint_selection.json")
    ap.add_argument("--speaker", default="fa_female1")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import soundfile as sf
    import torch
    from qwen3_tts import Qwen3TTSAdapter
    from transcribe_asr import WhisperAsr, score_pair

    # Persian reference text, keyed by sample id (the Finglish is the model
    # input; CER is measured against the Persian the audio should convey).
    rows = {r["sample_id"]: r for r in csv.DictReader(open(args.rows, encoding="utf-8"))}
    val = [json.loads(l) for l in Path(args.val_jsonl).open(encoding="utf-8") if l.strip()]
    if args.limit:
        val = val[:args.limit]
    print(f"validation split: {len(val)} utterances", flush=True)

    ckpts = sorted(p for p in Path(args.checkpoints_dir).glob("checkpoint-epoch-*")
                   if (p / "config.json").exists())
    if not ckpts:
        print("[FATAL] no checkpoints found")
        return 2
    print(f"candidates: {[c.name for c in ckpts]}", flush=True)

    # val losses recorded during training
    val_losses: dict[str, float] = {}
    mp = Path("/work/logs/qwen3_tts_metrics.jsonl")
    if mp.exists():
        for line in mp.open(encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("event") == "checkpoint" and r.get("path", "").startswith(args.checkpoints_dir):
                val_losses[Path(r["path"]).name] = r.get("val_loss")

    asr = WhisperAsr(device=args.device.split(":")[0] if ":" not in args.device
                     else args.device, cache_dir=".cache/asr_qwen_select")
    print("loading Whisper ...", flush=True)
    asr.load()

    # --- speaker centroid from real validation audio ------------------------
    from evaluate_speaker import EcapaEmbedder, cosine

    emb = EcapaEmbedder(device=args.device, savedir=".cache/ecapa")
    emb.load()
    ref_vecs = []
    for v in val[:20]:
        e = emb.embed(v["audio"])
        if e is not None:
            ref_vecs.append(e)
    centroid = np.mean(ref_vecs, axis=0)
    centroid /= np.linalg.norm(centroid)
    print(f"speaker centroid from {len(ref_vecs)} real validation clips", flush=True)

    results: list[dict[str, Any]] = []
    for ck in ckpts:
        print(f"\n{'='*70}\n{ck.name}\n{'='*70}", flush=True)
        ad = Qwen3TTSAdapter(checkpoint=str(ck), speaker=args.speaker,
                             device=args.device)
        ad.load()
        out_dir = Path(args.audio_out) / ck.name
        out_dir.mkdir(parents=True, exist_ok=True)

        cers, sims, durs, ratios = [], [], [], []
        n_fail = n_empty = n_abnormal = n_nonfinite = 0
        t0 = time.perf_counter()

        for i, v in enumerate(val):
            sid = v["sample_id"]
            res = ad.synthesize(sid, v["text"])
            if not res.success or res.audio is None:
                n_fail += 1
                continue
            if not np.all(np.isfinite(res.audio)):
                n_nonfinite += 1
                n_fail += 1
                continue
            p = out_dir / f"{sid}.wav"
            sf.write(str(p), res.audio, res.sample_rate)
            dur = res.audio_duration_seconds
            durs.append(dur)

            ref_dur = float(rows.get(sid, {}).get("duration_seconds", "nan"))
            if np.isfinite(ref_dur) and ref_dur > 0:
                ratio = dur / ref_dur
                ratios.append(ratio)
                if ratio < 0.5 or ratio > 2.0:
                    n_abnormal += 1

            persian = rows.get(sid, {}).get("persian_text", "")
            a = asr.run_file(sid, p, persian)
            if a.is_empty:
                n_empty += 1
            if np.isfinite(a.cer_strict):
                cers.append(a.cer_strict)

            e = emb.embed(p)
            if e is not None:
                sims.append(cosine(e, centroid))
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(val)}", flush=True)

        ad.unload()
        el = time.perf_counter() - t0
        n = len(val)
        rec = {
            "checkpoint": ck.name,
            "path": str(ck),
            "sample_presentations": 19108 * (int(ck.name.rsplit("-", 1)[-1]) + 1),
            # Orpheus saw 19,458 presentations in its single epoch. Epoch 0 is
            # the CLOSEST AVAILABLE checkpoint to that exposure (19,108 --
            # 350 fewer, 1.80%), not an exact match.
            "orpheus_presentations_1_epoch": 19458,
            "exposure_delta_vs_orpheus": 19108 * (int(ck.name.rsplit("-", 1)[-1]) + 1) - 19458,
            "exposure_label": ("closest available to Orpheus 1-epoch exposure "
                               "(350 fewer presentations, 1.80%)"
                               if ck.name.endswith("-0") else
                               "exceeds Orpheus 1-epoch exposure"),
            "val_loss": val_losses.get(ck.name),
            "n_val": n,
            "failure_rate": round(n_fail / max(n, 1), 5),
            "nonempty_rate": round(1 - n_empty / max(n, 1), 5),
            "nonfinite_count": n_nonfinite,
            "cer_mean": round(float(np.mean(cers)), 5) if cers else float("nan"),
            "cer_median": round(float(np.median(cers)), 5) if cers else float("nan"),
            "speaker_sim_mean": round(float(np.mean(sims)), 5) if sims else float("nan"),
            "duration_ratio_mean": round(float(np.mean(ratios)), 4) if ratios else float("nan"),
            "abnormal_duration_rate": round(n_abnormal / max(n, 1), 5),
            "mean_gen_seconds": round(el / max(n, 1), 3),
        }
        # hard filters
        rec["passes_hard_filters"] = bool(
            rec["failure_rate"] <= MAX_FAILURE_RATE
            and rec["nonempty_rate"] >= MIN_NONEMPTY
            and rec["nonfinite_count"] == 0)
        results.append(rec)
        print(f"  CER={rec['cer_mean']}  spk={rec['speaker_sim_mean']}  "
              f"fail={rec['failure_rate']}  abn={rec['abnormal_duration_rate']}  "
              f"hard_filters={'PASS' if rec['passes_hard_filters'] else 'FAIL'}",
              flush=True)

    # --- apply the pre-registered rule ---------------------------------------
    eligible = [r for r in results if r["passes_hard_filters"]
                and np.isfinite(r["cer_mean"])]
    selection: dict[str, Any]
    if not eligible:
        selection = {"selected": None, "reason": "no checkpoint passed the hard filters"}
    else:
        best_cer = min(r["cer_mean"] for r in eligible)
        tied = [r for r in eligible if r["cer_mean"] - best_cer <= MAX_CER_TIE]
        if len(tied) == 1:
            win = tied[0]
            reason = f"lowest validation CER ({win['cer_mean']:.5f})"
        else:
            win = max(tied, key=lambda r: (r["speaker_sim_mean"]
                                           if np.isfinite(r["speaker_sim_mean"]) else -1))
            others = [t for t in tied if t is not win]
            if others and abs(win["speaker_sim_mean"]
                              - max(o["speaker_sim_mean"] for o in others)) < 1e-9:
                win = min(tied, key=lambda r: r["abnormal_duration_rate"])
                reason = ("CER and speaker similarity tied; lowest "
                          "abnormal-duration rate")
            else:
                reason = (f"CER within {MAX_CER_TIE} across "
                          f"{len(tied)} checkpoints; highest speaker similarity "
                          f"({win['speaker_sim_mean']:.5f})")
        selection = {"selected": win["checkpoint"], "path": win["path"],
                     "reason": reason, "tied_candidates": [t["checkpoint"] for t in tied]}

    out = {
        "rule": {
            "pre_registered": True,
            "source": "docs/qwen3_tts_audit.md §8",
            "hard_filters": {"max_failure_rate": MAX_FAILURE_RATE,
                             "min_nonempty_rate": MIN_NONEMPTY,
                             "no_nan_or_inf": True},
            "primary": "lowest validation CER",
            "tie_break_1": f"highest ECAPA speaker similarity within {MAX_CER_TIE} CER",
            "tie_break_2": "lowest abnormal-duration rate",
        },
        "validation_split": {
            "n": len(val),
            "source": "corpus tail, held out from Qwen training",
            "disjoint_from_evaluation_sets": True,
        },
        "candidates": results,
        "selection": selection,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)

    print(f"\n{'='*70}\nSELECTED: {selection.get('selected')}")
    print(f"REASON  : {selection.get('reason')}")
    print(f"-> {args.out_json}\n-> {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
