"""Stage 3 smoke test: 5 sentences per system, with automatic validation.

Full generation must not start until this passes (spec §25.3). Validation
criteria are those of spec §7.11.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))

from ours_orpheus import OrpheusAdapter  # noqa: E402

BASE_MODEL = "unsloth/orpheus-3b-0.1-ft"
LORA = "David-ger/Orpheus-llama3b-fa-finetuned-gpt5-mini-4865"


def validate(audio: np.ndarray, sr: int) -> tuple[bool, list[str]]:
    """Spec §7.11 checks. Returns (ok, list_of_problems)."""
    problems: list[str] = []
    if audio is None or audio.size == 0:
        return False, ["empty waveform"]
    if not np.all(np.isfinite(audio)):
        problems.append("non-finite samples (NaN/Inf)")
    if sr <= 0:
        problems.append(f"invalid sample rate {sr}")
    dur = audio.size / sr
    if dur < 0.15:
        problems.append(f"implausibly short ({dur:.3f}s)")
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-4:
        problems.append(f"silent (peak={peak:.2e})")
    clip = float(np.mean(np.abs(audio) >= 0.999))
    if clip > 0.01:
        problems.append(f"severe clipping ({clip:.2%} of samples)")
    return not problems, problems


def build_systems(which: list[str]) -> dict[str, OrpheusAdapter]:
    """S1/S2/S3 all share the Orpheus stack, differing in LoRA and input text."""
    specs = {
        # S1 -- proposed: LoRA + Finglish (input comes from the manifest)
        "ours_orpheus_finglish": dict(lora_path=LORA, use_finglish=True),
        # S2 -- control: no Persian adaptation, same prompt format
        "orpheus_base": dict(lora_path=None, use_finglish=True),
        # S3 -- ablation: LoRA but raw Persian script
        "ours_orpheus_persian_script": dict(lora_path=LORA, use_finglish=False),
    }
    return {
        name: OrpheusAdapter(model_id=name, base_model=BASE_MODEL, lora_path=cfg["lora_path"])
        for name, cfg in specs.items()
        if name in which
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/smoke_manifest.csv")
    ap.add_argument("--outdir", default="generated_smoke")
    ap.add_argument(
        "--models",
        default="ours_orpheus_finglish,orpheus_base,ours_orpheus_persian_script",
    )
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
    out_root = Path(args.outdir)
    wanted = args.models.split(",")
    uses_finglish = {
        "ours_orpheus_finglish": True,
        "orpheus_base": True,
        "ours_orpheus_persian_script": False,
    }

    report: list[dict] = []
    for name, adapter in build_systems(wanted).items():
        print(f"\n{'='*70}\n{name}\n{'='*70}", flush=True)
        adapter.load()
        print(f"  loaded in {adapter.load_time_seconds:.1f}s", flush=True)
        (out_root / name).mkdir(parents=True, exist_ok=True)

        for row in rows:
            # The shared semantic sentence is the Persian text; each system
            # declares which surface form it consumes (spec §18.2).
            text = row["finglish_text"] if uses_finglish[name] else row["persian_text"]
            res = adapter.synthesize(row["sample_id"], text)

            rec = {
                "model": name,
                "sample_id": row["sample_id"],
                "actual_model_input": res.actual_model_input[:120],
                "success": res.success,
                "failure_type": res.failure_type,
                "error": (res.error_message or "")[:200],
                "gen_time_s": round(res.generation_time_seconds, 2),
                "audio_s": round(res.audio_duration_seconds, 3)
                if res.audio is not None
                else None,
                "ref_s": float(row["ref_duration_s"]),
                "rtf": round(res.real_time_factor, 3) if res.audio is not None else None,
                "peak_gpu_mb": round(res.peak_gpu_memory_mb, 1),
                **{k: res.metadata.get(k) for k in
                   ("n_new_tokens", "n_groups", "invalid_groups", "hit_token_cap")},
            }

            if res.success and res.audio is not None:
                ok, problems = validate(res.audio, res.sample_rate)
                rec["valid"] = ok
                rec["problems"] = "; ".join(problems)
                path = out_root / name / f"{row['sample_id']}.wav"
                sf.write(path, res.audio, res.sample_rate)
                rec["path"] = str(path)
            else:
                rec["valid"] = False
                rec["problems"] = res.failure_type or "generation failed"

            report.append(rec)
            flag = "ok " if rec["valid"] else "FAIL"
            print(
                f"  [{flag}] {rec['sample_id']}  gen={rec['gen_time_s']}s "
                f"audio={rec['audio_s']}s (ref {rec['ref_s']}s) rtf={rec['rtf']} "
                f"cap={rec['hit_token_cap']} bad_groups={rec['invalid_groups']} "
                f"{rec['problems']}",
                flush=True,
            )
        adapter.unload()

    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "smoke_report.json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    n_ok = sum(r["valid"] for r in report)
    print(f"\n{'='*70}\nSMOKE RESULT: {n_ok}/{len(report)} valid")
    for m in wanted:
        sub = [r for r in report if r["model"] == m]
        print(f"  {m:32s} {sum(r['valid'] for r in sub)}/{len(sub)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
