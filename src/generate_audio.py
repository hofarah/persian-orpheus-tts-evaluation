"""Stage 4 -- generate every system's audio for every evaluation sentence.

Guarantees (spec §7):

* every system receives the same semantic sentence, and the exact string it was
  given is recorded per sample;
* raw waveforms are written at each system's native rate, and an
  evaluation-normalized copy is resampled to a common rate -- no loudness
  normalization is applied here, because later metrics need original amplitude;
* every output is validated (exists, non-empty, finite, valid rate, plausible
  duration, not clipped) before being accepted;
* failures are recorded with a type and a bounded retry count instead of being
  retried forever or silently dropped;
* completed samples are skipped on restart.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "adapters"))
sys.path.insert(0, str(ROOT / "src"))

def flatten_ids(raw) -> set[str]:
    """Collect sample ids from any nesting depth.

    ``contaminated_samples.json`` is two levels deep --
    ``{category: {model: ["dataset/sample_id", ...]}}`` -- so a single-level
    flatten yields *model names* instead of ids. This walks the structure to
    whatever depth it actually has and takes the trailing path component.
    """
    out: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, (list, tuple, set)):
            for v in node:
                walk(v)
        elif node is not None:
            out.add(str(node).split("/")[-1])

    walk(raw)
    return out


MAX_PLAUSIBLE_SECONDS = 60.0
MIN_PLAUSIBLE_SECONDS = 0.15


def validate_audio(audio: np.ndarray | None, sr: int | None) -> tuple[bool, str]:
    """Spec §7.11 acceptance checks. Returns (ok, reason_if_not)."""
    if audio is None or audio.size == 0:
        return False, "empty_waveform"
    if sr is None or sr <= 0:
        return False, "invalid_sample_rate"
    if not np.all(np.isfinite(audio)):
        return False, "non_finite_samples"
    dur = audio.size / sr
    if dur < MIN_PLAUSIBLE_SECONDS:
        return False, "too_short"
    if dur > MAX_PLAUSIBLE_SECONDS:
        return False, "too_long"
    if float(np.max(np.abs(audio))) < 1e-4:
        return False, "silent"
    if float(np.mean(np.abs(audio) >= 0.999)) > 0.01:
        return False, "severe_clipping"
    return True, ""


def build_adapter(name: str, cfg: dict[str, Any], device: str) -> Any:
    """Instantiate a system from its models.yaml entry."""
    from ours_orpheus import OrpheusAdapter
    from mms_tts import MmsTtsAdapter
    from qwen3_tts import Qwen3TTSAdapter

    module = cfg["adapter"].split(".")[0]
    if module == "ours_orpheus":
        return OrpheusAdapter(
            model_id=name,
            base_model=cfg.get("base_model", "unsloth/orpheus-3b-0.1-ft"),
            lora_path=cfg.get("lora_path"),
            voice_tag=cfg.get("voice_tag", "female1"),
            device=device,
            dtype=cfg.get("dtype", "bfloat16"),
        )
    if module == "mms_tts":
        return MmsTtsAdapter(
            model_id=name, checkpoint=cfg.get("checkpoint", "facebook/mms-tts-fas"),
            device=device)
    if module == "qwen3_tts":
        ck = cfg.get("checkpoint", "")
        if not ck or ck == "SET_BY_CHECKPOINT_SELECTION":
            raise ValueError(
                f"{name}: checkpoint not set. Run src/qwen_select_checkpoint.py "
                "and write the winner into configs/models.yaml before generating.")
        return Qwen3TTSAdapter(
            model_id=name, checkpoint=ck,
            speaker=cfg.get("speaker", "fa_female1"), device=device,
            init_checkpoint=cfg.get("init_checkpoint", ""),
            requested_checkpoint=cfg.get("requested_checkpoint", ""))
    raise ValueError(f"unknown adapter module {module!r} for system {name!r}")


def input_text_for(row: dict[str, str], input_form: str) -> str:
    if input_form == "finglish":
        return row.get("finglish_text", "").strip()
    if input_form == "persian_script":
        return row.get("persian_text", "").strip()
    raise ValueError(f"unknown input_form {input_form!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate evaluation audio")
    ap.add_argument("--config", default="configs/evaluation.yaml")
    ap.add_argument("--models-config", default="configs/models.yaml")
    ap.add_argument("--model", default="all")
    ap.add_argument("--dataset", default="all")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="0 = no limit (debug aid)")
    ap.add_argument(
        "--only-ids", default="",
        help="JSON file or comma-list of sample_ids to (re)generate. Overrides "
             "--resume for exactly these ids, so a sample whose manifest input "
             "changed can be redone without touching anything else.")
    args = ap.parse_args()

    only_ids: set[str] = set()
    if args.only_ids:
        p = Path(args.only_ids)
        if p.exists():
            only_ids = flatten_ids(json.loads(p.read_text()))
        else:
            only_ids = {s.strip() for s in args.only_ids.split(",") if s.strip()}
        print(f"--only-ids: restricted to {len(only_ids)} sample(s); "
              f"these are regenerated even if already complete")

    import yaml

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    models_cfg = yaml.safe_load(open(args.models_config, encoding="utf-8"))["systems"]

    device = os.environ.get("EVALUATION_DEVICE", "cuda")
    eval_sr = int(cfg["run"]["evaluation_sample_rate"])
    gen_root = Path(cfg["paths"]["generated_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    max_retries = int(cfg["generation"].get("max_retries", 2))

    wanted_models = (
        [m for m, c in models_cfg.items() if c.get("enabled")]
        if args.model == "all" else args.model.split(",")
    )
    wanted_datasets = (
        [d for d, c in cfg["datasets"].items() if Path(c["manifest"]).exists()]
        if args.dataset == "all" else args.dataset.split(",")
    )
    print(f"models  : {wanted_models}")
    print(f"datasets: {wanted_datasets}", flush=True)

    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    rec_path = results_dir / "generation_records.jsonl"
    done: set[tuple[str, str, str]] = set()
    if args.resume and rec_path.exists():
        for line in rec_path.open(encoding="utf-8"):
            try:
                r = json.loads(line)
                if r.get("generation_success"):
                    done.add((r["model"], r["dataset"], r["sample_id"]))
            except json.JSONDecodeError:
                continue
        print(f"resume: {len(done)} samples already completed", flush=True)

    import librosa

    for model_name in wanted_models:
        mcfg = models_cfg.get(model_name)
        if mcfg is None:
            print(f"[skip] {model_name}: not in models.yaml")
            continue
        input_form = mcfg["input_form"]

        pending = []
        for ds in wanted_datasets:
            mpath = Path(cfg["datasets"][ds]["manifest"])
            if not mpath.exists():
                continue
            rows = list(csv.DictReader(mpath.open(encoding="utf-8")))
            if args.limit:
                rows = rows[:args.limit]
            if only_ids:
                pending += [(ds, r) for r in rows if r["sample_id"] in only_ids]
            else:
                pending += [(ds, r) for r in rows
                            if (model_name, ds, r["sample_id"]) not in done]
        if not pending:
            print(f"[skip] {model_name}: nothing to do")
            continue

        print(f"\n{'='*78}\n{model_name}  ({len(pending)} samples, input={input_form})\n{'='*78}",
              flush=True)
        adapter = build_adapter(model_name, mcfg, device)
        try:
            adapter.load()
        except Exception:
            print(f"[FATAL] {model_name} failed to load:\n{traceback.format_exc()}")
            continue
        print(f"  loaded in {adapter.load_time_seconds:.1f}s", flush=True)
        (results_dir / "model_versions.json").write_text(json.dumps(
            {model_name: adapter.describe()}, indent=2, default=str))

        t_start = time.perf_counter()
        n_ok = 0
        for i, (ds, row) in enumerate(pending):
            sid = row["sample_id"]
            text = input_text_for(row, input_form)
            raw_dir = gen_root / model_name / ds / "raw"
            eval_dir = gen_root / model_name / ds / "eval"
            raw_dir.mkdir(parents=True, exist_ok=True)
            eval_dir.mkdir(parents=True, exist_ok=True)

            res = None
            reason = "empty_input" if not text else ""
            for attempt in range(max_retries + 1):
                if not text:
                    break
                res = adapter.synthesize(sid, text)
                if res.success:
                    ok, reason = validate_audio(res.audio, res.sample_rate)
                    if ok:
                        break
                else:
                    reason = res.failure_type or "generation_failed"
                res.retry_count = attempt

            rec: dict[str, Any] = {
                "run_id": cfg["run"]["run_id"],
                "model": model_name,
                "dataset": ds,
                "sample_id": sid,
                "category": row.get("category", ""),
                "persian_text": row.get("persian_text", ""),
                "finglish_text": row.get("finglish_text", ""),
                "actual_model_input": text,
                "input_form": input_form,
                "reference_audio_path": row.get("reference_audio_path", ""),
            }
            if res is not None and res.success and not reason:
                raw_path = raw_dir / f"{sid}.wav"
                sf.write(raw_path, res.audio, res.sample_rate)
                a = res.audio
                if res.sample_rate != eval_sr:
                    a = librosa.resample(a, orig_sr=res.sample_rate, target_sr=eval_sr)
                eval_path = eval_dir / f"{sid}.wav"
                sf.write(eval_path, a, eval_sr)
                rec.update(
                    generation_success=True, failure_type=None,
                    generated_audio_path=str(eval_path),
                    raw_audio_path=str(raw_path),
                    native_sample_rate=res.sample_rate,
                    evaluation_sample_rate=eval_sr,
                    generation_time_seconds=res.generation_time_seconds,
                    audio_duration_seconds=res.audio_duration_seconds,
                    real_time_factor=res.real_time_factor,
                    peak_gpu_memory_mb=res.peak_gpu_memory_mb,
                    retry_count=res.retry_count, **res.metadata)
                n_ok += 1
            else:
                rec.update(
                    generation_success=False,
                    failure_type=reason or "unknown",
                    error_message=(res.error_message if res else "no attempt")or "",
                    generated_audio_path="", raw_audio_path="",
                    generation_time_seconds=res.generation_time_seconds if res else float("nan"),
                    audio_duration_seconds=float("nan"),
                    real_time_factor=float("nan"),
                    retry_count=res.retry_count if res else 0)
                failures.append(rec)

            records.append(rec)
            with rec_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

            if (i + 1) % 25 == 0 or i + 1 == len(pending):
                el = time.perf_counter() - t_start
                rate = (i + 1) / el
                print(f"  {i+1}/{len(pending)}  ok={n_ok}  "
                      f"{rate*60:.1f}/min  eta={(len(pending)-i-1)/rate/60:.1f}min",
                      flush=True)
        adapter.unload()
        print(f"  {model_name}: {n_ok}/{len(pending)} succeeded", flush=True)

    if failures:
        keys = sorted({k for f in failures for k in f})
        with (results_dir / "failure_manifest.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for f in failures:
                w.writerow(f)
        print(f"\n{len(failures)} failures -> {results_dir/'failure_manifest.csv'}")
    print(f"\nwrote {len(records)} records -> {rec_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
