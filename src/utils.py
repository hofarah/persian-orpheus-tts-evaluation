"""Shared helpers: environment capture and reproducibility manifests (spec §21)."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=15).stdout.strip() or None
    except Exception:
        return None


def package_versions(names: list[str] | None = None) -> dict[str, str]:
    import importlib.metadata as md

    names = names or ["torch", "transformers", "peft", "snac", "librosa",
                      "soundfile", "numpy", "scipy", "pandas", "speechbrain",
                      "jiwer", "matplotlib", "huggingface_hub"]
    out = {}
    for n in names:
        try:
            out[n] = md.version(n)
        except Exception:
            out[n] = "not installed"
    return out


def gpu_info() -> dict[str, Any]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"cuda_available": False}
        i = torch.cuda.current_device()
        p = torch.cuda.get_device_properties(i)
        return {
            "cuda_available": True, "device_name": p.name,
            "total_memory_gb": round(p.total_memory / 1e9, 2),
            "capability": f"{p.major}.{p.minor}",
            "cuda_version": torch.version.cuda,
            "device_count": torch.cuda.device_count(),
        }
    except Exception as exc:
        return {"cuda_available": False, "error": str(exc)}


def capture_environment() -> dict[str, Any]:
    """Everything spec §21 asks to record about the machine."""
    import multiprocessing

    mem_gb = None
    try:
        mem_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except Exception:
        pass
    return {
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": multiprocessing.cpu_count(),
        "ram_gb": mem_gb,
        "gpu": gpu_info(),
        "packages": package_versions(),
        # The project root is not a git repository, so no commit hash exists;
        # model/dataset revision SHAs are recorded instead (see model_versions).
        "git_commit": _run(["git", "rev-parse", "HEAD"]),
        "hostname": platform.node(),
    }


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str | None:
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        while blk := f.read(chunk):
            h.update(blk)
    return h.hexdigest()


def manifest_hashes(paths: list[str]) -> dict[str, str | None]:
    return {p: file_sha256(p) for p in paths}


def write_environment(out: str = "results/environment.json") -> dict[str, Any]:
    env = capture_environment()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(env, indent=2))
    return env


def write_run_manifest(config: dict[str, Any], extra: dict[str, Any] | None = None,
                       out: str = "results/run_manifest.json") -> dict[str, Any]:
    import datetime

    man = {
        "run_id": config.get("run", {}).get("run_id"),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "seed": config.get("run", {}).get("seed"),
        "config": config,
        "dataset_manifest_hashes": manifest_hashes([
            "data/in_domain_manifest.csv", "data/challenge_manifest.csv",
            "data/challenge_manifest.csv"]),
        **(extra or {}),
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(man, indent=2, default=str))
    return man


if __name__ == "__main__":
    import yaml

    env = write_environment()
    cfg_path = Path("configs/evaluation.yaml")
    if cfg_path.exists():
        write_run_manifest(yaml.safe_load(cfg_path.read_text(encoding="utf-8")))
    print(json.dumps(env, indent=2))


# --- error-rate aggregation --------------------------------------------------
#: References shorter than this make per-utterance CER numerically unstable:
#: the rate is edits/len(ref), so a 2-character reference can yield a CER in the
#: hundreds from a single hallucinated ASR output. Such samples are excluded
#: from *macro* averages and reported separately, never silently dropped.
MIN_STABLE_REF_CHARS = 15


def _f(row: dict, key: str) -> float:
    try:
        v = float(row[key])
        return v
    except (TypeError, ValueError, KeyError):
        return float("nan")


def corpus_error_rate(rows: list[dict], metric: str = "cer_strict") -> float:
    """Length-weighted (corpus-level) error rate: total edits / total units.

    This is the standard definition of corpus CER/WER and is the primary
    aggregate reported. Unlike a macro average it is insensitive to reference
    length, so a two-character sentence cannot dominate the mean.
    """
    import math

    unit = "ref_chars" if "cer" in metric else "ref_words"
    edits = 0.0
    units = 0.0
    for r in rows:
        rate, n = _f(r, metric), _f(r, unit)
        if math.isfinite(rate) and math.isfinite(n) and n > 0:
            edits += rate * n
            units += n
    return edits / units if units else float("nan")


def macro_error_rate(rows: list[dict], metric: str = "cer_strict",
                     min_ref_chars: int = MIN_STABLE_REF_CHARS) -> float:
    """Unweighted mean over utterances with a numerically stable reference."""
    import math

    import numpy as np

    vals = [_f(r, metric) for r in rows
            if _f(r, "ref_chars") >= min_ref_chars and math.isfinite(_f(r, metric))]
    return float(np.mean(vals)) if vals else float("nan")


def error_rate_summary(rows: list[dict], metric: str = "cer_strict") -> dict:
    """All three views, plus how many samples were too short to macro-average."""
    import math

    import numpy as np

    vals = np.array([_f(r, metric) for r in rows], dtype=float)
    vals = vals[np.isfinite(vals)]
    n_short = sum(1 for r in rows
                  if 0 < _f(r, "ref_chars") < MIN_STABLE_REF_CHARS)
    return {
        "corpus_level": corpus_error_rate(rows, metric),
        "macro_stable": macro_error_rate(rows, metric),
        "median": float(np.median(vals)) if vals.size else float("nan"),
        "macro_all": float(vals.mean()) if vals.size else float("nan"),
        "n": int(vals.size),
        "n_excluded_short_ref": n_short,
        "min_stable_ref_chars": MIN_STABLE_REF_CHARS,
    }
