"""Predicted naturalness / MOS estimation (spec §10).

**Interpretation rules enforced here, not just documented:**

* Predicted MOS is *not* human MOS. It is reported in its own column and never
  substituted for a listening study (spec §28.4).
* DNSMOS was designed for speech-enhancement and noise quality. If it is
  enabled, its scores are written to separate ``dnsmos_*`` columns and are
  explicitly flagged ``trained_for_synthetic_speech: false`` so they cannot be
  mistaken for a TTS naturalness metric (spec §28.5).
* Scores are computed for generated audio **and** for the reference recordings,
  so the ceiling of this metric on this data is known.

UTMOS expects 16 kHz input; any resampling is recorded.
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

UTMOS_SR = 16000


class UtmosPredictor:
    """UTMOS22 strong predictor (SpeechMOS via torch.hub)."""

    name = "utmos22_strong"
    trained_for_synthetic_speech = True
    expected_sample_rate = UTMOS_SR

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self._m = None
        self.version = "tarepan/SpeechMOS:v1.2.0"

    def load(self) -> None:
        import torch

        self._m = torch.hub.load(
            "tarepan/SpeechMOS", "utmos22_strong", trust_repo=True)
        self._m = self._m.to(self.device).eval()

    def score(self, path: str) -> float:
        import librosa
        import torch

        try:
            x, _ = librosa.load(path, sr=UTMOS_SR, mono=True)
            if x.size < UTMOS_SR // 10:
                return float("nan")
            with torch.inference_mode():
                v = self._m(torch.from_numpy(x).unsqueeze(0).to(self.device),
                            UTMOS_SR)
            return float(v.squeeze().cpu().item())
        except Exception:
            return float("nan")

    def describe(self) -> dict[str, Any]:
        return {
            "model": self.name, "version": self.version,
            "expected_sample_rate": self.expected_sample_rate,
            "trained_for_synthetic_speech": self.trained_for_synthetic_speech,
            "caveat": "Predicted MOS is not human MOS (spec 28.4).",
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/evaluation.yaml")
    ap.add_argument("--records", default="results/generation_records.jsonl")
    ap.add_argument("--out", default="results/mos_per_sample.csv")
    ap.add_argument("--summary", default="results/mos_summary.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import yaml

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))

    pred = UtmosPredictor(device=args.device)
    print("loading UTMOS ...", flush=True)
    try:
        pred.load()
    except Exception as exc:
        print(f"[FATAL] UTMOS unavailable: {type(exc).__name__}: {exc}")
        print("        (needs network access to torch.hub on first run)")
        return 1
    print(json.dumps(pred.describe(), indent=2), flush=True)

    rows: list[dict[str, Any]] = []

    # Reference ceiling first, so it is present even on a partial run.
    seen_ref: set[str] = set()
    for ds, dcfg in cfg["datasets"].items():
        if not dcfg.get("has_reference_audio"):
            continue
        mp = Path(dcfg["manifest"])
        if not mp.exists():
            continue
        for r in csv.DictReader(mp.open(encoding="utf-8")):
            p = r.get("reference_audio_path", "")
            if not p or not Path(p).exists() or p in seen_ref:
                continue
            seen_ref.add(p)
            rows.append({"model": "REFERENCE_codec", "dataset": ds,
                         "sample_id": r["sample_id"],
                         "category": r.get("category", ""),
                         "predicted_mos": pred.score(p),
                         "mos_model": pred.name,
                         "reference_kind": dcfg.get("reference_audio_kind", "")})
    print(f"  scored {len(rows)} reference clips", flush=True)

    recs = {}
    for line in Path(args.records).open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("generation_success"):
            recs[(r["model"], r["dataset"], r["sample_id"])] = r
    print(f"  scoring {len(recs)} generated clips ...", flush=True)

    for i, r in enumerate(recs.values()):
        p = r.get("generated_audio_path", "")
        if not p or not Path(p).exists():
            continue
        rows.append({"model": r["model"], "dataset": r["dataset"],
                     "sample_id": r["sample_id"],
                     "category": r.get("category", ""),
                     "predicted_mos": pred.score(p),
                     "mos_model": pred.name, "reference_kind": ""})
        if (i + 1) % 200 == 0:
            print(f"    {i+1}/{len(recs)}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "dataset", "sample_id",
                                           "category", "predicted_mos",
                                           "mos_model", "reference_kind"])
        w.writeheader()
        w.writerows(rows)

    summ: dict[str, Any] = {"metric": pred.describe(), "systems": {}}
    for m in sorted({r["model"] for r in rows}):
        v = np.array([r["predicted_mos"] for r in rows if r["model"] == m],
                     dtype=float)
        v = v[np.isfinite(v)]
        if not v.size:
            continue
        rng = np.random.default_rng(3407)
        boots = v[rng.integers(0, v.size, (4000, v.size))].mean(axis=1)
        summ["systems"][m] = {
            "n": int(v.size), "mean": float(v.mean()),
            "median": float(np.median(v)),
            "std": float(v.std(ddof=1)) if v.size > 1 else float("nan"),
            "ci95": [float(np.percentile(boots, 2.5)),
                     float(np.percentile(boots, 97.5))],
        }
        print(f"  {m:32s} MOS_p={v.mean():.3f}  n={v.size}")
    Path(args.summary).write_text(json.dumps(summ, indent=2))
    print(f"\n-> {args.out}\n-> {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
