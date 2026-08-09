"""Speaker-similarity evaluation (spec §11).

Applied **only** where the comparison is scientifically valid. The proposed
model is single-speaker (``female1``, confirmed across all 19 458 training
rows), so similarity against that speaker's centroid is meaningful for the
in-domain set. For the challenge set there is no reference speaker, and for any
cross-speaker external corpus the comparison is not a quality measure at all --
in both cases this module emits NaN rather than a misleading number
(spec §28.6/§28.8).

Method (spec §11): build a centroid from 10-30 clean reference utterances
rather than comparing against one arbitrary clip, then report the distribution
of cosine similarities -- including the distribution of *held-out reference
utterances* against the same centroid, which is the ceiling any synthesizer
could reach. Those references are SNAC codec reconstructions, not original
waveforms, so the ceiling is a codec ceiling.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


class EcapaEmbedder:
    """ECAPA-TDNN speaker embeddings (SpeechBrain)."""

    def __init__(self, source: str = "speechbrain/spkrec-ecapa-voxceleb",
                 device: str = "cuda", savedir: str = ".cache/ecapa") -> None:
        self.source = source
        self.device = device
        self.savedir = savedir
        self._m = None

    def load(self) -> None:
        from speechbrain.inference.speaker import EncoderClassifier

        self._m = EncoderClassifier.from_hparams(
            source=self.source, savedir=self.savedir,
            run_opts={"device": self.device if ":" in self.device
                                       else f"{self.device}:0"})

    def embed(self, path: str | Path) -> np.ndarray | None:
        import librosa
        import torch

        try:
            wav, _ = librosa.load(str(path), sr=16000, mono=True)
            if wav.size < 1600:  # < 0.1 s carries no speaker information
                return None
            with torch.inference_mode():
                e = self._m.encode_batch(torch.tensor(wav).unsqueeze(0).to(self.device))
            v = e.squeeze().detach().cpu().numpy().astype(np.float64)
            n = np.linalg.norm(v)
            return v / n if n > 0 else None
        except Exception:
            return None


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def bootstrap_ci(x: np.ndarray, n: int = 10000, level: float = 0.95,
                 seed: int = 3407) -> tuple[float, float]:
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    lo = (1 - level) / 2 * 100
    return float(np.percentile(means, lo)), float(np.percentile(means, 100 - lo))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/evaluation.yaml")
    ap.add_argument("--models-config", default="configs/models.yaml")
    ap.add_argument("--records", default="results/generation_records.jsonl")
    ap.add_argument("--manifest", default="data/in_domain_manifest.csv")
    ap.add_argument("--n-centroid", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/speaker_similarity.json")
    ap.add_argument("--per-sample-out", default="results/speaker_per_sample.csv")
    args = ap.parse_args()

    import yaml

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    models_cfg = yaml.safe_load(
        open(args.models_config, encoding="utf-8"))["systems"]
    # Only systems that attempt to reproduce the training speaker get a score.
    targets_speaker = {m: bool(c.get("targets_training_speaker"))
                       for m, c in models_cfg.items()}
    rows = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
    refs = [r for r in rows if r.get("reference_audio_path")
            and Path(r["reference_audio_path"]).exists()]
    if len(refs) < args.n_centroid + 10:
        print(f"[warn] only {len(refs)} reference clips available")

    emb = EcapaEmbedder(device=args.device)
    print("loading ECAPA-TDNN ...", flush=True)
    emb.load()

    # Longest clips make the cleanest centroid; hold the rest out as the ceiling.
    refs_sorted = sorted(refs, key=lambda r: -float(r["duration_seconds"]))
    centroid_rows = refs_sorted[:args.n_centroid]
    holdout_rows = refs_sorted[args.n_centroid:]

    print(f"building centroid from {len(centroid_rows)} utterances ...", flush=True)
    cvecs = [v for v in (emb.embed(r["reference_audio_path"]) for r in centroid_rows)
             if v is not None]
    if len(cvecs) < 5:
        print("[FATAL] too few usable reference embeddings for a centroid")
        return 1
    centroid = np.mean(cvecs, axis=0)
    centroid /= np.linalg.norm(centroid)

    per_sample: list[dict] = []

    # Ceiling: held-out REFERENCE_codec recordings vs the same centroid.
    # These are SNAC reconstructions, so this is a codec ceiling.
    real_sims = []
    for r in holdout_rows:
        v = emb.embed(r["reference_audio_path"])
        if v is None:
            continue
        s = cosine(v, centroid)
        real_sims.append(s)
        per_sample.append({"model": "REFERENCE_codec", "dataset": "in_domain",
                           "sample_id": r["sample_id"], "similarity_ecapa": round(s, 5)})
    real_sims_arr = np.array(real_sims)
    print(f"  reference ceiling: mean={real_sims_arr.mean():.4f} "
          f"(n={len(real_sims_arr)})", flush=True)

    # Generated audio, per system, in-domain only.
    by_model: dict[str, list[float]] = {}
    valid_ds = {d for d, c in cfg["datasets"].items() if c.get("speaker_similarity_valid")}
    for line in Path(args.records).open(encoding="utf-8"):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not rec.get("generation_success"):
            continue
        ds = rec["dataset"]
        m = rec["model"]
        if not targets_speaker.get(m, True):
            # Different voice by design; a similarity number here would be
            # read as quality. NaN, and recorded with the reason.
            per_sample.append({"model": m, "dataset": ds,
                               "sample_id": rec["sample_id"],
                               "similarity_ecapa": float("nan")})
            continue
        if ds not in valid_ds:
            # Recorded as NaN, never as zero (spec §22).
            per_sample.append({"model": m, "dataset": ds,
                               "sample_id": rec["sample_id"],
                               "similarity_ecapa": float("nan")})
            continue
        p = rec.get("generated_audio_path", "")
        if not p or not Path(p).exists():
            continue
        v = emb.embed(p)
        if v is None:
            continue
        s = cosine(v, centroid)
        by_model.setdefault(m, []).append(s)
        per_sample.append({"model": m, "dataset": ds, "sample_id": rec["sample_id"],
                           "similarity_ecapa": round(s, 5)})

    summary = {
        "centroid": {
            "n_utterances": len(cvecs),
            "source": "in_domain held-out reference (SNAC codec reconstruction)",
            "embedding_model": emb.source,
        },
        "reference_ceiling": {
            "n": int(len(real_sims_arr)),
            "mean": float(real_sims_arr.mean()) if len(real_sims_arr) else float("nan"),
            "median": float(np.median(real_sims_arr)) if len(real_sims_arr) else float("nan"),
            "std": float(real_sims_arr.std(ddof=1)) if len(real_sims_arr) > 1 else float("nan"),
            "ci95": bootstrap_ci(real_sims_arr),
        },
        "systems": {},
        "excluded_systems": {
            m: "different speaker by design; cross-speaker similarity is not a "
               "quality metric (spec 28.6/28.8)"
            for m, t in targets_speaker.items() if not t},
        "caveats": [
            "Valid only for the single-speaker in-domain set; other datasets are NaN.",
            "Reference audio is SNAC codec reconstruction, not the original waveform.",
            "Cross-speaker similarity is never reported as a quality metric (spec 28.8).",
        ],
    }
    for m, vals in by_model.items():
        a = np.array(vals)
        summary["systems"][m] = {
            "n": int(a.size),
            "mean": float(a.mean()),
            "median": float(np.median(a)),
            "std": float(a.std(ddof=1)) if a.size > 1 else float("nan"),
            "ci95": bootstrap_ci(a),
        }
        print(f"  {m:34s} mean={a.mean():.4f}  n={a.size}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    with open(args.per_sample_out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "dataset", "sample_id",
                                           "similarity_ecapa"])
        w.writeheader()
        w.writerows(per_sample)
    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
