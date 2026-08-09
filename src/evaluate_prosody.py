"""Prosody and acoustic analysis (spec §12).

**Paired** measures (MCD, F0 RMSE/correlation, duration ratio, V/UV error) are
computed only where the comparison is defensible: identical text, same speaker,
aligned reference. That is the in-domain set alone. For every other dataset the
paired columns are NaN by construction (spec §28.7/§28.8) -- computing MCD
against an unrelated speaker would produce a number that looks like quality and
is not.

Unpaired descriptive measures (mean F0, F0 spread, energy, pause structure,
speaking rate) are computed everywhere, since they describe the generated audio
on its own terms.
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

F0_MIN, F0_MAX = 65.0, 400.0
SR = 22050


def load_mono(path: str, sr: int = SR) -> np.ndarray | None:
    import librosa

    try:
        x, _ = librosa.load(path, sr=sr, mono=True)
        return x if x.size else None
    except Exception:
        return None


def f0_track(x: np.ndarray, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    """pYIN F0 contour and voiced mask."""
    import librosa

    f0, voiced, _ = librosa.pyin(x, fmin=F0_MIN, fmax=F0_MAX, sr=sr,
                                 frame_length=1024, hop_length=256)
    f0 = np.nan_to_num(f0)
    return f0, np.asarray(voiced, dtype=bool)


def descriptive(x: np.ndarray, sr: int = SR) -> dict[str, float]:
    """Speaker/style descriptors that need no reference."""
    import librosa

    out: dict[str, float] = {}
    f0, voiced = f0_track(x, sr)
    vf = f0[voiced & (f0 > 0)]
    out["mean_f0"] = float(vf.mean()) if vf.size else float("nan")
    out["f0_std"] = float(vf.std(ddof=1)) if vf.size > 1 else float("nan")
    out["f0_range"] = float(vf.max() - vf.min()) if vf.size else float("nan")
    out["voiced_ratio"] = float(voiced.mean()) if voiced.size else float("nan")

    rms = librosa.feature.rms(y=x, frame_length=1024, hop_length=256)[0]
    out["energy_mean"] = float(rms.mean())
    out["energy_std"] = float(rms.std())
    dur = x.size / sr
    out["total_duration"] = float(dur)

    # Pause structure from an energy threshold relative to the utterance peak.
    thr = max(rms.max() * 0.02, 1e-5)
    sil = rms < thr
    hop_s = 256 / sr
    runs, cur = [], 0
    for s in sil:
        if s:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    long_pauses = [r for r in runs if r * hop_s >= 0.2]
    out["pause_count"] = float(len(long_pauses))
    out["pause_duration"] = float(sum(long_pauses) * hop_s)
    out["phonation_ratio"] = float(1.0 - sil.mean())
    return out


#: MCD constant: 10/ln(10) * sqrt(2). Valid only for **natural-log** cepstra.
_MCD_CONST = (10.0 / np.log(10.0)) * np.sqrt(2.0)


#: All-pass warping coefficient approximating the mel scale (Fukada et al.).
#: 0.42 is the standard value at 16 kHz.
_MCEP_ALPHA = {16000: 0.42, 22050: 0.455, 24000: 0.466, 44100: 0.544}


def _mel_cepstra(x: np.ndarray, sr: int, order: int = 24,
                 frame_len: int = 1024, hop: int = 256) -> np.ndarray:
    """SPTK mel-cepstral coefficients, c0 dropped. Shape (order, n_frames).

    ``librosa.feature.mfcc`` is deliberately not used: it is a DCT of a
    dB-scaled mel filterbank, whose coefficients are on a completely different
    scale from the mel-generalized cepstra the MCD formula was defined for.
    Feeding those into the standard constant inflates MCD by roughly an order
    of magnitude (measured here: ~70-80 dB instead of ~5-10 dB).
    """
    import pysptk

    alpha = _MCEP_ALPHA.get(sr, 0.466)
    frames = librosa_frames(x, frame_len, hop)
    if frames.size == 0:
        return np.empty((order, 0))
    windowed = frames * pysptk.blackman(frame_len)
    mc = np.apply_along_axis(
        pysptk.mcep, 1, windowed, order, alpha, eps=1e-8, etype=1)
    return mc[:, 1:].T          # drop c0 (energy), -> (order, n_frames)


def librosa_frames(x: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
    """Frame a signal into overlapping windows, shape (n_frames, frame_len)."""
    if x.size < frame_len:
        return np.empty((0, frame_len))
    n = 1 + (x.size - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n)[:, None]
    return x[idx].astype(np.float64)


def mcd_dtw(ref: np.ndarray, hyp: np.ndarray, sr: int = SR,
            order: int = 24) -> float:
    """Mel-cepstral distortion with DTW alignment, in dB.

    Uses SPTK mel-cepstral analysis with all-pass warping, so values are on the
    conventional scale (typically ~4-10 dB for reasonable TTS). c0 is excluded
    so that a pure loudness difference is not scored as spectral distortion.
    """
    import librosa

    try:
        a = _mel_cepstra(ref, sr, order)
        b = _mel_cepstra(hyp, sr, order)
    except Exception:
        return float("nan")
    if a.shape[1] < 2 or b.shape[1] < 2:
        return float("nan")
    _, wp = librosa.sequence.dtw(X=a, Y=b, metric="euclidean")
    wp = np.asarray(wp)[::-1]
    diff = a[:, wp[:, 0]] - b[:, wp[:, 1]]
    return float(_MCD_CONST * np.mean(np.sqrt((diff ** 2).sum(axis=0))))


def paired(ref: np.ndarray, hyp: np.ndarray, sr: int = SR) -> dict[str, float]:
    """Reference-dependent measures. Only valid for identical text + speaker."""
    out: dict[str, float] = {}
    out["duration_ratio"] = float((hyp.size / sr) / (ref.size / sr)) if ref.size else float("nan")
    try:
        out["mcd_dtw"] = mcd_dtw(ref, hyp, sr)
    except Exception:
        out["mcd_dtw"] = float("nan")

    fr, vr = f0_track(ref, sr)
    fh, vh = f0_track(hyp, sr)
    n = min(fr.size, fh.size)
    if n < 5:
        return {**out, "f0_rmse": float("nan"), "f0_correlation": float("nan"),
                "vuv_error": float("nan")}
    fr, fh, vr, vh = fr[:n], fh[:n], vr[:n], vh[:n]
    both = vr & vh & (fr > 0) & (fh > 0)
    if both.sum() >= 5:
        # Compared in semitones: perceptually linear and speaker-scale invariant.
        a = 12 * np.log2(fr[both] / F0_MIN)
        b = 12 * np.log2(fh[both] / F0_MIN)
        out["f0_rmse"] = float(np.sqrt(((a - b) ** 2).mean()))
        out["f0_correlation"] = float(np.corrcoef(a, b)[0, 1]) if a.size > 2 else float("nan")
    else:
        out["f0_rmse"] = float("nan")
        out["f0_correlation"] = float("nan")
    out["vuv_error"] = float((vr != vh).mean())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/evaluation.yaml")
    ap.add_argument("--records", default="results/generation_records.jsonl")
    ap.add_argument("--out", default="results/prosody_per_sample.csv")
    ap.add_argument("--summary", default="results/prosody_summary.json")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import yaml

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    paired_ok = {d for d, c in cfg["datasets"].items() if c.get("paired_prosody_valid")}
    print(f"paired prosody valid for: {sorted(paired_ok)}")

    recs = []
    for line in Path(args.records).open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("generation_success"):
            recs.append(r)
    dedup = {(r["model"], r["dataset"], r["sample_id"]): r for r in recs}
    recs = list(dedup.values())
    if args.limit:
        recs = recs[:args.limit]
    print(f"{len(recs)} generated samples", flush=True)

    rows: list[dict[str, Any]] = []
    for i, r in enumerate(recs):
        p = r.get("generated_audio_path", "")
        if not p or not Path(p).exists():
            continue
        x = load_mono(p)
        if x is None:
            continue
        row: dict[str, Any] = {"model": r["model"], "dataset": r["dataset"],
                               "sample_id": r["sample_id"],
                               "category": r.get("category", "")}
        row.update(descriptive(x))
        ref_path = r.get("reference_audio_path", "")
        if r["dataset"] in paired_ok and ref_path and Path(ref_path).exists():
            ref = load_mono(ref_path)
            if ref is not None:
                row.update(paired(ref, x))
        else:
            row.update(duration_ratio=float("nan"), mcd_dtw=float("nan"),
                       f0_rmse=float("nan"), f0_correlation=float("nan"),
                       vuv_error=float("nan"))
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(recs)}", flush=True)

    if not rows:
        print("no rows produced")
        return 1
    keys = sorted({k for r in rows for k in r})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    summ: dict[str, Any] = {}
    for m in sorted({r["model"] for r in rows}):
        sub = [r for r in rows if r["model"] == m]
        d: dict[str, Any] = {"n": len(sub)}
        for k in ("mean_f0", "f0_std", "energy_mean", "pause_count",
                  "phonation_ratio", "duration_ratio", "mcd_dtw",
                  "f0_rmse", "f0_correlation", "vuv_error"):
            v = np.array([r.get(k, np.nan) for r in sub], dtype=float)
            v = v[np.isfinite(v)]
            d[k] = {"mean": float(v.mean()), "median": float(np.median(v)),
                    "n": int(v.size)} if v.size else None
        summ[m] = d
    Path(args.summary).write_text(json.dumps(summ, indent=2))
    print(f"\n-> {args.out}\n-> {args.summary}")
    for m, d in summ.items():
        f0 = d.get("mean_f0")
        mcd = d.get("mcd_dtw")
        print(f"  {m:32s} F0={f0['mean']:.1f}Hz " if f0 else f"  {m:32s} F0=-- ",
              f"MCD={mcd['mean']:.2f}dB" if mcd else "MCD=--")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
