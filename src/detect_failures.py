"""Waveform-level failure and artifact detection (spec §13).

These are the pathologies a TTS system produces that a CER number alone hides:
silence, truncation, runaway repetition, clipping, and excessive lead/trail
silence. Every measure here is computed from the audio itself so it applies
uniformly to all systems.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

#: Frames below this fraction of peak amplitude count as silence.
SILENCE_REL_THRESHOLD = 0.02
FRAME_MS = 20.0


def _frame_energy(x: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    n = max(int(sr * FRAME_MS / 1000), 1)
    usable = (len(x) // n) * n
    if usable == 0:
        return np.zeros(0), n
    return np.sqrt((x[:usable].reshape(-1, n) ** 2).mean(axis=1)), n


def detect_repetition(x: np.ndarray, sr: int) -> float:
    """Self-similarity of the second half against the first (0..1).

    Autoregressive TTS failure often looks like a loop: the model re-emits the
    same acoustic pattern until the token budget runs out. A high value here
    with a ``hit_token_cap`` flag is the signature.
    """
    env, _ = _frame_energy(x, sr)
    if env.size < 20:
        return 0.0
    env = env - env.mean()
    if not np.any(env):
        return 0.0
    ac = np.correlate(env, env, mode="full")[env.size - 1:]
    if ac[0] <= 0:
        return 0.0
    ac = ac / ac[0]
    # Ignore very short lags (natural periodicity of speech).
    lo = max(int(0.25 * 1000 / FRAME_MS), 1)
    return float(np.max(ac[lo:])) if ac.size > lo else 0.0


def analyze_waveform(path: str | Path) -> dict[str, Any]:
    """Return artifact measures for one audio file. Never raises."""
    import soundfile as sf

    out: dict[str, Any] = {}
    try:
        x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception as exc:
        return {"waveform_error": f"{type(exc).__name__}: {exc}"}
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.size == 0:
        return {"duration_seconds": 0.0, "is_empty": True}

    finite = np.isfinite(x)
    out["has_non_finite"] = bool(not finite.all())
    x = np.nan_to_num(x)
    dur = x.size / sr
    peak = float(np.max(np.abs(x)))

    out.update(
        duration_seconds=round(dur, 4),
        sample_rate=int(sr),
        peak_amplitude=round(peak, 6),
        rms=round(float(np.sqrt((x ** 2).mean())), 6),
        clipping_ratio=round(float(np.mean(np.abs(x) >= 0.999)), 6),
        is_silent=bool(peak < 1e-4),
        is_empty=False,
    )

    env, n = _frame_energy(x, sr)
    if env.size:
        thr = max(peak * SILENCE_REL_THRESHOLD, 1e-5)
        voiced = env > thr
        idx = np.flatnonzero(voiced)
        if idx.size:
            out["leading_silence_seconds"] = round(idx[0] * n / sr, 4)
            out["trailing_silence_seconds"] = round((env.size - 1 - idx[-1]) * n / sr, 4)
            # Internal pauses: silent runs between the first and last voiced frame.
            inner = voiced[idx[0]:idx[-1] + 1]
            gaps, run = [], 0
            for v in inner:
                if v:
                    if run:
                        gaps.append(run)
                    run = 0
                else:
                    run += 1
            if run:
                gaps.append(run)
            long_gaps = [g for g in gaps if g * n / sr >= 0.2]
            out["pause_count"] = len(long_gaps)
            out["pause_total_seconds"] = round(sum(long_gaps) * n / sr, 4)
            out["phonation_ratio"] = round(float(voiced.mean()), 4)
        else:
            out.update(leading_silence_seconds=round(dur, 4),
                       trailing_silence_seconds=round(dur, 4),
                       pause_count=0, pause_total_seconds=0.0, phonation_ratio=0.0)
        out["energy_mean"] = round(float(env.mean()), 6)
        out["energy_std"] = round(float(env.std()), 6)

    out["repetition_score"] = round(detect_repetition(x, sr), 4)

    flags = []
    if out.get("is_silent"):
        flags.append("silent_output")
    if dur < 0.3:
        flags.append("extremely_short")
    if dur > 30.0:
        flags.append("extremely_long")
    if out.get("clipping_ratio", 0) > 0.01:
        flags.append("severe_clipping")
    if out.get("has_non_finite"):
        flags.append("non_finite")
    if out.get("leading_silence_seconds", 0) > 1.0:
        flags.append("excessive_leading_silence")
    if out.get("trailing_silence_seconds", 0) > 1.5:
        flags.append("excessive_trailing_silence")
    if out.get("repetition_score", 0) > 0.75:
        flags.append("repetition_loop")
    out["artifact_flags"] = ";".join(flags)
    return out
