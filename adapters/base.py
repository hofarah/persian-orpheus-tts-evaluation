"""Common interface every TTS system under evaluation must implement.

Fairness rules this interface enforces (spec §18):

* Every adapter receives the *same* semantic sentence. Any model-specific
  transformation of that sentence (transliteration, punctuation policy) must be
  returned in :attr:`SynthesisResult.actual_model_input` so it appears in the
  per-sample results table and can be audited.
* Adapters never silently retry or swallow exceptions. A failure is recorded as
  a :class:`SynthesisResult` with ``success=False`` and a ``failure_type`` so it
  still counts toward the failure rate (spec §28.11).
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class SynthesisResult:
    """Outcome of synthesizing one sentence with one system."""

    sample_id: str
    model_id: str
    actual_model_input: str
    """The exact string handed to the model, after model-specific processing."""

    audio: np.ndarray | None = None
    """Mono float32 waveform in [-1, 1], or None on failure."""

    sample_rate: int | None = None
    success: bool = True
    failure_type: str | None = None
    error_message: str | None = None
    retry_count: int = 0
    generation_time_seconds: float = float("nan")
    peak_gpu_memory_mb: float = float("nan")
    metadata: dict[str, Any] = field(default_factory=dict)
    """Free-form per-sample diagnostics (token counts, invalid codec groups...)."""

    @property
    def audio_duration_seconds(self) -> float:
        if self.audio is None or self.sample_rate is None or self.audio.size == 0:
            return float("nan")
        return float(self.audio.shape[-1] / self.sample_rate)

    @property
    def real_time_factor(self) -> float:
        """RTF = generation_time / audio_duration (spec §14). Lower is faster."""
        dur = self.audio_duration_seconds
        if not np.isfinite(dur) or dur <= 0:
            return float("nan")
        return self.generation_time_seconds / dur


class TTSAdapter(abc.ABC):
    """Base class for a synthesizable system."""

    model_id: str
    native_sample_rate: int

    @abc.abstractmethod
    def load(self) -> None:
        """Load weights. Called once; separate from synthesis so that model-load
        time is reported apart from steady-state latency (spec §14)."""

    @abc.abstractmethod
    def synthesize(self, sample_id: str, persian_text: str, **kwargs: Any) -> SynthesisResult:
        """Generate one utterance from the shared Persian sentence."""

    def describe(self) -> dict[str, Any]:
        """Static facts recorded into ``model_versions.json`` (spec §21)."""
        return {"model_id": self.model_id, "native_sample_rate": self.native_sample_rate}

    def unload(self) -> None:
        """Release GPU memory. Default is a no-op."""
