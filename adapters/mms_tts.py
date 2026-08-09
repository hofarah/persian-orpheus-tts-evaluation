"""S4 -- Meta MMS Persian TTS (``facebook/mms-tts-fas``).

A VITS model that consumes Persian script directly, so unlike S1 it needs no
transliteration. Native output is 16 kHz (Orpheus is 24 kHz); resampling to a
common evaluation rate is done by the generation driver, not here, so the raw
waveform is preserved (spec §7.5-§7.7).

Some MMS checkpoints expect Latin-romanized input (``is_uroman``). That flag is
read from the tokenizer at load time and reported in :meth:`describe` rather
than assumed, because feeding the wrong script would silently destroy quality.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from base import SynthesisResult, TTSAdapter


class MmsTtsAdapter(TTSAdapter):
    def __init__(
        self,
        model_id: str = "mms_tts_fas",
        checkpoint: str = "facebook/mms-tts-fas",
        device: str = "cuda",
        seed: int = 3407,
    ) -> None:
        self.model_id = model_id
        self.checkpoint = checkpoint
        self.device = device
        self.seed = seed
        self.native_sample_rate = 16000
        self._model = None
        self._tokenizer = None
        self.is_uroman = False
        self.load_time_seconds = float("nan")

    def load(self) -> None:
        from transformers import AutoTokenizer, VitsModel

        t0 = time.perf_counter()
        self._tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        self._model = VitsModel.from_pretrained(self.checkpoint).to(self.device).eval()
        self.native_sample_rate = int(self._model.config.sampling_rate)
        self.is_uroman = bool(getattr(self._tokenizer, "is_uroman", False))
        self.load_time_seconds = time.perf_counter() - t0

    def unload(self) -> None:
        self._model = self._tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def synthesize(self, sample_id: str, persian_text: str, **kwargs: Any) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("mms_tts: load() must be called before synthesize()")

        res = SynthesisResult(
            sample_id=sample_id, model_id=self.model_id, actual_model_input=persian_text
        )
        if not persian_text.strip():
            res.success = False
            res.failure_type = "empty_input"
            res.error_message = "empty text"
            return res

        torch.manual_seed(self.seed + (hash(sample_id) % 100_000))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        try:
            inputs = self._tokenizer(persian_text, return_tensors="pt").to(self.device)
            if inputs["input_ids"].shape[1] == 0:
                res.success = False
                res.failure_type = "empty_tokenization"
                res.error_message = "tokenizer produced no tokens for this text"
                return res
            t0 = time.perf_counter()
            with torch.inference_mode():
                wav = self._model(**inputs).waveform
            res.generation_time_seconds = time.perf_counter() - t0
            audio = wav.squeeze().float().cpu().numpy()
            if torch.cuda.is_available():
                res.peak_gpu_memory_mb = torch.cuda.max_memory_allocated() / 1e6
            if audio.size == 0:
                res.success = False
                res.failure_type = "empty_waveform"
                res.error_message = "model returned a zero-length waveform"
                return res
            res.audio = audio.astype(np.float32)
            res.sample_rate = self.native_sample_rate
            res.metadata = {"n_input_tokens": int(inputs["input_ids"].shape[1])}
            return res
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            res.success = False
            res.failure_type = "cuda_oom"
            res.error_message = str(exc)
            return res
        except Exception as exc:
            res.success = False
            res.failure_type = type(exc).__name__
            res.error_message = str(exc)
            return res

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            "checkpoint": self.checkpoint,
            "architecture": "VITS",
            "input_script": "latin_uroman" if self.is_uroman else "persian_script",
            "is_uroman": self.is_uroman,
            "seed": self.seed,
            "load_time_seconds": self.load_time_seconds,
            "license": "CC-BY-NC-4.0 (Meta MMS)",
        }
