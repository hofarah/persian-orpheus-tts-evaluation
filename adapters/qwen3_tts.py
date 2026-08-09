"""``ours_qwen3_tts_1.7b`` -- Persian-adapted Qwen3-TTS.

Initialized from ``Qwen/Qwen3-TTS-12Hz-1.7B-Base`` (**not** the requested
CustomVoice checkpoint -- see ``docs/qwen3_tts_audit.md`` §1: CustomVoice is the
*output* format of the official SFT script, which sets
``tts_model_type="custom_voice"`` and populates ``spk_id`` at save time).

Fine-tuning registers a new speaker in the model's own embedding table, so
inference addresses it by name through ``generate_custom_voice`` -- unlike
Orpheus, which conditions on a ``female1:`` prompt tag. That difference is
architectural and is recorded in :meth:`describe`.

Consumes the **same Finglish string** as ``ours_orpheus_finglish``, so the
architecture and training method are the only differences between the two
systems.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from base import SynthesisResult, TTSAdapter


class Qwen3TTSAdapter(TTSAdapter):
    #: Qwen3-TTS-Tokenizer-12Hz reconstructs at 24 kHz, same as SNAC.
    native_sample_rate = 24000

    def __init__(
        self,
        model_id: str = "ours_qwen3_tts_1.7b",
        checkpoint: str = "/work/checkpoints/qwen3_tts/checkpoint-epoch-0",
        speaker: str = "fa_female1",
        device: str = "cuda",
        dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
        seed: int = 3407,
        init_checkpoint: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        requested_checkpoint: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        max_seconds: float = 60.0,
    ) -> None:
        self.model_id = model_id
        self.checkpoint = checkpoint
        self.speaker = speaker
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.attn_implementation = attn_implementation
        self.seed = seed
        self.init_checkpoint = init_checkpoint
        self.requested_checkpoint = requested_checkpoint
        self.max_seconds = max_seconds
        self._model = None
        self.load_time_seconds = float("nan")

    def load(self) -> None:
        from qwen_tts import Qwen3TTSModel

        t0 = time.perf_counter()
        self._model = Qwen3TTSModel.from_pretrained(
            self.checkpoint,
            device_map=self.device if ":" in self.device else f"{self.device}:0",
            dtype=self.dtype,
            attn_implementation=self.attn_implementation,
        )
        self.load_time_seconds = time.perf_counter() - t0

    def unload(self) -> None:
        self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def synthesize(self, sample_id: str, persian_text: str, **kwargs: Any) -> SynthesisResult:
        """``persian_text`` carries whatever surface form the driver selected;
        for this system that is the Finglish string, identical to S1's input."""
        if self._model is None:
            raise RuntimeError("qwen3_tts: load() must be called before synthesize()")

        text = persian_text
        res = SynthesisResult(
            sample_id=sample_id, model_id=self.model_id, actual_model_input=text
        )
        if not text.strip():
            res.success = False
            res.failure_type = "empty_input"
            res.error_message = "empty text"
            return res

        # Per-sample deterministic seed, same scheme as the Orpheus adapter so
        # the two systems are seeded comparably.
        torch.manual_seed(self.seed + (hash(sample_id) % 100_000))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        try:
            t0 = time.perf_counter()
            with torch.inference_mode():
                wavs, sr = self._model.generate_custom_voice(
                    text=text, speaker=self.speaker)
            gen_time = time.perf_counter() - t0
            res.generation_time_seconds = gen_time

            if wavs is None or len(wavs) == 0:
                res.success = False
                res.failure_type = "no_waveform_returned"
                res.error_message = "generate_custom_voice returned no audio"
                return res

            audio = np.asarray(wavs[0], dtype=np.float32).squeeze()
            if torch.cuda.is_available():
                res.peak_gpu_memory_mb = torch.cuda.max_memory_allocated() / 1e6

            if audio.size == 0:
                res.success = False
                res.failure_type = "empty_waveform"
                res.error_message = "zero-length waveform"
                return res

            dur = audio.size / int(sr)
            res.audio = audio
            res.sample_rate = int(sr)
            res.metadata = {
                "checkpoint": self.checkpoint,
                "speaker": self.speaker,
                # Qwen's generate() stops on EOS; a run at the duration ceiling
                # is the analogue of Orpheus's token cap and is flagged so
                # truncation is never mistaken for a modelling failure.
                "hit_token_cap": bool(dur >= self.max_seconds - 0.05),
                "stop_reason": "duration_ceiling" if dur >= self.max_seconds - 0.05 else "eos",
                "n_samples": int(audio.size),
            }
            return res

        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            res.success = False
            res.failure_type = "cuda_oom"
            res.error_message = str(exc)[:400]
            return res
        except Exception as exc:
            res.success = False
            res.failure_type = type(exc).__name__
            res.error_message = str(exc)[:400]
            return res

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            "checkpoint": self.checkpoint,
            "init_checkpoint": self.init_checkpoint,
            "requested_checkpoint": self.requested_checkpoint,
            "init_deviation_reason":
                "CustomVoice is the OUTPUT format of the official SFT script "
                "(sft_12hz.py sets tts_model_type=custom_voice and writes "
                "spk_id={name:3000}); Base is the documented FT target.",
            "architecture": "Qwen3-TTS 12Hz multi-codebook LM",
            "audio_tokenizer": "Qwen/Qwen3-TTS-Tokenizer-12Hz",
            "speaker": self.speaker,
            "speaker_mechanism": "dedicated embedding slot 3000 + ref_audio "
                                 "(vs Orpheus's 'female1:' prompt tag)",
            "input_form": "finglish",
            "tuning_method": "full fine-tuning (~1.93B trainable params; the "
                             "official trainer has no LoRA path)",
            "dtype": str(self.dtype),
            "attn_implementation": self.attn_implementation,
            "seed": self.seed,
            "load_time_seconds": self.load_time_seconds,
            "license": "Apache-2.0",
        }
