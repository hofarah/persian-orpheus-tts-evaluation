"""Orpheus + Persian LoRA adapter, and the two controls that share its stack.

The token protocol here is transcribed directly from the project's own
`inference_Orpheus_(3B)_TTS.ipynb` (cells 10/12) so that evaluation uses the
same prompt construction and SNAC de-interleaving as the released model
(spec §1.4/1.5). The deviations from the notebook are deliberate and listed in
``docs/baseline_notes.md``:

* plain ``transformers`` + ``peft`` instead of ``unsloth`` -- unsloth swaps
  kernels, not maths, and pins a fragile dependency set;
* bf16 instead of ``load_in_4bit=True`` -- the LoRA was *trained* against an
  unquantized base (``finetune-orpheus.py`` sets ``load_in_4bit=False``), so
  bf16 inference is closer to the training condition than the notebook is;
* an explicit per-sample seed, which the notebook lacks (spec §7.1).

Three systems are built from this one implementation:

``ours_orpheus_finglish``      S1 -- LoRA, Finglish input (the proposed model)
``orpheus_base``               S2 -- no LoRA, same prompt format
``ours_orpheus_persian_script``S3 -- LoRA, raw Persian script input
"""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import torch

from base import SynthesisResult, TTSAdapter

# --- token protocol (notebook cells 4, 10, 12) -------------------------------
START_OF_HUMAN = 128259
END_OF_TEXT = 128009
END_OF_HUMAN = 128260
START_OF_SPEECH = 128257
END_OF_SPEECH = 128258
PAD_TOKEN = 128263
AUDIO_BASE = 128266
CODEBOOK_SIZE = 4096
SNAC_SAMPLE_RATE = 24000
#: One 7-token group == one coarse SNAC frame == 2048 samples at 24 kHz.
SAMPLES_PER_GROUP = 2048


def _to_layers(g: list[int]) -> tuple[list[int], list[int], list[int]]:
    """De-interleave one 7-token group into SNAC's three codebook layers.

    Slot offsets are ``i * 4096``; the layer assignment is the notebook's
    (L1: slot0; L2: slots 1,4; L3: slots 2,3,5,6).
    """
    return (
        [g[0]],
        [g[1] - 4096, g[4] - 4 * 4096],
        [g[2] - 2 * 4096, g[3] - 3 * 4096, g[5] - 5 * 4096, g[6] - 6 * 4096],
    )


class OrpheusAdapter(TTSAdapter):
    """Shared implementation for S1/S2/S3."""

    native_sample_rate = SNAC_SAMPLE_RATE

    def __init__(
        self,
        model_id: str,
        base_model: str = "unsloth/orpheus-3b-0.1-ft",
        lora_path: str | None = None,
        snac_model: str = "hubertsiuzdak/snac_24khz",
        voice_tag: str = "female1",
        device: str = "cuda",
        dtype: str = "bfloat16",
        snac_device: str = "cpu",
        text_transform: Callable[[str], str] | None = None,
        max_new_tokens: int = 1200,
        temperature: float = 0.6,
        top_p: float = 0.95,
        repetition_penalty: float = 1.1,
        seed: int = 3407,
    ) -> None:
        self.model_id = model_id
        self.base_model = base_model
        self.lora_path = lora_path
        self.snac_model_name = snac_model
        self.voice_tag = voice_tag
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.snac_device = snac_device
        #: Maps the shared Persian sentence to this system's actual input.
        self.text_transform = text_transform or (lambda s: s)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.seed = seed
        self._model = None
        self._tokenizer = None
        self._snac = None
        self.load_time_seconds = float("nan")

    # -- lifecycle ------------------------------------------------------------
    def load(self) -> None:
        from peft import PeftModel
        from snac import SNAC
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.perf_counter()
        # The adapter repo carries the resized tokenizer (base vocab + audio
        # tokens); prefer it so vocab size matches the LoRA exactly.
        tok_src = self.lora_path or self.base_model
        self._tokenizer = AutoTokenizer.from_pretrained(tok_src)
        model = AutoModelForCausalLM.from_pretrained(
            self.base_model, torch_dtype=self.dtype, device_map=self.device
        )
        if len(self._tokenizer) > model.get_input_embeddings().weight.shape[0]:
            model.resize_token_embeddings(len(self._tokenizer))
        if self.lora_path:
            model = PeftModel.from_pretrained(model, self.lora_path)
        self._model = model.eval()
        self._snac = SNAC.from_pretrained(self.snac_model_name).to(self.snac_device).eval()
        self.load_time_seconds = time.perf_counter() - t0

    def unload(self) -> None:
        self._model = self._snac = self._tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -- synthesis ------------------------------------------------------------
    def _build_prompt(self, text: str) -> torch.Tensor:
        ids = self._tokenizer(f"{self.voice_tag}: {text}", return_tensors="pt").input_ids
        return torch.cat(
            [
                torch.tensor([[START_OF_HUMAN]], dtype=torch.long),
                ids,
                torch.tensor([[END_OF_TEXT, END_OF_HUMAN]], dtype=torch.long),
            ],
            dim=1,
        )

    def _decode_snac(self, generated: torch.Tensor) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Crop to the speech span, de-interleave, and decode to a waveform."""
        row = generated[0].detach().cpu()
        hits = (row == START_OF_SPEECH).nonzero()
        # Generation continues after the prompt, so take the LAST marker.
        row = row[int(hits[-1].item()) + 1:] if hits.numel() else row
        row = row[row != END_OF_SPEECH]
        row = row[row >= AUDIO_BASE] - AUDIO_BASE
        n_groups_raw = row.numel() // 7
        row = row[: n_groups_raw * 7]
        if n_groups_raw == 0:
            return None, {"n_groups": 0, "invalid_groups": 0}

        l1: list[int] = []
        l2: list[int] = []
        l3: list[int] = []
        invalid = 0
        for i in range(n_groups_raw):
            g = row[i * 7:(i + 1) * 7].tolist()
            a, b, c = _to_layers(g)
            # A group with an out-of-range index is a codec failure; drop it and
            # count it rather than clamping, so the rate is measurable (§13).
            if all(0 <= v < CODEBOOK_SIZE for v in (*a, *b, *c)):
                l1 += a
                l2 += b
                l3 += c
            else:
                invalid += 1

        meta = {"n_groups": len(l1), "invalid_groups": invalid, "n_groups_raw": n_groups_raw}
        if not l1:
            return None, meta

        dev = self.snac_device
        codes = [
            torch.tensor(l1, dtype=torch.long, device=dev).unsqueeze(0),
            torch.tensor(l2, dtype=torch.long, device=dev).unsqueeze(0),
            torch.tensor(l3, dtype=torch.long, device=dev).unsqueeze(0),
        ]
        with torch.inference_mode():
            wav = self._snac.decode(codes)
        return wav.squeeze().float().cpu().numpy(), meta

    def synthesize(self, sample_id: str, persian_text: str, **kwargs: Any) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError(f"{self.model_id}: load() must be called before synthesize()")

        model_input = self.text_transform(persian_text)
        result = SynthesisResult(
            sample_id=sample_id, model_id=self.model_id, actual_model_input=model_input
        )
        if not model_input.strip():
            result.success = False
            result.failure_type = "empty_input"
            result.error_message = "text_transform produced an empty string"
            return result

        # Per-sample deterministic seed: reproducible yet not identical across
        # sentences (spec §7.1, §21).
        torch.manual_seed(self.seed + (hash(sample_id) % 100_000))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        try:
            ids = self._build_prompt(model_input).to(self._model.device)
            attn = torch.ones_like(ids)
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = self._model.generate(
                    input_ids=ids,
                    attention_mask=attn,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=True,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    repetition_penalty=self.repetition_penalty,
                    num_return_sequences=1,
                    eos_token_id=END_OF_SPEECH,
                    pad_token_id=PAD_TOKEN,
                    use_cache=True,
                )
            gen_time = time.perf_counter() - t0
            audio, meta = self._decode_snac(out)

            result.generation_time_seconds = gen_time
            n_new = int(out.shape[1] - ids.shape[1])
            meta["n_new_tokens"] = n_new
            # The model was trained on utterances up to 29.8 s but can only emit
            # max_new_tokens/7 groups; flag the ceiling so truncation is not
            # misread as a modelling failure (inspection finding F4).
            meta["hit_token_cap"] = n_new >= self.max_new_tokens
            result.metadata = meta
            if torch.cuda.is_available():
                result.peak_gpu_memory_mb = torch.cuda.max_memory_allocated() / 1e6

            if audio is None or audio.size == 0:
                result.success = False
                result.failure_type = "no_audio_tokens"
                result.error_message = f"decoded 0 usable SNAC groups (meta={meta})"
                return result

            result.audio = audio.astype(np.float32)
            result.sample_rate = SNAC_SAMPLE_RATE
            return result

        except torch.cuda.OutOfMemoryError as exc:  # explicit, not swallowed
            torch.cuda.empty_cache()
            result.success = False
            result.failure_type = "cuda_oom"
            result.error_message = str(exc)
            return result
        except Exception as exc:
            result.success = False
            result.failure_type = type(exc).__name__
            result.error_message = str(exc)
            return result

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            "base_model": self.base_model,
            "lora_path": self.lora_path,
            "snac_model": self.snac_model_name,
            "voice_tag": self.voice_tag,
            "dtype": str(self.dtype),
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "repetition_penalty": self.repetition_penalty,
            "seed": self.seed,
            "load_time_seconds": self.load_time_seconds,
            "max_generatable_seconds": self.max_new_tokens // 7 * SAMPLES_PER_GROUP / SNAC_SAMPLE_RATE,
        }
