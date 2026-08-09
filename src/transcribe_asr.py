"""ASR-based intelligibility evaluation (spec §8) and language ID (spec §9).

Two things this module is careful about:

1. **The ASR floor.** CER/WER measure the *pair* (TTS system, ASR system). The
   same pipeline is therefore run over the ``REFERENCE_codec`` recordings so
   that the evaluator's own error rate on this material is known. A synthesizer
   must not be charged for errors the ASR itself makes (spec §28.1/§28.2).
   Those references are SNAC reconstructions of held-out audio, not original
   natural speech, so the floor is a codec floor.
2. **Language forcing.** Persian is forced for the primary transcription (so
   CER is comparable across systems), but a second pass with automatic language
   detection records what the audio actually sounds like. For an English base
   model adapted to Persian, that distinction is a result, not a detail
   (spec §8, §9).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from normalize_persian import (
    NORMALIZATION_VERSION,
    normalize_for_cer,
    normalize_for_wer,
)


@dataclass(slots=True)
class AsrResult:
    """One utterance transcribed by one ASR system."""

    sample_id: str
    audio_path: str
    asr_model: str
    transcript_raw: str = ""
    transcript_normalized: str = ""
    cer_strict: float = float("nan")
    cer_relaxed: float = float("nan")
    wer_strict: float = float("nan")
    wer_relaxed: float = float("nan")
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    ref_words: int = 0
    ref_chars: int = 0
    is_empty: bool = False
    predicted_language: str | None = None
    language_confidence: float = float("nan")
    top_k_languages: list[tuple[str, float]] = field(default_factory=list)
    persian_ranked_first: bool | None = None
    error: str | None = None


def _edit_counts(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Levenshtein backtrace giving (substitutions, deletions, insertions)."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + cost)
    i, j, sub, dele, ins = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] != hyp[j - 1]:
                sub += 1
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            dele += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return sub, dele, ins


def _rate(ref: list[str], hyp: list[str]) -> float:
    """Error rate over ``ref`` units. Empty reference yields NaN, not 0."""
    if not ref:
        return float("nan")
    s, d, i = _edit_counts(ref, hyp)
    return (s + d + i) / len(ref)


def score_pair(reference_text: str, hypothesis_text: str) -> dict[str, Any]:
    """CER/WER under both normalization modes, plus edit counts (spec §8)."""
    out: dict[str, Any] = {}
    for mode in ("strict", "relaxed"):
        r_c = list(normalize_for_cer(reference_text, mode))
        h_c = list(normalize_for_cer(hypothesis_text, mode))
        out[f"cer_{mode}"] = _rate(r_c, h_c)
        r_w = normalize_for_wer(reference_text, mode).split()
        h_w = normalize_for_wer(hypothesis_text, mode).split()
        out[f"wer_{mode}"] = _rate(r_w, h_w)
        if mode == "strict":
            s, d, i = _edit_counts(r_w, h_w)
            out.update(
                substitutions=s, deletions=d, insertions=i,
                ref_words=len(r_w), ref_chars=len(r_c),
            )
    return out


class WhisperAsr:
    """Whisper transcription with Persian forcing plus a language-ID pass."""

    def __init__(
        self,
        model_name: str = "openai/whisper-large-v3",
        device: str = "cuda",
        dtype: str = "float16",
        language: str | None = "fa",
        num_beams: int = 5,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.dtype_name = dtype
        self.language = language
        self.num_beams = num_beams
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = None
        self._processor = None

    def load(self) -> None:
        import torch
        from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

        self._processor = AutoProcessor.from_pretrained(self.model_name)
        self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_name, torch_dtype=getattr(torch, self.dtype_name)
        ).to(self.device).eval()

    def describe(self) -> dict[str, Any]:
        """Recorded verbatim into results for reproducibility (spec §8, §21)."""
        return {
            "asr_model": self.model_name,
            "device": self.device,
            "precision": self.dtype_name,
            "language_forced": self.language,
            "num_beams": self.num_beams,
            "normalization_version": NORMALIZATION_VERSION,
        }

    def _cache_path(self, audio_path: Path) -> Path | None:
        if not self.cache_dir:
            return None
        key = hashlib.md5(
            f"{audio_path.resolve()}|{self.model_name}|{self.language}|{self.num_beams}".encode()
        ).hexdigest()
        return self.cache_dir / f"{key}.json"

    def detect_language(self, audio: np.ndarray, sr: int, top_k: int = 5) -> list[tuple[str, float]]:
        """Whisper's own language posterior over the first 30 s (spec §9)."""
        import torch

        feats = self._processor(
            audio, sampling_rate=sr, return_tensors="pt"
        ).input_features.to(self.device, dtype=getattr(torch, self.dtype_name))
        with torch.inference_mode():
            enc = self._model.model.encoder(feats)
            sot = torch.tensor(
                [[self._processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")]],
                device=self.device,
            )
            logits = self._model(
                encoder_outputs=enc, decoder_input_ids=sot
            ).logits[0, -1]
        tok = self._processor.tokenizer
        lang_ids = {
            t: tok.convert_tokens_to_ids(t)
            for t in tok.additional_special_tokens
            if len(t) == 6 and t.startswith("<|") and t.endswith("|>")
        }
        ids = list(lang_ids.values())
        probs = torch.softmax(logits[ids].float(), dim=-1).cpu().numpy()
        names = [t.strip("<|>") for t in lang_ids]
        order = np.argsort(-probs)[:top_k]
        return [(names[i], float(probs[i])) for i in order]

    def transcribe(
        self,
        audio: np.ndarray,
        sr: int,
        *,
        with_language_id: bool = True,
    ) -> tuple[str, list[tuple[str, float]]]:
        import torch

        feats = self._processor(
            audio, sampling_rate=sr, return_tensors="pt"
        ).input_features.to(self.device, dtype=getattr(torch, self.dtype_name))
        kwargs: dict[str, Any] = {"num_beams": self.num_beams, "max_new_tokens": 440}
        if self.language:
            kwargs["language"] = self.language
            kwargs["task"] = "transcribe"
        with torch.inference_mode():
            ids = self._model.generate(feats, **kwargs)
        text = self._processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        langs = self.detect_language(audio, sr) if with_language_id else []
        return text, langs

    def run_file(
        self, sample_id: str, audio_path: str | Path, reference_text: str
    ) -> AsrResult:
        """Transcribe one file and score it. Caches on disk (spec §27)."""
        import soundfile as sf
        import librosa

        audio_path = Path(audio_path)
        res = AsrResult(sample_id=sample_id, audio_path=str(audio_path),
                        asr_model=self.model_name)
        cp = self._cache_path(audio_path)
        if cp and cp.exists():
            cached = json.loads(cp.read_text())
            cached["top_k_languages"] = [tuple(x) for x in cached.get("top_k_languages", [])]
            return AsrResult(**cached)

        try:
            audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != 16000:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            text, langs = self.transcribe(audio, 16000)
            res.transcript_raw = text
            res.transcript_normalized = normalize_for_wer(text, "strict")
            res.is_empty = not text.strip()
            res.top_k_languages = langs
            if langs:
                res.predicted_language = langs[0][0]
                res.persian_ranked_first = langs[0][0] == "fa"
                res.language_confidence = next(
                    (p for lang, p in langs if lang == "fa"), 0.0
                )
            for k, v in score_pair(reference_text, text).items():
                setattr(res, k, v)
        except Exception as exc:
            res.error = f"{type(exc).__name__}: {exc}"

        if cp:
            cp.write_text(json.dumps(asdict(res), ensure_ascii=False))
        return res
