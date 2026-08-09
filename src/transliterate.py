"""Persian -> Finglish transliteration, with three policies (spec §17.E).

The proposed model consumes Finglish, so the transliteration policy is part of
the system under test. Evaluating S1 with a transliteration unlike the one it
was trained on measures a distribution mismatch rather than model quality, so
the policies are made explicit and comparable:

``llm``
    Few-shot prompted LLM, anchored on real (Persian, Finglish) pairs recovered
    from the training set. This is the *training-matched* policy.

    **Deviation on record:** the released model was trained with ``gpt-5-mini``
    (hence the checkpoint name). That model is not offered by the configured
    endpoint. ``gpt-4.1-mini`` was selected by measuring reproduction of the
    actual training transliteration on held-out training sentences:

        gpt-4.1-mini  + few-shot : CER 0.084   <- selected
        gpt-4.1       + few-shot : CER 0.094
        gpt-5.4-mini  + few-shot : CER 0.108
        gpt-4.1-mini  zero-shot  : CER 0.104
        gpt-5.4-nano  zero-shot  : CER 0.265

    The residual is comparable to the training data's own internal
    inconsistency (``een``/``in``, ``chaapkhane``/``chaapkhaaneh``).

``lexicon``
    Offline. Word-level dictionary mined from word-count-aligned training pairs,
    with ``rule`` as the fallback for out-of-vocabulary words. No API needed.

``rule``
    Verbatim reimplementation of ``persian_to_finglish`` from
    ``dataset_finglish_generator.ipynb``. Deliberately lossy -- it drops every
    short vowel -- and exists as the Ablation E floor, not as a usable policy.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Callable, Iterable, Sequence

# --- policy 3: the repository's own rule-based map --------------------------
# Copied verbatim from dataset_finglish_generator.ipynb so Ablation E compares
# against what the project actually shipped.
_REPO_MAP: dict[str, str] = {
    'ا': 'a', 'آ': 'aa', 'ب': 'b', 'پ': 'p', 'ت': 't', 'ث': 's', 'ج': 'j',
    'چ': 'ch', 'ح': 'h', 'خ': 'kh', 'د': 'd', 'ذ': 'z', 'ر': 'r', 'ز': 'z',
    'ژ': 'zh', 'س': 's', 'ش': 'sh', 'ص': 's', 'ض': 'z', 'ط': 't', 'ظ': 'z',
    'ع': 'a', 'غ': 'gh', 'ف': 'f', 'ق': 'gh', 'ک': 'k', 'گ': 'g', 'ل': 'l',
    'م': 'm', 'ن': 'n', 'و': 'v', 'ه': 'h', 'ی': 'i', 'ء': '', ' ': ' ',
    'ً': '', 'ٌ': '', 'ٍ': '', 'َ': 'a', 'ُ': 'o', 'ِ': 'e', 'ّ': '', 'ٔ': '',
}


def transliterate_rule(text: str) -> str:
    """The repository's original character map. Lossy: no short vowels."""
    return "".join(_REPO_MAP.get(ch, ch) for ch in text)


class LexiconTransliterator:
    """Word-level lookup mined from aligned training pairs, rule fallback."""

    def __init__(self, lexicon: dict[str, str]) -> None:
        self.lexicon = lexicon

    @classmethod
    def from_json(cls, path: str | Path) -> "LexiconTransliterator":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def __call__(self, text: str) -> str:
        out = []
        for w in text.split():
            core = w.strip(".,!?؟،؛:()»«\"'")
            out.append(self.lexicon.get(core) or transliterate_rule(core))
        return " ".join(out)

    def coverage(self, text: str) -> float:
        ws = [w.strip(".,!?؟،؛:()»«\"'") for w in text.split()]
        return sum(w in self.lexicon for w in ws) / max(len(ws), 1)


# --- policy 1: few-shot LLM --------------------------------------------------
_INSTRUCTION = """Convert Persian sentences into Finglish (Romanized Persian).
Output exactly the same number of items, in the same order, as JSON.
Make sure to distinguish between short and long vowels.
Follow the romanization convention of these examples EXACTLY -- note how long
vowels are doubled (aa, oo), ezafe is written -e or -ye, and ain/hamza is '.

Input:
sentences = [
{ex_in}
]

Output:
{{ "sentences" : [
{ex_out}
]}}

Now convert the following sentences using the same convention:"""


class LlmTransliterator:
    """Batched, cached, resumable LLM transliteration."""

    def __init__(
        self,
        few_shot: Sequence[tuple[str, str]],
        model: str = "gpt-4.1-mini",
        batch_size: int = 20,
        cache_path: str | Path = ".cache/translit_cache.json",
        max_retries: int = 3,
    ) -> None:
        if not few_shot:
            raise ValueError("few-shot anchors are required for training-matched style")
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, str] = (
            json.loads(self.cache_path.read_text(encoding="utf-8"))
            if self.cache_path.exists() else {}
        )
        self.system = _INSTRUCTION.format(
            ex_in="\n".join(f'    "{fa}"' for fa, _ in few_shot),
            ex_out=",\n".join(f'    "{fi}"' for _, fi in few_shot),
        )
        from openai import OpenAI

        base = os.environ.get("OPENAI_BASE_URL")
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError(
                "OPENAI_API_KEY is unset. Export it (and OPENAI_BASE_URL) or use "
                "--policy lexicon for the offline path."
            )
        self.client = OpenAI(api_key=key, base_url=base)

    def _flush(self) -> None:
        self.cache_path.write_text(
            json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")

    def _call(self, batch: list[str]) -> list[str]:
        import json_repair

        prompt = "sentences = [\n" + "\n".join(f'    "{s}"' for s in batch) + "\n] Output:"
        last: Exception | None = None
        for _ in range(self.max_retries):
            try:
                r = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.system},
                        {"role": "user", "content": prompt},
                    ],
                    max_completion_tokens=10000,
                )
                obj = json_repair.repair_json(
                    r.choices[0].message.content, ensure_ascii=False, return_objects=True)
                out = obj["sentences"] if isinstance(obj, dict) else obj
                if not isinstance(out, list) or len(out) != len(batch):
                    raise ValueError(
                        f"expected {len(batch)} items, got "
                        f"{len(out) if isinstance(out, list) else type(out)}")
                return [str(x) for x in out]
            except Exception as exc:  # recorded, then retried a bounded number of times
                last = exc
        raise RuntimeError(f"transliteration failed after {self.max_retries} tries: {last}")

    def __call__(self, texts: Iterable[str], verbose: bool = True) -> list[str]:
        texts = list(texts)
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        for i in range(0, len(todo), self.batch_size):
            batch = todo[i:i + self.batch_size]
            for src, dst in zip(batch, self._call(batch)):
                self.cache[src] = dst
            self._flush()
            if verbose:
                print(f"  transliterated {min(i+self.batch_size, len(todo))}/{len(todo)}",
                      flush=True)
        return [self.cache[t] for t in texts]


def build_policy(name: str, **kw) -> Callable[[Iterable[str]], list[str]]:
    """Return a callable mapping a list of Persian strings to Finglish."""
    if name == "rule":
        return lambda xs: [transliterate_rule(x) for x in xs]
    if name == "lexicon":
        lex = LexiconTransliterator.from_json(kw["lexicon_path"])
        return lambda xs: [lex(x) for x in xs]
    if name == "llm":
        return LlmTransliterator(
            few_shot=kw["few_shot"], model=kw.get("model", "gpt-4.1-mini"),
            cache_path=kw.get("cache_path", ".cache/translit_cache.json"))
    raise ValueError(f"unknown transliteration policy: {name!r}")
