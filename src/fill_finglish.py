"""Populate ``finglish_text`` in the evaluation manifests (spec §18.2/§18.5).

Few-shot anchors are drawn from the *training* set so that the transliteration
style matches what the model was trained on. Anchors are taken only from clean
rows (no Persian-script contamination -- inspection finding F6).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transliterate import build_policy, transliterate_rule  # noqa: E402

PERSIAN = re.compile(r"[؀-ۿ]")


def load_anchors(cache_dir: str, n: int = 12) -> list[tuple[str, str]]:
    """Recover (Persian, training-Finglish) pairs to anchor the LLM's style."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, snapshot_download
    from tokenizers import Tokenizer

    gem = Tokenizer.from_file(
        hf_hub_download("unsloth/gemma-3-1b-it", "tokenizer.json", cache_dir=cache_dir))
    orph = Tokenizer.from_file(hf_hub_download(
        "David-ger/Orpheus-llama3b-fa-finetuned-gpt5-mini-4865",
        "tokenizer.json", cache_dir=cache_dir))
    full = snapshot_download("David-ger/tts-orpheus-persian",
                             repo_type="dataset", cache_dir=cache_dir)
    tr = snapshot_download("David-ger/Persian-tts-finglish-orpheus",
                           repo_type="dataset", cache_dir=cache_dir)
    fb = pq.read_table(sorted(glob.glob(f"{full}/data/*.parquet"))[0]).column("input_ids").to_pylist()
    ta = pq.read_table(sorted(glob.glob(f"{tr}/data/*.parquet"))[0]).column("input_ids").to_pylist()

    def text_of(ids, tok, upto=128009):
        a = np.asarray(ids)
        s = np.where(a == 128259)[0]
        e = np.where(a == upto)[0]
        if not len(s) or not len(e):
            return ""
        return tok.decode([int(x) for x in a[int(s[0]) + 1:int(e[0])] if x < 128000]).strip()

    out: list[tuple[str, str]] = []
    for i in range(len(ta)):
        fi = text_of(ta[i], orph).split(":", 1)[-1].strip()
        if PERSIAN.search(fi) or not (40 < len(fi) < 110):
            continue
        fa = text_of(fb[i], gem)
        if 40 < len(fa) < 110:
            out.append((fa, fi))
        if len(out) >= n:
            break
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--policy", default="llm", choices=["llm", "lexicon", "rule"])
    ap.add_argument("--model", default="gpt-4.1-mini")
    ap.add_argument("--cache-dir", default=".cache")
    ap.add_argument("--lexicon-path", default=".cache/lexicon.json")
    ap.add_argument("--column", default="finglish_text")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
    texts = [r["persian_text"] for r in rows]
    print(f"{args.manifest}: {len(rows)} rows, policy={args.policy}", flush=True)

    kw: dict = {"lexicon_path": args.lexicon_path, "model": args.model,
                "cache_path": f"{args.cache_dir}/translit_{args.policy}.json"}
    if args.policy == "llm":
        kw["few_shot"] = load_anchors(args.cache_dir)
        print(f"  few-shot anchors: {len(kw['few_shot'])}", flush=True)

    policy = build_policy(args.policy, **kw)
    fings = policy(texts)
    for r, f in zip(rows, fings):
        r[args.column] = f

    # Repair pass: the LLM occasionally leaves a Persian word untransliterated
    # (e.g. موتولد). Retry those rows one at a time -- a singleton batch removes
    # the list-alignment pressure that causes the slip. Anything still leaking
    # falls back to the deterministic rule map rather than shipping mixed script.
    if args.policy == "llm":
        for attempt in range(2):
            bad = [r for r in rows
                   if PERSIAN.search(r[args.column]) or not r[args.column].strip()]
            if not bad:
                break
            print(f"  repair pass {attempt + 1}: {len(bad)} row(s) with residual "
                  f"Persian/empty", flush=True)
            for r in bad:
                policy.cache.pop(r["persian_text"], None)
                try:
                    r[args.column] = policy([r["persian_text"]], verbose=False)[0]
                except Exception as exc:
                    print(f"    {r['sample_id']}: retry failed ({exc})")
        for r in rows:
            if PERSIAN.search(r[args.column]):
                fixed = " ".join(
                    transliterate_rule(w) if PERSIAN.search(w) else w
                    for w in r[args.column].split())
                print(f"  rule-fallback applied to {r['sample_id']}: "
                      f"{r[args.column][:50]} -> {fixed[:50]}")
                r[args.column] = fixed

    fields = list(rows[0])
    with open(args.manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    empty = sum(1 for r in rows if not r[args.column].strip())
    leaked = sum(1 for r in rows if PERSIAN.search(r[args.column]))
    print(f"  filled {len(rows)}  empty={empty}  persian_leaked={leaked}")
    for r in rows[:3]:
        print(f"   FA: {r['persian_text'][:70]}")
        print(f"   FI: {r[args.column][:70]}")
    return 1 if empty or leaked else 0


if __name__ == "__main__":
    raise SystemExit(main())
