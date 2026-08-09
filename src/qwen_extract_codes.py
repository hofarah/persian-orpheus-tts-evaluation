"""Extract Qwen3-TTS 12 Hz audio codes -- minimal adaptation of the official
``finetuning/prepare_data.py`` (commit 022e286b).

Three changes, all forced by our data and hardware; the encoding call itself is
the official ``Qwen3TTSTokenizer.encode`` and is untouched:

1. **Duration-sorted batching.** The official script batches 32 clips in file
   order and pads to the longest. Our corpus spans 0.36-29.9 s, so a batch
   containing one 30 s clip pads 31 others up to 30 s. On a shared 24 GB card
   that OOMs (observed: a single batch tried to allocate 5.43 GiB). Sorting by
   duration makes each batch near-uniform, cutting padding waste dramatically.
   Original order is restored on write.

2. **OOM backoff.** A batch that still OOMs is retried at successively smaller
   sizes down to 1 before being recorded as a failure, so one pathological clip
   cannot abort a 19k-row job.

3. **Resumable, incremental writes.** Output is appended per batch and existing
   ``sample_id`` values are skipped on restart.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in p.open(encoding="utf-8") if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tokenizer_model_path", default="Qwen/Qwen3-TTS-Tokenizer-12Hz")
    ap.add_argument("--input_jsonl", required=True)
    ap.add_argument("--output_jsonl", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    import torch
    from qwen_tts import Qwen3TTSTokenizer
    import soundfile as sf

    inp, outp = Path(args.input_jsonl), Path(args.output_jsonl)
    rows = load_jsonl(inp)
    print(f"{len(rows)} rows from {inp}", flush=True)

    done: set[str] = set()
    if args.resume and outp.exists():
        for line in outp.open(encoding="utf-8"):
            try:
                done.add(json.loads(line)["sample_id"])
            except Exception:
                continue
        print(f"  resume: {len(done)} already encoded", flush=True)
    todo = [r for r in rows if r.get("sample_id") not in done]
    if not todo:
        print("  nothing to do")
        return 0

    # Attach durations so batches can be made near-uniform in length.
    for r in todo:
        try:
            r["_dur"] = sf.info(r["audio"]).duration
        except Exception:
            r["_dur"] = 0.0
    todo.sort(key=lambda r: r["_dur"])

    tok = Qwen3TTSTokenizer.from_pretrained(
        args.tokenizer_model_path, device_map=args.device)
    print("tokenizer loaded", flush=True)

    fout = outp.open("a", encoding="utf-8")
    n_ok = 0
    n_fail = 0
    failures: list[dict[str, str]] = []
    t0 = time.perf_counter()

    def encode_batch(batch: list[dict], bs: int) -> bool:
        """Encode a batch, halving on OOM. Returns True if fully handled."""
        nonlocal n_ok, n_fail
        if not batch:
            return True
        try:
            res = tok.encode([b["audio"] for b in batch])
            for code, b in zip(res.audio_codes, batch):
                rec = {k: v for k, v in b.items() if not k.startswith("_")}
                rec["audio_codes"] = code.cpu().tolist()
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_ok += 1
            fout.flush()
            return True
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 1:
                b = batch[0]
                n_fail += 1
                failures.append({"sample_id": b.get("sample_id", "?"),
                                 "audio": b["audio"], "reason": "OOM at batch size 1",
                                 "duration": str(b.get("_dur"))})
                print(f"    [FAIL] {b.get('sample_id')} OOM even alone "
                      f"({b.get('_dur'):.1f}s)", flush=True)
                return True
            half = max(1, bs // 2)
            print(f"    OOM at bs={bs}, retrying at {half}", flush=True)
            for i in range(0, len(batch), half):
                encode_batch(batch[i:i + half], half)
            return True
        except Exception as exc:
            for b in batch:
                n_fail += 1
                failures.append({"sample_id": b.get("sample_id", "?"),
                                 "audio": b["audio"],
                                 "reason": f"{type(exc).__name__}: {exc}"[:150]})
            return True

    bs = args.batch_size
    for i in range(0, len(todo), bs):
        encode_batch(todo[i:i + bs], bs)
        n = n_ok + n_fail
        if n and (i // bs) % 25 == 0:
            el = time.perf_counter() - t0
            rate = n / el
            print(f"  {n}/{len(todo)}  ok={n_ok} fail={n_fail}  "
                  f"{rate*60:.0f}/min  eta={(len(todo)-n)/rate/60:.1f}min",
                  flush=True)
    fout.close()

    summary = {"input": str(inp), "output": str(outp),
               "encoded": n_ok, "failed": n_fail,
               "batch_size": args.batch_size,
               "tokenizer": args.tokenizer_model_path,
               "failures": failures[:100]}
    Path(str(outp) + ".summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nencoded={n_ok} failed={n_fail} -> {outp}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
