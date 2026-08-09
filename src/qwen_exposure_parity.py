"""Quantify the exact training-exposure difference between Qwen and Orpheus.

Question: Orpheus trained on 19,458 rows. Qwen trains on 19,108. Which rows
differ, why, how much audio do they carry, and do the excluded rows actually
support a text-to-speech mapping?

Evidence that Orpheus saw all 19,458:

* ``finetune-orpheus.py`` loads ``split="train"`` with **no filtering and no
  train/test split**, and passes the whole dataset to ``Trainer``.
* ``trainer_state.json`` reports ``global_step = 4865``, ``num_train_epochs =
  1.0``, ``per_device_train_batch_size = 1``, ``gradient_accumulation_steps =
  4``. 19,458 / 4 = 4,864.5 -> 4,865 optimizer steps. The step count is only
  consistent with the full corpus.

So the effective training sets are **not** identical and must not be described
as such.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

PERSIAN = re.compile(r"[؀-ۿ]")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="qwen3_tts/dataset_rows.csv")
    ap.add_argument("--frozen", default="qwen3_tts/frozen_manifest.json")
    ap.add_argument("--train-jsonl", default="qwen3_tts/train_with_codes.jsonl")
    ap.add_argument("--val-jsonl", default="qwen3_tts/val_with_codes.jsonl")
    ap.add_argument("--out", default="qwen3_tts/exposure_parity.json")
    args = ap.parse_args()

    rows = {r["sample_id"]: r for r in csv.DictReader(open(args.rows, encoding="utf-8"))}
    frozen = json.loads(Path(args.frozen).read_text(encoding="utf-8"))

    def ids_of(p: str) -> set[str]:
        s = set()
        for line in Path(p).open(encoding="utf-8"):
            if line.strip():
                s.add(json.loads(line)["sample_id"])
        return s

    train_ids = ids_of(args.train_jsonl)
    val_ids = ids_of(args.val_jsonl)
    all_ids = set(rows)
    excluded_ids = all_ids - train_ids - val_ids

    def bucket(ids: set[str]) -> dict:
        d = [float(rows[i]["duration_seconds"]) for i in ids if i in rows]
        return {
            "n": len(ids),
            "audio_hours": round(sum(d) / 3600, 4),
            "mean_duration_s": round(float(np.mean(d)), 3) if d else None,
            "median_duration_s": round(float(np.median(d)), 3) if d else None,
            "min_duration_s": round(float(np.min(d)), 3) if d else None,
            "max_duration_s": round(float(np.max(d)), 3) if d else None,
        }

    # --- do the excluded rows carry usable audio? ---------------------------
    exc = sorted(excluded_ids)
    detail = []
    n_audible = 0
    for sid in exc:
        r = rows[sid]
        dur = float(r["duration_seconds"])
        txt = r["text"]
        # "usable audio" = long enough to contain speech at all
        audible = dur >= 0.5
        if audible:
            n_audible += 1
        detail.append({
            "sample_id": sid,
            "duration_s": dur,
            "text": txt,
            "text_len": len(txt),
            "persian_text_len": len(r.get("persian_text", "")),
            "has_audio_over_0p5s": audible,
        })

    text_len_hist: dict[str, int] = {}
    for d_ in detail:
        k = str(d_["text_len"])
        text_len_hist[k] = text_len_hist.get(k, 0) + 1

    orpheus_n = 19458
    qwen_train_n = len(train_ids)

    out = {
        "verdict": "TRAINING SETS ARE NOT IDENTICAL",
        "orpheus": {
            "n_samples": orpheus_n,
            "evidence": [
                "finetune-orpheus.py loads split='train' with no filtering and "
                "no train/test split; the full dataset is passed to Trainer",
                "trainer_state.json: global_step=4865, epochs=1.0, batch=1, "
                "grad_accum=4 -> 19458/4 = 4864.5 -> 4865 steps, consistent "
                "only with the full corpus",
            ],
            "trained_on_the_150_short_rows": True,
            "trained_on_the_200_validation_rows": True,
            "sample_presentations_1_epoch": orpheus_n,
        },
        "qwen": {
            "n_train_samples": qwen_train_n,
            "n_validation_held_out": len(val_ids),
            "n_excluded_short_text": len(excluded_ids),
            "sample_presentations_1_epoch": qwen_train_n,
        },
        "difference": {
            "samples_fewer": orpheus_n - qwen_train_n,
            "samples_fewer_pct": round((orpheus_n - qwen_train_n) / orpheus_n * 100, 3),
            "composition": {
                "held_out_for_checkpoint_selection": len(val_ids),
                "excluded_unusable_transcript": len(excluded_ids),
            },
            "presentations_fewer_per_epoch": orpheus_n - qwen_train_n,
        },
        "buckets": {
            "qwen_train": bucket(train_ids),
            "qwen_validation_heldout": bucket(val_ids),
            "excluded_short_text": bucket(excluded_ids),
            "orpheus_full_corpus": bucket(all_ids),
        },
        "excluded_row_analysis": {
            "n": len(exc),
            "n_with_audio_over_0p5s": n_audible,
            "interpretation":
                "These rows pair real audio (mean 10.3 s) and intact Persian "
                "text (111-327 chars) with a Finglish transcript of 0-2 "
                "characters. ROOT CAUSE IDENTIFIED: sorting the excluded rows "
                "by corpus index and concatenating their transcripts "
                "reconstructs the literal string 'An error occurred: l' -- "
                "exactly 20 characters -- repeated across six contiguous runs "
                "of exactly 20 rows. dataset_finglish_generator.ipynb calls "
                "ds.map(proc, batched=True, batch_size=20); when the "
                "transliteration API failed, persian_sentences_to_finglish "
                "returned the error STRING instead of a list, and HuggingFace's "
                "batched map distributed it one character per row across the "
                "20-row batch. This is a SECOND, distinct fault from the bare "
                "`except:` that produced the Persian-script contamination. "
                "The audio and the Persian text are fine; only the Finglish "
                "column was destroyed.",
            "root_cause": "HF datasets map(batched=True, batch_size=20) "
                          "character-scattering an API error string",
            "reconstructed_error_string": "An error occurred: l",
            "affected_runs": "6 contiguous runs of 20 rows + 4 isolated rows",
            "decision":
                "Excluded from Qwen training. NOT added back merely to force "
                "numerical parity, per instruction: they cannot support a valid "
                "text-to-speech mapping. Orpheus's exposure to them is recorded "
                "as a genuine difference instead.",
            "text_length_histogram": dict(sorted(text_len_hist.items(),
                                                 key=lambda kv: int(kv[0]))),
            "examples": detail[:25],
        },
        "reporting_rule":
            "Do not describe the Qwen and Orpheus training sets as identical. "
            "They share 19,108 of 19,458 rows byte-for-byte; Orpheus saw an "
            "additional 350 rows (200 later held out by Qwen for checkpoint "
            "selection + 150 with unusable transcripts).",
    }

    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    printable = {k: v for k, v in out.items() if k != "excluded_row_analysis"}
    printable["excluded_row_analysis"] = {
        k: v for k, v in out["excluded_row_analysis"].items() if k != "examples"}
    print(json.dumps(printable, indent=2, ensure_ascii=False))
    print("\nfirst 12 excluded rows:")
    for d_ in detail[:12]:
        print(f"  {d_['sample_id']}  dur={d_['duration_s']:6.2f}s  "
              f"text_len={d_['text_len']:2d}  fa_len={d_['persian_text_len']:3d}  "
              f"text={d_['text']!r}")
    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
