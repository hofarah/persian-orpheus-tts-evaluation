"""Strict input audit: verify every system received the input it should have.

Checks, per system, that ``actual_model_input`` is byte-identical to the
manifest field that system is contracted to consume:

    ours_orpheus_finglish        -> finglish_text
    orpheus_base                 -> finglish_text   (same string as S1, so the
                                    LoRA is the only difference in that contrast)
    ours_orpheus_persian_script  -> persian_text    (ablation only)
    mms_tts_fas                  -> persian_text

and that no Persian/Arabic codepoint reaches a Finglish-consuming system. A
single contaminated input would invalidate the RQ4/RQ5 contrasts, so this exits
non-zero on any violation and writes the affected sample ids for targeted
regeneration.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PERSIAN_ARABIC = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")

#: The contract. Key = model id, value = manifest column it must receive.
EXPECTED_SOURCE: dict[str, str] = {
    "ours_orpheus_finglish": "finglish_text",
    "orpheus_base": "finglish_text",
    "ours_orpheus_persian_script": "persian_text",
    "mms_tts_fas": "persian_text",
    # Qwen consumes the SAME Finglish string as ours_orpheus_finglish, so the
    # architecture and training method are the only differences between them.
    "ours_qwen3_tts_1.7b": "finglish_text",
}
FINGLISH_SYSTEMS = [m for m, f in EXPECTED_SOURCE.items() if f == "finglish_text"]

#: Excluded from the primary system-vs-MMS comparison; ablation reporting only.
ABLATION_ONLY = {"ours_orpheus_persian_script"}


def load_manifests(cfg: dict) -> dict[str, dict[str, dict]]:
    """dataset -> sample_id -> manifest row."""
    out: dict[str, dict[str, dict]] = {}
    for ds, dcfg in cfg["datasets"].items():
        p = Path(dcfg["manifest"])
        if not p.exists():
            continue
        out[ds] = {r["sample_id"]: r for r in csv.DictReader(p.open(encoding="utf-8"))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/evaluation.yaml")
    ap.add_argument("--per-sample", default="results/per_sample_results.csv")
    ap.add_argument("--records", default="results/generation_records.jsonl")
    ap.add_argument("--out", default="results/input_audit.json")
    ap.add_argument("--bad-ids-out", default="results/contaminated_samples.json")
    ap.add_argument("--examples", type=int, default=5)
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()

    import yaml

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    manifests = load_manifests(cfg)
    rng = random.Random(args.seed)

    # Audit the generation records (authoritative: what was actually sent to the
    # model), falling back to per_sample_results.csv if records are absent.
    rows: list[dict[str, Any]] = []
    src_name = args.records
    if Path(args.records).exists():
        seen: dict[tuple, dict] = {}
        for line in Path(args.records).open(encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            seen[(r["model"], r["dataset"], r["sample_id"])] = r
        rows = list(seen.values())
    elif Path(args.per_sample).exists():
        src_name = args.per_sample
        rows = list(csv.DictReader(open(args.per_sample, encoding="utf-8")))
    else:
        print("[FATAL] no generation records or per-sample results found")
        return 2
    rows = [r for r in rows if r.get("model") in EXPECTED_SOURCE]
    print(f"auditing {len(rows)} generated samples from {src_name}\n")

    report: dict[str, Any] = {"source": src_name, "contract": EXPECTED_SOURCE,
                              "systems": {}}
    contaminated: dict[str, list[str]] = defaultdict(list)
    mismatched: dict[str, list[str]] = defaultdict(list)
    total_violations = 0

    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)

    for model in sorted(by_model):
        field = EXPECTED_SOURCE[model]
        entry: dict[str, Any] = {
            "expected_source_field": field,
            "role": "ablation_only" if model in ABLATION_ONLY else "primary",
            "per_dataset": {},
        }
        for ds in sorted({r["dataset"] for r in by_model[model]}):
            sub = [r for r in by_model[model] if r["dataset"] == ds]
            n_persian = 0
            n_mismatch = 0
            n_empty = 0
            for r in sub:
                got = (r.get("actual_model_input") or "")
                want = (manifests.get(ds, {}).get(r["sample_id"], {})
                        .get(field, "") or "").strip()
                if not got.strip():
                    n_empty += 1
                if want and got.strip() != want:
                    n_mismatch += 1
                    mismatched[model].append(f"{ds}/{r['sample_id']}")
                if field == "finglish_text" and PERSIAN_ARABIC.search(got):
                    n_persian += 1
                    contaminated[model].append(f"{ds}/{r['sample_id']}")
            entry["per_dataset"][ds] = {
                "n": len(sub),
                "n_persian_chars_in_input": n_persian,
                "n_mismatched_vs_manifest": n_mismatch,
                "n_empty_input": n_empty,
            }
            total_violations += n_persian + n_mismatch
        report["systems"][model] = entry

    # --- console report ------------------------------------------------------
    print("=" * 78)
    print("CONTRACT CHECK  (actual_model_input == manifest field, byte-identical)")
    print("=" * 78)
    for model in sorted(report["systems"]):
        e = report["systems"][model]
        print(f"\n{model}   <- {e['expected_source_field']}   [{e['role']}]")
        for ds, d in e["per_dataset"].items():
            flag = "OK " if (d["n_persian_chars_in_input"] == 0
                             and d["n_mismatched_vs_manifest"] == 0) else "FAIL"
            print(f"  [{flag}] {ds:10s} n={d['n']:4d}  "
                  f"persian_chars={d['n_persian_chars_in_input']:4d}  "
                  f"mismatch={d['n_mismatched_vs_manifest']:4d}  "
                  f"empty={d['n_empty_input']:3d}")

    print("\n" + "=" * 78)
    print(f"PERSIAN-SCRIPT CONTAMINATION IN FINGLISH SYSTEMS (expected: 0)")
    print("=" * 78)
    for model in FINGLISH_SYSTEMS:
        e = report["systems"].get(model)
        if not e:
            print(f"  {model}: no samples yet")
            continue
        tot = sum(d["n_persian_chars_in_input"] for d in e["per_dataset"].values())
        n = sum(d["n"] for d in e["per_dataset"].values())
        print(f"  {model:32s} {tot} / {n}")

    print("\n" + "=" * 78)
    print(f"RANDOM actual_model_input EXAMPLES ({args.examples} per dataset)")
    print("=" * 78)
    examples: dict[str, dict[str, list[str]]] = {}
    for model in FINGLISH_SYSTEMS:
        examples[model] = {}
        for ds in sorted({r["dataset"] for r in by_model.get(model, [])}):
            sub = [r for r in by_model[model] if r["dataset"] == ds]
            picks = rng.sample(sub, min(args.examples, len(sub)))
            print(f"\n--- {model} / {ds} ---")
            texts = []
            for r in picks:
                t = (r.get("actual_model_input") or "")
                has_fa = "  <<< PERSIAN SCRIPT PRESENT" if PERSIAN_ARABIC.search(t) else ""
                print(f"  [{r['sample_id']}] {t[:110]}{has_fa}")
                texts.append(t)
            examples[model][ds] = texts
    report["examples"] = examples

    # --- ablation exclusion note --------------------------------------------
    report["primary_comparison_systems"] = sorted(
        m for m in EXPECTED_SOURCE if m not in ABLATION_ONLY)
    report["excluded_from_primary_comparison"] = sorted(ABLATION_ONLY)
    print("\n" + "=" * 78)
    print("PRIMARY COMPARISON SET")
    print("=" * 78)
    print(f"  included: {report['primary_comparison_systems']}")
    print(f"  ablation-only (excluded): {report['excluded_from_primary_comparison']}")

    report["total_violations"] = total_violations
    report["verdict"] = "PASS" if total_violations == 0 else "FAIL"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))

    bad = {m: sorted(set(v)) for m, v in contaminated.items() if v}
    mis = {m: sorted(set(v)) for m, v in mismatched.items() if v}
    if bad or mis:
        Path(args.bad_ids_out).write_text(json.dumps(
            {"contaminated_persian_in_finglish": bad,
             "mismatched_vs_manifest": mis}, indent=2, ensure_ascii=False))
        print(f"\n  affected sample ids -> {args.bad_ids_out}")

    print(f"\nVERDICT: {report['verdict']}  ({total_violations} violations)")
    print(f"-> {args.out}")
    return 0 if total_violations == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
