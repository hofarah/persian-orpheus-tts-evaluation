"""Freeze and checksum the evaluation manifests before any Qwen generation.

The 61-sample drift incident happened because Qwen-side work could otherwise
read a manifest that changed after another system had already generated from it.
Freezing pins the exact bytes every system must consume, and records a checksum
so a later mismatch is detectable rather than silent.

Run this **after** the Orpheus 61-sample repair has completed, so the frozen
copy already contains the repaired Finglish.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while blk := f.read(1 << 20):
            h.update(blk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/evaluation.yaml")
    ap.add_argument("--frozen-dir", default="data/frozen_v1")
    ap.add_argument("--out", default="results/frozen_eval_manifests.json")
    ap.add_argument("--force", action="store_true",
                    help="re-freeze even if a frozen copy already exists")
    args = ap.parse_args()

    import yaml

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    frozen_dir = Path(args.frozen_dir)
    frozen_dir.mkdir(parents=True, exist_ok=True)

    record: dict[str, Any] = {
        "frozen_at_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "purpose": "pin the exact manifest bytes every system generates from; "
                   "prevents a repeat of the 61-sample drift",
        "datasets": {},
    }

    for ds, dcfg in cfg["datasets"].items():
        src = Path(dcfg["manifest"])
        if not src.exists():
            continue
        dst = frozen_dir / src.name
        if dst.exists() and not args.force:
            print(f"[keep] {ds}: already frozen ({dst})")
        else:
            shutil.copyfile(src, dst)
            print(f"[freeze] {ds}: {src} -> {dst}")

        rows = list(csv.DictReader(dst.open(encoding="utf-8")))
        ids = [r["sample_id"] for r in rows]
        n_dupe = len(ids) - len(set(ids))
        n_fing = sum(1 for r in rows if r.get("finglish_text", "").strip())
        record["datasets"][ds] = {
            "source_path": str(src),
            "frozen_path": str(dst),
            "sha256": sha256_file(dst),
            "live_sha256": sha256_file(src),
            "matches_live": sha256_file(dst) == sha256_file(src),
            "n_rows": len(rows),
            "n_duplicate_sample_ids": n_dupe,
            "n_with_finglish": n_fing,
        }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=2, ensure_ascii=False))
    print("\n" + json.dumps(record, indent=2, ensure_ascii=False))

    bad = [d for d, v in record["datasets"].items() if not v["matches_live"]]
    if bad:
        print(f"\n[WARN] frozen copy differs from live manifest for: {bad}")
        print("       Frozen bytes govern. Investigate before generating.")
    dupes = [d for d, v in record["datasets"].items() if v["n_duplicate_sample_ids"]]
    if dupes:
        print(f"[FAIL] duplicate sample_ids in: {dupes}")
        return 1
    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
