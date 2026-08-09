"""Write the selected Qwen checkpoint (path + checksum) into models.yaml.

Requirement: the exact checkpoint path and checksum must appear in
``models.yaml``, the generation records, the tables, and the report. This
records it once, at the single source of truth the generation driver reads.

The checksum covers ``model.safetensors`` and ``config.json`` -- the two files
that define the checkpoint's behaviour.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while blk := f.read(1 << 20):
            h.update(blk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", default="results/qwen3_checkpoint_selection.json")
    ap.add_argument("--models-config", default="configs/models.yaml")
    ap.add_argument("--system", default="ours_qwen3_tts_1.7b")
    ap.add_argument("--out", default="results/qwen3_selected_checkpoint.json")
    args = ap.parse_args()

    sel = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    chosen = sel.get("selection", {})
    ckpt = chosen.get("path")
    if not ckpt:
        print("[FATAL] no checkpoint selected; cannot proceed to generation")
        return 2

    ck = Path(ckpt)
    weights = ck / "model.safetensors"
    conf = ck / "config.json"
    if not weights.exists() or not conf.exists():
        print(f"[FATAL] incomplete checkpoint at {ck}")
        return 2

    record = {
        "system": args.system,
        "checkpoint_name": chosen.get("selected"),
        "checkpoint_path": str(ck.resolve()),
        "selection_reason": chosen.get("reason"),
        "model_safetensors_sha256": sha256_file(weights),
        "model_safetensors_bytes": weights.stat().st_size,
        "config_sha256": sha256_file(conf),
        "selected_without_test_results": True,
        "selection_split": "held-out corpus tail (200 utterances), disjoint "
                           "from in_domain / challenge / external",
        "candidates": [
            {k: c.get(k) for k in
             ("checkpoint", "sample_presentations", "exposure_delta_vs_orpheus",
              "val_loss", "cer_mean", "cer_median", "speaker_sim_mean",
              "failure_rate", "abnormal_duration_rate", "passes_hard_filters")}
            for c in sel.get("candidates", [])
        ],
    }

    # patch models.yaml in place, preserving comments (plain text edit)
    mp = Path(args.models_config)
    text = mp.read_text(encoding="utf-8")
    if "SET_BY_CHECKPOINT_SELECTION" in text:
        text = text.replace(
            'checkpoint: "SET_BY_CHECKPOINT_SELECTION"',
            f'checkpoint: "{ck.resolve()}"\n'
            f'    checkpoint_sha256: "{record["model_safetensors_sha256"]}"\n'
            f'    checkpoint_selection_reason: >\n'
            f'      {chosen.get("reason")}')
        mp.write_text(text, encoding="utf-8")
        print(f"models.yaml updated -> {ck.resolve()}")
    else:
        print("[note] models.yaml already has a checkpoint set; leaving as is")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in record.items() if k != "candidates"},
                     indent=2, ensure_ascii=False))
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
