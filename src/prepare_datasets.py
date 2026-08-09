"""Build Dataset A -- the in-domain, same-speaker, held-out evaluation set.

Provenance (established in ``docs/project_inspection.md``):

* ``David-ger/tts-orpheus-persian`` holds the **full** PersianVox_NM corpus as
  35 378 pre-tokenized rows: Gemma-3 text tokens for the Persian sentence, then
  Orpheus/SNAC audio tokens at base 128266.
* ``David-ger/Persian-tts-finglish-orpheus`` is the first **55 %** of exactly
  that corpus (19 458 rows) and is what the released LoRA was trained on --
  ``load_dataset(..., split="train[:55%]")`` takes a *contiguous* prefix.

Rows ``>= 19458`` are therefore held out by construction, and because the corpus
is sequential magazine-article readings, the split is at the **source level**
(later articles), not a random utterance split -- which is what spec §4.A.3
requires. A configurable buffer of rows is dropped at the boundary so that an
article straddling the 55 % cut cannot leak.

Reference audio for held-out rows is reconstructed by decoding the stored SNAC
codes. That is *codec-reconstructed*, not the original waveform (the originals
live only in the gated ``saeedzou/PersianVox_NM``). This is recorded honestly in
the manifest: it makes the reference a **codec ceiling** anchor, which is the
right comparison for a codec-based synthesizer, but it must not be presented as
natural speech in listening tests (spec §10, §28).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize_persian import collapse_for_matching, normalize_strict  # noqa: E402

FULL_CORPUS = "David-ger/tts-orpheus-persian"
TRAIN_SUBSET = "David-ger/Persian-tts-finglish-orpheus"
GEMMA_TOKENIZER = "unsloth/gemma-3-1b-it"
ORPHEUS_TOKENIZER = "David-ger/Orpheus-llama3b-fa-finetuned-gpt5-mini-4865"

START_OF_HUMAN = 128259
END_OF_TEXT = 128009
START_OF_SPEECH = 128257
END_OF_SPEECH = 128258
AUDIO_BASE = 128266
CODEBOOK_SIZE = 4096
SR = 24000
SAMPLES_PER_GROUP = 2048
#: Training consumed a contiguous 55 % prefix of the full corpus.
TRAIN_ROWS = 19458


def load_rows(repo: str, cache_dir: str) -> list[list[int]]:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    p = snapshot_download(repo, repo_type="dataset", cache_dir=cache_dir)
    files = sorted(glob.glob(f"{p}/data/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet under {p}/data")
    import pyarrow as pa

    tbl = pa.concat_tables([pq.read_table(f) for f in files])
    return tbl.column("input_ids").to_pylist()


def split_row(ids: list[int]) -> tuple[list[int], np.ndarray]:
    """Return (text_token_ids, snac_codes) for one row."""
    a = np.asarray(ids)
    s = np.where(a == START_OF_HUMAN)[0]
    e = np.where(a == END_OF_TEXT)[0]
    text_ids = [int(x) for x in a[int(s[0]) + 1: int(e[0])]] if len(s) and len(e) else []
    w = np.where(a == START_OF_SPEECH)[0]
    if not len(w):
        return text_ids, np.empty(0, dtype=np.int64)
    t = a[int(w[-1]) + 1:]
    t = t[t >= AUDIO_BASE] - AUDIO_BASE
    return text_ids, t[: (len(t) // 7) * 7]


def codes_to_layers(codes: np.ndarray) -> tuple[list[int], list[int], list[int], int]:
    """De-interleave 7-token groups into SNAC's three layers; count bad groups."""
    l1: list[int] = []
    l2: list[int] = []
    l3: list[int] = []
    invalid = 0
    for i in range(len(codes) // 7):
        g = codes[i * 7:(i + 1) * 7].tolist()
        a = [g[0]]
        b = [g[1] - 4096, g[4] - 4 * 4096]
        c = [g[2] - 2 * 4096, g[3] - 3 * 4096, g[5] - 5 * 4096, g[6] - 6 * 4096]
        if all(0 <= v < CODEBOOK_SIZE for v in (*a, *b, *c)):
            l1 += a
            l2 += b
            l3 += c
        else:
            invalid += 1
    return l1, l2, l3, invalid


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the in-domain held-out manifest")
    ap.add_argument("--cache-dir", default=".cache")
    ap.add_argument("--out-manifest", default="data/in_domain_manifest.csv")
    ap.add_argument("--out-audio", default="data/reference_audio/in_domain")
    ap.add_argument("--n", type=int, default=400, help="target utterances (spec §4.A: 200-500)")
    ap.add_argument("--boundary-buffer", type=int, default=300,
                    help="rows skipped after the 55%% cut to avoid same-article bleed")
    ap.add_argument("--min-seconds", type=float, default=1.5)
    ap.add_argument("--max-seconds", type=float, default=14.5,
                    help="default matches the 1200-token generation ceiling")
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--decode-audio", action="store_true",
                    help="decode SNAC codes to reference wavs (needs the snac package)")
    args = ap.parse_args()

    from tokenizers import Tokenizer
    from huggingface_hub import hf_hub_download

    print("loading full corpus + training subset ...", flush=True)
    full = load_rows(FULL_CORPUS, args.cache_dir)
    train = load_rows(TRAIN_SUBSET, args.cache_dir)
    print(f"  full={len(full)} rows, train={len(train)} rows "
          f"(ratio {len(train)/len(full):.4f})", flush=True)
    if len(train) != TRAIN_ROWS:
        print(f"  WARNING: expected {TRAIN_ROWS} training rows, got {len(train)}")

    gem = Tokenizer.from_file(
        hf_hub_download(GEMMA_TOKENIZER, "tokenizer.json", cache_dir=args.cache_dir))
    orph = Tokenizer.from_file(
        hf_hub_download(ORPHEUS_TOKENIZER, "tokenizer.json", cache_dir=args.cache_dir))

    # Training-side text, for the leakage guard below.
    train_keys: set[str] = set()
    for ids in train:
        tids, _ = split_row(ids)
        fing = orph.decode([t for t in tids if t < 128000])
        train_keys.add(collapse_for_matching(fing.split(":", 1)[-1]))

    persian_train: set[str] = set()
    for ids in full[:TRAIN_ROWS]:
        tids, _ = split_row(ids)
        persian_train.add(collapse_for_matching(gem.decode(tids)))

    start = TRAIN_ROWS + args.boundary_buffer
    print(f"held-out pool: rows {start}..{len(full)-1} "
          f"({len(full)-start} utterances)", flush=True)

    cands = []
    for idx in range(start, len(full)):
        tids, codes = split_row(full[idx])
        n_groups = len(codes) // 7
        dur = n_groups * SAMPLES_PER_GROUP / SR
        if not (args.min_seconds <= dur <= args.max_seconds):
            continue
        text = gem.decode(tids).strip()
        if len(text) < 10:
            continue
        key = collapse_for_matching(text)
        # Hard guard: never admit a held-out row whose text also appears in
        # training (spec §5). Should be empty given the contiguous split.
        if key in persian_train or key in train_keys:
            continue
        cands.append((idx, text, codes, n_groups, dur))

    print(f"  candidates after filters: {len(cands)}", flush=True)

    # Stratify by duration so the set spans short..long rather than clustering.
    rng = np.random.default_rng(args.seed)
    cands.sort(key=lambda c: c[4])
    n = min(args.n, len(cands))
    bins = np.array_split(np.arange(len(cands)), n)
    chosen = [cands[int(rng.choice(b))] for b in bins if len(b)]

    out_audio = Path(args.out_audio)
    snac = None
    if args.decode_audio:
        import torch
        from snac import SNAC

        out_audio.mkdir(parents=True, exist_ok=True)
        snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval()

    rows = []
    total_dur = 0.0
    for i, (idx, text, codes, n_groups, dur) in enumerate(chosen):
        sid = f"indomain_{i:04d}"
        ref_path = ""
        if snac is not None:
            import soundfile as sf
            import torch

            l1, l2, l3, invalid = codes_to_layers(codes)
            if not l1:
                continue
            with torch.inference_mode():
                wav = snac.decode([
                    torch.tensor(l1).unsqueeze(0),
                    torch.tensor(l2).unsqueeze(0),
                    torch.tensor(l3).unsqueeze(0),
                ])
            ref_path = str(out_audio / f"{sid}.wav")
            sf.write(ref_path, wav.squeeze().float().cpu().numpy(), SR)
        rows.append({
            "sample_id": sid,
            "persian_text": text,
            "finglish_text": "",  # filled by transliterate.py (see docs)
            "normalized_persian_text": normalize_strict(text),
            "reference_audio_path": ref_path,
            "reference_audio_kind": "snac_codec_reconstruction",
            "speaker_id": "female1",
            "source_id": f"persianvox_nm_row_{idx}",
            "source_type": "magazine_article_reading",
            "duration_seconds": round(dur, 3),
            "split": "in_domain_heldout",
            "training_overlap_status": "verified_disjoint",
            "corpus_row_index": idx,
        })
        total_dur += dur

    out = Path(args.out_manifest)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    stats = {
        "n_utterances": len(rows),
        "total_seconds": round(total_dur, 1),
        "total_minutes": round(total_dur / 60, 1),
        "mean_seconds": round(total_dur / max(len(rows), 1), 2),
        "held_out_pool_size": len(full) - start,
        "boundary_buffer_rows": args.boundary_buffer,
        "speaker_count": 1,
        "reference_audio": "snac_codec_reconstruction" if args.decode_audio else "none",
        "source_corpus": FULL_CORPUS,
        "split_rule": "contiguous 55% prefix used for training; evaluation drawn "
                      "from the remainder (source-level, not random utterance)",
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/in_domain_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
