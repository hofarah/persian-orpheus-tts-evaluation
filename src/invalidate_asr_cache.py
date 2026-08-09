"""Drop cached ASR results for files that are about to be, or have been, rewritten.

``WhisperAsr`` keys its cache on the *resolved audio path*, so overwriting a wav
in place would silently return the previous transcript. Any targeted
regeneration must therefore invalidate the matching cache entries first, or the
recomputed metrics would describe the old audio.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def flatten_ids(raw) -> set[str]:
    """Collect sample ids from any nesting depth.

    ``contaminated_samples.json`` is two levels deep --
    ``{category: {model: ["dataset/sample_id", ...]}}`` -- so a single-level
    flatten yields *model names* instead of ids. This walks the structure to
    whatever depth it actually has and takes the trailing path component.
    """
    out: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, (list, tuple, set)):
            for v in node:
                walk(v)
        elif node is not None:
            out.add(str(node).split("/")[-1])

    walk(raw)
    return out


def cache_key(audio_path: Path, model: str, language: str | None, beams: int) -> str:
    """Must mirror WhisperAsr._cache_path exactly."""
    return hashlib.md5(
        f"{audio_path.resolve()}|{model}|{language}|{beams}".encode()
    ).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/evaluation.yaml")
    ap.add_argument("--cache-dir", default=".cache/asr")
    ap.add_argument("--ids", required=True,
                    help="JSON file or comma-list of sample_ids")
    ap.add_argument("--models", default="ours_orpheus_finglish")
    ap.add_argument("--generated-dir", default="generated")
    ap.add_argument("--delete-audio", action="store_true",
                    help="also remove the wav files so regeneration cannot be skipped")
    args = ap.parse_args()

    import yaml

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    asr_name = cfg["asr"]["primary"]["name"]
    lang = cfg["asr"]["primary"].get("language", "fa")
    beams = int(cfg["asr"]["primary"].get("num_beams", 5))

    p = Path(args.ids)
    if p.exists():
        ids = flatten_ids(json.loads(p.read_text()))
    else:
        ids = {s.strip() for s in args.ids.split(",") if s.strip()}
    print(f"{len(ids)} sample id(s)")

    cache = Path(args.cache_dir)
    removed = 0
    audio_removed = 0
    for model in args.models.split(","):
        for ds in cfg["datasets"]:
            for sub in ("eval", "raw"):
                d = Path(args.generated_dir) / model / ds / sub
                if not d.exists():
                    continue
                for sid in ids:
                    wav = d / f"{sid}.wav"
                    if not wav.exists():
                        continue
                    ck = cache / f"{cache_key(wav, asr_name, lang, beams)}.json"
                    if ck.exists():
                        ck.unlink()
                        removed += 1
                    if args.delete_audio:
                        wav.unlink()
                        audio_removed += 1
    print(f"removed {removed} stale ASR cache entr(ies)")
    if args.delete_audio:
        print(f"removed {audio_removed} wav file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
