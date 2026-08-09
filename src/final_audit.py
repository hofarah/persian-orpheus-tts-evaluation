"""Final pre-completion audit.

Eight independent checks, each of which can fail the run on its own:

1. every enabled system produced the expected number of samples per dataset;
2. no missing Qwen output lacks a recorded failure;
3. no ASR cache entry is stale with respect to the audio it describes;
4. the evaluation manifests still match their frozen checksums;
5. no duplicate sample ids anywhere;
6. no pre-existing system's audio was overwritten by the Qwen run;
7. every figure and table includes the Qwen system;
8. the numbers in the report match the machine-readable result files.

Exits non-zero if any check fails, so it can gate "done".
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

QWEN = "ours_qwen3_tts_1.7b"

#: The Qwen run began only after the manifests were frozen, so any *earlier*
#: system whose audio carries a later mtime would have been overwritten.
FREEZE_KEY = "frozen_at_utc"

csv.field_size_limit(10_000_000)


class Audit:
    def __init__(self) -> None:
        self.problems: list[str] = []
        self.lines: list[str] = []

    def ok(self, msg: str) -> None:
        self.lines.append(f"  PASS  {msg}")

    def fail(self, msg: str) -> None:
        self.problems.append(msg)
        self.lines.append(f"  FAIL  {msg}")

    def note(self, msg: str) -> None:
        self.lines.append(f"        {msg}")

    def head(self, msg: str) -> None:
        self.lines.append(f"\n{msg}\n{'-' * len(msg)}")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while blk := f.read(1 << 20):
            h.update(blk)
    return h.hexdigest()


def cache_key(audio: Path, model: str, lang: str | None, beams: int) -> str:
    return hashlib.md5(
        f"{audio.resolve()}|{model}|{lang}|{beams}".encode()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/evaluation.yaml")
    ap.add_argument("--models-config", default="configs/models.yaml")
    ap.add_argument("--out", default="results/final_audit.json")
    args = ap.parse_args()

    import yaml

    a = Audit()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    models = yaml.safe_load(open(args.models_config, encoding="utf-8"))["systems"]
    enabled = [m for m, c in models.items() if c.get("enabled")]
    datasets = list(cfg["datasets"])
    results = Path(cfg["paths"]["results_dir"])
    gen_root = Path(cfg["paths"]["generated_dir"])
    figures = Path(cfg["paths"]["figures_dir"])
    tables = Path(cfg["paths"]["tables_dir"])

    frozen = json.loads((results / "frozen_eval_manifests.json").read_text())
    expected: dict[str, int] = {d: frozen["datasets"][d]["n_rows"] for d in datasets}
    manifest_ids: dict[str, list[str]] = {}
    for d in datasets:
        rows = list(csv.DictReader(
            Path(cfg["datasets"][d]["manifest"]).open(encoding="utf-8")))
        manifest_ids[d] = [r["sample_id"] for r in rows]

    summary: dict[str, Any] = {"expected_counts": expected, "systems": enabled}

    # ---- 1. expected sample counts ---------------------------------------
    a.head("1. expected sample count per system x dataset")
    recs = defaultdict(dict)          # (model,dataset) -> {sid: record}
    with (results / "generation_records.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            recs[(r["model"], r["dataset"])][r["sample_id"]] = r   # last wins

    counts: dict[str, dict[str, dict[str, int]]] = {}
    for m in enabled:
        counts[m] = {}
        for d in datasets:
            rr = recs.get((m, d), {})
            n_ok = sum(1 for r in rr.values() if r.get("generation_success"))
            wavs = list((gen_root / m / d / "eval").glob("*.wav")) \
                if (gen_root / m / d / "eval").exists() else []
            counts[m][d] = {"records": len(rr), "success": n_ok, "wavs": len(wavs),
                            "expected": expected[d]}
            tag = f"{m}/{d}: {n_ok}/{expected[d]} generated, {len(wavs)} wav"
            if n_ok == expected[d] == len(wavs):
                a.ok(tag)
            else:
                a.fail(tag)
    summary["counts"] = counts

    # ---- 2. missing Qwen outputs without a recorded failure --------------
    a.head("2. every missing Qwen output has a recorded failure")
    unexplained = []
    for d in datasets:
        rr = recs.get((QWEN, d), {})
        for sid in manifest_ids[d]:
            r = rr.get(sid)
            if r is None:
                unexplained.append(f"{d}/{sid}: no record at all")
            elif not r.get("generation_success") and not r.get("failure_type"):
                unexplained.append(f"{d}/{sid}: failed with no failure_type")
    if unexplained:
        for u in unexplained[:20]:
            a.fail(u)
    else:
        a.ok(f"all {sum(expected.values())} Qwen sentences have a record; "
             "no silent gaps")
    summary["qwen_unexplained_missing"] = unexplained

    # ---- 3. stale ASR cache ----------------------------------------------
    a.head("3. ASR cache entries are newer than the audio they describe")
    asr_cfg = cfg["asr"]["primary"]
    cache_dir = Path(cfg["paths"]["cache_dir"]) / "asr"
    stale, uncached = [], 0
    for m in enabled:
        for d in datasets:
            ed = gen_root / m / d / "eval"
            if not ed.exists():
                continue
            for wav in ed.glob("*.wav"):
                ck = cache_dir / f"{cache_key(wav, asr_cfg['name'], asr_cfg.get('language', 'fa'), int(asr_cfg.get('num_beams', 5)))}.json"
                if not ck.exists():
                    uncached += 1
                elif ck.stat().st_mtime < wav.stat().st_mtime:
                    stale.append(f"{m}/{d}/{wav.name}")
    if stale:
        for s in stale[:20]:
            a.fail(f"stale ASR cache: {s}")
        a.note(f"... {len(stale)} stale total")
    else:
        a.ok("0 stale cache entries (no transcript predates its audio)")
    a.note(f"{uncached} wav(s) with no cache entry (transcribed without cache "
           "or cache pruned) -- not an error by itself")
    summary["stale_asr_cache"] = stale

    # ---- 4. manifest checksum consistency --------------------------------
    a.head("4. evaluation manifests match their frozen checksums")
    for d, info in frozen["datasets"].items():
        live = Path(info["source_path"])
        froz = Path(info["frozen_path"])
        h_live = sha256_file(live) if live.exists() else "<missing>"
        h_froz = sha256_file(froz) if froz.exists() else "<missing>"
        if h_live == h_froz == info["sha256"]:
            a.ok(f"{d}: live == frozen == recorded ({info['sha256'][:12]}…)")
        else:
            a.fail(f"{d}: checksum drift  live={h_live[:12]} "
                   f"frozen={h_froz[:12]} recorded={info['sha256'][:12]}")

    # ---- 5. duplicate sample ids -----------------------------------------
    a.head("5. no duplicate sample ids")
    dupes = []
    for d in datasets:
        c = Counter(manifest_ids[d])
        bad = [k for k, v in c.items() if v > 1]
        if bad:
            dupes += [f"{d}: {k} x{c[k]}" for k in bad]
        else:
            a.ok(f"{d} manifest: {len(manifest_ids[d])} unique ids")
    seen: Counter = Counter()
    with (results / "per_sample_results.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            seen[(r["model"], r["dataset"], r["sample_id"])] += 1
    bad = [k for k, v in seen.items() if v > 1]
    if bad:
        dupes += [f"per_sample_results: {k} x{seen[k]}" for k in bad[:10]]
        a.fail(f"per_sample_results.csv has {len(bad)} duplicated "
               "(model,dataset,sample_id) keys")
    else:
        a.ok(f"per_sample_results.csv: {len(seen)} unique "
             "(model,dataset,sample_id) rows")
    summary["duplicates"] = dupes

    # ---- 6. no overwriting of pre-existing systems -----------------------
    a.head("6. the Qwen run did not overwrite any pre-existing system")
    from datetime import datetime

    freeze_ts = datetime.fromisoformat(frozen[FREEZE_KEY]).timestamp()
    touched = []
    for m in enabled:
        if m == QWEN:
            continue
        newest = 0.0
        n_after = 0
        for d in datasets:
            for sub in ("eval", "raw"):
                dd = gen_root / m / d / sub
                if not dd.exists():
                    continue
                for wav in dd.glob("*.wav"):
                    ts = wav.stat().st_mtime
                    newest = max(newest, ts)
                    if ts > freeze_ts:
                        n_after += 1
        if n_after:
            touched.append(f"{m}: {n_after} wav modified after manifest freeze")
            a.fail(touched[-1])
        else:
            a.ok(f"{m}: newest audio {datetime.utcfromtimestamp(newest):%Y-%m-%d %H:%M} "
                 f"UTC, before the freeze — untouched")
    summary["overwritten_systems"] = touched

    # ---- 7. figures and tables include Qwen ------------------------------
    a.head("7. figures and tables include the Qwen system")
    #: Tables that legitimately contain no Qwen row, with the reason. Each must
    #: state that reason in the table itself, which is verified below.
    JUSTIFIED_TEX = {
        "dataset_statistics.tex": ("per-dataset, not per-system", None),
        "human_results.tex": ("human listening study not yet run", None),
        "ablation_results.tex": (
            "single-factor ablation over a shared Orpheus-3B backbone; "
            "Qwen varies backbone, codec and training regime at once",
            "deliberately absent"),
    }
    tex_missing = []
    for t in sorted(tables.glob("*.tex")):
        txt = t.read_text(encoding="utf-8", errors="ignore")
        has_qwen = "qwen" in txt.lower()
        if t.name in JUSTIFIED_TEX:
            reason, must_say = JUSTIFIED_TEX[t.name]
            if must_say and must_say not in txt.lower():
                tex_missing.append(t.name)
                a.fail(f"{t.name} omits Qwen without stating why in the table")
            else:
                a.ok(f"{t.name}: Qwen justifiably absent ({reason})")
            continue
        if has_qwen:
            a.ok(f"{t.name} includes Qwen")
        else:
            tex_missing.append(t.name)
            a.fail(f"{t.name} does NOT include Qwen")

    # Matplotlib subsets its fonts, so pdftotext cannot recover series names.
    # create_figures.py records the rendered labels at draw time instead.
    fig_missing = []
    prov_path = figures / "figure_provenance.json"
    if not prov_path.exists():
        a.fail("figures/figure_provenance.json missing; figure contents "
               "cannot be verified — re-run src/create_figures.py")
        fig_missing.append("<provenance missing>")
    else:
        prov = json.loads(prov_path.read_text())["figures"]
        for name, labels in sorted(prov.items()):
            if not (figures / f"{name}.pdf").exists():
                fig_missing.append(f"{name}: pdf missing")
                a.fail(fig_missing[-1])
                continue
            per_system = any(l in enabled for l in labels)
            if not per_system:
                a.note(f"{name}: not a per-system figure "
                       f"({', '.join(labels[:4])}…)")
            elif QWEN in labels:
                a.ok(f"{name} renders a {QWEN} series")
            else:
                fig_missing.append(name)
                a.fail(f"{name} is per-system but has NO Qwen series")
    summary["figures_without_qwen"] = fig_missing
    summary["tables_without_qwen"] = tex_missing

    # ---- 8. report numbers match the machine-readable files --------------
    a.head("8. report numbers match the machine-readable result files")
    rep = (results / "evaluation_report.md").read_text(encoding="utf-8")
    checked = 0
    mismatches = []

    def in_report(v: float) -> bool:
        """The report rounds; accept any of the plausible renderings."""
        return any(f"{v:.{p}f}" in rep for p in (4, 3, 2))

    # (a) corpus-level CER per system per dataset, from statistical_tests.json
    st = json.loads((results / "statistical_tests.json").read_text())
    desc = st.get("descriptive", {}).get("cer_strict", {})
    for d, per_model in desc.items():
        for m, v in per_model.items():
            cl = v.get("corpus_level") if isinstance(v, dict) else None
            if cl is None:
                continue
            checked += 1
            if not in_report(cl):
                mismatches.append(
                    f"corpus CER {m}/{d} = {cl:.4f} not found in report")

    # (b) challenge corpus CER, both with and without short_ambiguous
    with (results / "challenge_summary.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            for col in ("corpus_all", "corpus_excl"):
                if not r.get(col):
                    continue
                v = float(r[col])
                checked += 1
                if not in_report(v):
                    mismatches.append(
                        f"challenge {r.get('model')} {col}={v:.4f} "
                        "not found in report")

    # (c) the selected checkpoint and its checksum must appear in the report
    selck = json.loads((results / "qwen3_selected_checkpoint.json").read_text())
    for field, label in (("checkpoint_name", "checkpoint name"),
                         ("model_safetensors_sha256", "checkpoint sha256")):
        val = str(selck[field])
        checked += 1
        if val[:16] not in rep:
            mismatches.append(f"{label} {val[:16]}… missing from report")

    # (d) the per-category CER in the report must equal the LaTeX table's.
    # These are generated by different code paths from the same data, and drifted
    # apart once (report used a macro mean, the table used corpus-level).
    cat_tex = tables / "category_results.tex"
    if cat_tex.exists():
        for line in cat_tex.read_text(encoding="utf-8").splitlines():
            m_ = re.match(r"^([\w\\_]+) & ([\d.]+) &", line.strip())
            if not m_:
                continue
            cat, val = m_.group(1).replace("\\_", "_"), float(m_.group(2))
            checked += 1
            if not in_report(val):
                mismatches.append(
                    f"category {cat} CER {val} in category_results.tex "
                    "but not in the report")

    # (e) every dataset must have a pairwise-significance block in the report.
    # Section 5 silently emptied itself when the per-dataset split renamed the
    # statistics keys, and nothing caught it.
    for d in datasets:
        pw = st.get("pairwise", {}).get("cer_strict", {}).get(d, [])
        checked += 1
        if pw and f"### {d}" not in rep:
            mismatches.append(
                f"statistical_tests.json has {len(pw)} pairwise CER tests for "
                f"'{d}' but the report has no '### {d}' significance block")

    if mismatches:
        for m_ in mismatches[:25]:
            a.fail(m_)
        a.note(f"{len(mismatches)} of {checked} checked values not found")
    else:
        a.ok(f"all {checked} spot-checked values appear verbatim in the report")
    summary["report_mismatches"] = mismatches

    # ---- 9. no silently-empty report section -----------------------------
    a.head("9. no report section is silently empty")
    # Human evaluation is empty by design (no listeners yet); everything else
    # having a heading but no content underneath is a generation bug.
    ALLOWED_EMPTY = {"8. Human evaluation"}
    empty = []
    secs = re.split(r"^## ", rep, flags=re.M)[1:]
    for s in secs:
        title = s.splitlines()[0].strip()
        body = "\n".join(s.splitlines()[1:]).strip()
        if title in ALLOWED_EMPTY:
            a.note(f"'{title}': empty by design (no listener data)")
            continue
        if not body:
            empty.append(title)
            a.fail(f"report section '{title}' has a heading but no content")
    if not empty:
        a.ok(f"all {len(secs)} report sections have content")
    summary["empty_report_sections"] = empty

    # ---- verdict ----------------------------------------------------------
    print("\n".join(a.lines))
    verdict = "PASS" if not a.problems else "FAIL"
    print(f"\n{'=' * 70}\nFINAL AUDIT VERDICT: {verdict} "
          f"({len(a.problems)} problem(s))\n{'=' * 70}")
    for p in a.problems:
        print(f"  - {p}")
    summary["verdict"] = verdict
    summary["problems"] = a.problems
    Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    print(f"-> {args.out}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
