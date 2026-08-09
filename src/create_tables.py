"""Publication-ready LaTeX tables (spec §24).

Cells that were not computed are emitted as ``--``, never as a plausible-looking
placeholder number (spec §24, final paragraph).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import corpus_error_rate, error_rate_summary  # noqa: E402

NA = "--"

#: Input-representation ablation. Excluded from the primary system-vs-MMS
#: comparison (Table 2) and reported only in the ablation table (Table 4).
ABLATION_ONLY = {"ours_orpheus_persian_script"}


def fnum(r: dict, k: str) -> float:
    try:
        return float(r[k])
    except (TypeError, ValueError, KeyError):
        return float("nan")


def fmt(v, nd=3):
    return NA if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def esc(s: str) -> str:
    return (s.replace("\\", r"\textbackslash{}").replace("_", r"\_")
            .replace("%", r"\%").replace("&", r"\&").replace("#", r"\#"))


def wrap(body: str, caption: str, label: str, spec: str, note: str = "") -> str:
    n = f"\n\\begin{{tablenotes}}\\footnotesize\n\\item {note}\n\\end{{tablenotes}}" if note else ""
    env = "threeparttable" if note else None
    inner = (f"\\begin{{threeparttable}}\n\\begin{{tabular}}{{{spec}}}\n{body}\n"
             f"\\end{{tabular}}{n}\n\\end{{threeparttable}}") if env else (
        f"\\begin{{tabular}}{{{spec}}}\n{body}\n\\end{{tabular}}")
    return (f"% Auto-generated -- do not edit by hand.\n"
            f"\\begin{{table}}[t]\n\\centering\n\\caption{{{caption}}}\n"
            f"\\label{{{label}}}\n{inner}\n\\end{{table}}\n")


def table1(cfg, stats_paths, out: Path):
    rows = []
    for name, dcfg in cfg["datasets"].items():
        mpath = Path(dcfg["manifest"])
        if not mpath.exists():
            continue
        man = list(csv.DictReader(mpath.open(encoding="utf-8")))
        durs = [fnum(r, "duration_seconds") for r in man]
        durs = [d for d in durs if np.isfinite(d)]
        total_min = sum(durs) / 60 if durs else float("nan")
        spk = len({r.get("speaker_id", "") for r in man if r.get("speaker_id")})
        rows.append((esc(name), len(man), fmt(total_min, 1),
                     spk if spk else NA,
                     "magazine reading" if name == "in_domain" else
                     ("authored challenge" if name == "challenge" else "external"),
                     "yes" if dcfg.get("has_reference_audio") else "no"))
    hdr = ("\\toprule\nDataset & Utterances & Duration (min) & Speakers & Domain & "
           "Ref.\\ audio \\\\\n\\midrule")
    body = hdr + "\n" + "\n".join(
        f"{a} & {b} & {c} & {d} & {e} & {f} \\\\" for a, b, c, d, e, f in rows
    ) + "\n\\bottomrule"
    (out / "dataset_statistics.tex").write_text(wrap(
        body, "Evaluation dataset statistics.", "tab:datasets", "lrrrll",
        note="In-domain reference audio is SNAC codec reconstruction of held-out "
             "recordings, not the original waveform; see Limitations."))
    print("  -> dataset_statistics.tex")


def table2(rows, gen_models, speaker, out: Path):
    # Primary comparison only: the Persian-script arm is an input-representation
    # ablation, not a competing system, so it does not belong in the headline
    # model-vs-MMS table. It appears in Table 4 instead.
    rows = [r for r in rows if r["model"] not in ABLATION_ONLY]
    rows_by_model = defaultdict(list)
    for r in rows:
        rows_by_model[r["model"]].append(r)
    per_model = defaultdict(lambda: defaultdict(list))
    fails = defaultdict(lambda: [0, 0])
    for r in rows:
        m = r["model"]
        fails[m][1] += 1
        if str(r.get("generation_success")).lower() != "true":
            fails[m][0] += 1
        for k in ("cer_strict", "wer_strict", "real_time_factor", "predicted_mos"):
            v = fnum(r, k)
            if np.isfinite(v):
                per_model[m][k].append(v)
        if r.get("predicted_language"):
            per_model[m]["lid"].append(1.0 if r["predicted_language"] == "fa" else 0.0)

    meta = {
        # Verified corpus figures (src/inspect_project.py): 19,458 utterances,
        # 50.79 h total of which 43.44 h are clean-Finglish rows. The 29 h
        # figure in the project brief is not reproducible and is not used.
        "ours_orpheus_finglish": ("Orpheus-3B", "50.79 h", "LoRA r=64", "3.2B (60M tr.)"),
        "ours_orpheus_persian_script": ("Orpheus-3B", "50.79 h", "LoRA r=64", "3.2B (60M tr.)"),
        "orpheus_base": ("Orpheus-3B", "none", "none", "3.2B"),
        "mms_tts_fas": ("VITS", "MMS corpus", "full", "36M"),
        # Qwen: full FT, ~32x more trainable params than the Orpheus LoRA, and a
        # slightly smaller training set (see docs/qwen3_tts_audit.md §3).
        "ours_qwen3_tts_1.7b": ("Qwen3-TTS 12Hz", "50.68 h", "full FT", "1.93B"),
        "REFERENCE_codec": ("SNAC recon.", "--", "--", "--"),
    }
    def _key(m):
        v = corpus_error_rate(rows_by_model[m], "cer_strict")
        return v if np.isfinite(v) else 9.0
    order = sorted(per_model, key=_key)
    lines = []
    for m in order:
        d = per_model[m]
        arch, data, adapt, params = meta.get(m, (NA, NA, NA, NA))
        sim = NA
        if speaker:
            s = speaker.get("systems", {}).get(m) or (
                speaker.get("reference_ceiling") if m == "REFERENCE_codec" else None)
            if s:
                sim = fmt(s.get("mean"))
        fr = fails[m][0] / max(fails[m][1], 1) * 100
        # CER is reported PER DATASET. Pooling is misleading: REFERENCE_codec
        # exists only for the in-domain set, so a pooled column would compare a
        # two-dataset system average against a one-dataset reference.
        in_rows = [r for r in rows_by_model[m] if r["dataset"] == "in_domain"]
        ch_rows = [r for r in rows_by_model[m] if r["dataset"] == "challenge"]
        lines.append(" & ".join([
            esc(m), arch, data, adapt, params,
            fmt(corpus_error_rate(in_rows, "cer_strict")) if in_rows else NA,
            fmt(corpus_error_rate(ch_rows, "cer_strict")) if ch_rows else NA,
            fmt(corpus_error_rate(rows_by_model[m], "wer_strict")),
            fmt(np.mean(d["predicted_mos"]), 2) if d["predicted_mos"] else NA,
            fmt(np.mean(d["lid"]), 3) if d["lid"] else NA,
            sim,
            fmt(np.mean(d["real_time_factor"]), 2) if d["real_time_factor"] else NA,
            fmt(fr, 1),
        ]) + " \\\\")
    hdr = ("\\toprule\n & & & & & \\multicolumn{2}{c}{CER $\\downarrow$} & & & & & \\\\\n"
           "\\cmidrule(lr){6-7}\n"
           "System & Arch. & Persian data & Adapt. & Params & in-dom. & chall. & WER & "
           "MOS$_p$ & LID & Spk.\\ sim & RTF & Fail\\% \\\\\n\\midrule")
    (out / "main_results.tex").write_text(wrap(
        hdr + "\n" + "\n".join(lines) + "\n\\bottomrule",
        "Main comparison across all evaluation sets.", "tab:main",
        "llllrrrrrrrrr",
        note="Primary comparison. The Persian-script arm is an "
             "input-representation \\emph{ablation} and is reported in "
             "Table~\\ref{tab:ablation}, not here. CER is reported separately "
             "for the in-domain and challenge sets; "
             "pooling them would compare a two-set system average against a "
             "reference that exists only in-domain. CER/WER are \\emph{corpus-level} (total edits / total reference units), "
             "the length-weighted definition; a macro average is unstable here because "
             "reference lengths span two orders of magnitude. Lower is better. MOS$_p$ is \\emph{predicted} MOS and is "
             "not human MOS. LID is the fraction identified as Persian by Whisper. "
             "Speaker similarity is defined only for the single-speaker in-domain set. "
             "\\textbf{ours\\_qwen3\\_tts\\_1.7b is not method-matched to the Orpheus "
             "systems}: it uses full fine-tuning (1{,}928{,}677{,}440 trainable "
             "parameters) because the official Qwen trainer has no LoRA path, "
             "versus roughly 60M for the Orpheus LoRA, and it trained on 19{,}108 "
             "rows versus 19{,}458. "
             f"{NA} denotes a metric that is not applicable or was not computed."))
    print("  -> main_results.tex")


def table3(out: Path, human_csv: str):
    p = Path(human_csv)
    if not p.exists():
        body = ("\\toprule\nSystem & Naturalness & Intelligibility & Native accent \\\\\n"
                "\\midrule\n\\multicolumn{4}{c}{\\emph{Awaiting listening study; "
                "no listener data collected yet.}} \\\\\n\\bottomrule")
        (out / "human_results.tex").write_text(wrap(
            body, "Human listening results (MOS with 95\\% CI).", "tab:human", "lccc",
            note="This table is intentionally empty: no human ratings have been "
                 "collected. The listening package is built and ready to run."))
        print("  -> human_results.tex (empty, awaiting listeners)")
        return
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    lines = [" & ".join([esc(r["model"]), r.get("naturalness", NA),
                         r.get("intelligibility", NA), r.get("native_accent", NA)]) + " \\\\"
             for r in rows]
    (out / "human_results.tex").write_text(wrap(
        "\\toprule\nSystem & Naturalness & Intelligibility & Native accent \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule",
        "Human listening results (MOS with 95\\% CI).", "tab:human", "lccc"))
    print("  -> human_results.tex")


def table4(rows, out: Path):
    spec = {
        "orpheus_base":                ("Orpheus-3B", "no",  "Finglish"),
        "ours_orpheus_finglish":       ("Orpheus-3B", "yes", "Finglish"),
        "ours_orpheus_persian_script": ("Orpheus-3B", "yes", "Persian script"),
    }
    rows_by_model = defaultdict(list)
    for r in rows:
        if r["model"] in spec:
            rows_by_model[r["model"]].append(r)
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["model"] not in spec:
            continue
        for k in ("cer_strict", "wer_strict", "predicted_mos"):
            v = fnum(r, k)
            if np.isfinite(v):
                agg[r["model"]][k].append(v)
        if r.get("predicted_language"):
            agg[r["model"]]["lid"].append(1.0 if r["predicted_language"] == "fa" else 0.0)
    lines = []
    for m, (base, lora, inp) in spec.items():
        d = agg.get(m)
        if not d:
            continue
        lines.append(" & ".join([
            base, lora, inp,
            fmt(corpus_error_rate(rows_by_model[m], "cer_strict")),
            fmt(corpus_error_rate(rows_by_model[m], "wer_strict")),
            fmt(np.mean(d["predicted_mos"]), 2) if d["predicted_mos"] else NA,
            fmt(np.mean(d["lid"]), 3) if d["lid"] else NA]) + " \\\\")
    (out / "ablation_results.tex").write_text(wrap(
        "\\toprule\nBase & LoRA & Input & CER & WER & MOS$_p$ & LID \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule",
        "Ablation: Persian LoRA adaptation and input representation.",
        "tab:ablation", "lllrrrr",
        note="The Persian-script row is not a clean zero-shot condition: 10.5\\% of "
             "training rows contained Persian script because of a data-pipeline "
             "fault, so the model has seen this input form. "
             "\\textbf{Qwen3-TTS is deliberately absent from this table:} every "
             "row here varies one factor against a shared Orpheus-3B backbone, "
             "whereas Qwen3-TTS differs in backbone, codec, and training "
             "regime simultaneously, so it is not an arm of this ablation. It "
             "is reported in the main results and challenge tables instead."))
    print("  -> ablation_results.tex")


def table5(rows, out: Path):
    cat = defaultdict(lambda: defaultdict(list))
    fails = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["dataset"] != "challenge" or not r.get("category"):
            continue
        c = r["category"]
        fails[c][1] += 1
        if str(r.get("generation_success")).lower() != "true":
            fails[c][0] += 1
        for k in ("cer_strict", "wer_strict"):
            v = fnum(r, k)
            if np.isfinite(v):
                cat[c][k].append(v)
        if r.get("predicted_language"):
            cat[c]["lid"].append(1.0 if r["predicted_language"] == "fa" else 0.0)
    if not cat:
        print("  -> category_results.tex skipped (no challenge rows yet)")
        return
    catrows = defaultdict(list)
    for r in rows:
        if r["dataset"] == "challenge" and r.get("category"):
            catrows[r["category"]].append(r)
    def _ck(c):
        v = corpus_error_rate(catrows[c], "cer_strict")
        return -v if np.isfinite(v) else 0
    order = sorted(cat, key=_ck)
    lines = [" & ".join([
        esc(c),
        fmt(corpus_error_rate(catrows[c], "cer_strict")),
        fmt(corpus_error_rate(catrows[c], "wer_strict")),
        fmt(np.mean(cat[c]["lid"]), 3) if cat[c]["lid"] else NA,
        fmt(fails[c][0] / max(fails[c][1], 1) * 100, 1)]) + " \\\\" for c in order]
    # Name the pooled systems explicitly. "All systems pooled" is not auditable
    # on its own -- a reader (and the final audit) cannot otherwise tell whether
    # a given system contributed to these numbers.
    pooled = sorted({r["model"] for rs in catrows.values() for r in rs})
    note = ("Pooled over " + str(len(pooled)) + " systems: "
            + ", ".join(esc(p) for p in pooled) + ". "
            "CER and WER are corpus-level (total edit distance over total "
            "reference length), so a category whose references are very short "
            "can exceed 1.0; see \\texttt{short\\_ambiguous}.")
    (out / "category_results.tex").write_text(wrap(
        "\\toprule\nCategory & CER & WER & LID & Fail\\% \\\\\n\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule",
        "Challenge-set performance by linguistic category, pooled across systems.",
        "tab:category", "lrrrr", note))
    print(f"  -> category_results.tex (pooled over {len(pooled)}: {', '.join(pooled)})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-sample", default="results/per_sample_results.csv")
    ap.add_argument("--config", default="configs/evaluation.yaml")
    ap.add_argument("--speaker", default="results/speaker_similarity.json")
    ap.add_argument("--human", default="results/human_mos_summary.csv")
    ap.add_argument("--exclusions", default="results/leakage_exclusions.json")
    ap.add_argument("--out", default="tables")
    args = ap.parse_args()

    import yaml

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    excl = set(json.loads(Path(args.exclusions).read_text())) if Path(args.exclusions).exists() else set()
    rows = [r for r in csv.DictReader(open(args.per_sample, encoding="utf-8"))
            if r["sample_id"] not in excl]
    speaker = json.loads(Path(args.speaker).read_text()) if Path(args.speaker).exists() else None
    models = sorted({r["model"] for r in rows})

    table1(cfg, None, out)
    table2(rows, models, speaker, out)
    table3(out, args.human)
    table4(rows, out)
    table5(rows, out)
    print(f"\ntables written to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
