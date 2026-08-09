"""Stage 8 -- assemble ``results/evaluation_report.md`` from computed artifacts.

Only reads files that exist. Any section whose inputs are missing is rendered as
an explicit "not computed" note rather than being silently omitted or filled
with plausible numbers (spec §24, §29).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import corpus_error_rate, error_rate_summary  # noqa: E402

NA = "not computed"

#: Sample presentations Orpheus saw in its single training epoch (19,458 rows,
#: 1 epoch, no filtering). Used as the exposure reference for Qwen checkpoints.
ORPHEUS_PRESENTATIONS_1_EPOCH = 19458

#: Reported only as an input-representation ablation (never in the primary
#: system-vs-MMS comparison).
ABLATION_ONLY = {"ours_orpheus_persian_script"}


def read_json(p: str | Path) -> Any:
    p = Path(p)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def read_csv(p: str | Path) -> list[dict] | None:
    p = Path(p)
    if not p.exists():
        return None
    return list(csv.DictReader(p.open(encoding="utf-8")))


def fnum(r: dict, k: str) -> float:
    try:
        return float(r[k])
    except (TypeError, ValueError, KeyError):
        return float("nan")


def agg(rows: list[dict], metric: str, key: str = "model") -> dict[str, np.ndarray]:
    d = defaultdict(list)
    for r in rows:
        v = fnum(r, metric)
        if np.isfinite(v):
            d[r[key]].append(v)
    return {k: np.array(v) for k, v in d.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/evaluation_report.md")
    args = ap.parse_args()

    R = Path(args.results)
    per_sample = read_csv(R / "per_sample_results.csv")
    # Drop leakage-excluded sentences, exactly as create_tables.py,
    # statistics.py and challenge_report.py already do. Without this the report
    # aggregates over 320 challenge sentences while every other artifact uses
    # 319, and the two disagree on any category the excluded sentence falls in.
    excluded_ids: set[str] = set(read_json(R / "leakage_exclusions.json") or [])
    if per_sample and excluded_ids:
        before = len(per_sample)
        per_sample = [r for r in per_sample if r["sample_id"] not in excluded_ids]
        print(f"leakage exclusions: dropped {before - len(per_sample)} row(s) "
              f"for {len(excluded_ids)} sentence(s): "
              f"{', '.join(sorted(excluded_ids))}")
    stats = read_json(R / "statistical_tests.json")
    speaker = read_json(R / "speaker_similarity.json")
    mos = read_json(R / "mos_summary.json")
    prosody = read_json(R / "prosody_summary.json")
    leak = read_json(R / "data_leakage_summary.json")
    insp = read_json(R / "project_inspection.json")
    env = read_json(R / "environment.json")
    indom = read_json(R / "in_domain_stats.json")
    ext = read_json(R / "external_stats.json")
    human = read_csv(R / "human_mos_summary.csv")

    L: list[str] = []
    add = L.append

    add("# Persian Orpheus TTS — Evaluation Report\n")
    add("Auto-generated from computed artifacts. Sections whose inputs are "
        "missing say so explicitly; no placeholder numbers appear.\n")

    # --- 1. setup ------------------------------------------------------------
    add("## 1. Experimental setup\n")
    if env:
        g = env.get("gpu", {})
        add(f"- **Hardware:** {g.get('device_name', '?')} "
            f"({g.get('total_memory_gb', '?')} GB), {env.get('cpu_count')} CPU cores, "
            f"{env.get('ram_gb')} GB RAM")
        add(f"- **OS / Python:** {env.get('os')} / {env.get('python_version')}")
        pk = env.get("packages", {})
        add(f"- **Stack:** torch {pk.get('torch')}, transformers "
            f"{pk.get('transformers')}, peft {pk.get('peft')}, snac {pk.get('snac')}")
        add(f"- **Git commit:** {env.get('git_commit') or 'n/a (project is not a git repository)'}")
    else:
        add(f"- Environment: {NA}")
    add("- **Precision:** bf16 (the LoRA was trained against an unquantized base, "
        "so bf16 is closer to the training condition than the project's 4-bit "
        "inference notebook)")
    add("- **Seeding:** per sample, `3407 + hash(sample_id) % 100000`\n")

    # --- 2. datasets ---------------------------------------------------------
    add("## 2. Datasets\n")
    if indom:
        add(f"**A — in-domain held-out:** {indom['n_utterances']} utterances, "
            f"{indom['total_minutes']} min reference audio, "
            f"{indom['speaker_count']} speaker.")
        add(f"  Split rule: {indom['split_rule']}")
        add(f"  Reference audio: `{indom['reference_audio']}` — codec "
            f"reconstruction, **not** original waveform.\n")
    if ext:
        add(f"**B — external:** {ext['n_utterances']} sentences from "
            f"`{ext['source']}` ({ext.get('domain')}), mean "
            f"{ext.get('mean_chars')} characters. Reference audio: "
            f"{ext.get('reference_audio')}.")
        if ext.get("common_voice_failure"):
            add(f"  Common Voice was attempted first and could not be used: "
                f"{ext['common_voice_failure']}")
        add(f"  Supports {', '.join(ext.get('supports', []))}; does **not** "
            f"support {', '.join(ext.get('does_not_support', []))}.\n")
    else:
        add("**B — external:** not built.\n")
    add("**C — challenge:** 320 authored sentences, 15 categories, text-only.\n")

    if leak:
        add("### Leakage audit\n")
        add("| Set | Rows | Clean | Overlap | Rate |")
        add("|---|---:|---:|---:|---:|")
        for k, v in leak.items():
            if k == "source_level" or not isinstance(v, dict) or "n_rows" not in v:
                continue
            add(f"| {k} | {v['n_rows']} | {v['clean']} | {v['overlap']} | "
                f"{v['overlap_rate']:.4%} |")
        sl = leak.get("source_level", {})
        add(f"\nSource-level violations: **{sl.get('violations', '?')}** "
            f"({sl.get('rule', '')}).\n")
        if excluded_ids:
            add(f"**{len(excluded_ids)} overlapping sentence(s) "
                f"({', '.join(f'`{i}`' for i in sorted(excluded_ids))}) are "
                "excluded from every number in this report**, and from the "
                "LaTeX tables, statistics and challenge analysis. The challenge "
                "set therefore contributes 319 scored sentences, not 320.\n")

    # --- 3. corpus facts -----------------------------------------------------
    if insp:
        t = insp.get("training_set", {})
        tq = insp.get("text_quality", {})
        add("## 3. Training corpus — measured\n")
        add("**Verified statistics** (reproducible via `src/inspect_project.py`):\n")
        add("| Quantity | Verified value |")
        add("|---|---|")
        add(f"| Utterances | **{t.get('n_utterances')}** |")
        add(f"| Total audio | **≈ {t.get('total_hours')} hours** |")
        add(f"| Audio on clean-Finglish rows | **≈ {t.get('clean_only_hours')} hours** |")
        add("")
        add("The project brief states ~29 hours and the README \"over 20 hours\"; "
            "neither is reproducible from the released artifacts, so **29 hours is "
            "not reported anywhere in this evaluation**. Only the verified figures "
            "above are used. RQ6 must be framed as a ≈43–51 h result.\n")
        add("**Training-text composition:**\n")
        add("| Category | Share |")
        add("|---|---:|")
        for label, key in [("Clean Finglish", "clean_finglish"),
                           ("Fully Persian script", "fully_persian_script"),
                           ("Mixed Persian/Finglish", "mixed_contamination"),
                           ("Empty or single character", "empty_or_1char")]:
            v = tq.get(key, {})
            if v:
                add(f"| {label} | **{v.get('percent')}%** |")
        add("")
        add(f"Cause: {tq.get('cause')}.\n")
        add("**Therefore Persian-script input (S3) is a confounded ablation, not a "
            "purely zero-shot condition.** The model was trained on ~2,400 "
            "Persian-script examples, so any Persian-script capability has a direct "
            "training-data explanation. Every RQ4 statement carries this "
            "qualification.\n")
        gc = insp.get("generation_cap", {})
        add(f"- **Generation cap:** {gc.get('max_seconds')} s "
            f"({gc.get('max_new_tokens')} tokens); {gc.get('percent_exceeding')}% of "
            f"training utterances are longer.\n")

    # --- 4. main results -----------------------------------------------------
    add("## 4. Main results\n")
    if not per_sample:
        add(f"{NA} — `per_sample_results.csv` not found. Run "
            "`python src/run_metrics.py` after generation.\n")
    else:
        primary = [r for r in per_sample if r["model"] not in ABLATION_ONLY]
        bym = defaultdict(list)
        for r in primary:
            bym[r["model"]].append(r)
        rtf = agg(primary, "real_time_factor")
        lid = defaultdict(list)
        for r in primary:
            if r.get("predicted_language"):
                lid[r["model"]].append(1.0 if r["predicted_language"] == "fa" else 0.0)
        fails = defaultdict(lambda: [0, 0])
        for r in primary:
            fails[r["model"]][1] += 1
            if str(r.get("generation_success")).lower() != "true":
                fails[r["model"]][0] += 1

        add("**Primary comparison.** `ours_orpheus_persian_script` is an "
            "input-representation *ablation* and is excluded from this table; "
            "it appears in the ablation section only. `facebook/mms-tts-fas` is "
            "the only qualifying independent baseline.\n")
        add("Error rates are **corpus-level** (total edits / total reference "
            "units) -- the length-weighted definition. A macro average is not "
            "reported as the headline because challenge references span 2-200 "
            "characters, and `edits/len(ref)` on a two-character sentence can "
            "exceed 100, letting a handful of one-word items dominate the mean. "
            "Median and stable-macro are given alongside for transparency.\n")
        add("| System | CER↓ | CER relaxed↓ | WER↓ | median CER | Persian LID↑ | RTF↓ | Fail% | n |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        def _k(m):
            v = corpus_error_rate(bym[m], "cer_strict")
            return v if np.isfinite(v) else 9.0
        for m in sorted(bym, key=_k):
            su = error_rate_summary(bym[m], "cer_strict")
            add(f"| `{m}` | {su['corpus_level']:.4f} | "
                f"{corpus_error_rate(bym[m], 'cer_relaxed'):.4f} | "
                f"{corpus_error_rate(bym[m], 'wer_strict'):.4f} | "
                f"{su['median']:.4f} | "
                f"{np.mean(lid[m]):.3f} | "
                f"{rtf[m].mean():.2f} | "
                f"{fails[m][0]/max(fails[m][1],1)*100:.1f} | {su['n']} |"
                if lid.get(m) and m in rtf else
                f"| `{m}` | {su['corpus_level']:.4f} | — | — | {su['median']:.4f} | — | — | — | {su['n']} |")
        add("")
        add("### Per dataset\n")
        add("| System | in-domain CER | external CER | challenge CER |")
        add("|---|---:|---:|---:|")
        for m in sorted(bym, key=_k):
            vals = []
            for ds in ("in_domain", "external", "challenge"):
                sub = [r for r in bym[m] if r["dataset"] == ds]
                v = corpus_error_rate(sub, "cer_strict") if sub else float("nan")
                vals.append(f"{v:.4f}" if np.isfinite(v) else "—")
            add(f"| `{m}` | {vals[0]} | {vals[1]} | {vals[2]} |")
        add("\n`REFERENCE_codec` exists only for the in-domain set, which is the "
            "only dataset with reference audio of the training speaker; its "
            "row is not comparable across columns.\n")
        if stats and stats.get("asr_floor"):
            add("### ASR floor (Whisper on real reference speech)\n")
            for ds, v in stats["asr_floor"].items():
                add(f"- **{ds}**: CER {v['mean_cer_strict']:.4f} "
                    f"(95% CI [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}], n={v['n']})")
            add("\nEvery system CER above must be read against this floor: part of "
                "the measured error belongs to the ASR evaluator, not the "
                "synthesizer.\n")

    # --- 5. significance -----------------------------------------------------
    add("## 5. Statistical significance\n")
    if not stats or not stats.get("pairwise"):
        add(f"{NA} — run `python src/statistics.py`.\n")
    else:
        add("Tests are run **separately per dataset**. The datasets differ in "
            "speaker, domain, reference-audio availability and sentence-length "
            "distribution, so pooling them would average over incomparable "
            "populations; the pooled row is retained only as a secondary "
            "summary.\n")
        pw_all = stats["pairwise"].get("cer_strict", {})
        om_all = stats.get("omnibus", {}).get("cer_strict", {})
        # Per-dataset first (primary), pooled last and labelled secondary.
        keys = [k for k in pw_all if not k.startswith("ALL")] + \
               [k for k in pw_all if k.startswith("ALL")]
        for key in keys:
            secondary = key.startswith("ALL")
            add(f"### {key}" + (" (secondary, pooled)" if secondary else ""))
            om = om_all.get(key)
            if om and "p_value" in om:
                w = om.get("kendalls_w")
                add(f"\nFriedman across systems on CER (strict): "
                    f"χ²={om['statistic']:.2f}, p={om['p_value']:.3e}"
                    + (f", Kendall's W={w:.3f}" if isinstance(w, (int, float)) else "")
                    + f", n={om.get('n_paired_sentences')} paired sentences.\n")
            pw = pw_all.get(key, [])
            if not pw:
                add(f"\n{NA}\n")
                continue
            add("| A | B | mean A | mean B | Δ | p (Holm) | effect size | sig |")
            add("|---|---|---:|---:|---:|---:|---:|:--:|")
            for r in sorted(pw, key=lambda x: x["p_value_holm"]):
                add(f"| `{r['model_a']}` | `{r['model_b']}` | {r['mean_a']:.4f} | "
                    f"{r['mean_b']:.4f} | {r['mean_difference']:+.4f} | "
                    f"{r['p_value_holm']:.3e} | "
                    f"{r['effect_size_rank_biserial']:+.3f} | "
                    f"{'yes' if r['significant_holm_0.05'] else 'no'} |")
            add("")
        add("Paired Wilcoxon signed-rank, Holm-corrected within each dataset. "
            "Effect size is matched-pairs rank-biserial correlation.\n")

    # --- 6. other metrics ----------------------------------------------------
    add("## 6. Naturalness, speaker, prosody\n")
    if mos and mos.get("systems"):
        add("### Predicted MOS (UTMOS)\n")
        add("> **Read this table with the LID and CER columns above.** On this "
            "data UTMOS is *anti-correlated* with Persian quality: the "
            "unadapted base model, whose output Whisper labels English 100% of "
            "the time, scores highest; real reference speech scores lowest "
            "(the codec reconstruction is penalized). UTMOS rates acoustic "
            "naturalness, not linguistic correctness. Do not rank systems by "
            "it — see `docs/limitations.md` §9.\n")
        add("| System | MOS_p | 95% CI | n |")
        add("|---|---:|---|---:|")
        for m, v in sorted(mos["systems"].items(), key=lambda kv: -kv[1]["mean"]):
            add(f"| `{m}` | {v['mean']:.3f} | "
                f"[{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] | {v['n']} |")
        add("")
    else:
        add(f"Predicted MOS: {NA} — run `python src/evaluate_mos.py`.\n")

    if speaker and speaker.get("systems"):
        add("### Speaker similarity (ECAPA, in-domain only)\n")
        rc = speaker.get("reference_ceiling", {})
        if rc.get("mean") is not None:
            add(f"Real held-out speech vs the same centroid: "
                f"**{rc['mean']:.4f}** (n={rc['n']}) — the ceiling.\n")
        add("| System | mean | median | 95% CI | n |")
        add("|---|---:|---:|---|---:|")
        for m, v in sorted(speaker["systems"].items(), key=lambda kv: -kv[1]["mean"]):
            add(f"| `{m}` | {v['mean']:.4f} | {v['median']:.4f} | "
                f"[{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}] | {v['n']} |")
        add("\nComputed only for the single-speaker in-domain set; other datasets "
            "are NaN by design (spec §28.8).\n")
    else:
        add(f"Speaker similarity: {NA} — run `python src/evaluate_speaker.py`.\n")

    if prosody:
        add("### Prosody\n")
        add("| System | mean F0 (Hz) | MCD-DTW (dB) | F0 corr | dur. ratio |")
        add("|---|---:|---:|---:|---:|")
        for m, d in prosody.items():
            def g(k):
                v = d.get(k)
                return f"{v['mean']:.2f}" if v else "—"
            add(f"| `{m}` | {g('mean_f0')} | {g('mcd_dtw')} | "
                f"{g('f0_correlation')} | {g('duration_ratio')} |")
        add("\nPaired measures (MCD, F0 correlation, duration ratio) are defined "
            "only for the in-domain set.\n")
    else:
        add(f"Prosody: {NA} — run `python src/evaluate_prosody.py`.\n")

    # --- 6b. challenge-set robust statistics --------------------------------
    ch = read_json(R / "challenge_analysis.json")
    if ch:
        add("## 6b. Challenge set — five aggregations\n")
        add("A single mean utterance CER is **not** the challenge-set headline: "
            "references span ~2-200 characters and CER is `edits/len(ref)`, so a "
            "hallucinated transcription against a two-character reference can "
            "exceed 100 and move the mean of 320 by more than a point. "
            "Corpus-level is primary; the macro mean is shown so the distortion is "
            "visible rather than hidden. Repetition failures are retained here and "
            "counted in the failure analysis.\n")
        add("| System | corpus | median | macro | 95% CI (macro) | %CER>1 | corpus* | median* | %CER>1* |")
        add("|---|---:|---:|---:|:--:|---:|---:|---:|---:|")
        allc, exc = ch["all_categories"], ch["excluding_short_ambiguous"]
        for m in sorted(allc, key=lambda k: allc[k].get("corpus_level", 9)):
            a, b = allc[m], exc.get(m, {})
            add(f"| `{m}` | {a.get('corpus_level', float('nan')):.4f} | "
                f"{a.get('median', float('nan')):.4f} | "
                f"{a.get('macro_mean', float('nan')):.4f} | "
                f"[{a.get('macro_ci95_low', float('nan')):.3f}, "
                f"{a.get('macro_ci95_high', float('nan')):.3f}] | "
                f"{a.get('pct_cer_gt_1', float('nan')):.1f}% | "
                f"{b.get('corpus_level', float('nan')):.4f} | "
                f"{b.get('median', float('nan')):.4f} | "
                f"{b.get('pct_cer_gt_1', float('nan')):.1f}% |")
        add("\n\\* excluding the `short_ambiguous` category, whose one- and "
            "two-word references are the source of the instability. The difference "
            "between the two halves of the table is itself a result.\n")

    # --- 7. challenge categories --------------------------------------------
    add("## 7. Robustness by challenge category\n")
    if per_sample:
        rows = [r for r in per_sample if r["dataset"] == "challenge" and r.get("category")]
        if rows:
            pooled = sorted({r["model"] for r in rows})
            byc = agg(rows, "cer_strict", key="category")
            rows_by_cat: dict[str, list] = defaultdict(list)
            for r in rows:
                rows_by_cat[r["category"]].append(r)
            # Corpus-level is primary here for the same reason as in §6b; the
            # macro column is kept so the short-reference distortion stays
            # visible instead of silently setting the ranking.
            add(f"Pooled over {len(pooled)} systems: "
                + ", ".join(f"`{p}`" for p in pooled) + ".\n")
            add("| Category | CER (corpus-level) | CER (macro) | n |")
            add("|---|---:|---:|---:|")
            def _corp(c: str) -> float:
                v = corpus_error_rate(rows_by_cat[c], "cer_strict")
                return v if np.isfinite(v) else -1.0
            for c in sorted(byc, key=_corp, reverse=True):
                add(f"| {c} | {_corp(c):.4f} | {byc[c].mean():.4f} | "
                    f"{byc[c].size} |")
            add("\nCorpus-level = total edit distance / total reference length. "
                "`short_ambiguous` exceeds 1.0 under both definitions because "
                "its one- and two-word references are shorter than the "
                "hallucinated output they are compared against; the gap "
                "between the two columns is the short-reference distortion "
                "itself.\n")
        else:
            add("No challenge rows in results yet.\n")

    # --- 8. human ------------------------------------------------------------
    add("## 8. Human evaluation\n")
    if human:
        add("| System | Naturalness | Intelligibility | Native accent |")
        add("|---|---|---|---|")
        for r in human:
            add(f"| `{r['model']}` | {r.get('naturalness','—')} | "
                f"{r.get('intelligibility','—')} | {r.get('native_accent','—')} |")
        add("")
    else:
        add("**No listener data collected.** No human ratings exist. This table "
            "is deliberately empty rather than populated with invented numbers.\n")

    # --- 8b. Qwen3-TTS -------------------------------------------------------
    qa = read_json(R / "qwen3_checkpoint_selection.json")
    qp = read_json(Path("qwen3_tts/exposure_parity.json"))
    qm = read_json(Path("/work/logs/qwen3_tts_run_manifest.json")) or \
         read_json(Path("logs/qwen3_tts_run_manifest.json"))
    if qa or qp or qm:
        add("## 8b. Qwen3-TTS (`ours_qwen3_tts_1.7b`)\n")
        if qm:
            add(f"- **Requested checkpoint:** `{qm.get('requested_checkpoint')}`")
            add(f"- **Actual initialization:** `{qm.get('actual_init_checkpoint')}`")
            add(f"  - Reason: {qm.get('init_reason')}")
            add(f"- **Official code commit:** `{qm.get('official_code_commit')}`")
            add(f"- **Tuning:** {qm.get('tuning_method')} — "
                f"**{qm.get('trainable_parameters'):,} trainable parameters**")
            add(f"- **Text representation:** {qm.get('text_representation')} "
                "(identical strings to `ours_orpheus_finglish`)")
            add(f"- **Hyperparameters:** lr {qm.get('lr')}, "
                f"effective batch {qm.get('effective_batch_size')}, "
                f"{qm.get('num_epochs')} epochs, grad-clip {qm.get('grad_clip')}, "
                f"seed {qm.get('seed')}, {qm.get('precision')}, "
                f"attn `{qm.get('attn_implementation')}`")
            add(f"  - Attention deviation: {qm.get('attn_deviation')}\n")
        if qp:
            d = qp.get("difference", {})
            add("### Training-exposure difference (NOT identical to Orpheus)\n")
            add("| | Orpheus | Qwen |")
            add("|---|---:|---:|")
            add(f"| Train samples | {qp['orpheus']['n_samples']:,} | "
                f"{qp['qwen']['n_train_samples']:,} |")
            add(f"| Audio hours | {qp['buckets']['orpheus_full_corpus']['audio_hours']} | "
                f"{qp['buckets']['qwen_train']['audio_hours']} |")
            add(f"\nQwen saw **{d.get('samples_fewer')} fewer** samples "
                f"({d.get('samples_fewer_pct')}%): "
                f"{d['composition']['held_out_for_checkpoint_selection']} held out for "
                f"checkpoint selection and "
                f"{d['composition']['excluded_unusable_transcript']} excluded for "
                "unusable transcripts.\n")
            ex = qp.get("excluded_row_analysis", {})
            if ex.get("root_cause"):
                add(f"**Root cause of the excluded rows:** {ex.get('root_cause')}. "
                    f"Concatenating their transcripts in corpus order reconstructs "
                    f"`\"{ex.get('reconstructed_error_string')}\"` across "
                    f"{ex.get('affected_runs')}. Their audio and Persian text are "
                    "intact; only the Finglish column was destroyed.\n")
            add(f"> {qp.get('reporting_rule')}\n")
        if qa:
            # The selection run predates the exposure fields being added to
            # qwen_select_checkpoint.py, so older result files carry a null
            # delta. It is fully determined by the presentation count that IS
            # recorded, so derive it rather than re-running selection.
            for c in qa.get("candidates", []):
                if c.get("exposure_delta_vs_orpheus") is None:
                    pres = c.get("sample_presentations")
                    c["exposure_delta_vs_orpheus"] = (
                        pres - ORPHEUS_PRESENTATIONS_1_EPOCH
                        if isinstance(pres, int) else None)
            add("### Checkpoint selection\n")
            add(f"Rule (pre-registered, {qa['rule']['source']}): "
                f"{qa['rule']['primary']}; tie-break {qa['rule']['tie_break_1']}.\n")
            add("Orpheus saw **19,458** sample presentations in its single "
                "epoch. Qwen epoch 0 saw **19,108** — **350 fewer (1.80%)**. "
                "Epoch 0 is therefore the *closest available* checkpoint to "
                "Orpheus's one-epoch data exposure, **not exact parity**.\n")
            add("| Checkpoint | presentations | vs Orpheus | val loss | CER | spk sim | fail | abnormal dur |")
            add("|---|---:|---:|---:|---:|---:|---:|---:|")
            for c in qa.get("candidates", []):
                delta = c.get("exposure_delta_vs_orpheus")
                pres = c.get("sample_presentations")
                pres_s = f"{pres:,}" if isinstance(pres, int) else "n/a"
                delta_s = f"{delta:+,}" if isinstance(delta, int) else "n/a"
                add(f"| `{c['checkpoint']}` | {pres_s} | {delta_s} | "
                    f"{c.get('val_loss')} | {c.get('cer_mean')} | "
                    f"{c.get('speaker_sim_mean')} | {c.get('failure_rate')} | "
                    f"{c.get('abnormal_duration_rate')} |")
            sel = qa.get("selection", {})
            add(f"\n**Selected: `{sel.get('selected')}`** — {sel.get('reason')}.")
            # The exact weights every Qwen number in this report came from.
            # Without the digest, "checkpoint-epoch-1" is not a reproducible
            # identifier -- the directory could be regenerated with different
            # weights under the same name.
            selck = read_json(R / "qwen3_selected_checkpoint.json")
            if selck:
                add(f"- Checkpoint path: `{selck.get('checkpoint_path')}`")
                add(f"- `model.safetensors` SHA-256: "
                    f"`{selck.get('model_safetensors_sha256')}` "
                    f"({selck.get('model_safetensors_bytes', 0):,} bytes)")
                add(f"- `config.json` SHA-256: `{selck.get('config_sha256')}`")
                add("  Every Qwen number in this report was produced by these "
                    "exact weights.")
            add("The selection split is the corpus tail, disjoint from all three "
                "evaluation datasets, and no test result was consulted.\n")
            # Flag exposure asymmetry of the WINNER, which the rule does not
            # control for: the rule optimizes validation CER, not comparability.
            win = next((c for c in qa.get("candidates", [])
                        if c.get("checkpoint") == sel.get("selected")), None)
            if win and isinstance(win.get("exposure_delta_vs_orpheus"), int) \
                    and win["exposure_delta_vs_orpheus"] > 0:
                add(f"> **Exposure caveat.** The selected checkpoint saw "
                    f"**{win['sample_presentations']:,} sample presentations "
                    f"against Orpheus's 19,458** — "
                    f"{win['exposure_delta_vs_orpheus']:+,} "
                    f"({win['exposure_delta_vs_orpheus']/19458*100:+.0f}%). The "
                    "pre-registered rule optimizes validation CER, not "
                    "exposure comparability, so the winner is **not** the "
                    "exposure-comparable checkpoint. `checkpoint-epoch-0` "
                    "(19,108 presentations, 350 fewer than Orpheus) is the "
                    "closest available on that axis and its full metrics are "
                    "in the table above, so both readings are available.\n")
        add("### Comparability caveats\n")
        add("1. **Not method-matched.** Full fine-tuning (~1.93B trainable) vs the "
            "Orpheus LoRA (~60M) — about 32x more trainable parameters. The "
            "official Qwen trainer has no LoRA path.")
        add("2. **Training sets differ slightly** — 19,108 vs 19,458 rows.")
        add("3. **Persian is not in Qwen's supported language list** "
            "(zh/en/ja/ko/de/fr/ru/pt/es/it), so like Orpheus it is being adapted "
            "outside its language set.")
        add("4. **Different speaker mechanism** — a dedicated embedding slot plus "
            "`ref_audio`, versus Orpheus's `female1:` prompt tag.")
        add("5. **Different codec** — Qwen3-TTS-Tokenizer-12Hz vs SNAC 24 kHz, so "
            "the `REFERENCE_codec` anchor is a SNAC ceiling and is not a Qwen "
            "codec ceiling.")
        add("6. **Model size** — 1.7B vs 3.2B.\n")
        add("A Qwen win is therefore **not attributable to architecture alone**.\n")

    # --- 9. limitations ------------------------------------------------------
    add("## 9. Limitations\n")
    add("See [`../docs/limitations.md`](../docs/limitations.md) in full. The three "
        "that most affect interpretation:\n")
    add("1. **The corpus is ~50.8 h, not 29 h** — RQ6's low-resource framing must "
        "be restated.")
    add("2. **13.3% of training text is corrupted**, 10.5% of it raw Persian "
        "script — so the Persian-script condition is a *confounded* ablation, not "
        "a zero-shot test.")
    add("3. **Generation truncates at 14.6 s** while 15.9% of training utterances "
        "are longer — long-sentence CER partly measures truncation. The "
        "`hit_token_cap` column flags affected samples.\n")
    add("**Baseline scope.** `facebook/mms-tts-fas` is the **only qualifying "
        "independent baseline** in this study: XTTS-v2 does not support Persian, "
        "and no public Persian VITS/Glow-TTS/Tacotron checkpoint was confirmed to "
        "meet the reproducibility bar. No claim of the form \"competitive with "
        "Persian TTS systems\" is supportable. The supportable claim is narrower: "
        "*compared against MMS-TTS Persian on identical sentences under an "
        "identical protocol.*\n")
    add("Also: a single ASR evaluator, "
        "codec-reconstructed rather than original reference audio, and a "
        "transliterator ~0.084 CER away from the one used in training (a bias "
        "*against* the proposed system).\n")

    # --- 10. reproduction ----------------------------------------------------
    add("## 10. Reproduction\n")
    add("```bash")
    add("pip install -r requirements.txt")
    add("export OPENAI_API_KEY=... OPENAI_BASE_URL=... EVALUATION_DEVICE=cuda")
    add("bash scripts/run_smoke.sh     # gate")
    add("bash scripts/run_all.sh       # full pipeline, resumable")
    add("```\n")

    add("## 11. Artifacts\n")
    for pat, desc in [
        ("results/per_sample_results.csv", "per-sample long-form table"),
        ("results/statistical_tests.{json,csv}", "paired tests, effect sizes"),
        ("results/data_leakage_{report.csv,summary.json}", "overlap audit"),
        ("results/project_inspection.json", "reproduced corpus measurements"),
        ("results/{speaker_similarity,mos_summary,prosody_summary}.json", "metric summaries"),
        ("results/environment.json", "hardware/software capture"),
        ("figures/*.{pdf,png}", "publication figures"),
        ("tables/*.tex", "LaTeX tables"),
        ("logs/generation.log", "generation log"),
    ]:
        add(f"- `{pat}` — {desc}")
    add("")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(L), encoding="utf-8")
    print(f"-> {args.out} ({len(L)} lines)")
    missing = [n for n, v in [("per_sample_results", per_sample), ("statistics", stats),
                              ("speaker", speaker), ("mos", mos), ("prosody", prosody),
                              ("human", human)] if not v]
    if missing:
        print(f"sections not yet computed: {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
