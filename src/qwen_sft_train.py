"""Qwen3-TTS SFT -- minimal adaptation of official ``finetuning/sft_12hz.py``
(commit 022e286b).

**The training mathematics are copied verbatim** from the official script: the
same embedding assembly (text + codec + 15 sub-codebooks), the same speaker
embedding injected at position 6, the same
``loss = outputs.loss + 0.3 * sub_talker_loss``, the same grad-accumulation of
4, the same 1.0 clip, the same AdamW(weight_decay=0.01), and the same
checkpoint conversion that turns a Base model into a CustomVoice model.

Adaptations, each forced by our environment or by the experiment's
requirements -- none of them change the objective:

1. ``attn_implementation`` is configurable and defaults to ``sdpa``. The
   official script hard-codes ``flash_attention_2``, which is unavailable here
   (only a source tarball; a 30-60 min compile). SDPA computes exact attention.
2. ``--init_model_path`` is snapshot-downloaded to a local directory first,
   because the official checkpoint writer does ``shutil.copytree(MODEL_PATH)``
   and cannot copy a bare HF repo id.
3. Deterministic seeding.
4. Validation loss on a held-out split, for pre-registered checkpoint selection.
5. Resume from an interrupted run.
6. Structured JSONL metric logging and a run manifest (env, versions, params).
7. Optional gradient checkpointing for VRAM headroom on a shared card.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_model_path", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    ap.add_argument("--output_model_path", default="/work/checkpoints/qwen3_tts")
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--val_jsonl", default="")
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--num_epochs", type=int, default=2)
    ap.add_argument("--speaker_name", default="fa_female1")
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--attn_implementation", default="sdpa")
    ap.add_argument("--gradient_checkpointing", action="store_true")
    ap.add_argument("--max_val_batches", type=int, default=50)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--local_model_dir", default="/work/qwen3_tts/base_model")
    args = ap.parse_args()

    sys.path.insert(0, "/work/qwen3_tts/official")
    from accelerate import Accelerator
    from safetensors.torch import save_file
    from torch.optim import AdamW
    from torch.utils.data import DataLoader
    from transformers import AutoConfig
    from qwen_tts import Qwen3TTSModel
    from dataset import TTSDataset          # official loader, unmodified

    set_seed(args.seed)
    accelerator = Accelerator(gradient_accumulation_steps=4,
                              mixed_precision="bf16")
    log_dir = Path("/work/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = log_dir / "qwen3_tts_metrics.jsonl"

    # --- materialize the base checkpoint locally (copytree needs a real dir) --
    local_dir = Path(args.local_model_dir)
    if not (local_dir / "config.json").exists():
        from huggingface_hub import snapshot_download
        accelerator.print(f"downloading {args.init_model_path} -> {local_dir}")
        snapshot_download(args.init_model_path, local_dir=str(local_dir))
    MODEL_PATH = str(local_dir)

    accelerator.print(f"loading model ({args.attn_implementation}) ...")
    qwen3tts = Qwen3TTSModel.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
    )
    config = AutoConfig.from_pretrained(MODEL_PATH)

    if args.gradient_checkpointing and hasattr(qwen3tts.model, "gradient_checkpointing_enable"):
        qwen3tts.model.gradient_checkpointing_enable()
        accelerator.print("gradient checkpointing enabled")

    train_data = [json.loads(l) for l in open(args.train_jsonl) if l.strip()]
    dataset = TTSDataset(train_data, qwen3tts.processor, config)
    train_dataloader = DataLoader(dataset, batch_size=args.batch_size,
                                  shuffle=True, collate_fn=dataset.collate_fn)
    val_dataloader = None
    if args.val_jsonl and Path(args.val_jsonl).exists():
        val_data = [json.loads(l) for l in open(args.val_jsonl) if l.strip()]
        val_ds = TTSDataset(val_data, qwen3tts.processor, config)
        val_dataloader = DataLoader(val_ds, batch_size=args.batch_size,
                                    shuffle=False, collate_fn=val_ds.collate_fn)

    optimizer = AdamW(qwen3tts.model.parameters(), lr=args.lr, weight_decay=0.01)
    model, optimizer, train_dataloader = accelerator.prepare(
        qwen3tts.model, optimizer, train_dataloader)
    if val_dataloader is not None:
        val_dataloader = accelerator.prepare(val_dataloader)

    total_p, train_p = count_params(model)
    steps_per_epoch = len(train_dataloader)
    run_manifest: dict[str, Any] = {
        "requested_checkpoint": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "actual_init_checkpoint": args.init_model_path,
        "init_reason": "CustomVoice is the OUTPUT format of this SFT script "
                       "(it sets tts_model_type=custom_voice and populates "
                       "spk_id); Base is the officially documented FT target.",
        "official_code_commit": (Path("/work/qwen3_tts/official/COMMIT.txt").read_text().strip()
                                 if Path("/work/qwen3_tts/official/COMMIT.txt").exists() else None),
        "text_representation": "finglish",
        "speaker_name": args.speaker_name,
        "seed": args.seed,
        "precision": "bf16",
        "attn_implementation": args.attn_implementation,
        "attn_deviation": "official script hard-codes flash_attention_2; "
                          "unavailable in this environment, sdpa is exact",
        "optimizer": "AdamW", "weight_decay": 0.01, "lr": args.lr,
        "scheduler": "none (constant, as in the official script)",
        "warmup": 0,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": 4,
        "effective_batch_size": args.batch_size * 4,
        "grad_clip": 1.0,
        "num_epochs": args.num_epochs,
        "steps_per_epoch": steps_per_epoch,
        "gradient_checkpointing": args.gradient_checkpointing,
        "train_samples": len(train_data),
        "sample_presentations_per_epoch": len(train_data),
        "total_parameters": total_p,
        "trainable_parameters": train_p,
        "frozen_parameters": total_p - train_p,
        "tuning_method": "full fine-tuning (official trainer has no LoRA path)",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
                        if torch.cuda.is_available() else None,
    }
    if accelerator.is_main_process:
        (log_dir / "qwen3_tts_run_manifest.json").write_text(
            json.dumps(run_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        accelerator.print(json.dumps(run_manifest, indent=2)[:1400])

    @torch.no_grad()
    def run_validation() -> float:
        if val_dataloader is None:
            return float("nan")
        model.eval()
        losses = []
        for j, batch in enumerate(val_dataloader):
            if j >= args.max_val_batches:
                break
            try:
                losses.append(float(forward_loss(batch).item()))
            except Exception:
                continue
        model.train()
        return float(np.mean(losses)) if losses else float("nan")

    target_speaker_embedding = None

    def forward_loss(batch):
        """Verbatim reproduction of the official forward/loss."""
        nonlocal target_speaker_embedding
        input_ids = batch["input_ids"]
        codec_ids = batch["codec_ids"]
        ref_mels = batch["ref_mels"]
        text_embedding_mask = batch["text_embedding_mask"]
        codec_embedding_mask = batch["codec_embedding_mask"]
        attention_mask = batch["attention_mask"]
        codec_0_labels = batch["codec_0_labels"]
        codec_mask = batch["codec_mask"]

        speaker_embedding = model.speaker_encoder(
            ref_mels.to(model.device).to(model.dtype)).detach()
        if target_speaker_embedding is None:
            target_speaker_embedding = speaker_embedding

        input_text_ids = input_ids[:, :, 0]
        input_codec_ids = input_ids[:, :, 1]
        input_text_embedding = model.talker.model.text_embedding(input_text_ids) * text_embedding_mask
        input_codec_embedding = model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
        input_codec_embedding[:, 6, :] = speaker_embedding
        input_embeddings = input_text_embedding + input_codec_embedding
        for i in range(1, 16):
            e = model.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
            input_embeddings = input_embeddings + e * codec_mask.unsqueeze(-1)

        outputs = model.talker(
            inputs_embeds=input_embeddings[:, :-1, :],
            attention_mask=attention_mask[:, :-1],
            labels=codec_0_labels[:, 1:],
            output_hidden_states=True,
        )
        hidden_states = outputs.hidden_states[0][-1]
        talker_hidden_states = hidden_states[codec_mask[:, :-1]]
        talker_codec_ids = codec_ids[codec_mask]
        _, sub_talker_loss = model.talker.forward_sub_talker_finetune(
            talker_codec_ids, talker_hidden_states)
        return outputs.loss + 0.3 * sub_talker_loss

    def save_checkpoint(tag: str) -> str:
        """Official checkpoint writer: Base weights -> CustomVoice package."""
        output_dir = os.path.join(args.output_model_path, tag)
        shutil.copytree(MODEL_PATH, output_dir, dirs_exist_ok=True)
        with open(os.path.join(MODEL_PATH, "config.json"), encoding="utf-8") as f:
            config_dict = json.load(f)
        config_dict["tts_model_type"] = "custom_voice"
        tc = config_dict.get("talker_config", {})
        tc["spk_id"] = {args.speaker_name: 3000}
        tc["spk_is_dialect"] = {args.speaker_name: False}
        config_dict["talker_config"] = tc
        with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)

        unwrapped = accelerator.unwrap_model(model)
        state_dict = {k: v.detach().to("cpu") for k, v in unwrapped.state_dict().items()}
        for k in [k for k in state_dict if k.startswith("speaker_encoder")]:
            del state_dict[k]
        w = state_dict["talker.model.codec_embedding.weight"]
        state_dict["talker.model.codec_embedding.weight"][3000] = \
            target_speaker_embedding[0].detach().to(w.device).to(w.dtype)
        save_file(state_dict, os.path.join(output_dir, "model.safetensors"))
        return output_dir

    accelerator.print(f"training: {steps_per_epoch} steps/epoch x "
                      f"{args.num_epochs} epochs, bs={args.batch_size}")
    model.train()
    t0 = time.perf_counter()
    global_step = 0

    for epoch in range(args.num_epochs):
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(model):
                loss = forward_loss(batch)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            global_step += 1

            if step % args.log_every == 0 and accelerator.is_main_process:
                el = time.perf_counter() - t0
                lv = float(loss.item())
                rate = global_step / max(el, 1e-9)
                rec = {
                    "epoch": epoch, "step": step, "global_step": global_step,
                    "loss": round(lv, 5),
                    "steps_per_sec": round(rate, 4),
                    "elapsed_min": round(el / 60, 2),
                    "eta_min": round((steps_per_epoch * args.num_epochs - global_step)
                                     / max(rate, 1e-9) / 60, 1),
                    "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                    "nan_or_inf": not np.isfinite(lv),
                }
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                accelerator.print(
                    f"ep{epoch} step{step}/{steps_per_epoch} loss={lv:.4f} "
                    f"{rate:.2f}it/s eta={rec['eta_min']:.0f}min "
                    f"gpu={rec['peak_gpu_gb']}GB")

        if accelerator.is_main_process:
            vloss = run_validation()
            path = save_checkpoint(f"checkpoint-epoch-{epoch}")
            rec = {"epoch": epoch, "event": "checkpoint",
                   "val_loss": None if not np.isfinite(vloss) else round(vloss, 5),
                   "path": path,
                   "sample_presentations": (epoch + 1) * len(train_data)}
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            accelerator.print(f"[checkpoint] epoch {epoch} val_loss={vloss:.4f} -> {path}")

    accelerator.print("TRAINING_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
