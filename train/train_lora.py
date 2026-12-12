#!/usr/bin/env python3
"""Single-pass option-logit LoRA fine-tuning script for Glancer.

Implements the paper's training objective (Sec. 3.3, Eqs. 1-2):
- Formats each visual or text-only judgment query as a multiple-choice prompt.
- Reads the vocabulary logits of the active option letters at the final prompt
  position in a single forward pass (no autoregressive decoding).
- Minimizes cross-entropy against one-hot labels or target probability
  distributions (for text-only distillation).

Supports single-GPU runs and multi-GPU DDP via ``torchrun``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from glancer.prompts import Query, execution_anomaly, subtask_completion


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_query_from_row(row: dict[str, Any]) -> Query:
    kind = row["kind"]
    if kind == "subtask_completion":
        return subtask_completion(
            task=row["task"],
            subtask=row["subtask"],
            previous_subtasks=row.get("previous_subtasks"),
            camera_names=row.get("camera_names"),
        )
    if kind == "execution_anomaly":
        return execution_anomaly(task=row["task"])
    # Generic multi-option visual or text-only choice query
    options = tuple((opt["id"], opt["text"]) for opt in row["options"])
    captions = tuple(row.get("captions", ()))
    return Query(
        kind=kind,
        question=row["question"],
        options=options,
        positive_option=row.get("answer", options[0][0]),
        captions=captions,
    )


class GlancerJsonlDataset(Dataset):
    """JSONL dataset of Glancer training queries."""

    def __init__(self, manifest_path: Path, media_root: Path | None = None) -> None:
        self.media_root = media_root
        self.rows = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        query = build_query_from_row(row)
        images: list[Image.Image] = []
        for frame_path in row.get("frames", []):
            p = Path(frame_path)
            if self.media_root is not None and not p.is_absolute():
                p = self.media_root / p
            images.append(Image.open(p).convert("RGB"))

        opt_letters = [oid for oid, _ in query.options]
        if "target_probs" in row and row["target_probs"] is not None:
            target = [float(row["target_probs"][oid]) for oid in opt_letters]
            total = sum(target)
            target = [v / total for v in target]
        else:
            if "answer" in row:
                ans = str(row["answer"])
            elif "label" in row:
                ans = query.positive_option if bool(row["label"]) else next(
                    oid for oid in opt_letters if oid != query.positive_option
                )
            else:
                raise ValueError(f"Row {row.get('id')!r} missing 'answer', 'label', or 'target_probs'")
            target = [1.0 if oid == ans else 0.0 for oid in opt_letters]

        return {
            "query": query,
            "images": images,
            "opt_letters": opt_letters,
            "target_probs": target,
            "is_spatial": row.get("capability") == "spatial",
        }


def compute_option_ce_loss(
    logits_last: torch.Tensor,
    option_token_ids: list[int],
    target_probs: list[float],
) -> torch.Tensor:
    """Single-pass option-letter cross-entropy loss (Paper Eq. 1-2)."""
    selected = logits_last[option_token_ids].float()
    log_probs = F.log_softmax(selected, dim=-1)
    target = torch.tensor(target_probs, device=selected.device, dtype=torch.float32)
    return -(target * log_probs).sum()


def merge_lora_and_save(model: Any, processor: Any, output_dir: Path) -> None:
    """Untie output embeddings before merging LoRA into base weights and save."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_emb = model.get_output_embeddings()
    if hasattr(out_emb, "get_base_layer"):
        base_layer = out_emb.get_base_layer()
        base_layer.weight = torch.nn.Parameter(
            base_layer.weight.detach().clone(), requires_grad=False
        )
    merged = model.merge_and_unload(safe_merge=True)
    merged.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Glancer LoRA adapters.")
    parser.add_argument("--config", type=Path, default=Path("train/config.yaml"))
    parser.add_argument("--train-manifest", type=Path, required=True, help="Training JSONL manifest.")
    parser.add_argument("--media-root", type=Path, default=None, help="Base dir for relative frame paths.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Checkpoint output directory.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps from config.")
    parser.add_argument("--save-every", type=int, default=2000, help="Save adapter checkpoint every N steps.")
    parser.add_argument("--merge-final", action="store_true", help="Also save merged weights at the end.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    opt_cfg = cfg["optimization"]
    lora_cfg = cfg["lora"]
    res_cfg = cfg["resolution"]
    max_steps = args.max_steps or int(opt_cfg["max_steps"])

    # Distributed setup (works cleanly under both single-GPU python and torchrun)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1
    if is_distributed:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    seed_everything(int(opt_cfg["seed"]) + rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True

    runtime = None
    if cfg.get("use_fast_kernels", False):
        from glancer.accel.runtime import KernelRuntime

        runtime = KernelRuntime().activate()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    dtype = getattr(torch, cfg.get("dtype", "bfloat16"))
    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        cfg["base_model"],
        dtype=dtype,
        attn_implementation=cfg.get("attn_implementation", "sdpa"),
    ).to(device)
    base_model.config.use_cache = False

    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=float(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        bias=lora_cfg.get("bias", "none"),
        target_modules=list(lora_cfg["target_modules"]),
    )
    model = get_peft_model(base_model, peft_config)

    if cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    processor = AutoProcessor.from_pretrained(cfg["base_model"])
    processor.tokenizer.padding_side = "left"

    if is_distributed:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )

    dataset = GlancerJsonlDataset(args.train_manifest, media_root=args.media_root)
    sampler = (
        DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=int(opt_cfg["seed"]))
        if is_distributed
        else None
    )
    loader = DataLoader(
        dataset,
        batch_size=int(opt_cfg["micro_batch_size"]),
        shuffle=(sampler is None),
        sampler=sampler,
        collate_fn=lambda batch: batch,
    )

    grad_accum = max(1, int(opt_cfg["global_batch_size"]) // (world_size * int(opt_cfg["micro_batch_size"])))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(opt_cfg["learning_rate"]),
        weight_decay=float(opt_cfg["weight_decay"]),
    )
    warmup_steps = int(opt_cfg["warmup_steps"])
    total_decay_steps = int(opt_cfg.get("total_decay_steps", max_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        denom = max(1, total_decay_steps - warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(denom))
        return max(0.0, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    letter_cache: dict[str, int] = {}

    def token_id_for(letter: str) -> int:
        if letter not in letter_cache:
            letter_cache[letter] = processor.tokenizer.encode(letter, add_special_tokens=False)[0]
        return letter_cache[letter]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.train()
    global_step = 0
    accum_count = 0
    running_loss = 0.0
    epoch = 0

    try:
        while global_step < max_steps:
            if sampler is not None:
                sampler.set_epoch(epoch)
            epoch += 1

            for micro_batch in loader:
                if global_step >= max_steps:
                    break

                micro_loss = torch.tensor(0.0, device=device)
                for sample in micro_batch:
                    query: Query = sample["query"]
                    images: list[Image.Image] = sample["images"]
                    prompt = processor.apply_chat_template(
                        query.to_messages(),
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    max_pix = (
                        int(res_cfg["max_pixels_spatial"])
                        if sample["is_spatial"]
                        else int(res_cfg["max_pixels_default"])
                    )
                    if images:
                        inputs = processor(
                            text=[prompt],
                            images=images,
                            padding=True,
                            return_tensors="pt",
                            images_kwargs={"min_pixels": int(res_cfg["min_pixels"]), "max_pixels": max_pix},
                        )
                    else:
                        inputs = processor(text=[prompt], padding=True, return_tensors="pt")

                    gpu_inputs = {k: v.to(device) for k, v in inputs.items() if torch.is_tensor(v)}
                    out = model(**gpu_inputs, use_cache=False, logits_to_keep=1)
                    logits_last = out.logits[0, -1, :]
                    opt_ids = [token_id_for(letter) for letter in sample["opt_letters"]]
                    sample_loss = compute_option_ce_loss(logits_last, opt_ids, sample["target_probs"])
                    micro_loss = micro_loss + sample_loss / len(micro_batch)

                (micro_loss / grad_accum).backward()
                running_loss += float(micro_loss.detach().item())
                accum_count += 1

                if accum_count >= grad_accum:
                    torch.nn.utils.clip_grad_norm_(trainable_params, float(opt_cfg.get("max_grad_norm", 1.0)))
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                    if rank == 0 and (global_step % 10 == 0 or global_step == 1):
                        avg_loss = running_loss / accum_count
                        lr = scheduler.get_last_lr()[0]
                        print(f"[step {global_step:05d}/{max_steps}] loss={avg_loss:.4f} lr={lr:.2e}", flush=True)

                    running_loss = 0.0
                    accum_count = 0

                    if rank == 0 and args.save_every > 0 and global_step % args.save_every == 0:
                        ckpt_dir = args.output_dir / f"step-{global_step:06d}"
                        raw_model = model.module if is_distributed else model
                        raw_model.save_pretrained(ckpt_dir)
                        processor.save_pretrained(ckpt_dir)

        if rank == 0:
            raw_model = model.module if is_distributed else model
            final_adapter = args.output_dir / "final_adapter"
            raw_model.save_pretrained(final_adapter)
            processor.save_pretrained(final_adapter)
            if args.merge_final:
                merge_lora_and_save(raw_model, processor, args.output_dir / "final_merged")
    finally:
        if runtime is not None:
            runtime.close()
        if is_distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
