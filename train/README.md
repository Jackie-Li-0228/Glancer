# Glancer LoRA Training

This directory provides the single-pass option-logit LoRA fine-tuning recipe described in Section 3.3 of the paper.

## Install Training Dependencies

```bash
pip install -e ".[train]"
```

## Input Manifest Format (JSONL)

Each line is a JSON object for either a visual judgment query (`subtask_completion`, `execution_anomaly`, or multi-option reasoning) or a text-only judgment query:

```json
{
  "id": "anom_0001",
  "kind": "execution_anomaly",
  "task": "Put the moka pot on the stove.",
  "frames": ["frame_0.jpg", "frame_1.jpg", "frame_2.jpg", "frame_3.jpg", "frame_4.jpg", "frame_5.jpg", "frame_6.jpg", "frame_7.jpg"],
  "label": 1
}
```

- For `subtask_completion`, include `"subtask"` and optional `"previous_subtasks"` / `"camera_names"`.
- For multi-option reasoning or text-only judgment distillation, provide `"question"`, `"options"` (`[{"id": "A", "text": "..."}, ...]`), and either `"answer"` (one-hot) or `"target_probs"` (`{"A": 0.85, "B": 0.15}`).
- Set `"capability": "spatial"` on spatial reasoning rows to apply the $384 \times 384$ pixel budget (`147,456` pixels); all other rows use $256 \times 256$ (`65,536` pixels).

## Launch Training

```bash
# Single GPU
python train/train_lora.py \
  --config train/config.yaml \
  --train-manifest path/to/train.jsonl \
  --media-root path/to/frames \
  --output-dir outputs/glancer_lora \
  --merge-final

# Multi-GPU DDP (e.g. 8 GPUs)
torchrun --nproc_per_node=8 train/train_lora.py \
  --config train/config.yaml \
  --train-manifest path/to/train.jsonl \
  --media-root path/to/frames \
  --output-dir outputs/glancer_lora \
  --merge-final
```

Passing `--merge-final` unties the output projection, merges the LoRA adapters into `Qwen3.5-4B`, and saves a ready-to-serve checkpoint under `outputs/glancer_lora/final_merged`.
