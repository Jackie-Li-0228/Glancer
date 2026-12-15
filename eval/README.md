# Glancer Evaluation Suite

This directory provides the offline evaluation runner and exact metric implementations used in the paper:

- **Balanced Accuracy (BA)** at threshold `0.5` (or a calibrated threshold)
- **Tie-aware AUROC** (exact-score ties counted as `0.5`)
- **Parent-video cluster bootstrap 95% CIs** (`10,000` replicates, seed `20261114`)
- **Online $k$-in-a-row alarm evaluation** (rollout-level recall vs. failure-free false-alarm rate)

## Input Manifest Format (JSONL)

Each line in the evaluation manifest is a JSON object:

```json
{
  "id": "example_0001",
  "kind": "execution_anomaly",
  "task": "Put the moka pot on the stove.",
  "frames": ["frame_0.jpg", "frame_1.jpg", "frame_2.jpg", "frame_3.jpg", "frame_4.jpg", "frame_5.jpg", "frame_6.jpg", "frame_7.jpg"],
  "label": 1,
  "parent_video": "rollout_0042"
}
```

For `kind: "subtask_completion"`, include `"subtask"` (string), optional `"previous_subtasks"` (list of strings), and optional `"camera_names"` (list of strings for multi-view benchmarks), with 4 frames per camera view.

## Running Evaluation

```bash
# Standard PyTorch / HuggingFace inference
python eval/run_eval.py \
  --model AlexLi0228/Glancer-4B \
  --manifest path/to/benchmark.jsonl \
  --media-root path/to/frames \
  --output-dir outputs/eval_standard

# CUDA-graph accelerated inference
python eval/run_eval.py \
  --model AlexLi0228/Glancer-4B \
  --manifest path/to/benchmark.jsonl \
  --media-root path/to/frames \
  --output-dir outputs/eval_accel \
  --accel
```

Outputs are written to `predictions.jsonl` and `metrics.json` inside `--output-dir`.
