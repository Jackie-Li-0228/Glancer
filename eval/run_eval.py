#!/usr/bin/env python3
"""Offline benchmark evaluator for Glancer (JSONL manifest -> predictions + metrics)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from glancer import (
    GlancerJudge,
    StreamingGlancerJudge,
    execution_anomaly,
    subtask_completion,
)
from metrics import cluster_bootstrap_metrics, compute_binary_metrics


def _load_frames(item: dict, root: Path | None) -> list[Image.Image]:
    frame_paths = item.get("frames")
    if frame_paths:
        imgs = []
        for p in frame_paths:
            path = Path(p)
            if root is not None and not path.is_absolute():
                path = root / path
            imgs.append(Image.open(path).convert("RGB"))
        return imgs
    raise ValueError(f"Item {item.get('id')!r} must provide a 'frames' list of image paths.")


def _build_query(item: dict):
    kind = item["kind"]
    if kind == "subtask_completion":
        return subtask_completion(
            task=item["task"],
            subtask=item["subtask"],
            previous_subtasks=item.get("previous_subtasks"),
            camera_names=item.get("camera_names"),
        )
    if kind == "execution_anomaly":
        return execution_anomaly(task=item["task"])
    raise ValueError(f"Unsupported query kind: {kind!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Glancer on a JSONL benchmark manifest.")
    parser.add_argument("--model", required=True, help="HF model ID or local checkpoint path.")
    parser.add_argument("--manifest", type=Path, required=True, help="Input benchmark JSONL file.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for outputs.")
    parser.add_argument("--media-root", type=Path, default=None, help="Optional base path for relative frame paths.")
    parser.add_argument("--accel", action="store_true", help="Use CUDA-graph accelerated inference.")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261114)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    items = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]

    judge = (
        StreamingGlancerJudge(args.model, cache_vision=False, cache_prefix=False)
        if args.accel
        else GlancerJudge(args.model)
    )

    predictions = []
    labels = []
    scores = []
    clusters = []

    try:
        for item in tqdm(items, desc="Evaluating"):
            query = _build_query(item)
            frames = _load_frames(item, args.media_root)
            res = judge.score_query(query, frames)
            row = {
                "id": item["id"],
                "kind": item["kind"],
                "label": int(bool(item["label"])),
                "parent_video": str(item.get("parent_video", item["id"])),
                "probability": res.probability,
                "raw_logits": res.raw_logits,
                "latency_s": res.latency_s,
            }
            predictions.append(row)
            labels.append(bool(item["label"]))
            scores.append(res.probability)
            clusters.append(row["parent_video"])
    finally:
        judge.close()

    pred_path = args.output_dir / "predictions.jsonl"
    pred_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in predictions) + "\n",
        encoding="utf-8",
    )

    if args.bootstrap_replicates > 0:
        summary = cluster_bootstrap_metrics(
            labels,
            scores,
            clusters,
            threshold=args.threshold,
            replicates=args.bootstrap_replicates,
            seed=args.seed,
        )
    else:
        summary = compute_binary_metrics(labels, scores, threshold=args.threshold)

    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
