#!/usr/bin/env python3
"""Benchmark Glancer latency and throughput (standard, single-query accel, streaming)."""

from __future__ import annotations

import argparse
import statistics

import numpy as np

from glancer import (
    GlancerJudge,
    StreamingGlancerJudge,
    execution_anomaly,
    subtask_completion,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Glancer inference latency.")
    parser.add_argument("--model", required=True, help="HF model ID or local checkpoint path.")
    parser.add_argument(
        "--mode",
        choices=("standard", "single", "streaming"),
        default="streaming",
        help="Inference backend mode to benchmark.",
    )
    parser.add_argument("--kind", choices=("comp", "anom"), default="comp")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument(
        "--new-frames-per-tick",
        type=int,
        default=1,
        help="Number of newly arriving frames per check in streaming mode.",
    )
    parser.add_argument("--no-gemm-plan", action="store_true")
    args = parser.parse_args()

    if args.kind == "comp":
        query = subtask_completion(
            task="Put the moka pot on the stove.",
            subtask="Turn on the stove.",
            previous_subtasks=[],
        )
    else:
        query = execution_anomaly(task="Put the moka pot on the stove.")

    rng = np.random.default_rng(0)
    total_frames = query.num_frames + (args.warmup + args.iters) * args.new_frames_per_tick
    stream_frames = [
        rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8) for _ in range(total_frames)
    ]

    if args.mode == "standard":
        judge = GlancerJudge(args.model)
    elif args.mode == "single":
        judge = StreamingGlancerJudge(
            args.model,
            cache_vision=False,
            cache_prefix=False,
            use_gemm_plan=not args.no_gemm_plan,
        )
    else:
        judge = StreamingGlancerJudge(
            args.model,
            cache_vision=True,
            cache_prefix=True,
            use_gemm_plan=not args.no_gemm_plan,
        )

    latencies_ms: list[float] = []
    try:
        for step in range(args.warmup + args.iters):
            start_idx = step * args.new_frames_per_tick
            end_idx = start_idx + query.num_frames
            window = stream_frames[start_idx:end_idx]
            frame_ids = list(range(start_idx, end_idx)) if args.mode == "streaming" else None

            if isinstance(judge, StreamingGlancerJudge):
                res = judge.score_query(query, window, frame_ids=frame_ids)
            else:
                res = judge.score_query(query, window)

            if step >= args.warmup:
                latencies_ms.append(res.latency_s * 1000.0)
    finally:
        judge.close()

    mean_ms = statistics.mean(latencies_ms)
    median_ms = statistics.median(latencies_ms)
    print(f"Mode: {args.mode} | Kind: {args.kind} | Iters: {args.iters}")
    print(f"Mean latency:   {mean_ms:.2f} ms ({1000.0 / mean_ms:.2f} FPS)")
    print(f"Median latency: {median_ms:.2f} ms ({1000.0 / median_ms:.2f} FPS)")


if __name__ == "__main__":
    main()
