#!/usr/bin/env python3
"""Quick-start CLI demo for running Glancer on a video clip."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from glancer import (
    ANOMALY_OFFSETS_S,
    SUBTASK_OFFSETS_S,
    GlancerJudge,
    StreamingGlancerJudge,
    execution_anomaly,
    subtask_completion,
)


def _sample_video_frames(video_path: Path, offsets_s: tuple[float, ...], end_time_s: float | None):
    frames_all = None
    fps = None
    try:
        from decord import VideoReader, cpu

        vr = VideoReader(str(video_path), ctx=cpu(0))
        fps = float(vr.get_avg_fps())
        num_frames = len(vr)
        get_frame = lambda i: vr[i].asnumpy()
    except ImportError:
        try:
            import cv2
        except ImportError as exc:
            raise SystemExit(
                "Install video deps first: pip install -e '.[eval]' (or pip install opencv-python)"
            ) from exc
        cap = cv2.VideoCapture(str(video_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames_all = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames_all.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        num_frames = len(frames_all)
        get_frame = lambda i: frames_all[i]

    duration = (num_frames - 1) / fps
    t_end = duration if end_time_s is None else min(max(end_time_s, 0.0), duration)

    indices = []
    for dt in offsets_s:
        t = max(0.0, t_end + dt)
        idx = int(round(t * fps))
        idx = min(max(idx, 0), num_frames - 1)
        indices.append(idx)

    frames = [get_frame(idx) for idx in indices]
    return frames, indices, t_end


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Glancer on a video clip.")
    parser.add_argument("--model", required=True, help="HF model ID or local checkpoint path.")
    parser.add_argument("--mode", choices=("comp", "anom"), default="anom", help="Check type.")
    parser.add_argument("--video", type=Path, required=True, help="Path to an MP4/RGB video.")
    parser.add_argument("--instruction", required=True, help="Overall task instruction.")
    parser.add_argument("--subtask", default="", help="Active subtask (required for --mode comp).")
    parser.add_argument(
        "--previous",
        nargs="*",
        default=[],
        help="Optional list of previously completed subtasks (for --mode comp).",
    )
    parser.add_argument(
        "--end-time",
        type=float,
        default=None,
        help="Query timestamp in seconds (defaults to end of video).",
    )
    parser.add_argument(
        "--accel",
        action="store_true",
        help="Use CUDA-graph accelerated StreamingGlancerJudge.",
    )
    args = parser.parse_args()

    if args.mode == "comp":
        if not args.subtask:
            parser.error("--subtask is required when --mode comp")
        query = subtask_completion(args.instruction, args.subtask, args.previous)
        offsets = SUBTASK_OFFSETS_S
    else:
        query = execution_anomaly(args.instruction)
        offsets = ANOMALY_OFFSETS_S

    frames, indices, t_end = _sample_video_frames(args.video, offsets, args.end_time)

    judge = StreamingGlancerJudge(args.model) if args.accel else GlancerJudge(args.model)
    try:
        result = judge.score_query(query, frames)
    finally:
        judge.close()

    print(f"Video: {args.video} @ t={t_end:.2f}s (frame indices: {indices})")
    print(f"Kind: {result.kind} | Positive option: {result.positive_option}")
    print(f"Probability: {result.probability:.4f}")
    print(f"Logits: {result.raw_logits} | Latency: {result.latency_s * 1000:.1f} ms")


if __name__ == "__main__":
    main()
