"""Standard and accelerated online inference interfaces for Glancer."""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image

from .prompts import (
    DEFAULT_PIXEL_BUDGET,
    Query,
    execution_anomaly,
    subtask_completion,
)

FrameLike = Image.Image | np.ndarray


@dataclass(frozen=True)
class JudgeResult:
    """Output of a single Glancer online check."""

    probability: float
    positive_option: str
    option_probabilities: dict[str, float]
    raw_logits: dict[str, float]
    latency_s: float
    kind: str
    meta: dict[str, Any] = field(default_factory=dict)


def _load_optional_choice_bias(model_path: str | Path, option_ids: Sequence[int]) -> list[float]:
    """Load optional per-option decision bias if decision_head.json exists locally."""
    path = Path(model_path) / "decision_head.json"
    if not path.is_file():
        return [0.0] * len(option_ids)
    head = json.loads(path.read_text(encoding="utf-8"))
    verb_ids = head.get("verbalizer_ids", [])
    biases = head.get("bias", [])
    lookup = dict(zip(verb_ids, biases))
    return [float(lookup.get(tid, 0.0)) for tid in option_ids]


def _to_pil(frame: FrameLike) -> Image.Image:
    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    if isinstance(frame, np.ndarray):
        return Image.fromarray(frame).convert("RGB")
    raise TypeError(f"Unsupported frame type: {type(frame)!r}")


def _to_numpy_rgb(frame: FrameLike) -> np.ndarray:
    if isinstance(frame, np.ndarray):
        arr = frame
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB array, got shape {arr.shape}")
        return np.ascontiguousarray(arr, dtype=np.uint8)
    if isinstance(frame, Image.Image):
        return np.ascontiguousarray(np.asarray(frame.convert("RGB"), dtype=np.uint8))
    raise TypeError(f"Unsupported frame type: {type(frame)!r}")


class GlancerJudge:
    """Standard PyTorch / HuggingFace single-pass online judge.

    Works out of the box without custom CUDA graphs or Triton kernels.
    Optionally applies FLA/Triton kernels and batched vision attention when
    ``use_fast_kernels=True`` and ``flash-linear-attention`` is installed.
    """

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        processor_path: str | Path | None = None,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        pixel_budget: int = DEFAULT_PIXEL_BUDGET,
        use_fast_kernels: bool = False,
        local_files_only: bool = False,
    ) -> None:
        self.device = device
        self.pixel_budget = pixel_budget
        self._runtime = None

        if use_fast_kernels:
            from .accel.runtime import KernelRuntime

            self._runtime = KernelRuntime().activate()

        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        self.model = (
            Qwen3_5ForConditionalGeneration.from_pretrained(
                str(model_name_or_path),
                local_files_only=local_files_only,
                dtype=dtype,
                attn_implementation="sdpa",
            )
            .to(device)
            .eval()
        )
        self.model.config.use_cache = False

        if use_fast_kernels:
            from .accel.runtime import enable_batched_vision_attention, enable_patch_embed_gemm

            enable_batched_vision_attention(self.model)
            enable_patch_embed_gemm(self.model)

        self.processor = AutoProcessor.from_pretrained(
            str(processor_path or model_name_or_path),
            local_files_only=local_files_only,
        )
        self.processor.tokenizer.padding_side = "left"

        self._option_token_ids = {
            letter: self.processor.tokenizer.encode(letter, add_special_tokens=False)[0]
            for letter in ("A", "B")
        }
        ab_ids = [self._option_token_ids["A"], self._option_token_ids["B"]]
        self._bias_ab = torch.tensor(
            _load_optional_choice_bias(model_name_or_path, ab_ids),
            device=device,
            dtype=torch.float32,
        )

    def score_query(
        self,
        query: Query,
        frames: Sequence[FrameLike],
        *,
        pixel_budget: int | None = None,
    ) -> JudgeResult:
        if len(frames) != query.num_frames:
            raise ValueError(
                f"Query {query.kind!r} expects {query.num_frames} frames, got {len(frames)}"
            )
        budget = pixel_budget or self.pixel_budget
        images = [_to_pil(f) for f in frames]
        prompt = self.processor.apply_chat_template(
            query.to_messages(),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        started = monotonic()
        batch = self.processor(
            text=[prompt],
            images=images,
            padding=True,
            return_tensors="pt",
            images_kwargs={"min_pixels": budget, "max_pixels": budget},
        )
        gpu_batch = {k: v.to(self.device) for k, v in batch.items() if torch.is_tensor(v)}
        with torch.inference_mode():
            logits = self.model(**gpu_batch, use_cache=False, logits_to_keep=1).logits[0, -1, :]

        opt_letters = [oid for oid, _ in query.options]
        opt_ids = [
            self._option_token_ids.get(
                letter, self.processor.tokenizer.encode(letter, add_special_tokens=False)[0]
            )
            for letter in opt_letters
        ]
        raw = logits[opt_ids].float()
        if opt_letters == ["A", "B"]:
            probs_t = (raw + self._bias_ab).softmax(dim=-1)
        else:
            probs_t = raw.softmax(dim=-1)

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = monotonic() - started

        raw_list = raw.tolist()
        prob_list = probs_t.tolist()
        raw_map = dict(zip(opt_letters, raw_list))
        prob_map = dict(zip(opt_letters, prob_list))

        return JudgeResult(
            probability=prob_map[query.positive_option],
            positive_option=query.positive_option,
            option_probabilities=prob_map,
            raw_logits=raw_map,
            latency_s=elapsed,
            kind=query.kind,
            meta={"num_tokens": int(batch["input_ids"].numel()), "pixel_budget": budget},
        )

    def score_completion(
        self,
        frames: Sequence[FrameLike],
        task: str,
        subtask: str,
        previous_subtasks: Sequence[str] | None = None,
        camera_names: Sequence[str] | None = None,
    ) -> JudgeResult:
        query = subtask_completion(
            task=task,
            subtask=subtask,
            previous_subtasks=previous_subtasks,
            camera_names=camera_names,
        )
        return self.score_query(query, frames)

    def score_anomaly(self, frames: Sequence[FrameLike], task: str) -> JudgeResult:
        query = execution_anomaly(task=task)
        return self.score_query(query, frames)

    def close(self) -> None:
        if self._runtime is not None:
            self._runtime.close()
            self._runtime = None


class StreamingGlancerJudge:
    """CUDA-graph accelerated single-query and closed-loop streaming judge.

    Uses fused FLA/Triton kernels, batched vision attention, GPU frame resize,
    static CUDA Graphs, LRU visual embedding caching across sliding-window ticks,
    and precomputed prefix KV/linear-attention states.
    """

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        processor_path: str | Path | None = None,
        pixel_budget: int = DEFAULT_PIXEL_BUDGET,
        cache_vision: bool = True,
        cache_prefix: bool = True,
        visual_cache_size: int = 96,
        use_gemm_plan: bool = True,
        local_files_only: bool = False,
        num_threads: int = 2,
    ) -> None:
        from .accel import lean
        from .accel.runtime import (
            STREAMING_OPTIONS,
            KernelRuntime,
            enable_batched_vision_attention,
        )

        self.torch = torch
        self.pixel_budget = pixel_budget
        self.cache_vision = cache_vision
        self.cache_prefix = cache_prefix
        self.visual_cache_size = visual_cache_size

        torch.set_num_threads(num_threads)
        if not torch.cuda.is_available():
            raise RuntimeError("StreamingGlancerJudge requires a CUDA GPU.")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("highest")

        self.runtime = KernelRuntime().activate()

        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        self.model = (
            Qwen3_5ForConditionalGeneration.from_pretrained(
                str(model_name_or_path),
                local_files_only=local_files_only,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .to("cuda:0")
            .eval()
        )
        self.model.config.use_cache = False

        self.processor = AutoProcessor.from_pretrained(
            str(processor_path or model_name_or_path),
            local_files_only=local_files_only,
        )
        self.processor.tokenizer.padding_side = "left"

        self._option_token_ids = [
            self.processor.tokenizer.encode("A", add_special_tokens=False)[0],
            self.processor.tokenizer.encode("B", add_special_tokens=False)[0],
        ]
        self.bias_ab = _load_optional_choice_bias(model_name_or_path, self._option_token_ids)

        self.image_token = self.processor.image_token
        self.placeholder = f"<|vision_start|>{self.image_token}<|vision_end|>"
        self.image_id = self.model.config.image_token_id
        self.merge = self.processor.image_processor.merge_size ** 2

        enable_batched_vision_attention(self.model)
        lean.install_preprocess_frames(self)

        options = dict(STREAMING_OPTIONS)
        if not use_gemm_plan:
            options.pop("gemm_plan", None)
        lean.install_forward(self, **options)

        self._embed = self.model.model.language_model.embed_tokens
        self._text_cache: dict[tuple[str, tuple[tuple[int, int, int], ...]], Any] = {}
        self._vision_cache: OrderedDict[Any, tuple[torch.Tensor, tuple[int, int, int]]] = OrderedDict()

    def reset(self) -> None:
        """Clear cached visual embeddings between episodes."""
        self._vision_cache.clear()

    def _get_text_layout(self, prompt: str, grids: tuple[tuple[int, int, int], ...]):
        key = (prompt, grids)
        if key not in self._text_cache:
            words = self.preprocess_text(prompt, grids)
            ids, positions = words["input_ids"], words["position_ids"]
            prefix_length = int((ids[0] == self.image_id).nonzero()[0, 0])
            ids, positions = ids.cuda(), positions.cuda()
            prefix = None
            if self.cache_prefix and prefix_length >= 4:
                prefix_embed = self._embed(ids[:, :prefix_length])
                flat, states, shapes = self.lean_parts["prefix_replay"](
                    prefix_embed, positions[:, :, :prefix_length]
                )
                prefix = (flat.clone(), states.clone(), shapes)
            embeds = self._embed(ids)
            self._text_cache[key] = (
                embeds,
                ids == self.image_id,
                positions,
                prefix_length,
                prefix,
            )
        return self._text_cache[key]

    def score_query(
        self,
        query: Query,
        frames: Sequence[FrameLike],
        *,
        frame_ids: Sequence[Any] | None = None,
        pixel_budget: int | None = None,
    ) -> JudgeResult:
        """Score a query with optional frame-ID visual caching for streaming loops.

        Pass stable ``frame_ids`` (e.g. camera frame indices within an episode) to
        reuse visual embeddings across overlapping sliding windows. Call
        :meth:`reset` at episode boundaries.
        """
        if len(frames) != query.num_frames:
            raise ValueError(
                f"Query {query.kind!r} expects {query.num_frames} frames, got {len(frames)}"
            )
        budget = pixel_budget or self.pixel_budget
        prompt = self.processor.apply_chat_template(
            query.to_messages(),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        started = monotonic()
        use_cache = self.cache_vision and frame_ids is not None
        if not use_cache:
            self._vision_cache.clear()
            keys = list(range(len(frames)))
        else:
            keys = list(frame_ids)

        missing = {
            k: frame for k, frame in zip(keys, frames) if k not in self._vision_cache
        }

        with torch.inference_mode():
            if missing:
                pixels = [_to_numpy_rgb(frame) for frame in missing.values()]
                inputs = self.preprocess(pixels, self.placeholder * len(pixels), budget)
                grids = inputs["_layout"]
                merged = self.lean_parts["vision_replay"](
                    inputs["pixel_values"], inputs["image_grid_thw"].cuda(), grids
                )
                parts = merged.split([t * h * w // self.merge for t, h, w in grids])
                for k, feat, grid in zip(missing, parts, grids):
                    self._vision_cache[k] = (feat.clone(), grid)

            for k in keys:
                self._vision_cache.move_to_end(k)
            while len(self._vision_cache) > self.visual_cache_size:
                self._vision_cache.popitem(last=False)

            features, grids = zip(*(self._vision_cache[k] for k in keys))
            embeds, mask, positions, prefix_len, prefix = self._get_text_layout(
                prompt, tuple(grids)
            )
            vision = torch.cat(features).to(embeds.dtype)
            if prefix is None:
                spliced = embeds.masked_scatter(mask.unsqueeze(-1), vision)
                logits = self.lean_parts["language_replay"](
                    spliced, positions, spliced.shape[1]
                )
            else:
                spliced = embeds[:, prefix_len:].masked_scatter(
                    mask[:, prefix_len:].unsqueeze(-1), vision
                )
                logits = self.lean_parts["suffix_replay"](
                    spliced, positions[:, :, prefix_len:], spliced.shape[1], prefix_len, *prefix
                )
            a, b = logits[:2].float().tolist()

        odds_b_over_a = (b - a) + (self.bias_ab[1] - self.bias_ab[0])
        if not math.isfinite(odds_b_over_a):
            raise ValueError(f"Non-finite logits from accelerated engine: A={a}, B={b}")
        p_b = 1.0 / (1.0 + math.exp(-odds_b_over_a))
        p_a = 1.0 - p_b
        prob_map = {"A": p_a, "B": p_b}
        elapsed = monotonic() - started

        return JudgeResult(
            probability=prob_map[query.positive_option],
            positive_option=query.positive_option,
            option_probabilities=prob_map,
            raw_logits={"A": a, "B": b},
            latency_s=elapsed,
            kind=query.kind,
            meta={
                "new_encoded_frames": len(missing),
                "reused_frames": len(keys) - len(missing),
                "prefix_cached": prefix is not None,
            },
        )

    def score_completion(
        self,
        frames: Sequence[FrameLike],
        task: str,
        subtask: str,
        previous_subtasks: Sequence[str] | None = None,
        camera_names: Sequence[str] | None = None,
        frame_ids: Sequence[Any] | None = None,
    ) -> JudgeResult:
        query = subtask_completion(
            task=task,
            subtask=subtask,
            previous_subtasks=previous_subtasks,
            camera_names=camera_names,
        )
        return self.score_query(query, frames, frame_ids=frame_ids)

    def score_anomaly(
        self,
        frames: Sequence[FrameLike],
        task: str,
        frame_ids: Sequence[Any] | None = None,
    ) -> JudgeResult:
        query = execution_anomaly(task=task)
        return self.score_query(query, frames, frame_ids=frame_ids)

    def close(self) -> None:
        self.runtime.close()
