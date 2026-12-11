"""Accelerated single-query and streaming inference kernels for Glancer."""

from .runtime import (
    GEMM_PLAN_A800,
    SINGLE_QUERY_OPTIONS,
    STREAMING_OPTIONS,
    KernelRuntime,
    enable_batched_vision_attention,
    enable_patch_embed_gemm,
)

__all__ = [
    "GEMM_PLAN_A800",
    "SINGLE_QUERY_OPTIONS",
    "STREAMING_OPTIONS",
    "KernelRuntime",
    "enable_batched_vision_attention",
    "enable_patch_embed_gemm",
]
