"""Process-local FLA / Triton kernel patching and batched vision attention for Qwen3.5."""

from __future__ import annotations

import inspect
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

GEMM_PLAN_A800 = Path(__file__).resolve().parent / "gemm_plan_a800.json"

SINGLE_QUERY_OPTIONS: dict[str, Any] = {
    "compile_lm": True,
    "compile_vision": True,
    "graphs": True,
    "bucket": 32,
    "fuse_gdn": True,
    "fuse_attention": True,
    "fold_conv_activation": True,
    "gemm_plan": str(GEMM_PLAN_A800),
}

STREAMING_OPTIONS: dict[str, Any] = {
    **SINGLE_QUERY_OPTIONS,
    "drop_all": True,
}


class KernelRuntime:
    """Patches Qwen3.5 linear-attention and causal-conv1d ops to use FLA & Triton kernels."""

    def __init__(self) -> None:
        self.architecture: Any = None
        self._orig_gdn: Any = None
        self._orig_conv: Any = None
        self._active = False

    def activate(self) -> "KernelRuntime":
        if self._active:
            return self
        if not torch.cuda.is_available():
            raise RuntimeError("Accelerated Glancer kernels require a CUDA GPU.")

        import transformers.models.qwen3_5.modeling_qwen3_5 as architecture
        from fla.modules.causal_conv1d import causal_conv1d
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        self.architecture = architecture
        self._orig_gdn = architecture.torch_chunk_gated_delta_rule
        self._orig_conv = architecture.causal_conv1d_fn

        def fast_gdn(query, key, value, g, beta, **kwargs):
            kwargs.pop("chunk_size", None)
            return chunk_gated_delta_rule(query, key, value, g, beta, **kwargs)

        def fast_conv(hidden_states, weight, bias=None, activation=None, **kwargs):
            x = hidden_states.transpose(1, 2).to(weight.dtype)
            out, _ = causal_conv1d(
                x, weight, bias, activation=None, output_final_state=False, backend="triton"
            )
            out = out.transpose(1, 2)
            if activation is not None:
                out = architecture.ACT2FN[activation](out)
            return out.to(hidden_states.dtype)

        architecture.torch_chunk_gated_delta_rule = fast_gdn
        architecture.causal_conv1d_fn = fast_conv
        self._active = True
        return self

    def close(self) -> None:
        if not self._active:
            return
        self.architecture.torch_chunk_gated_delta_rule = self._orig_gdn
        self.architecture.causal_conv1d_fn = self._orig_conv
        self._active = False


def enable_batched_vision_attention(model: Any) -> int:
    """Batch vision-encoder SDPA across same-sized frames (one call per block instead of per image)."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as architecture

    rotary = architecture.apply_rotary_pos_emb_vision
    seen: dict[str, Any] = {"key": None, "lengths": None}

    def forward(self, hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, **kwargs):
        seq_length = hidden_states.shape[0]
        q, k, v = (
            self.qkv(hidden_states)
            .reshape(seq_length, 3, self.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        q, k = rotary(q, k, cos, sin)
        if seen["key"] is not cu_seqlens:
            seen["key"] = cu_seqlens
            seen["lengths"] = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        lengths = seen["lengths"]
        outputs = []
        start = 0
        i = 0
        while i < len(lengths):
            j = i
            while j < len(lengths) and lengths[j] == lengths[i]:
                j += 1
            n, length = j - i, lengths[i]
            end = start + n * length
            shape = (n, length, self.num_heads, -1)
            out = F.scaled_dot_product_attention(
                q[start:end].reshape(shape).transpose(1, 2),
                k[start:end].reshape(shape).transpose(1, 2),
                v[start:end].reshape(shape).transpose(1, 2),
            )
            outputs.append(out.transpose(1, 2).reshape(n * length, -1))
            start = end
            i = j
        attn_output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, 0)
        return self.proj(attn_output.contiguous())

    count = 0
    for module in model.modules():
        if type(module).__name__ == "Qwen3_5VisionAttention":
            module.forward = types.MethodType(forward, module)
            count += 1
    return count


def enable_patch_embed_gemm(model: Any) -> None:
    """Compute Conv3d patch embedding as a single flattened linear GEMM."""
    patch = model.model.visual.patch_embed

    def patch_forward(self, x):
        return F.linear(
            x.reshape(-1, self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size).to(
                self.proj.weight.dtype
            ),
            self.proj.weight.reshape(self.embed_dim, -1),
            self.proj.bias,
        )

    patch.forward = types.MethodType(patch_forward, patch)
