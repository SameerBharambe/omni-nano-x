"""Custom fused RMSNorm + SwiGLU Triton kernel (with PyTorch/NumPy reference fallback)."""

from __future__ import annotations

import numpy as np


try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

    HAS_TRITON = True
except ImportError:  # pragma: no cover - GPU optional
    HAS_TRITON = False


if HAS_TRITON:  # pragma: no cover

    @triton.jit
    def fused_rmsnorm_swiglu_kernel(
        x_ptr,
        w_gate_ptr,
        w_up_ptr,
        out_ptr,
        stride_row,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
        rms = tl.sqrt(tl.sum(x * x, axis=0) / n_cols + eps)
        normed = x / rms
        g = tl.load(w_gate_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(w_up_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        gate = normed * g
        silu_gate = gate * tl.sigmoid(gate)
        tl.store(out_ptr + row * stride_row + cols, silu_gate * (normed * u), mask=mask)


def rmsnorm_swiglu_reference(
    x: np.ndarray, w_gate: np.ndarray, w_up: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """Exact numerical reference matching the fused Triton kernel."""
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    normed = x / rms
    gate = normed * w_gate
    silu = gate / (1.0 + np.exp(-gate))
    return silu * (normed * w_up)
