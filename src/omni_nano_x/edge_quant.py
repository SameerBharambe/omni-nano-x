"""On-Device INT8 / INT4 Symmetric Group Quantization & Fragility Profiler (Apple/Nvidia Edge)."""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np


@dataclass(frozen=True)
class QuantProfile:
    bits: int
    fp32_mb: float
    quant_mb: float
    compression_ratio: float
    cosine_retention: float
    relative_mse: float
    matvec_ms: float


def symmetric_group_quantize_dequantize(
    weight: np.ndarray, bits: int = 4, group_size: int = 32
) -> np.ndarray:
    """Simulates group-wise symmetric INT8/INT4 weight quantization (llama.cpp/CoreML style)."""
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    qmax = (1 << (bits - 1)) - 1
    orig_shape = weight.shape
    flat = weight.reshape(-1)
    pad = (-len(flat)) % group_size
    if pad:
        flat = np.pad(flat, (0, pad))
    groups = flat.reshape(-1, group_size)
    scales = np.max(np.abs(groups), axis=1, keepdims=True) / max(1, qmax)
    scales = np.maximum(scales, 1e-8)
    q = np.clip(np.round(groups / scales), -qmax, qmax)
    deq = (q * scales).reshape(-1)
    if pad:
        deq = deq[: len(deq) - pad]
    return deq.reshape(orig_shape)


def profile_edge_quantization(weight: np.ndarray, x: np.ndarray, bits: int = 4) -> QuantProfile:
    q_w = symmetric_group_quantize_dequantize(weight, bits=bits, group_size=32)

    t0 = time.perf_counter()
    y_fp32 = x @ weight
    y_q = x @ q_w
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    cos = float(np.sum(y_fp32 * y_q) / (np.linalg.norm(y_fp32) * np.linalg.norm(y_q) + 1e-12))
    rel_mse = float(np.mean((y_fp32 - y_q) ** 2) / (np.mean(y_fp32**2) + 1e-12))

    n_params = weight.size
    fp32_mb = (n_params * 4.0) / (1024.0 * 1024.0)
    quant_mb = (n_params * (bits / 8.0)) / (1024.0 * 1024.0)
    return QuantProfile(
        bits=bits,
        fp32_mb=round(fp32_mb, 4),
        quant_mb=round(quant_mb, 4),
        compression_ratio=round(fp32_mb / max(1e-9, quant_mb), 2),
        cosine_retention=round(cos, 5),
        relative_mse=round(rel_mse, 6),
        matvec_ms=round(elapsed_ms, 3),
    )
