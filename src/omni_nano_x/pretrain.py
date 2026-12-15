"""Modern LLM primitives: Newton-Schulz Muon orthogonalization, RoPE, QK-Norm, val_bpb & MFU."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def newton_schulz_orthogonalize(grad: np.ndarray, steps: int = 5) -> np.ndarray:
    """5-step Newton-Schulz iteration approximating the orthogonal polar factor (Muon core)."""
    if grad.ndim != 2:
        raise ValueError("Newton-Schulz expects a 2D weight/gradient matrix")
    x = grad.astype(np.float64, copy=True)
    transposed = False
    if x.shape[0] > x.shape[1]:
        x = x.T
        transposed = True

    norm = float(np.linalg.norm(x))
    if norm < 1e-12:
        return np.zeros_like(grad)
    x /= norm

    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x

    return x.T if transposed else x


def apply_rope(x: np.ndarray, base: float = 10000.0) -> np.ndarray:
    """Applies Rotary Position Embeddings (RoPE) across (seq_len, head_dim)."""
    seq_len, dim = x.shape
    if dim % 2 != 0:
        raise ValueError("head_dim must be even for RoPE")
    inv_freq = 1.0 / (base ** (np.arange(0, dim, 2, dtype=float) / dim))
    positions = np.arange(seq_len, dtype=float)[:, None]
    angles = positions * inv_freq[None, :]
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    x_even = x[:, 0::2]
    x_odd = x[:, 1::2]
    out = np.empty_like(x, dtype=float)
    out[:, 0::2] = x_even * cos_a - x_odd * sin_a
    out[:, 1::2] = x_even * sin_a + x_odd * cos_a
    return out


def rms_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """RMSNorm used for pre-norm blocks and QK-Norm stability."""
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / rms


def compute_val_bpb(cross_entropy_nats: float, bytes_per_token: float = 4.0) -> float:
    """Vocabulary-independent validation bits-per-byte (Karpathy autoresearch metric)."""
    return round(float(cross_entropy_nats) / (math.log(2.0) * max(1e-6, bytes_per_token)), 4)


def estimate_mfu(
    num_params: int,
    tokens_per_sec: float,
    peak_gpu_flops: float = 989e12,  # H100 SXM BF16 peak
) -> float:
    """Estimates Model FLOPs Utilization (6 * N * tokens_per_sec / peak_flops)."""
    achieved = 6.0 * float(num_params) * float(tokens_per_sec)
    return round(achieved / max(1.0, peak_gpu_flops), 4)


def muon_vs_adamw_toy_benchmark(steps: int = 80, seed: int = 42) -> Tuple[float, float]:
    """Benchmarks Muon orthogonalized momentum vs AdamW on ill-conditioned 2-layer factorization."""
    rng = np.random.default_rng(seed)
    u, _, vh = np.linalg.svd(rng.normal(size=(24, 24)))
    s = np.geomspace(8.0, 0.2, 24)
    x_in = (u * s) @ vh
    w_target = rng.normal(0.0, 0.5, size=(24, 24))
    y_target = x_in @ w_target

    w1_m = rng.normal(0.0, 0.1, size=(24, 24))
    w2_m = rng.normal(0.0, 0.1, size=(24, 24))
    v1_m, v2_m = np.zeros_like(w1_m), np.zeros_like(w2_m)

    w1_a, w2_a = w1_m.copy(), w2_m.copy()
    m1_a, v1_a = np.zeros_like(w1_a), np.zeros_like(w1_a)
    m2_a, v2_a = np.zeros_like(w2_a), np.zeros_like(w2_a)

    for step in range(1, steps + 1):
        # Muon update (spectral orthogonalization per 2D hidden matrix)
        h_m = x_in @ w1_m
        err_m = (h_m @ w2_m - y_target) / 24.0
        g2_m = h_m.T @ err_m
        g1_m = x_in.T @ (err_m @ w2_m.T)
        v1_m = 0.85 * v1_m + g1_m
        v2_m = 0.85 * v2_m + g2_m
        lr_m = 0.04 * (1.0 - 0.5 * step / steps)
        w1_m -= lr_m * newton_schulz_orthogonalize(v1_m, steps=5)
        w2_m -= lr_m * newton_schulz_orthogonalize(v2_m, steps=5)

        # AdamW update
        h_a = x_in @ w1_a
        err_a = (h_a @ w2_a - y_target) / 24.0
        g2_a = h_a.T @ err_a
        g1_a = x_in.T @ (err_a @ w2_a.T)
        for w, g, m, v in ((w1_a, g1_a, m1_a, v1_a), (w2_a, g2_a, m2_a, v2_a)):
            m[:] = 0.9 * m + 0.1 * g
            v[:] = 0.999 * v + 0.001 * (g * g)
            m_hat = m / (1.0 - 0.9**step)
            v_hat = v / (1.0 - 0.999**step)
            w -= 0.02 * m_hat / (np.sqrt(v_hat) + 1e-8)

    loss_muon = float(np.mean((x_in @ w1_m @ w2_m - y_target) ** 2))
    loss_adam = float(np.mean((x_in @ w1_a @ w2_a - y_target) ** 2))
    return round(loss_muon, 5), round(loss_adam, 5)
