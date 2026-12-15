"""Mechanistic Interpretability: TopK Sparse Autoencoder (SAE) & Causal Activation Patching."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


class TopKSparseAutoencoder:
    """Overcomplete TopK SAE with unit-norm decoder columns to resolve polysemanticity."""

    def __init__(self, d_model: int, d_sae: int, top_k: int = 8, seed: int = 42) -> None:
        self.d_model = d_model
        self.d_sae = d_sae
        self.top_k = min(top_k, d_sae)
        rng = np.random.default_rng(seed)
        self.w_enc = rng.normal(0.0, 0.05, size=(d_model, d_sae))
        self.b_enc = np.zeros(d_sae, dtype=float)
        self.w_dec = rng.normal(0.0, 0.05, size=(d_sae, d_model))
        self.b_dec = np.zeros(d_model, dtype=float)
        self._normalize_decoder()

    def _normalize_decoder(self) -> None:
        norms = np.linalg.norm(self.w_dec, axis=1, keepdims=True)
        self.w_dec /= np.maximum(1e-8, norms)

    def encode(self, acts: np.ndarray) -> np.ndarray:
        pre = (acts - self.b_dec) @ self.w_enc + self.b_enc
        pre = np.maximum(0.0, pre)
        # Keep only Top-K activations per sample for hard L0 sparsity.
        out = np.zeros_like(pre)
        idx = np.argpartition(-pre, self.top_k - 1, axis=-1)[:, : self.top_k]
        rows = np.arange(pre.shape[0])[:, None]
        out[rows, idx] = pre[rows, idx]
        return out

    def forward(self, acts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        latents = self.encode(acts)
        recon = latents @ self.w_dec + self.b_dec
        return recon, latents

    def fit_step(self, acts: np.ndarray, lr: float = 0.05) -> float:
        recon, latents = self.forward(acts)
        err = recon - acts
        mse = float(np.mean(err * err))
        n = acts.shape[0]

        grad_w_dec = (latents.T @ err) / n
        grad_b_dec = np.mean(err, axis=0)
        grad_latents = err @ self.w_dec.T
        mask = (latents > 0).astype(float)
        grad_pre = grad_latents * mask
        grad_w_enc = ((acts - self.b_dec).T @ grad_pre) / n
        grad_b_enc = np.mean(grad_pre, axis=0)

        self.w_dec -= lr * grad_w_dec
        self.b_dec -= lr * grad_b_dec
        self.w_enc -= lr * grad_w_enc
        self.b_enc -= lr * grad_b_enc
        self._normalize_decoder()
        return mse


@dataclass(frozen=True)
class PatchingAttribution:
    clean_logit_diff: float
    corrupted_logit_diff: float
    patched_logit_diff: float
    causal_recovery_ratio: float


def causal_activation_patch(
    clean_act: np.ndarray,
    corrupted_act: np.ndarray,
    feature_mask: np.ndarray,
    logit_diff_fn: Callable[[np.ndarray], float],
) -> PatchingAttribution:
    """Swaps selected clean latent/activation indices into corrupted state to prove causal recovery."""
    clean_ld = logit_diff_fn(clean_act)
    corr_ld = logit_diff_fn(corrupted_act)
    patched = np.where(feature_mask, clean_act, corrupted_act)
    patched_ld = logit_diff_fn(patched)
    denom = clean_ld - corr_ld
    recovery = (patched_ld - corr_ld) / denom if abs(denom) > 1e-9 else 0.0
    return PatchingAttribution(
        clean_logit_diff=round(clean_ld, 4),
        corrupted_logit_diff=round(corr_ld, 4),
        patched_logit_diff=round(patched_ld, 4),
        causal_recovery_ratio=round(float(recovery), 4),
    )
