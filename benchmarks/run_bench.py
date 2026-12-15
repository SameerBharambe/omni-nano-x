"""End-to-end OmniNano-X benchmark: real PyTorch MicroGPT Autoresearch, SAE, Outlier Quantization & GPU telemetry."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omni_nano_x.autoresearch import ExperimentProposal, run_autoresearch_loop
from omni_nano_x.edge_quant import (
    profile_edge_quantization,
    symmetric_group_quantize_dequantize,
)
from omni_nano_x.gpt_model import MicroGPT, _build_byte_corpus, _newton_schulz_5
from omni_nano_x.pretrain import compute_val_bpb, estimate_mfu
from omni_nano_x.sae_interp import TopKSparseAutoencoder, causal_activation_patch


def _eval_microgpt_variant(
    use_muon: bool, use_qk_norm: bool, lr: float, steps: int = 30, seed: int = 42
) -> float:
    """Runs an actual MicroGPT training run and returns measured validation bits-per-byte (val_bpb)."""
    torch.manual_seed(seed)
    data = _build_byte_corpus(seq_len=32, n_seqs=48)
    train_x, train_y = data[:36, :-1], data[:36, 1:]
    val_x, val_y = data[36:, :-1], data[36:, 1:]

    model = MicroGPT(
        vocab_size=128, n_embd=48, n_head=4, n_layer=2, block_size=32, use_qk_norm=use_qk_norm
    )
    matrix_params = [
        p
        for n, p in model.named_parameters()
        if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n
    ]
    scalar_params = [
        p for n, p in model.named_parameters() if p.ndim != 2 or "tok_emb" in n or "lm_head" in n
    ]

    if use_muon:
        opt_scalar = torch.optim.AdamW(scalar_params, lr=3e-3, weight_decay=0.01)
        mom_bufs = [torch.zeros_like(p) for p in matrix_params]
        opt_all = None
    else:
        opt_scalar = None
        mom_bufs = []
        opt_all = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    model.train()
    for _ in range(steps):
        _, loss, _ = model(train_x, train_y)
        assert loss is not None
        loss.backward()
        if use_muon and opt_scalar is not None:
            opt_scalar.step()
            opt_scalar.zero_grad(set_to_none=True)
            with torch.no_grad():
                for p, buf in zip(matrix_params, mom_bufs, strict=True):
                    if p.grad is None:
                        continue
                    buf.mul_(0.85).add_(p.grad)
                    upd = _newton_schulz_5(buf, steps=5)
                    scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                    p.add_(upd, alpha=-lr * scale)
                    p.grad = None
        elif opt_all is not None:
            opt_all.step()
            opt_all.zero_grad(set_to_none=True)

    model.eval()
    with torch.no_grad():
        _, val_loss, _ = model(val_x, val_y)
        assert val_loss is not None
    return compute_val_bpb(float(val_loss.item()), bytes_per_token=1.0)


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. Real PyTorch MicroGPT Autoresearch Loop (no hardcoded mock losses)
    baseline_bpb = _eval_microgpt_variant(use_muon=False, use_qk_norm=True, lr=3e-3, steps=30)
    proposals = [
        ExperimentProposal(
            "swap_adamw_to_muon", {"use_muon": True, "use_qk_norm": True, "lr": 0.02}
        ),
        ExperimentProposal(
            "unstable_lr_no_qk_norm", {"use_muon": True, "use_qk_norm": False, "lr": 1.25}
        ),
    ]
    decisions = run_autoresearch_loop(
        baseline_val_bpb=baseline_bpb,
        proposals=proposals,
        runner_fn=lambda p: _eval_microgpt_variant(
            use_muon=bool(p.params["use_muon"]),
            use_qk_norm=bool(p.params["use_qk_norm"]),
            lr=float(p.params["lr"]),
            steps=30,
        ),
    )

    # 2. Mechanistic Interpretability (TopK SAE + Causal Patching)
    acts = rng.normal(size=(256, 32))
    sae = TopKSparseAutoencoder(d_model=32, d_sae=128, top_k=6)
    mse_init = sae.fit_step(acts, lr=0.1)
    mse_final = mse_init
    for _ in range(50):
        mse_final = sae.fit_step(acts, lr=0.1)
    attr = causal_activation_patch(
        np.array([2.5, 0.4, -0.1]),
        np.array([-1.5, 0.4, -0.1]),
        np.array([True, False, False]),
        lambda v: float(v[0]),
    )

    # 3. Quantization Outlier Ablation: Naive Per-Tensor INT4 vs Group-32 INT4
    w = rng.normal(0.0, 0.15, size=(512, 512))
    w[0, :64] *= 18.0  # Inject structured magnitude outlier row (common in LLM MLP projections)
    x = rng.normal(0.0, 1.0, size=(16, 512))
    y_fp32 = x @ w
    y_naive_int4 = x @ symmetric_group_quantize_dequantize(w, bits=4, group_size=w.size)
    naive_int4_cos = float(
        np.sum(y_fp32 * y_naive_int4)
        / (np.linalg.norm(y_fp32) * np.linalg.norm(y_naive_int4) + 1e-12)
    )
    p8 = profile_edge_quantization(w, x, bits=8)
    p4 = profile_edge_quantization(w, x, bits=4)

    mfu = estimate_mfu(124_000_000, 480_000.0)

    print("=== OmniNano-X Benchmark Report ===")
    print(f"Baseline AdamW MicroGPT : val_bpb={baseline_bpb} (30 steps)")
    print(
        "Autoresearch Decisions  : "
        + " | ".join(f"{d.name}:{d.action}({d.val_bpb})" for d in decisions)
    )
    print(f"Pretrain Est (H100 Ref) : MFU@480k_tok/s={mfu}")
    print(
        f"TopK SAE Interp (L0=6)  : MSE {mse_init:.4f} -> {mse_final:.4f} | CausalPatchRecovery={attr.causal_recovery_ratio}"
    )
    print(
        f"Outlier Quant Ablation  : Naive_INT4 cos={naive_int4_cos:.5f} | Group32_INT4 cos={p4.cosine_retention:.5f} ({p4.quant_mb}MB) | Group32_INT8 cos={p8.cosine_retention:.5f} ({p8.quant_mb}MB)"
    )


if __name__ == "__main__":
    main()
