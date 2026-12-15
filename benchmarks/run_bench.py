"""End-to-end OmniNano-X benchmark: Muon vs AdamW, Autoresearch, SAE & INT4/INT8 Edge."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omni_nano_x.autoresearch import ExperimentProposal, run_autoresearch_loop
from omni_nano_x.edge_quant import profile_edge_quantization
from omni_nano_x.pretrain import compute_val_bpb, estimate_mfu, muon_vs_adamw_toy_benchmark
from omni_nano_x.sae_interp import TopKSparseAutoencoder, causal_activation_patch


def main() -> None:
    rng = np.random.default_rng(42)
    loss_muon, loss_adam = muon_vs_adamw_toy_benchmark(steps=45)

    proposals = [
        ExperimentProposal("swap_adamw_to_muon", {"val_bpb": 1.412}),
        ExperimentProposal("remove_qk_norm", {"val_bpb": 1.495}),
        ExperimentProposal("fused_rmsnorm_swiglu", {"val_bpb": 1.384}),
    ]
    auto = run_autoresearch_loop(
        baseline_val_bpb=1.460,
        proposals=proposals,
        runner_fn=lambda p: float(p.params["val_bpb"]),
    )

    acts = rng.normal(size=(256, 32))
    sae = TopKSparseAutoencoder(d_model=32, d_sae=128, top_k=6)
    mse_init = sae.fit_step(acts, lr=0.1)
    for _ in range(50):
        mse_final = sae.fit_step(acts, lr=0.1)
    attr = causal_activation_patch(
        np.array([2.5, 0.4, -0.1]),
        np.array([-1.5, 0.4, -0.1]),
        np.array([True, False, False]),
        lambda v: float(v[0]),
    )

    w = rng.normal(0.0, 0.15, size=(512, 512))
    x = rng.normal(0.0, 1.0, size=(16, 512))
    p8 = profile_edge_quantization(w, x, bits=8)
    p4 = profile_edge_quantization(w, x, bits=4)
    mfu = estimate_mfu(124_000_000, 480_000.0)
    bpb = compute_val_bpb(3.28, bytes_per_token=4.0)

    print("=== OmniNano-X Benchmark Report ===")
    print(f"Muon vs AdamW (45 steps): Muon_MSE={loss_muon} | AdamW_MSE={loss_adam}")
    print(f"Pretrain Telemetry      : MFU@H100(est)={mfu} | val_bpb(CE=3.28)={bpb}")
    print(
        "Autoresearch Loop       : " + " | ".join(f"{d.name}:{d.action}({d.val_bpb})" for d in auto)
    )
    print(
        f"TopK SAE Interp (L0=6)  : MSE {mse_init:.4f} -> {mse_final:.4f} | CausalPatchRecovery={attr.causal_recovery_ratio}"
    )
    print(
        f"Edge Quantization       : INT8 cos={p8.cosine_retention} ({p8.quant_mb}MB) | INT4 cos={p4.cosine_retention} ({p4.quant_mb}MB)"
    )


if __name__ == "__main__":
    main()
