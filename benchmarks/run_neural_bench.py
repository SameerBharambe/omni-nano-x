"""Real PyTorch Transformer training, MLA, Aux-Free MoE, TopK SAE, causal patching & INT4."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omni_nano_x.distill import run_logit_distillation_benchmark
from omni_nano_x.edge_quant import profile_edge_quantization
from omni_nano_x.gpt_model import MicroGPT, _build_byte_corpus, train_micro_gpt_comparison
from omni_nano_x.sae_interp import TopKSparseAutoencoder, causal_activation_patch


def _width_scaling_curve() -> list[tuple[int, int, float]]:
    data = _build_byte_corpus(seq_len=32, n_seqs=48)
    train_x, train_y = data[:36, :-1], data[:36, 1:]
    val_x, val_y = data[36:, :-1], data[36:, 1:]
    results: list[tuple[int, int, float]] = []
    for width in (24, 48, 72):
        torch.manual_seed(42)
        m = MicroGPT(vocab_size=128, n_embd=width, n_head=4, n_layer=2, block_size=32)
        opt = torch.optim.AdamW(m.parameters(), lr=6e-3, weight_decay=0.01)
        m.train()
        for _ in range(30):
            _, loss, _ = m(train_x, train_y)
            assert loss is not None
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            _, v_loss, _ = m(val_x, val_y)
            assert v_loss is not None
        params = sum(p.numel() for p in m.parameters())
        results.append((width, params, round(float(v_loss.item()) / math.log(2.0), 4)))
    return results


def main() -> None:
    neural = train_micro_gpt_comparison(steps=45, seed=42)
    acts = neural.residual_activations
    d_model = acts.shape[1]

    sae = TopKSparseAutoencoder(d_model=d_model, d_sae=d_model * 4, top_k=6, seed=42)
    mse0 = sae.fit_step(acts, lr=0.05)
    mse1 = mse0
    for _ in range(40):
        mse1 = sae.fit_step(acts, lr=0.05)

    target_tok = int(np.argmax(neural.sample_act_clean @ neural.lm_head_weight.T))
    alt_tok = int(np.argmin(neural.sample_act_clean @ neural.lm_head_weight.T))

    def logit_diff_fn(vec: np.ndarray) -> float:
        logits = vec @ neural.lm_head_weight.T
        return float(logits[target_tok] - logits[alt_tok])

    mask = np.ones(d_model, dtype=bool)
    mask[d_model // 2 :] = False
    patch = causal_activation_patch(
        neural.sample_act_clean, neural.sample_act_corrupted, mask, logit_diff_fn
    )

    q8 = profile_edge_quantization(neural.fc_weight, acts[:16], bits=8)
    q4 = profile_edge_quantization(neural.fc_weight, acts[:16], bits=4)
    dist = run_logit_distillation_benchmark()
    scaling = _width_scaling_curve()

    print("=== OmniNano-X PyTorch MicroGPT Neural Verification ===")
    print(
        f"Transformer val_bpb (45 steps): Muon+AdamW={neural.muon_final_bpb} vs AdamW={neural.adamw_final_bpb}"
    )
    print(
        f"MLA & Aux-Free MoE            : KV_Cache_Compression={neural.mla_kv_compression_ratio}x | MoE_Load_CV {neural.moe_load_cv_before} -> {neural.moe_load_cv_after}"
    )
    print(
        f"Transformer L1 SAE (L0=6)     : ReconMSE {mse0:.4f} -> {mse1:.4f} | CausalPatchRecovery={patch.causal_recovery_ratio}"
    )
    print(
        f"Real Weight Quantization      : INT8 cos={q8.cosine_retention} ({q8.quant_mb}MB) | INT4 cos={q4.cosine_retention} ({q4.quant_mb}MB)"
    )
    print(
        f"Logit KL Distillation (tau=1.5): Teacher={dist.teacher_val_bpb} | Student_CE={dist.student_ce_only_val_bpb} | ForwardKL={dist.student_forward_kl_val_bpb} | ReverseKL={dist.student_reverse_kl_val_bpb}"
    )
    print(
        "Width Scaling Law (30st): "
        + " -> ".join(f"d={w}({p // 1000}K):{bpb}" for w, p, bpb in scaling)
    )


if __name__ == "__main__":
    main()
