"""Real PyTorch Transformer training, MLA, Aux-Free MoE, TopK SAE, causal patching & INT4."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omni_nano_x.distill import run_logit_distillation_benchmark
from omni_nano_x.edge_quant import profile_edge_quantization
from omni_nano_x.gpt_model import train_micro_gpt_comparison
from omni_nano_x.sae_interp import TopKSparseAutoencoder, causal_activation_patch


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


if __name__ == "__main__":
    main()
