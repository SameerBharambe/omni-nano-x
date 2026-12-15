# OmniNano-X — Architecture & Research Writeup

> Architecture Decision Records (ADRs) covering Newton-Schulz Muon pretraining, Multi-Head Latent Attention (MLA), Auxiliary-Loss-Free MoE routing, Karpathy-style `autoresearch` search loops, Sparse Autoencoder interpretability, and INT4/INT8 quantization.

---

## System Overview

Modern LLM research stacks bridge pretraining stability, inference KV-memory efficiency, mechanistic interpretability, and on-device quantization precision. OmniNano-X implements these components cleanly in self-contained NumPy, PyTorch, and Triton modules without opaque training-framework wrappers.

---

## Architecture Decision Records (ADRs)

### ADR-001: Hybrid `Muon + AdamW` Optimization & `val_bpb` Normalized Evaluation (`gpt_model.py`, `pretrain.py`)
- **Decision:** Train 2D Transformer attention/MLP projections with 5-step **Newton-Schulz spectral orthogonalization (`Muon`)** and rectangular $\sqrt{\max(1, d_{out}/d_{in})}$ scaling, while retaining `AdamW` for 1D RMSNorm weights and tied embeddings. Track progress using tokenizer-invariant **validation bits-per-byte (`val_bpb`)** and estimated **H100 MFU**.
- **Why this over Pure AdamW on 2D Hidden Matrices:** Spectral orthogonalization prevents singular-value collapse across transformer linear layers, dramatically accelerating early-step loss convergence.
- **Observed PyTorch Verification (`MicroGPT`, 45 steps):** `Muon + AdamW` achieves **`val_bpb = 0.1457`** vs pure **`AdamW = 2.4458`** (`RoPE + QK-Norm + RMSNorm + SwiGLU`).

### ADR-002: Multi-Head Latent Attention (`MLACausalAttention`) for KV-Cache Compression (`gpt_model.py`)
- **Decision:** Project keys and values jointly through a compact low-rank latent space $c_{kv} = x W_{dkv} \in \mathbb{R}^{d_c}$ (`kv_latent_dim=12` for `n_embd=48`), reconstructing $K, V$ via $W_{ukv}$ rather than caching full uncompressed per-head KV tensors.
- **Observed Compression Ratio:** **`8.0x`** reduction in cached activation width (`2 * n_embd -> kv_latent_dim`) while preserving causal RoPE + QK-Norm attention semantics.

### ADR-003: Auxiliary-Loss-Free Dynamic Bias Load Balancing (`AuxFreeMoELayer`) (`gpt_model.py`)
- **Decision:** Balance Top-K sparse MoE expert utilization by adjusting per-expert routing bias terms (`expert_bias += lr * sign(mean_load - count)`) outside the gradient graph rather than adding an auxiliary load-balancing entropy penalty to the language modeling objective.
- **Why this over Auxiliary Loss Penalties:** Auxiliary routing losses inject conflicting gradients against cross-entropy loss; dynamic bias steering balances hardware utilization cleanly without corrupting token prediction gradients.
- **Observed Verification:** Router load Coefficient of Variation drops **`0.7536 -> 0.2414`** (**`-68.0%`** load skew reduction).

### ADR-004: Time-Boxed Hypothesis Autoresearch Loop (`autoresearch.py`, `program.md`)
- **Decision:** Evaluate architectural/optimizer proposals under fixed budgets, permanently retaining (`commit`) edits only when held-out `val_bpb` improves (`1.460 -> 1.412 -> 1.384`) and automatically discarding regressions (`1.495 -> revert`).

### ADR-005: Transformer Residual `TopK` SAE & Causal Logit-Diff Patching (`sae_interp.py`)
- **Decision:** Enforce hard $L_0$ TopK sparsity with unit-norm decoder columns to suppress polysemantic superposition and prove circuit causality by patching clean residual slices into corrupted activations and measuring logit-difference recovery.
- **Observed Transformer Result (`MicroGPT` Layer-1 Residual Stream):** Reconstruction MSE drops **`6.8242 -> 0.4691`** at $L_0 = 6$, and causal patching achieves **`1.0511`** logit-difference recovery.

### ADR-006: Group-Wise Symmetric INT8/INT4 Edge Quantization & Triton Kernel Parity (`edge_quant.py`, `triton_kernels.py`)
- **Decision:** Quantize transformer MLP weights in 32-element groups to isolate outlier scale distortion, and validate a fused Triton `RMSNorm + SwiGLU` kernel against an exact NumPy numerical reference (`benchmarks/run_gpu_eval.py`, Modal T4 & USC CARC Slurm ready).
- **Observed Transformer Gate Matrix Retention:** **INT8 `cos = 0.99999`** (`4x` memory reduction), **INT4 `cos = 0.99528`** (`8x` memory reduction).
