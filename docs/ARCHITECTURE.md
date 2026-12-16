# OmniNano-X — Architecture & Research Decisions (HLD / LLD / ADRs)

> Structured High-Level Design, Low-Level Component Contracts, and Architecture Decision Records covering Newton-Schulz Muon, Multi-Head Latent Attention, Aux-Free MoE, Autoresearch gating, TopK SAE patching, and Group-32 INT4 quantization.

---

## 1. High-Level Design (HLD)

OmniNano-X unifies model optimization, inference memory shrinking, automated experimentation, interpretability, and edge compression:
- `program.md` Proposals $\to$ `run_autoresearch_loop` $\to$ `MicroGPT` (`Muon` + `MLA` + `AuxFreeMoE`) $\to$ accept/revert via `val_bpb` $\to$ `TopKSparseAutoencoder` + `profile_edge_quantization` / Triton CUDA.

---

## 2. Low-Level Design (LLD)

- **Parameter Partitioning (`gpt_model.py`):** 2D attention/MLP matrices route through 5-step Newton-Schulz orthogonalization (`_newton_schulz_5`), while 1D `RMSNorm` gains and tied embeddings update with `AdamW`.
- **Quantization Grouping (`edge_quant.py`):** Reshapes arbitrary flat tensors (with zero-padding remainder handling) into 32-element blocks so outlier channels distort at most 32 neighbors instead of an entire layer.
- **CUDA/Triton Parity (`triton_kernels.py`, `benchmarks/run_gpu_eval.py`):** Co-locates `@triton.jit` `fused_rmsnorm_swiglu_kernel` with exact NumPy reference (`rmsnorm_swiglu_reference`) so CPU CI validates numerical parity, while live **NVIDIA Tesla T4** (Google Colab) measures **`0.0802 ms`** Triton vs **`1.1368 ms`** PyTorch Eager (**`14.175x`** speedup, `muon_mse=0.0064` vs `0.02727`, `val_bpb=1.183`, `int4_cosine=0.9955`).

---

## 3. Architecture Decision Records (ADRs)

### ADR-001: Hybrid `Muon + AdamW` & `val_bpb` Evaluation (`gpt_model.py`, `pretrain.py`)
- **Decision:** Orthogonalize momentum updates on 2D linear projections (`_newton_schulz_5`) while using `AdamW` on 1D weights and embeddings, measured via byte-normalized `val_bpb`.
- **Measured Result (`run_neural_bench.py`, 45 steps):** `Muon + AdamW` reaches **`val_bpb = 0.1457`** vs pure **`AdamW = 2.4458`**.

### ADR-002: Multi-Head Latent Attention (`MLACausalAttention`)
- **Decision:** Project keys/values into low-rank latent `c_kv` (`kv_latent_dim=12` for `n_embd=48`), reducing cached KV width by **`8.0x`** (`96 -> 12` channels/token).

### ADR-003: Auxiliary-Loss-Free Sparse MoE (`AuxFreeMoELayer`)
- **Decision:** Adjust per-expert bias outside autograd (`expert_bias += lr * sign(mean_load - count)`), dropping load CV **`0.7536 -> 0.2414`** (**`-68.0%`**) without contaminating token cross-entropy gradients.

### ADR-004: Live Autoresearch Commit/Revert Loop (`autoresearch.py`, `benchmarks/run_bench.py`)
- **Decision:** Gate proposals on actual `MicroGPT` validation `val_bpb`: accepts **`swap_adamw_to_muon` (`1.5044` vs `3.5913` baseline)** and automatically reverts **`unstable_lr_no_qk_norm` (`1.8194`)**.

### ADR-005: Layer-1 `TopK SAE` & Causal Activation Patching (`sae_interp.py`)
- **Decision:** Enforce $L_0=6$ hard sparsity and unit-norm decoder renormalization; drops Layer-1 residual MSE **`6.8242 -> 0.4691`** with **`1.0511`** causal logit-difference recovery.

### ADR-006: Group-32 INT4 Edge Quantization, Swift Package & MLX Metal (`edge_quant.py`, `apple_silicon/`)
- **Decision:** Partition weights into 32-element symmetric blocks rather than single per-tensor scaling, and ship both a native Swift package (`OmniQuantSwift` + `swift-quant-bench`) and Apple Silicon `MLX` Metal GPU runner (`apple_silicon/bench_mlx_metal.py`) validated on `macos-15`.
- **Measured Result (`run_bench.py` & `macos-15` M1 CI):** Under magnitude outliers, Python Group-32 INT4 holds **`cos = 0.99538`** (vs `0.42555` Naive INT4). On live **Apple Silicon M1 (`macos-15`, `Device(gpu, 0)`, `metal_available=true`)**, Swift Group-32 INT4 holds **`cos = 0.99807`** vs `0.00000` Naive INT4 downstream (`0.293 ms`), while MLX M1 Metal GPU runs Group-32 INT4 matmul in **`3.024 ms`** (vs `4.879 ms` FP16 `RMSNorm+SwiGLU`).

### ADR-007: Temperature-Scaled Forward & Reverse KL Distillation (`distill.py`)
- **Decision:** Train a compressed 1-layer student (`n_embd=24`) from a 2-layer `MicroGPT` teacher (`n_embd=48`, `val_bpb = 0.1343`) via temperature-scaled Forward KL and Reverse KL ($\tau = 1.5$).
- **Measured Result (`run_neural_bench.py`):** Forward KL drops student `val_bpb` from **`1.7603`** (CE-only) to **`1.6371`**, while Reverse KL reaches `1.7454`.
