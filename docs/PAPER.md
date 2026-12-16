# OmniNano-X: Newton-Schulz Muon Pretraining, Multi-Head Latent Attention, Aux-Free MoE, and Residual SAE Patching

**Author:** Sameer Satish Bharambe  
**License:** All Rights Reserved (Source-Available Evaluation Only)  
**Source & Benchmarks:** [`src/omni_nano_x/`](../src/omni_nano_x/) · [`benchmarks/`](../benchmarks/) · [`LaTeX Source (paper.tex)`](paper.tex)

---

## Abstract

Training and deploying compact language models require aligned engineering across optimizer geometry, KV-cache memory footprint, sparse expert routing, mechanistic interpretability, and outlier-safe quantization. **OmniNano-X** implements all five layers inside transparent PyTorch, Triton, and NumPy modules without opaque framework wrappers: a decoder Transformer (`MicroGPT`) using RoPE, RMSNorm, QK-Norm, and SwiGLU trained with 5-step Newton-Schulz Muon on 2D matrices; Multi-Head Latent Attention (`MLACausalAttention`) cutting KV-cache width by `8.0x`; Auxiliary-Loss-Free sparse MoE (`AuxFreeMoELayer`); a time-boxed hypothesis loop evaluated by validation bits-per-byte (`val_bpb`); a Layer-1 `TopK` Sparse Autoencoder paired with causal logit-difference activation patching; and Group-32 INT8/INT4 profiling. Across matched 45-step `MicroGPT` runs, `Muon + AdamW` achieves `val_bpb = 0.1457` compared to `2.4458` for `AdamW`; an automated 30-step autoresearch sweep commits Muon (`1.5044` vs baseline `3.5913`) and reverts unstable un-normalized high-LR updates (`1.8194`); dynamic MoE bias cuts routing CV by `68.0%` (`0.7536 -> 0.2414`); Layer-1 SAE (`L0 = 6`) drops MSE from `6.8242` to `0.4691` (`CausalPatchRecovery = 1.0511`); and Group-32 INT4 retains `0.99538` cosine similarity under `18x` magnitude outliers where per-tensor INT4 collapses to `0.42555`.

---

## 1. Plain-English Overview

Most language model stacks split training scripts, attention kernels, interpretability probes, and quantization scripts across incompatible codebases. OmniNano-X makes every stage self-contained and measurable under one byte-normalized unit (`val_bpb`).

---

## 2. Architecture & Mathematical Formulations

### 2.1 Hybrid `Muon + AdamW` & `val_bpb` Autoresearch
*In plain terms: orthogonalize gradient updates on 2D hidden weight matrices so learning spreads evenly across directions instead of collapsing.*

For 2D attention and MLP weights $W$, momentum $B_t = 0.85 B_{t-1} + \nabla_W \mathcal{L}$ runs five quintic Newton-Schulz steps (`_newton_schulz_5`) with aspect scaling $\sqrt{\max(1, d_{\text{out}}/d_{\text{in}})}$, while 1D gains and embeddings use `AdamW`:

$$X_{k+1} = 3.4445 X_k - 4.7750 (X_k X_k^\top) X_k + 2.0315 (X_k X_k^\top)^2 X_k.$$

### 2.2 Multi-Head Latent Attention (`MLACausalAttention`)
*In plain terms: store compressed low-rank summaries instead of full per-head Key/Value matrices, cutting inference KV memory by 8x.*

`MLACausalAttention` projects hidden states into latent $c_{kv} = x W_{dkv} \in \mathbb{R}^{B \times T \times d_c}$ (`kv_latent_dim = 12` vs `2 * n_embd = 96`), reducing KV width `8.0x` and reconstructing $K, V$ on demand via $W_{ukv}$.

### 2.3 Auxiliary-Loss-Free Sparse MoE (`AuxFreeMoELayer`)
*In plain terms: nudge under-used experts gently outside the gradient graph so token prediction gradients stay clean.*

Instead of adding an auxiliary entropy penalty to cross-entropy loss, expert biases step outside autograd:

$$b_e \leftarrow b_e + \eta \cdot \operatorname{sign}(\bar{c} - c_e),$$

where $c_e$ counts tokens routed to expert $e$ and $\bar{c}$ is batch mean load. Selection adds $b_e$, while gate weights keep unperturbed router scores.

### 2.4 Residual `TopK` SAE & Causal Activation Patching
*In plain terms: decompose noisy neural vectors into sparse interpretable concepts and test whether swapping clean concepts flips the model's final prediction.*

`TopKSparseAutoencoder` retains the $k=6$ top positive pre-activations per token with unit-$\ell_2$ decoder columns. Swapping clean slices $a_{\text{clean}}$ into corrupted states $a_{\text{corr}}$ checks logit-difference recovery:

$$\text{Recovery} = \frac{\Delta \ell(a_{\text{patched}}) - \Delta \ell(a_{\text{corr}})}{\Delta \ell(a_{\text{clean}}) - \Delta \ell(a_{\text{corr}})}.$$

### 2.5 Outlier-Safe Group-32 Quantization & Triton Kernel
Quantizing across an entire matrix fails when isolated channels spike in amplitude (`18x` outliers collapse naive INT4 to `0.42555` cosine). Symmetric **Group-32 quantization** (`edge_quant.py`) bounds distortion locally (`cos = 0.99538` INT4, `0.99999` INT8), alongside a `@triton.jit` `fused_rmsnorm_swiglu_kernel` validated against a NumPy reference.

---

## 3. Experimental Results & Ablations (`run_bench.py` & `run_neural_bench.py`)

| Experiment | Baseline | OmniNano-X Result | Notes |
| :--- | :---: | :---: | :--- |
| Pretraining (`MicroGPT`, 45 steps) | `AdamW val_bpb = 2.4458` | **`Muon+AdamW = 0.1457`** | `n_embd=48, n_layer=2, n_head=4` |
| Live Autoresearch (30 steps) | `AdamW = 3.5913` | **`Muon commit = 1.5044` / `NoQKNorm revert = 1.8194`** | Real `MicroGPT` runner |
| KV Cache Footprint (`MLA`) | `96` dims/tok | **`12` dims/tok (`8.0x`)** | `kv_latent_dim=12`, RoPE + QK-Norm |
| MoE Load Skew (`AuxFreeMoE`) | `CV = 0.7536` | **`CV = 0.2414` (`-68.0%`)** | 15 steps, `n_experts=4, top_k=2` |
| Transformer Layer-1 `TopK SAE` | `6.8242` MSE | **`0.4691` MSE, `1.0511` recovery** | `L0 = 6`, real residual stream |
| Outlier `INT4` Retention | `0.42555` (Per-Tensor) | **`0.99538` (Group-32)** | `0.125 MB` vs `1.00 MB` FP32 |
| Logit KL Distillation ($\tau=1.5$) | `1.7603` (Student CE) | **`1.6371` (Forward KL)** / `1.7454` (Reverse KL) | Teacher `0.1343`, 45-step student |
| MLP Gate Quantization | FP32 | **INT8 `0.99999`, INT4 `0.99528`** | Real trained `MicroGPT` `w_gate` |
| Apple Silicon Swift + MLX M1 GPU (`macos-15`) | `0.00000` (Naive `INT4` downstream) | **Swift `0.99807` (`0.293 ms`), MLX `3.024 ms`** | `Device(gpu, 0)` Metal CI (`FP16 4.879 ms`) |
| Live CUDA Triton Kernel (`Tesla T4`) | `1.1368 ms` (PyTorch Eager) | **`0.0802 ms` (`14.175x` speedup)** | Colab Tesla T4 (`muon_mse=0.0064`, `val_bpb=1.183`, `int4=0.9955`) |
| Public `WikiText-2` (`CUDA T4`, `80` steps) | Student CE `6.3964` / `AdamW` `4.2311` | **KL `6.3531`, INT4 `0.99555`** (`Muon` `4.3218`) | Real `wikitext-2-raw-v1` byte tokens |

*(During testing, passing non-contiguous `data[:36, 1:]` triggered a `.view(-1)` `RuntimeError`; replacing it with `.reshape(-1)` fixed arbitrary batch slicing cleanly.)*

---

## 4. Hardware Verification Summary
- **CPU PyTorch + CI:** Unit tests (`7/7 pytest`), Bandit SAST (`0` issues), `MicroGPT` byte-corpus ablations, and Forward/Reverse KL distillation run deterministically on CPU CI.
- **Live NVIDIA Tesla T4 (Google Colab):** `benchmarks/run_gpu_eval.py --device cuda --steps 80` executed on real CUDA + `@triton.jit` (`NVIDIA-SMI 580.82.07`, CUDA 13.0), achieving **`14.175x`** Triton `fused_rmsnorm_swiglu_kernel` speedup (`0.0802 ms` vs `1.1368 ms` PyTorch Eager), `muon_mse = 0.0064` (vs `0.02727` AdamW), `val_bpb = 1.183`, and `int4_cosine = 0.9955`.
- **Live Apple Silicon M1 (`macos-15` CI):** `OmniQuantSwiftTests` verified Group-32 INT4 (`cos = 0.99807` in `0.293 ms` vs `0.00000` Naive INT4), and `MLX` ran Group-32 INT4 matmul in `3.024 ms` on `Device(gpu, 0)`.
