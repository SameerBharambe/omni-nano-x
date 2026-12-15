# OmniNano-X: Newton-Schulz Muon Pretraining, Multi-Head Latent Attention, Auxiliary-Loss-Free MoE, and Residual SAE Interpretability

**Author:** Sameer Satish Bharambe  
**License:** MIT  
**Code & Artifacts:** [`src/omni_nano_x/`](../../src/omni_nano_x/) · [`benchmarks/`](../../benchmarks/)

---

## Abstract

Training and deploying compact language models requires aligned design across optimization, attention KV-cache footprint, sparse routing, circuit interpretability, and weight compression. OmniNano-X implements these components in self-contained PyTorch, Triton, and NumPy modules without framework indirection: a decoder Transformer (`MicroGPT`) using RoPE, RMSNorm, QK-Norm, and SwiGLU trained with 5-step Newton-Schulz Muon on 2D hidden matrices; Multi-Head Latent Attention (`MLACausalAttention`) compressing cached KV activation width by `8.0x`; an auxiliary-loss-free sparse Mixture-of-Experts (`AuxFreeMoELayer`) balancing expert utilization dynamically; a time-boxed hypothesis search loop evaluating scalar validation bits-per-byte (`val_bpb`); a residual-stream `TopK` Sparse Autoencoder paired with causal logit-difference activation patching; and symmetric group-32 INT8/INT4 quantization profiling. On matched 45-step Transformer runs, hybrid `Muon + AdamW` reaches `val_bpb = 0.1457` compared to `2.4458` for pure `AdamW`, dynamic expert bias steering cuts MoE routing load Coefficient of Variation by `68.0%` (`0.7536` to `0.2414`), a Layer-1 `TopK` SAE (`L0 = 6`) drops reconstruction MSE from `6.8242` to `0.4691` with `CausalPatchRecovery = 1.0511`, and group-32 INT4 weight quantization retains `0.99528` cosine similarity.

---

## 1. Introduction

Production LLM research loops fail when optimization experiments, inference KV budgets, mechanistic probes, and edge quantization sit in disconnected stacks. OmniNano-X keeps every step directly inspectable against byte-level `val_bpb` and real checkpoint activations.

---

## 2. System Design and Mathematical Formulations

### 2.1 Hybrid `Muon + AdamW` and `val_bpb` Telemetry
For any 2D attention or SwiGLU projection matrix $W$, momentum $B_t = 0.85 B_{t-1} + \nabla_W \mathcal{L}$ is orthogonalized via five iterations of the quintic polynomial $X_{k+1} = 3.4445 X_k - 4.7750 (X_k X_k^\top) X_k + 2.0315 (X_k X_k^\top)^2 X_k$ (`_newton_schulz_5`) with aspect-ratio scaling $\sqrt{\max(1, d_{\text{out}}/d_{\text{in}})}$, while 1D gains and tied embeddings update under `AdamW`. Keeping `val_bpb` normalized by byte count lets time-boxed hypotheses (`autoresearch.py`, `program.md`) commit or revert modifications cleanly across tokenizer variants.

### 2.2 Multi-Head Latent Attention (`MLACausalAttention`)
Instead of storing full $K, V \in \mathbb{R}^{B \times T \times d_{\text{model}}}$ per layer (`2 * n_embd` channels), `MLACausalAttention` projects hidden states into a shared low-rank latent cache $c_{kv} = x W_{dkv} \in \mathbb{R}^{B \times T \times d_c}$ (`kv_latent_dim = 12` for `n_embd = 48`) and up-projects via $W_{ukv}$, yielding exact `8.0x` KV-cache width compression.

### 2.3 Auxiliary-Loss-Free Sparse MoE (`AuxFreeMoELayer`)
To balance Top-K routing without polluting language modeling gradients with auxiliary entropy terms, expert bias shifts outside the backward graph:

$$b_e \leftarrow b_e + \eta \cdot \text{sign}(\bar{c} - c_e),$$

where $c_e$ counts tokens dispatched to expert $e$ and $\bar{c}$ is batch mean load. Selection uses $s_{i,e} + b_e$, while gate weights use unperturbed affinities $\sigma(r_{i,e})$.

### 2.4 Residual `TopK` SAE and Causal Activation Patching
`TopKSparseAutoencoder` keeps only the $k$ highest positive pre-activations per token (`L0 = 6`) and renormalizes decoder columns to unit $\ell_2$ norm after every gradient step. `causal_activation_patch` swaps masked clean activations $a_{\text{clean}}$ into corrupted states $a_{\text{corr}}$ and verifies whether target-vs-alternative logit differences recover:

$$\text{Recovery} = \frac{\Delta \ell(a_{\text{patched}}) - \Delta \ell(a_{\text{corr}})}{\Delta \ell(a_{\text{clean}}) - \Delta \ell(a_{\text{corr}})}.$$

### 2.5 Group-Wise Quantization and Triton Parity
`edge_quant.py` quantizes weights symmetrically in groups of 32 (`INT8` at `4x`, `INT4` at `8x`). `triton_kernels.py` defines `@triton.jit` `fused_rmsnorm_swiglu_kernel` alongside an exact NumPy reference (`rmsnorm_swiglu_reference`), with cloud GPU harnesses in `benchmarks/run_gpu_eval.py` and `benchmarks/submit_carc.sh`.

---

## 3. Experimental Results (`benchmarks/run_neural_bench.py`)

| Experiment | Metric Before / Baseline | Measured Result | Configuration |
| :--- | :---: | :---: | :--- |
| Pretraining (`MicroGPT`, 45 steps) | `AdamW val_bpb = 2.4458` | **`Muon+AdamW = 0.1457`** | `n_embd=48, n_layer=2, n_head=4` |
| Attention KV Footprint (`MLACausalAttention`) | `2 * 48 = 96` dims/tok | **`12` dims/tok (`8.0x`)** | `kv_latent_dim=12`, QK-Norm + RoPE |
| MoE Routing Skew (`AuxFreeMoELayer`) | Load `CV = 0.7536` | **`CV = 0.2414` (`-68.0%`)** | 15 bias steps, `n_experts=4, top_k=2` |
| Transformer L1 `TopK SAE` (`L0=6`) | Initial MSE `6.8242` | **Recon MSE `0.4691`** | Trained on `MicroGPT` activations |
| Causal Patching (`lm_head` logits) | Corrupted vs Clean | **Recovery `1.0511`** | First `d_model/2` slice patched |
| Transformer MLP Gate Quantization | FP32 Baseline | **INT8 `0.99999`, INT4 `0.99528`** | Cosine retention, group size 32 |

*(A non-contiguous slice `targets.view(-1)` `RuntimeError` caught during initial testing on `data[:36, 1:]` was resolved via `.reshape(-1)`.)*

---

## 4. Limitations and Cloud GPU Scaling Path
- **Scale and Hardware:** Local runs execute CPU PyTorch (`MicroGPT` byte sequences); multi-million-token throughput, actual Triton wall-clock speedup over PyTorch eager, and `lm-evaluation-harness` perplexity require CUDA hardware via `benchmarks/run_gpu_eval.py` (Modal T4) or `benchmarks/submit_carc.sh` (USC CARC Slurm).
- **Zero-Loss Autoresearch Harness:** `run_autoresearch_loop` verifies the commit/revert policy loop locally cleanly; full multi-hour FineWeb training runs require cloud GPU execution.
