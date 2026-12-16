# OmniNano-X

[![CI](https://github.com/SameerBharambe/omni-nano-x/actions/workflows/ci.yml/badge.svg)](https://github.com/SameerBharambe/omni-nano-x/actions/workflows/ci.yml)
[![Interactive Architecture](https://img.shields.io/badge/GitDiagram-Interactive_Map-A78BFA.svg)](https://gitdiagram.com/SameerBharambe/omni-nano-x)
[![Apple Silicon CI](https://github.com/SameerBharambe/omni-nano-x/actions/workflows/apple-silicon.yml/badge.svg)](https://github.com/SameerBharambe/omni-nano-x/actions/workflows/apple-silicon.yml)
[![License: Evaluation Only](https://img.shields.io/badge/License-All_Rights_Reserved_(Eval_Only)-red.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/pytest-7%20passed-brightgreen.svg)](tests/)
[![Security: Bandit](https://img.shields.io/badge/security-bandit%200%20issues-brightgreen.svg)](.github/workflows/ci.yml)

**Faster LLM pretraining, 8x smaller KV memory, automated hypothesis search, circuit-level interpretability, and outlier-safe 4-bit compression.** Pure, readable PyTorch + Triton + Apple MLX/Swift primitives without heavy framework boilerplate.

> **Connected AI Systems Portfolio:** **`OmniNano-X`** *(Train, Distill & Kernels)* $\to$ [`AegisTrust`](https://github.com/SameerBharambe/aegis-trust) *(Serve, Guard, RAG & Align)* $\to$ [`CausalStream`](https://github.com/SameerBharambe/causal-stream) *(C++20 Stream, Causal OPE & Rank)*

| Subsystem Status | `Muon Pretrain: Active` · `Colab T4 Triton: 14.175x` · `Logit KL: 1.6371` · `Apple M1 MLX: 3.024 ms` · `Pytest: 7/7` |
| :--- | :--- |

![OmniNano-X Product Walkthrough](docs/media/demo-preview.gif)

> **Interactive Assets & Deep Dives:** [Product Video (1080p MP4)](docs/media/showcase.mp4) · [5-Slide Architecture Deck (PDF)](docs/media/architecture-deck.pdf) · [Interactive Repo Map](https://gitdiagram.com/SameerBharambe/omni-nano-x) · [Research Paper](docs/PAPER.md) · [`paper.tex`](docs/paper.tex) · [ADRs](docs/ARCHITECTURE.md)

---

## Why This Exists (In Plain English)

Building efficient language models involves four headaches that usually live in completely separate repos:
1. **Slow training convergence:** Standard optimizers waste early steps when weight matrices collapse along dominant directions.
2. **Exploding inference memory & expert collapse:** Long conversations bloat attention KV caches, and sparse Mixture-of-Experts layers collapse onto 1–2 overloaded experts unless carefully steered.
3. **Black-box weights:** When a model fails, teams guess blindly instead of measuring which internal features causally drive its logits.
4. **Quantization collapse on edge devices:** Compressing weights naively to 4-bit (`INT4`) breaks whenever a few large outlier weights stretch the scale across an entire layer.

**OmniNano-X** connects every step in clean, self-contained PyTorch and NumPy/Triton primitives:

| What Improved | Baseline | OmniNano-X | Verified Result | Scope |
| :--- | :--- | :--- | :--- | :--- |
| **45-Step Training (`val_bpb`)** | Pure `AdamW` (`2.4458`) | `Muon` (5-step NS) + `AdamW` | **`0.1457` (`-94.0%` loss)** | `MicroGPT` CPU PyTorch |
| **Real Autoresearch Loop** | Baseline `3.5913` | `swap_adamw_to_muon` vs `no_qk_norm` | **Commit `1.5044` / Revert `1.8194`** | Real 30-step `MicroGPT` |
| **KV-Cache Width (`MLA`)** | Full MHA KV (`96` dims/tok) | Low-rank latent `c_kv` | **`12` dims/tok (`8.0x` shrink)** | `MLACausalAttention` |
| **Sparse MoE Load Skew** | Biased Experts (`CV = 0.7536`) | Out-of-graph bias steering | **`CV = 0.2414` (`-68.0%`)** | `AuxFreeMoELayer` (15 steps) |
| **Circuit Interpretability** | Initial SAE MSE `6.8242` | `TopK SAE (L0=6)` + Patching | **MSE `0.4691`, Patch Recov `1.0511`** | Layer-1 residual stream |
| **Outlier `INT4` Edge Retention** | Naive Per-Tensor `INT4` (`0.4256`) | Group-32 Symmetric `INT4` | **`0.99538` cos (`8x` shrink)** | Structured `18x` outlier row |
| **Logit KL Distillation ($\tau=1.5$)** | Student CE-Only (`1.7603`) | Teacher-to-Student Forward/Reverse KL | **`1.6371` (`-0.1232` `val_bpb`)** | Teacher `0.1343`, 45-step student |
| **Width Scaling Law (`30` steps)** | Width `d=24`, `17K` params (`2.5072`) | Width `d=48` (`61K`) $\to$ `d=72` (`133K`) | **`2.5072` $\to$ `2.4901` $\to$ `2.4031`** | Monotonic `val_bpb` scaling |
| **CUDA Fused Kernel (`Tesla T4`)** | PyTorch Eager (`1.1368 ms`) | Live `@triton.jit` RMSNorm+SwiGLU | **`0.0802 ms` (`14.175x` faster)** | Live Colab Tesla T4 (`val_bpb=1.183`, `int4=0.9955`) |
| **Public `WikiText-2` (`CUDA T4`)** | Student CE (`6.3964`), `AdamW` (`4.2311`) | KL Distill + `Muon` + Group-32 | **KL `6.3531`, INT4 `0.99555`, `Muon` `4.3218`** | `Salesforce/wikitext` (`80`st, honest report) |
| **Apple Silicon (`Swift` + `MLX` GPU)** | Naive `INT4` (`0.0000` downstream cos) | `OmniQuantSwift` + `mlx` M1 Metal | **`0.99807` cos (`0.293 ms`), MLX `3.024 ms`** | Live `macos-15` M1 GPU CI |

---

## High-Level Design (HLD)

OmniNano-X wraps model training, architecture variations, interpretability probes, and edge quantization behind one byte-normalized metric (`val_bpb`):

![High-Level Architecture](docs/diagrams/architecture.svg)

<details>
<summary><b>Click to Expand: Interactive System Flow (Mermaid) & Low-Level Module Contracts (LLD)</b></summary>

```mermaid
flowchart LR
    H["program.md Ideas"] --> A["Autoresearch Loop (Real val_bpb Gate)"]
    A --> M["PyTorch MicroGPT (RoPE + QK-Norm + Muon + MLA + AuxFreeMoE)"]
    M --> G{"Held-out val_bpb Improved?"}
    G -->|"Yes (1.5044)"| C["Accept / Commit Checkpoint"]
    G -->|"No (1.8194)"| R["Revert Instability"]
    C --> S["TopK SAE (L0=6) + Causal Patching"]
    C --> Q["Group-32 INT4 + Colab T4 Triton + Apple MLX"]
```

| Subsystem | Module Path | Key Classes / Functions | Core Engineering Invariants |
| :--- | :--- | :--- | :--- |
| **Transformer & Muon** | [`gpt_model.py`](src/omni_nano_x/gpt_model.py), [`pretrain.py`](src/omni_nano_x/pretrain.py) | `MicroGPT`, `MLACausalAttention`, `AuxFreeMoELayer`, `_newton_schulz_5` | Applies 5-step Newton-Schulz orthogonalization only to 2D hidden matrices; AdamW on 1D/embeddings |
| **Autoresearch Gate** | [`autoresearch.py`](src/omni_nano_x/autoresearch.py), [`program.md`](program.md) | `run_autoresearch_loop` | Deterministic commit/revert strictly gated by scalar `val_bpb` improvement |
| **Mechanistic SAE** | [`sae_interp.py`](src/omni_nano_x/sae_interp.py) | `TopKSparseAutoencoder`, `causal_activation_patch` | Enforces exact $L_0=k$ active latents + unit-$\ell_2$ decoder renormalization every step |
| **Edge Quant & Triton** | [`edge_quant.py`](src/omni_nano_x/edge_quant.py), [`triton_kernels.py`](src/omni_nano_x/triton_kernels.py) | `profile_edge_quantization`, `fused_rmsnorm_swiglu_kernel` | 32-element group symmetric quantization + exact NumPy parity reference for Triton |
| **Distillation & Apple Silicon** | [`distill.py`](src/omni_nano_x/distill.py), [`apple_silicon/`](apple_silicon/) | `run_logit_distillation_benchmark`, `GroupQuantizer`, `bench_mlx_metal.py` | Forward/Reverse KL logit distillation (`1.7603 -> 1.6371`) + Native Swift & `MLX` M1 Metal GPU CI |
| **Cloud GPU Harnesses** | [`run_gpu_eval.py`](benchmarks/run_gpu_eval.py), [`submit_carc.sh`](benchmarks/submit_carc.sh) | CUDA + Triton + Modal T4 runners | Verified live on Colab Tesla T4 (`14.175x` Triton speedup); ready for Kaggle/Slurm clusters |

</details>

---

## ML System Design & Measured Results

![Verified Benchmark Comparison](docs/diagrams/benchmarks.svg)

<details>
<summary><b>Click to Expand: Optimizer Design, Hardware Verification & Verified Benchmark Log</b></summary>

- **Why Orthogonalized Updates (`Muon`) Beat Plain `AdamW` on 2D Weights:** Pure adaptive element-wise scaling lets attention/MLP singular values drift asymmetrically early in training. Five quintic Newton-Schulz iterations whiten gradient matrices before updating (`0.1457` vs `2.4458` `val_bpb` at 45 steps), while `QK-Norm` prevents logit explosions at aggressive learning rates (validated directly when `unsafe lr=1.25` without `QK-Norm` degrades `val_bpb` to `1.8194` and gets reverted).
- **Zero-Interference MoE Balancing:** Auxiliary load-balancing losses fight cross-entropy token prediction gradients. `AuxFreeMoELayer` adjusts discrete routing biases outside autograd, cutting load CV `-68.0%` cleanly.
- **Why Group-32 Beats Naive Per-Tensor INT4:** Real LLM MLP layers contain isolated outlier channels (`18x` magnitude spikes). Per-tensor quantization stretches one global scale over the entire matrix (`cos = 0.42555`), whereas Group-32 isolates outliers locally and keeps `cos = 0.99538`.
- **Honest Hardware Scope:** All `MicroGPT` training/SAE/distillation ablations are verified on CPU PyTorch, **Triton CUDA (`14.175x`, `0.0802 ms` vs `1.1368 ms` Eager, `muon_mse=0.0064` vs `0.02727`, `val_bpb=1.183`)** is verified live on an **NVIDIA Tesla T4 GPU** (Google Colab), and **Swift + MLX (`3.024 ms`)** is verified live on **Apple Silicon M1 (`macos-15` `Device(gpu, 0)`)**.

```text
Autoresearch (30st real): Base=3.5913 -> Muon:commit(1.5044) | NoQKNorm:revert(1.8194)
Transformer (45 steps)  : Muon+AdamW=0.1457 vs AdamW=2.4458 | MLA 8.0x KV | MoE CV 0.7536 -> 0.2414
Logit KL Distill (t=1.5): Teacher=0.1343 | Student_CE=1.7603 -> ForwardKL=1.6371 | ReverseKL=1.7454
Width Scaling Law (30st): d=24(17K):2.5072 -> d=48(61K):2.4901 -> d=72(133K):2.4031
Live Colab Tesla T4     : eager=1.1368ms -> triton=0.0802ms (14.175x) | val_bpb=1.183 | int4=0.9955
Public WikiText-2 (T4)  : StudentKL=6.3531 (vs 6.3964 CE) | INT4=0.99555 | AdamW=4.2311 vs Muon=4.3218
Apple Silicon M1 (CI)   : Swift Group-32 cos=0.99807 (0.293 ms) | MLX Metal GPU=3.024 ms
```
*(Honest WikiText-2 note: while `Muon` beats `AdamW` on structured code (`0.1457` vs `2.4458`), fixed-LR `0.02` `Muon` over a brief `80`-step schedule on noisy English byte tokens lags slightly (`4.3218` vs `4.2311`), whereas KL distillation (`6.3531`) and Group-32 INT4 (`0.99555`) generalize cleanly.)*

</details>

---

## Quickstart & Reproducibility

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv run ruff check src tests benchmarks && uv run bandit -r src/ -ll
uv run pytest -v --cov=omni_nano_x
uv run python benchmarks/run_bench.py
uv run python benchmarks/run_neural_bench.py
```

### Run Real CUDA / Triton Benchmarks (Free Colab or Kaggle T4)
```bash
git clone https://github.com/SameerBharambe/omni-nano-x.git && cd omni-nano-x
pip install -e ".[dev,gpu]" && python benchmarks/run_gpu_eval.py --device cuda --steps 80 --json-out gpu_results.json
python benchmarks/run_public_eval.py --device cuda --steps 80 --json-out public_results.json
```

---

## Documentation Index
- **Research Paper:** [`docs/PAPER.md`](docs/PAPER.md) · [`docs/paper.tex` (LaTeX)](docs/paper.tex)
- **Architecture Decision Records (ADRs):** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Milestone Notes:** [`001 Pretrain, SAE & Quant`](docs/lab-updates/001-v0.1-pretrain-sae-quant.md) · [`002 MicroGPT, MLA & Aux-Free MoE`](docs/lab-updates/002-v0.2-microgpt-mla-moe.md)
