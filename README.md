# OmniNano-X

[![CI](https://github.com/SameerBharambe/omni-nano-x/actions/workflows/ci.yml/badge.svg)](https://github.com/SameerBharambe/omni-nano-x/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-6%20passed-brightgreen.svg)](tests/)
[![Security: Bandit](https://img.shields.io/badge/security-bandit%200%20issues-brightgreen.svg)](.github/workflows/ci.yml)

**PyTorch MicroGPT Pretraining (`Muon`, `MLA`, `AuxFreeMoE`, RoPE, QK-Norm, Triton), Karpathy `autoresearch` Loop, SAE Mechanistic Interpretability & INT4 Edge Profiler**

## Showcase Video & Architecture Deck

- **1080p Showcase Video:** [`docs/media/showcase.mp4`](docs/media/showcase.mp4) · [Watch / Download](https://invideo.io/@sameer-752815/2027-ai-systems-portfolio-aegistrust-geocausalengine-omninan/notebook/seq-6.1)
- **Architecture Deck (PDF / Canva):** [`docs/media/architecture-deck.pdf`](docs/media/architecture-deck.pdf) · [View in Canva](https://canva.link/ur8qx5bs6f8uzxa)
- **Architecture Decision Records (ADRs):** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

## Architecture

```mermaid
flowchart LR
    Program["program.md Hypotheses"] --> Auto["Autoresearch Loop (Time-Boxed)"]
    Auto --> Pretrain["PyTorch MicroGPT (Muon + RoPE + QK-Norm + MLA + AuxFreeMoE + Triton)"]
    Pretrain --> Check["Evaluate val_bpb + MFU"]
    Check -->|"val_bpb Improved"| Commit["git commit"]
    Check -->|"Regressed"| Revert["git revert"]
    Commit --> Interp["TopK SAE (L0=6) + Causal Activation Patching"]
    Commit --> Edge["INT8 / INT4 Group Quantization Profiler"]
```

## Modules

1. **PyTorch MicroGPT, Muon, MLA & Aux-Free MoE (`gpt_model.py`, `pretrain.py`, `triton_kernels.py`):**
   - **Decoder Transformer (`MicroGPT`):** RMSNorm, RoPE, QK-Norm, SwiGLU MLP, **5-step Newton-Schulz Muon** on 2D hidden weights + `AdamW` on 1D/embeddings.
   - **Multi-Head Latent Attention (`MLACausalAttention`):** Low-rank joint KV compression cutting cached KV width by **`8.0x`**.
   - **Auxiliary-Loss-Free MoE (`AuxFreeMoELayer`):** Dynamic non-gradient routing bias balancing expert load without harming cross-entropy training.
   - **Fused Triton `RMSNorm + SwiGLU` Kernel** + exact NumPy parity reference & Modal T4 / USC CARC runners ([`run_gpu_eval.py`](benchmarks/run_gpu_eval.py), [`submit_carc.sh`](benchmarks/submit_carc.sh)).
2. **Karpathy `autoresearch` Loop (`autoresearch.py`, `program.md`):**
   - Time-boxed hypothesis loop committing improvements only on strict `val_bpb` gains and reverting regressions automatically.
3. **Mechanistic Interpretability (`sae_interp.py`):**
   - **TopK Sparse Autoencoder (SAE)** with unit-norm decoder columns + **Causal Activation Patching** over real Transformer residual activations.
4. **On-Device INT4/INT8 Edge Quantization (`edge_quant.py`):**
   - Group-wise INT8/INT4 symmetric weight quantization profiling compression ratio and cosine similarity retention on real Transformer MLP layers.

## Verified PyTorch & CPU Reference Results

| Benchmark (`benchmarks/run_neural_bench.py` / `run_bench.py`) | Result | Scope |
| :--- | :--- | :--- |
| **Pytest Suite (`uv run pytest -v`)** | **6/6 passed** | Pretrain, MicroGPT, MLA, AuxFreeMoE, SAE, Quantization, GPU runner CLI |
| **PyTorch MicroGPT `val_bpb` (45 steps)** | **`Muon+AdamW = 0.1457`** vs **`AdamW = 2.4458`** | Byte-sequence decoder (`RoPE + QK-Norm + SwiGLU`) |
| **MLA KV-Cache & Aux-Free MoE** | **`8.0x` KV compression**, MoE Load CV **`0.7536 -> 0.2414`** (`-68%`) | Joint low-rank KV projection + bias routing |
| **Transformer L1 TopK SAE & Causal Patching** | MSE **`6.8242 -> 0.4691`**, **`CausalPatchRecovery = 1.0511`** | Trained on MicroGPT residual activations (`L0=6`) |
| **Real MLP Weight INT8/INT4 Quantization** | **`INT8 cos = 0.99999`**, **`INT4 cos = 0.99528`** | Group-size 32 symmetric quantization |

## Quickstart

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv run ruff check src tests benchmarks && uv run bandit -r src/ -ll
uv run pytest -v --cov=omni_nano_x
uv run python benchmarks/run_neural_bench.py
```
