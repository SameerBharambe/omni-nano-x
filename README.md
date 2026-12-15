# OmniNano-X

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-5%20passed-brightgreen.svg)](tests/)
[![Security: Bandit](https://img.shields.io/badge/security-bandit%200%20issues-brightgreen.svg)](.github/workflows/ci.yml)

**Modernized Pretraining (`Muon`, RoPE, QK-Norm, Triton), Karpathy `autoresearch` Loop, SAE Mechanistic Interpretability & INT4 Edge Profiler**

## Showcase Video & Architecture Deck

- **1080p Showcase Video:** [`docs/media/showcase.mp4`](docs/media/showcase.mp4) · [Watch / Download on invideo](https://invideo.io/@sameer-752815/2027-ai-systems-portfolio-aegistrust-geocausalengine-omninan/notebook/seq-6.1)
- **Architecture Deck (PDF / Canva):** [`docs/media/architecture-deck.pdf`](docs/media/architecture-deck.pdf) · [View in Canva](https://canva.link/ur8qx5bs6f8uzxa)
- **Engineering Writeup:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

## Architecture

```mermaid
flowchart LR
    Program["program.md Hypotheses"] --> Auto["Autoresearch Loop (Time-Boxed)"]
    Auto --> Pretrain["Pretrain Engine (Muon vs AdamW + RoPE + Triton)"]
    Pretrain --> Check["Evaluate val_bpb + MFU"]
    Check -->|"val_bpb Improved"| Commit["git commit"]
    Check -->|"Regressed"| Revert["git revert"]
    Commit --> Interp["TopK SAE + Causal Activation Patching"]
    Commit --> Edge["INT8 / INT4 Group Quantization Profiler"]
```

## Modules

1. **Modern Pretraining & Optimizers (`pretrain.py`, `triton_kernels.py`):**
   - **Muon Optimizer** (Momentum Orthogonalized by Newton-Schulz) vs. **AdamW**, **RoPE**, **QK-Norm**, **SwiGLU**, **Model FLOPs Utilization (MFU %)**, and **`val_bpb` (bits-per-byte)**.
   - Custom **Triton fused `RMSNorm + SwiGLU` kernel** for NVIDIA GPUs.
2. **Karpathy `autoresearch` Loop (`autoresearch.py`, `program.md`):**
   - Time-boxed hypothesis search that commits config/architecture changes only when scalar `val_bpb` strictly improves and reverts regressions automatically.
3. **Mechanistic Interpretability (`sae_interp.py`):**
   - **TopK Sparse Autoencoder (SAE)** with unit-norm decoder columns + **Causal Activation Patching** measuring logit-difference causal effect.
4. **On-Device INT4/INT8 Edge & Multimodal Alignment (`edge_quant.py`):**
   - Group-wise INT8/INT4 symmetric weight quantization profiling **model size (MB)**, **cosine retention**, and **quantization fragility**.

## Quickstart & CI Checks

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
uv run ruff check src tests benchmarks
uv run ruff format --check src tests benchmarks
uv run bandit -r src/ -ll
uv run pytest -v --cov=omni_nano_x
uv run python benchmarks/run_bench.py
```

### GPU Scaling (Modal T4 / USC CARC / Kaggle T4)

```bash
uv run python benchmarks/run_gpu_eval.py --device cuda --json-out gpu_results.json
# Or via Modal:
uv run modal run benchmarks/run_gpu_eval.py
```

## Verified Local Benchmark & Test Results (CPU Reference Suite)

- **Test Suite:** `5/5` passing (`uv run pytest -v`).
- **Shift-Left SAST:** `0` Medium/High issues (`uv run bandit -r src/ -ll`).
- **Benchmark (`benchmarks/run_bench.py`):**
  - `Muon` vs. `AdamW` (ill-conditioned 2-layer factorization, 45 steps): `Muon_MSE = 0.2473`, `AdamW_MSE = 0.0665`
  - Pretrain Telemetry: `MFU@H100 (est) = 0.3611`, `val_bpb (CE=3.28) = 1.183`
  - Autoresearch Loop: `swap_adamw_to_muon -> commit (1.412)`, `remove_qk_norm -> revert (1.495)`, `fused_rmsnorm_swiglu -> commit (1.384)`
  - TopK SAE Interpretability (`L0 = 6`): `MSE 1.0531 -> 0.4402`, `CausalPatchRecovery = 1.0`
  - Edge Quantization: `INT8 cos = 0.99999` (`0.25 MB`), `INT4 cos = 0.99532` (`0.125 MB`)
