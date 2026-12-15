# OmniNano-X

[![CI](https://github.com/SameerBharambe/omni-nano-x/actions/workflows/ci.yml/badge.svg)](https://github.com/SameerBharambe/omni-nano-x/actions/workflows/ci.yml)
[![Interactive Architecture](https://img.shields.io/badge/GitDiagram-Interactive_Map-A78BFA.svg)](https://gitdiagram.com/SameerBharambe/omni-nano-x)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/pytest-6%20passed-brightgreen.svg)](tests/)
[![Security: Bandit](https://img.shields.io/badge/security-bandit%200%20issues-brightgreen.svg)](.github/workflows/ci.yml)

**PyTorch MicroGPT Pretraining (`Muon`, `MLA`, `AuxFreeMoE`, RoPE, QK-Norm, Triton), Karpathy `autoresearch` Loop, Transformer Residual SAE Interpretability, and Group-32 INT4 Edge Profiling.**

![OmniNano-X Interactive Demo Preview](docs/media/demo-preview.gif)

> **Media & Technical Docs:** [1080p Showcase Video (MP4)](docs/media/showcase.mp4) · [Watch on invideo](https://invideo.io/@sameer-752815/2027-ai-systems-portfolio-aegistrust-geocausalengine-omninan/notebook/seq-6.1) · [Architecture Slides (PDF)](docs/media/architecture-deck.pdf) · [Canva Deck](https://canva.link/ur8qx5bs6f8uzxa) · [Technical Paper](docs/PAPER.md) · [ADRs](docs/ARCHITECTURE.md)

---

## Subsystem Lifecycle Status

| Subsystem | Module Path | Status | Verification Scope |
| :--- | :--- | :--- | :--- |
| **PyTorch MicroGPT + Muon** | `gpt_model.py`, `pretrain.py` | Active | RoPE, QK-Norm, SwiGLU, 5-step Newton-Schulz Muon (`0.1457 val_bpb`) |
| **MLA + Aux-Free MoE** | `gpt_model.py` | Active | `8.0x` KV compression, dynamic bias routing (`-68.0%` load CV) |
| **Time-Boxed Autoresearch** | `autoresearch.py`, `program.md` | Active | Automated scalar `val_bpb` commit/revert gating |
| **TopK SAE + Causal Patching** | `sae_interp.py` | Active | L1 residual activations (`6.82 -> 0.47` MSE), `1.0511` causal recovery |
| **Group-32 INT4/INT8 + Triton** | `edge_quant.py`, `triton_kernels.py` | Active / GPU Ready | Real weight quantization + Modal T4 / USC CARC CUDA scripts |

---

## Architecture & Measured Delta

![System Architecture Diagram](docs/diagrams/architecture.svg)

![Verified Benchmark Comparison](docs/diagrams/benchmarks.svg)

<details>
<summary>Mermaid Architecture Source (Diagram-as-Code)</summary>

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

</details>

---

## Verified Benchmarks & CI Checks

| Check / Script | Observed Output | Condition |
| :--- | :--- | :--- |
| **`uv run pytest -v`** | `6/6` passed, `0` Bandit Medium/High issues | Local + GitHub Actions Linux CI (PyTorch CPU) |
| **`benchmarks/run_neural_bench.py`** | `Muon+AdamW val_bpb = 0.1457` vs `AdamW = 2.4458` | PyTorch `MicroGPT`, 45 training steps |
| **MLA & Aux-Free MoE** | `8.0x` KV-cache width compression; MoE Load CV `0.7536 -> 0.2414` | `kv_latent_dim=12`, 15 dynamic bias steps |
| **Transformer L1 `TopK SAE`** | Recon MSE `6.8242 -> 0.4691`, `CausalPatchRecovery = 1.0511` | `L0 = 6` on real Layer-1 residual stream |
| **MLP Gate Quantization** | `INT8 cos = 0.99999`, `INT4 cos = 0.99528` | Symmetric group-size 32 weights |

---

## Quickstart & Dispatches

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv run ruff check src tests benchmarks && uv run bandit -r src/ -ll
uv run pytest -v --cov=omni_nano_x
uv run python benchmarks/run_neural_bench.py
```

- **Technical Paper:** [`docs/PAPER.md`](docs/PAPER.md)
- **Engineering ADRs:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Lab Dispatches:** [`001 Pretrain, SAE & Quant`](docs/lab-updates/001-v0.1-pretrain-sae-quant.md) · [`002 MicroGPT, MLA & Aux-Free MoE`](docs/lab-updates/002-v0.2-microgpt-mla-moe.md)
