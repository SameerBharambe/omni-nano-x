# OmniNano-X

**Modernized Pretraining (`Muon`, RoPE, QK-Norm, Triton), Karpathy `autoresearch` Loop, SAE Mechanistic Interpretability & INT4 Edge Profiler**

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

## Quickstart

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
uv run pytest -v
uv run python benchmarks/run_bench.py
```

## Verified Local Benchmark & Test Results (CPU Reference Suite)

- **Test Suite:** `4/4` passing (`uv run pytest -v`).
- **Shift-Left SAST:** `0` Medium/High issues (`uv run bandit -r src/ -ll`).
- **Benchmark (`benchmarks/run_bench.py`):**
  - `Muon` vs. `AdamW` (ill-conditioned 2-layer factorization, 45 steps): `Muon_MSE = 0.2473`, `AdamW_MSE = 0.0665`
  - Pretrain Telemetry: `MFU@H100 (est) = 0.3611`, `val_bpb (CE=3.28) = 1.183`
  - Autoresearch Loop: `swap_adamw_to_muon -> commit (1.412)`, `remove_qk_norm -> revert (1.495)`, `fused_rmsnorm_swiglu -> commit (1.384)`
  - TopK SAE Interpretability (`L0 = 6`): `MSE 1.0531 -> 0.4402`, `CausalPatchRecovery = 1.0`
  - Edge Quantization: `INT8 cos = 0.99999` (`0.25 MB`), `INT4 cos = 0.99532` (`0.125 MB`)
