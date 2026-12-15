# OmniNano-X Architecture & Research Writeup

## 1. End-to-End Scope: From Optimizer Stability to Edge Compression
OmniNano-X unifies four phases of frontier LLM engineering under deterministic, reproducible telemetry:
1. **Modernized Pretraining Primitives (`pretrain.py`, `triton_kernels.py`):** 5-step Newton-Schulz Muon orthogonalization benchmarked against AdamW, Rotary Position Embeddings (RoPE), RMSNorm/QK-Norm, `val_bpb`, MFU estimation, and a fused Triton `RMSNorm + SwiGLU` kernel paired with an exact NumPy reference.
2. **Time-Boxed Autonomous Research Loop (`autoresearch.py`, `program.md`):** Automated hypothesis runner that retains (`commit`) updates only when vocabulary-independent scalar `val_bpb` improves (`1.460 -> 1.412 -> 1.384`) and automatically discards regressions (`1.495 -> revert`).
3. **Mechanistic Interpretability (`sae_interp.py`):** Overcomplete `TopK` Sparse Autoencoder (`L0 = 6`, unit-norm decoder columns) reducing reconstruction MSE (`1.0531 -> 0.4402`), combined with causal logit-difference activation patching (`CausalPatchRecovery = 1.00`) to distinguish true circuit rewiring from superficial suppression.
4. **On-Device INT8 / INT4 Quantization Profiler (`edge_quant.py`):** Symmetric group-wise quantization measuring footprint compression (`4x` / `0.25 MB` at INT8; `8x` / `0.125 MB` at INT4) vs cosine retention (`0.99999` INT8, `0.99532` INT4).

## 2. Tradeoffs & Cloud GPU Scaling Path
- **Why `val_bpb` over token-level perplexity:** Tokenizer changes alter token count; bits-per-byte normalizes by UTF-8 byte length (`cross_entropy / (ln(2) * bytes_per_token)`) so architectural hypotheses remain comparable.
- **CPU vs GPU Reference Verification:** All core math, Triton parity checks, and quantization metrics pass offline on CPU in CI (`pytest`), while `benchmarks/run_gpu_eval.py` and `benchmarks/submit_carc.sh` run the same kernels directly on Modal T4, Kaggle T4, or USC CARC A100 GPUs.
