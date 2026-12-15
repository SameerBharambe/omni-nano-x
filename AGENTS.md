# AGENTS.md — OmniNano-X

Repository conventions for contributors and AI coding agents:

- **Experiment discipline:** Follow `program.md` rules—one isolated hypothesis per run, commit only if `val_bpb` strictly improves, revert regressions cleanly.
- **Mandatory checks:** `uv run pytest -v`, `uv run bandit -r src/ -ll`, `uv run python benchmarks/run_bench.py`.
- **Hardware fallback:** Keep pure-NumPy reference paths passing on CPU-only hosts while preserving Triton/PyTorch GPU execution paths (`triton_kernels.py`).
