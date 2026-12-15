# OmniNano-X Autoresearch Program (`program.md`)

Objective: Minimize vocabulary-independent validation bits-per-byte (`val_bpb`) on fixed 5-minute compute budgets while keeping INT4 quantization fragility `< 2.5%`.

Rules:
1. Propose one isolated architectural or optimizer hypothesis per run (e.g., Muon vs AdamW, QK-Norm, ReLU^2 vs SwiGLU, RoPE base scaling).
2. Measure `val_bpb` on held-out validation shards.
3. If `val_bpb` strictly improves, `git commit` the change; otherwise `git revert` and log the negative result.
