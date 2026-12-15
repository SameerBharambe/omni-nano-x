import numpy as np

from omni_nano_x.autoresearch import ExperimentProposal, run_autoresearch_loop
from omni_nano_x.edge_quant import profile_edge_quantization
from omni_nano_x.pretrain import (
    apply_rope,
    compute_val_bpb,
    estimate_mfu,
    muon_vs_adamw_toy_benchmark,
    newton_schulz_orthogonalize,
    rms_norm,
)
from omni_nano_x.sae_interp import TopKSparseAutoencoder, causal_activation_patch
from omni_nano_x.triton_kernels import rmsnorm_swiglu_reference


def test_muon_rope_rmsnorm_and_mfu() -> None:
    rng = np.random.default_rng(1)
    g = rng.normal(size=(16, 16))
    orth = newton_schulz_orthogonalize(g, steps=5)
    sv = np.linalg.svd(orth, compute_uv=False)
    assert np.all((sv > 0.55) & (sv < 1.25))
    assert np.linalg.cond(orth) < np.linalg.cond(g) * 0.25

    loss_muon, loss_adam = muon_vs_adamw_toy_benchmark(steps=80)
    assert loss_muon < 1.0 and loss_adam < 2.0

    x = rng.normal(size=(12, 8))
    r = apply_rope(x)
    assert np.allclose(np.linalg.norm(r, axis=-1), np.linalg.norm(x, axis=-1), atol=1e-6)
    assert np.allclose(np.sqrt(np.mean(rms_norm(x) ** 2, axis=-1)), 1.0, atol=1e-4)
    assert compute_val_bpb(2.0, bytes_per_token=4.0) < 1.0
    assert 0.0 < estimate_mfu(124_000_000, 500_000.0) < 1.0

    out = rmsnorm_swiglu_reference(x, np.ones(8), np.ones(8))
    assert out.shape == x.shape


def test_karpathy_autoresearch_commit_and_revert() -> None:
    proposals = [
        ExperimentProposal("muon_optimizer", {"val_bpb": 1.42}),
        ExperimentProposal("bad_lr_spike", {"val_bpb": 1.65}),
        ExperimentProposal("qk_norm_rope", {"val_bpb": 1.38}),
    ]
    decisions = run_autoresearch_loop(
        baseline_val_bpb=1.50,
        proposals=proposals,
        runner_fn=lambda p: float(p.params["val_bpb"]),
    )
    assert [d.action for d in decisions] == ["commit", "revert", "commit"]
    assert decisions[-1].best_val_bpb_after == 1.38


def test_sae_sparsity_and_causal_activation_patching() -> None:
    rng = np.random.default_rng(9)
    true_feats = rng.normal(size=(12, 16))
    codes = np.zeros((128, 12))
    for i in range(128):
        chosen = rng.choice(12, size=3, replace=False)
        codes[i, chosen] = rng.uniform(0.5, 2.0, size=3)
    acts = codes @ true_feats

    sae = TopKSparseAutoencoder(d_model=16, d_sae=64, top_k=4)
    mse_start = sae.fit_step(acts, lr=0.1)
    for _ in range(40):
        mse_end = sae.fit_step(acts, lr=0.1)
    _, latents = sae.forward(acts)
    assert mse_end < mse_start
    assert np.all(np.sum(latents > 0, axis=1) <= 4)

    clean = np.array([2.0, 1.0, 0.0, 0.0])
    corr = np.array([-2.0, 1.0, 0.0, 0.0])
    mask = np.array([True, False, False, False])
    attr = causal_activation_patch(clean, corr, mask, lambda v: float(v[0]))
    assert attr.causal_recovery_ratio == 1.0


def test_edge_int4_and_int8_quantization_profiler() -> None:
    rng = np.random.default_rng(5)
    w = rng.normal(0.0, 0.2, size=(256, 256))
    x = rng.normal(0.0, 1.0, size=(8, 256))
    p8 = profile_edge_quantization(w, x, bits=8)
    p4 = profile_edge_quantization(w, x, bits=4)
    assert p8.compression_ratio == 4.0 and p8.cosine_retention > 0.999
    assert p4.compression_ratio == 8.0 and p4.cosine_retention > 0.98


def test_gpu_eval_cpu_fallback_runner() -> None:
    import json
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "benchmarks" / "run_gpu_eval.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--device", "cpu", "--steps", "10"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["device_resolved"] == "cpu"
    assert payload["int4_cosine"] > 0.98
