import pytest

torch = pytest.importorskip("torch")

from omni_nano_x.gpt_model import train_micro_gpt_comparison  # noqa: E402


def test_micro_gpt_muon_mla_moe_and_activations() -> None:
    res = train_micro_gpt_comparison(steps=30, seed=42)
    assert res.muon_final_bpb < 6.0 and res.adamw_final_bpb < 6.0
    assert res.mla_kv_compression_ratio == 8.0
    assert res.moe_load_cv_after <= res.moe_load_cv_before
    assert res.residual_activations.ndim == 2


def test_teacher_to_student_logit_kl_distillation() -> None:
    from omni_nano_x.distill import run_logit_distillation_benchmark

    dist = run_logit_distillation_benchmark(seed=42)
    assert dist.teacher_val_bpb < dist.student_ce_only_val_bpb
    assert (
        min(dist.student_forward_kl_val_bpb, dist.student_reverse_kl_val_bpb)
        <= dist.student_ce_only_val_bpb
    )
