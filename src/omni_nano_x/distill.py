"""Temperature-Scaled Logit Knowledge Distillation (Forward KL & Reverse KL) for MicroGPT."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .gpt_model import MicroGPT, _build_byte_corpus


@dataclass(frozen=True)
class DistillationResult:
    teacher_val_bpb: float
    student_ce_only_val_bpb: float
    student_forward_kl_val_bpb: float
    student_reverse_kl_val_bpb: float
    kl_gain_bpb: float


def _train_teacher(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    steps: int,
    seed: int,
) -> tuple[MicroGPT, float]:
    torch.manual_seed(seed)
    teacher = MicroGPT(vocab_size=128, n_embd=48, n_head=4, n_layer=2, block_size=32)
    opt = torch.optim.AdamW(teacher.parameters(), lr=8e-3, weight_decay=0.01)
    teacher.train()
    for _ in range(steps):
        _, loss, _ = teacher(train_x, train_y)
        assert loss is not None
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    teacher.eval()
    with torch.no_grad():
        _, val_loss, _ = teacher(val_x, val_y)
        assert val_loss is not None
    return teacher, round(float(val_loss.item()) / math.log(2.0), 4)


def run_logit_distillation_benchmark(
    teacher_steps: int = 65,
    student_steps: int = 45,
    temperature: float = 1.5,
    kl_weight: float = 0.25,
    seed: int = 42,
) -> DistillationResult:
    """Distills a 2-layer MicroGPT teacher into a compressed 1-layer student via Forward/Reverse KL."""
    data = _build_byte_corpus(seq_len=32, n_seqs=48)
    train_x, train_y = data[:36, :-1], data[:36, 1:]
    val_x, val_y = data[36:, :-1], data[36:, 1:]

    teacher, teacher_bpb = _train_teacher(train_x, train_y, val_x, val_y, teacher_steps, seed)
    with torch.no_grad():
        teacher_logits, _, _ = teacher(train_x)
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
        teacher_log_probs = F.log_softmax(teacher_logits / temperature, dim=-1)

    def _train_student(mode: str) -> float:
        torch.manual_seed(seed + 1)
        student = MicroGPT(vocab_size=128, n_embd=24, n_head=2, n_layer=1, block_size=32)
        opt = torch.optim.AdamW(student.parameters(), lr=8e-3, weight_decay=0.01)
        student.train()
        for _ in range(student_steps):
            s_logits, ce_loss, _ = student(train_x, train_y)
            assert ce_loss is not None
            if mode == "ce":
                loss = ce_loss
            elif mode == "forward_kl":
                s_log_probs = F.log_softmax(s_logits / temperature, dim=-1)
                fkl = torch.sum(
                    teacher_probs * (teacher_log_probs - s_log_probs), dim=-1
                ).mean() * (temperature**2)
                loss = (1.0 - kl_weight) * ce_loss + kl_weight * fkl
            elif mode == "reverse_kl":
                s_probs = F.softmax(s_logits / temperature, dim=-1)
                s_log_probs = F.log_softmax(s_logits / temperature, dim=-1)
                rev_kl = torch.sum(s_probs * (s_log_probs - teacher_log_probs), dim=-1).mean()
                loss = (1.0 - kl_weight) * ce_loss + kl_weight * rev_kl
            else:
                raise ValueError(f"Unknown distillation mode: {mode!r}")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        student.eval()
        with torch.no_grad():
            _, v_loss, _ = student(val_x, val_y)
            assert v_loss is not None
        return round(float(v_loss.item()) / math.log(2.0), 4)

    ce_bpb = _train_student("ce")
    fkl_bpb = _train_student("forward_kl")
    rkl_bpb = _train_student("reverse_kl")
    best_kl = min(fkl_bpb, rkl_bpb)
    return DistillationResult(
        teacher_val_bpb=teacher_bpb,
        student_ce_only_val_bpb=ce_bpb,
        student_forward_kl_val_bpb=fkl_bpb,
        student_reverse_kl_val_bpb=rkl_bpb,
        kl_gain_bpb=round(ce_bpb - best_kl, 4),
    )
