"""Public WikiText-2 evaluation for OmniNano-X: Muon vs AdamW, KL Distillation & Group-32 INT4 on GPU/CPU."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omni_nano_x.edge_quant import profile_edge_quantization
from omni_nano_x.gpt_model import MicroGPT, _newton_schulz_5


def _load_wikitext_bytes(split_spec: str, seq_len: int = 64, max_seqs: int = 256) -> torch.Tensor:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split_spec)
    joined = "\n".join(row["text"] for row in ds if row["text"].strip())
    byte_ids = [b % 128 for b in joined.encode("utf-8", errors="ignore")]
    raw = torch.tensor(byte_ids, dtype=torch.long)
    seqs = []
    stride = seq_len // 2
    for start in range(0, len(raw) - seq_len - 1, stride):
        seqs.append(raw[start : start + seq_len + 1])
        if len(seqs) >= max_seqs:
            break
    return torch.stack(seqs)


def _train_model(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    use_muon: bool,
    steps: int,
    device: str,
    n_embd: int = 64,
    n_layer: int = 2,
    teacher: MicroGPT | None = None,
) -> tuple[float, MicroGPT]:
    torch.manual_seed(42)
    model = MicroGPT(
        vocab_size=128, n_embd=n_embd, n_head=4, n_layer=n_layer, block_size=train_x.shape[1]
    ).to(device)
    mat_params = [
        p
        for n, p in model.named_parameters()
        if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n
    ]
    scalar_params = [
        p for n, p in model.named_parameters() if p.ndim != 2 or "tok_emb" in n or "lm_head" in n
    ]
    if use_muon:
        opt_s = torch.optim.AdamW(scalar_params, lr=3e-3, weight_decay=0.01)
        mom_bufs = [torch.zeros_like(p) for p in mat_params]
    else:
        opt_all = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

    batch_size = min(32, train_x.shape[0])
    for step in range(steps):
        idx = torch.randint(0, train_x.shape[0], (batch_size,), device=device)
        bx, by = train_x[idx], train_y[idx]
        logits, ce_loss, _ = model(bx, by)
        assert ce_loss is not None
        if teacher is not None:
            with torch.no_grad():
                t_logits, _, _ = teacher(bx)
            temp = 1.5
            kl = F.kl_div(
                F.log_softmax(logits / temp, dim=-1),
                F.softmax(t_logits / temp, dim=-1),
                reduction="batchmean",
            ) * (temp * temp)
            loss = 0.5 * ce_loss + 0.5 * kl
        else:
            loss = ce_loss
        loss.backward()
        if use_muon:
            opt_s.step()
            opt_s.zero_grad(set_to_none=True)
            with torch.no_grad():
                for p, buf in zip(mat_params, mom_bufs, strict=True):
                    if p.grad is None:
                        continue
                    buf.mul_(0.85).add_(p.grad)
                    upd = _newton_schulz_5(buf, steps=5)
                    scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                    p.add_(upd, alpha=-0.02 * scale)
                    p.grad = None
        else:
            opt_all.step()
            opt_all.zero_grad(set_to_none=True)
        _ = step

    with torch.no_grad():
        _, vloss, _ = model(val_x, val_y)
        assert vloss is not None
        val_bpb = round(float(vloss.item()) / math.log(2.0), 4)
    return val_bpb, model


def run_wikitext_eval(steps: int = 80, device: str = "auto") -> dict[str, object]:
    resolved = (
        "cuda"
        if (device == "auto" and torch.cuda.is_available())
        else (device if device != "auto" else "cpu")
    )
    train_data = _load_wikitext_bytes("train[:1200]", seq_len=64, max_seqs=256).to(resolved)
    val_data = _load_wikitext_bytes("validation[:300]", seq_len=64, max_seqs=64).to(resolved)

    train_x, train_y = train_data[:, :-1], train_data[:, 1:]
    val_x, val_y = val_data[:, :-1], val_data[:, 1:]

    adamw_bpb, _ = _train_model(
        train_x, train_y, val_x, val_y, use_muon=False, steps=steps, device=resolved
    )
    muon_bpb, teacher = _train_model(
        train_x, train_y, val_x, val_y, use_muon=True, steps=steps, device=resolved
    )

    student_ce_bpb, _ = _train_model(
        train_x,
        train_y,
        val_x,
        val_y,
        use_muon=False,
        steps=steps // 2,
        device=resolved,
        n_embd=32,
        n_layer=1,
    )
    student_kl_bpb, _ = _train_model(
        train_x,
        train_y,
        val_x,
        val_y,
        use_muon=False,
        steps=steps // 2,
        device=resolved,
        n_embd=32,
        n_layer=1,
        teacher=teacher,
    )

    w_np = teacher.blocks[0].mlp.w_gate.weight.detach().cpu().numpy().T
    x_probe = np.random.default_rng(42).normal(size=(32, w_np.shape[0])).astype(np.float32)
    q_prof = profile_edge_quantization(w_np, x_probe, bits=4)
    int4_cos = q_prof.cosine_retention

    return {
        "dataset": "Salesforce/wikitext (wikitext-2-raw-v1)",
        "device": resolved,
        "train_seqs": int(train_x.shape[0]),
        "val_seqs": int(val_x.shape[0]),
        "steps": steps,
        "adamw_val_bpb": adamw_bpb,
        "muon_val_bpb": muon_bpb,
        "student_ce_val_bpb": student_ce_bpb,
        "student_kl_val_bpb": student_kl_bpb,
        "trained_weight_int4_cos": int4_cos,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    res = run_wikitext_eval(steps=args.steps, device=args.device)
    print(json.dumps(res, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
