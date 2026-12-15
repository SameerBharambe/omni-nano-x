"""PyTorch Decoder Transformer (RoPE, QK-Norm, SwiGLU, MLA, Aux-Free MoE) & Muon Optimizer."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _newton_schulz_5(mat: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalization (Muon core for 2D hidden weights)."""
    x = mat.float()
    transposed = False
    if x.shape[0] > x.shape[1]:
        x = x.T
        transposed = True
    x = x / (x.norm() + 1e-7)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return (x.T if transposed else x).to(mat.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def _apply_rope_torch(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    _, _, seq_len, dim = x.shape
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=x.device).float() / dim))
    pos = torch.arange(seq_len, device=x.device).float()[:, None]
    angles = pos * inv_freq[None, :]
    cos_a = angles.cos()[None, None, :, :]
    sin_a = angles.sin()[None, None, :, :]
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x_even * cos_a - x_odd * sin_a
    out[..., 1::2] = x_even * sin_a + x_odd * cos_a
    return out


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, use_qk_norm: bool = True) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.use_qk_norm = use_qk_norm
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).split(c, dim=-1)
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        q = _apply_rope_torch(q)
        k = _apply_rope_torch(k)
        if self.use_qk_norm:
            q = F.rms_norm(q, (self.head_dim,))
            k = F.rms_norm(k, (self.head_dim,))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(b, t, c))


class MLACausalAttention(nn.Module):
    """Multi-Head Latent Attention compressing KV states into a low-rank latent cache c_kv."""

    def __init__(self, n_embd: int, n_head: int, kv_latent_dim: int = 12) -> None:
        super().__init__()
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.kv_latent_dim = kv_latent_dim
        self.w_q = nn.Linear(n_embd, n_embd, bias=False)
        self.w_dkv = nn.Linear(n_embd, kv_latent_dim, bias=False)
        self.w_ukv = nn.Linear(kv_latent_dim, 2 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)

    def kv_cache_compression_ratio(self) -> float:
        # Standard MHA caches K and V of width 2 * n_embd per token; MLA caches only kv_latent_dim.
        return round((2.0 * self.n_embd) / float(self.kv_latent_dim), 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c = x.shape
        c_kv = self.w_dkv(x)  # Compressed KV latent cached across decoding turns: (B, T, d_c)
        k, v = self.w_ukv(c_kv).split(c, dim=-1)
        q = self.w_q(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        q = _apply_rope_torch(q)
        k = _apply_rope_torch(k)
        q = F.rms_norm(q, (self.head_dim,))
        k = F.rms_norm(k, (self.head_dim,))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(b, t, c)), c_kv


class SwiGLUMLP(nn.Module):
    def __init__(self, n_embd: int) -> None:
        super().__init__()
        hidden = (8 * n_embd) // 3
        self.w_gate = nn.Linear(n_embd, hidden, bias=False)
        self.w_up = nn.Linear(n_embd, hidden, bias=False)
        self.w_down = nn.Linear(hidden, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class AuxFreeMoELayer(nn.Module):
    """Top-K Sparse MoE using Auxiliary-Loss-Free dynamic expert bias load balancing."""

    def __init__(
        self, n_embd: int, n_experts: int = 4, top_k: int = 2, bias_lr: float = 0.05
    ) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.bias_lr = bias_lr
        self.router = nn.Linear(n_embd, n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLUMLP(n_embd) for _ in range(n_experts)])
        self.register_buffer("expert_bias", torch.zeros(n_experts))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c = x.shape
        flat = x.view(-1, c)
        affinities = torch.sigmoid(self.router(flat))
        routed_scores = affinities + self.expert_bias.unsqueeze(0)
        _, topk_idx = torch.topk(routed_scores, k=self.top_k, dim=-1)
        weights = torch.gather(affinities, 1, topk_idx)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)

        out = torch.zeros_like(flat)
        counts = torch.zeros(self.n_experts, device=x.device)
        for e_idx, expert in enumerate(self.experts):
            mask = topk_idx == e_idx
            tok_mask = mask.any(dim=-1)
            if not torch.any(tok_mask):
                continue
            counts[e_idx] = float(tok_mask.sum().item())
            e_weights = (weights * mask.float()).sum(dim=-1)[tok_mask].unsqueeze(-1)
            out[tok_mask] += e_weights * expert(flat[tok_mask])

        if self.training:
            with torch.no_grad():
                mean_load = counts.mean()
                self.expert_bias.add_(self.bias_lr * torch.sign(mean_load - counts))

        return out.view(b, t, c), counts


class TransformerBlock(nn.Module):
    def __init__(self, n_embd: int, n_head: int, use_qk_norm: bool = True) -> None:
        super().__init__()
        self.ln1 = RMSNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, use_qk_norm=use_qk_norm)
        self.ln2 = RMSNorm(n_embd)
        self.mlp = SwiGLUMLP(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MicroGPT(nn.Module):
    """Compact decoder-only Transformer with RoPE, QK-Norm, RMSNorm, and SwiGLU."""

    def __init__(
        self,
        vocab_size: int = 128,
        n_embd: int = 64,
        n_head: int = 4,
        n_layer: int = 2,
        block_size: int = 64,
        use_qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.ModuleList(
            [TransformerBlock(n_embd, n_head, use_qk_norm=use_qk_norm) for _ in range(n_layer)]
        )
        self.ln_f = RMSNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        x = self.tok_emb(idx)
        mid_acts = x
        for layer_idx, block in enumerate(self.blocks):
            x = block(x)
            if layer_idx == 0:
                mid_acts = x
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, mid_acts


@dataclass(frozen=True)
class NeuralRunResult:
    muon_final_bpb: float
    adamw_final_bpb: float
    mla_kv_compression_ratio: float
    moe_load_cv_before: float
    moe_load_cv_after: float
    residual_activations: np.ndarray
    fc_weight: np.ndarray
    sample_act_clean: np.ndarray
    sample_act_corrupted: np.ndarray
    lm_head_weight: np.ndarray


def _build_byte_corpus(seq_len: int = 48, n_seqs: int = 64) -> torch.Tensor:
    text = (
        "def radix_route(prefix, workers): return min(workers, key=lambda w: w.queue)\n"
        "def causal_dml(x, t, y): return residualize(y, x) / residualize(t, x)\n"
    ) * 40
    raw = torch.tensor([ord(c) % 128 for c in text], dtype=torch.long)
    seqs = []
    stride = 7
    for i in range(0, len(raw) - seq_len - 1, stride):
        seqs.append(raw[i : i + seq_len + 1])
        if len(seqs) >= n_seqs:
            break
    return torch.stack(seqs)


def _cv(counts: torch.Tensor) -> float:
    mean = float(counts.mean().item())
    if mean < 1e-8:
        return 0.0
    return round(float(counts.std().item()) / mean, 4)


def train_micro_gpt_comparison(steps: int = 45, seed: int = 42) -> NeuralRunResult:
    """Trains identical MicroGPT checkpoints with AdamW vs Muon+AdamW + profiles MLA & AuxFreeMoE."""
    data = _build_byte_corpus(seq_len=32, n_seqs=48)
    train_x, train_y = data[:36, :-1], data[:36, 1:]
    val_x, val_y = data[36:, :-1], data[36:, 1:]

    def _run_opt(use_muon: bool) -> tuple[float, MicroGPT]:
        torch.manual_seed(seed)
        model = MicroGPT(vocab_size=128, n_embd=48, n_head=4, n_layer=2, block_size=32)
        matrix_params = [
            p
            for n, p in model.named_parameters()
            if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n
        ]
        scalar_params = [
            p
            for n, p in model.named_parameters()
            if p.ndim != 2 or "tok_emb" in n or "lm_head" in n
        ]
        if use_muon:
            opt_scalar = torch.optim.AdamW(scalar_params, lr=3e-3, weight_decay=0.01)
            mom_bufs = [torch.zeros_like(p) for p in matrix_params]
        else:
            opt_all = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

        for _ in range(steps):
            _, loss, _ = model(train_x, train_y)
            assert loss is not None
            loss.backward()
            if use_muon:
                opt_scalar.step()
                opt_scalar.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for p, buf in zip(matrix_params, mom_bufs, strict=True):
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

        with torch.no_grad():
            _, val_loss, _ = model(val_x, val_y)
            assert val_loss is not None
            val_bpb = round(float(val_loss.item()) / math.log(2.0), 4)
        return val_bpb, model

    adamw_bpb, _ = _run_opt(use_muon=False)
    muon_bpb, muon_model = _run_opt(use_muon=True)

    # Benchmark MLA KV-cache compression and Aux-Free MoE dynamic bias load balancing.
    torch.manual_seed(seed)
    mla = MLACausalAttention(n_embd=48, n_head=4, kv_latent_dim=12)
    moe = AuxFreeMoELayer(n_embd=48, n_experts=4, top_k=2, bias_lr=0.1)
    # Bias expert 0 initially to test dynamic bias correction without auxiliary loss.
    with torch.no_grad():
        moe.expert_bias[0] = 0.6

    with torch.no_grad():
        _, _, mid_acts = muon_model(val_x)
        _, c_kv = mla(mid_acts)
        assert c_kv.shape[-1] == 12
    _, counts_before = moe(mid_acts)
    for _ in range(15):
        _, counts_after = moe(mid_acts)

    with torch.no_grad():
        flat_acts = mid_acts.reshape(-1, mid_acts.shape[-1]).numpy()
        clean_vec = flat_acts[0].copy()
        corr_vec = flat_acts[1].copy()
        fc_w = muon_model.blocks[0].mlp.w_gate.weight.detach().numpy().T
        lm_w = muon_model.lm_head.weight.detach().numpy()

    return NeuralRunResult(
        muon_final_bpb=muon_bpb,
        adamw_final_bpb=adamw_bpb,
        mla_kv_compression_ratio=mla.kv_cache_compression_ratio(),
        moe_load_cv_before=_cv(counts_before),
        moe_load_cv_after=_cv(counts_after),
        residual_activations=flat_acts,
        fc_weight=fc_w,
        sample_act_clean=clean_vec,
        sample_act_corrupted=corr_vec,
        lm_head_weight=lm_w,
    )
