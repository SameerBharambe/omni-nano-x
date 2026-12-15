"""Apple Silicon MLX Metal GPU Benchmark for Group-32 INT4 & Fused RMSNorm+SwiGLU."""

from __future__ import annotations

import json
import time

import mlx.core as mx
import numpy as np


def _rmsnorm_swiglu(x: mx.array, w_gate: mx.array, w_up: mx.array, eps: float = 1e-6) -> mx.array:
    rms = mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)
    xn = x * rms
    return mx.sigmoid(xn @ w_gate) * (xn @ w_gate) * (xn @ w_up)


def main() -> None:
    dev = mx.default_device()
    dim = 1024
    hidden = 2048
    batch_seq = 256

    rng = np.random.default_rng(42)
    x_np = rng.normal(0.0, 1.0, size=(batch_seq, dim)).astype(np.float16)
    wg_np = rng.normal(0.0, 0.05, size=(dim, hidden)).astype(np.float16)
    wu_np = rng.normal(0.0, 0.05, size=(dim, hidden)).astype(np.float16)

    x_mx = mx.array(x_np)
    wg_mx = mx.array(wg_np)
    wu_mx = mx.array(wu_np)

    # Quantize weights natively with MLX 4-bit group=32 affine/quantized matmul
    wq_g, scales_g, biases_g = mx.quantize(wg_mx.T, group_size=32, bits=4)
    mx.eval(x_mx, wg_mx, wu_mx, wq_g, scales_g, biases_g)

    # Warmup
    for _ in range(5):
        out = _rmsnorm_swiglu(x_mx, wg_mx, wu_mx)
        q_out = mx.quantized_matmul(x_mx, wq_g, scales_g, biases_g, transpose=True, group_size=32, bits=4)
        mx.eval(out, q_out)

    iters = 30
    t0 = time.perf_counter()
    for _ in range(iters):
        out = _rmsnorm_swiglu(x_mx, wg_mx, wu_mx)
        mx.eval(out)
    fp16_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    t1 = time.perf_counter()
    for _ in range(iters):
        q_out = mx.quantized_matmul(x_mx, wq_g, scales_g, biases_g, transpose=True, group_size=32, bits=4)
        mx.eval(q_out)
    int4_ms = ((time.perf_counter() - t1) / iters) * 1000.0

    payload = {
        "device": str(dev),
        "metal_available": mx.metal.is_available(),
        "shape": [batch_seq, dim, hidden],
        "rmsnorm_swiglu_fp16_ms": round(fp16_ms, 3),
        "mlx_group32_int4_matmul_ms": round(int4_ms, 3),
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
