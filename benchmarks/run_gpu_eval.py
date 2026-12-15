"""GPU / Modal T4 / USC CARC runner for OmniNano-X Triton kernel & Muon pretraining telemetry.

Local CPU/GPU smoke check:
    uv run python benchmarks/run_gpu_eval.py --device auto --json-out gpu_results.json

Modal cloud T4 execution (once `modal token set` is configured):
    uv run modal run benchmarks/run_gpu_eval.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omni_nano_x.edge_quant import profile_edge_quantization
from omni_nano_x.pretrain import compute_val_bpb, estimate_mfu, muon_vs_adamw_toy_benchmark
from omni_nano_x.triton_kernels import HAS_TRITON, rmsnorm_swiglu_reference


def run_eval(device: str = "auto", steps: int = 45) -> dict[str, Any]:
    """Runs Triton kernel latency (when CUDA+Triton available) and optimizer/edge telemetry."""
    has_cuda = False
    gpu_name = "cpu-reference"
    triton_speedup: float | None = None
    triton_ms: float | None = None
    eager_ms: float | None = None

    try:
        import torch  # type: ignore

        has_cuda = torch.cuda.is_available() and device in ("auto", "cuda")
        if has_cuda:
            gpu_name = str(torch.cuda.get_device_name(0))
            rows, cols = 2048, 2048
            x_t = torch.randn((rows, cols), device="cuda", dtype=torch.bfloat16)
            w_g = torch.randn((cols,), device="cuda", dtype=torch.bfloat16)
            w_u = torch.randn((cols,), device="cuda", dtype=torch.bfloat16)

            def eager_fn() -> torch.Tensor:
                rms = torch.sqrt(torch.mean(x_t.float() ** 2, dim=-1, keepdim=True) + 1e-6)
                normed = (x_t.float() / rms).to(torch.bfloat16)
                return torch.nn.functional.silu(normed * w_g) * (normed * w_u)

            for _ in range(5):
                eager_fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(25):
                eager_fn()
            torch.cuda.synchronize()
            eager_ms = round((time.perf_counter() - t0) * 1000.0 / 25.0, 4)

            if HAS_TRITON:
                import triton  # type: ignore

                from omni_nano_x.triton_kernels import fused_rmsnorm_swiglu_kernel

                out_t = torch.empty_like(x_t)
                block = triton.next_power_of_2(cols)
                for _ in range(5):
                    fused_rmsnorm_swiglu_kernel[(rows,)](
                        x_t, w_g, w_u, out_t, x_t.stride(0), cols, 1e-6, BLOCK_SIZE=block
                    )
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                for _ in range(25):
                    fused_rmsnorm_swiglu_kernel[(rows,)](
                        x_t, w_g, w_u, out_t, x_t.stride(0), cols, 1e-6, BLOCK_SIZE=block
                    )
                torch.cuda.synchronize()
                triton_ms = round((time.perf_counter() - t1) * 1000.0 / 25.0, 4)
                if triton_ms > 0:
                    triton_speedup = round(eager_ms / triton_ms, 3)
    except ImportError:
        pass

    if not has_cuda:
        rng = np.random.default_rng(7)
        x_np = rng.normal(size=(64, 256))
        t0 = time.perf_counter()
        _ = rmsnorm_swiglu_reference(x_np, np.ones(256), np.ones(256))
        eager_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    loss_muon, loss_adam = muon_vs_adamw_toy_benchmark(steps=steps)
    rng = np.random.default_rng(42)
    p4 = profile_edge_quantization(
        rng.normal(0.0, 0.15, size=(512, 512)), rng.normal(size=(16, 512)), bits=4
    )

    return {
        "device_resolved": "cuda" if has_cuda else "cpu",
        "gpu_name": gpu_name,
        "has_triton": HAS_TRITON,
        "eager_rmsnorm_swiglu_ms": eager_ms,
        "triton_rmsnorm_swiglu_ms": triton_ms,
        "triton_speedup": triton_speedup,
        "muon_mse": loss_muon,
        "adamw_mse": loss_adam,
        "mfu_h100_est": estimate_mfu(124_000_000, 480_000.0),
        "val_bpb": compute_val_bpb(3.28, bytes_per_token=4.0),
        "int4_cosine": p4.cosine_retention,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="OmniNano-X GPU / CPU Kernel & Pretrain Telemetry Runner"
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--steps", type=int, default=45)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    report = run_eval(device=args.device, steps=args.steps)
    print(json.dumps(report, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")


try:
    import modal  # type: ignore

    _modal_image = modal.Image.debian_slim(python_version="3.12").pip_install(
        "numpy>=1.26.4", "torch>=2.4.0", "triton>=3.0.0"
    )
    app = modal.App("omni-nano-x-gpu", image=_modal_image)

    @app.function(gpu="T4", timeout=600)
    def run_on_modal_t4() -> dict[str, Any]:
        return run_eval(device="cuda", steps=80)

    @app.local_entrypoint()
    def modal_main() -> None:
        print(json.dumps(run_on_modal_t4.remote(), indent=2))
except ImportError:  # pragma: no cover - optional cloud SDK
    pass


if __name__ == "__main__":
    main()
