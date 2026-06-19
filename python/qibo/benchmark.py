"""
Qibo Benchmark — measure ANE operator performance for cost model.

Usage:
    import qibo
    results = qibo.benchmark_ops()  # Run full benchmark suite
    print(results)
"""

import time
from typing import Dict, List, Tuple
import numpy as np
import mlx.core as mx

from .device import Device, gpu, ane, cpu, predict_device
from .placer import Placer


def benchmark_matmul_ane(M: int, K: int, N: int, iters: int = 20) -> dict:
    """Benchmark matmul on ANE."""
    from .ane_ops import benchmark_matmul as _bm
    return _bm(M, K, N, iters)


def benchmark_matmul_gpu(M: int, K: int, N: int, iters: int = 20) -> dict:
    """Benchmark matmul on GPU using MLX."""
    a = mx.random.normal((M, K))
    b = mx.random.normal((K, N))

    # Warmup
    _ = (a @ b).item() if hasattr(a @ b, 'item') else mx.eval(a @ b)
    mx.eval(a @ b)

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mx.eval(a @ b)
        times.append((time.perf_counter() - t0) * 1000)

    flops = 2.0 * M * K * N
    mean_ms = np.mean(times[1:])  # Skip first for warmup
    return {
        "device": "gpu",
        "eval_ms": mean_ms,
        "eval_min_ms": np.min(times[1:]),
        "eval_max_ms": np.max(times[1:]),
        "gflops": (flops / mean_ms) / 1e6 if mean_ms > 0 else 0,
        "iters": iters,
        "success": True,
    }


def benchmark_matmul_cpu(M: int, K: int, N: int, iters: int = 20) -> dict:
    """Benchmark matmul on CPU using NumPy (Accelerate-backed)."""
    a = np.random.randn(M, K).astype(np.float32)
    b = np.random.randn(K, N).astype(np.float32)

    # Warmup
    _ = a @ b

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = a @ b
        times.append((time.perf_counter() - t0) * 1000)

    flops = 2.0 * M * K * N
    mean_ms = np.mean(times[1:])
    return {
        "device": "cpu",
        "eval_ms": mean_ms,
        "eval_min_ms": np.min(times[1:]),
        "eval_max_ms": np.max(times[1:]),
        "gflops": (flops / mean_ms) / 1e6 if mean_ms > 0 else 0,
        "iters": iters,
        "success": True,
    }


# ── Full benchmark suite ───────────────────────────────────────

# Test matrix sizes for cost model
_MATMUL_SIZES = [
    # (M, K, N) — representative of transformer ops
    (64, 64, 64),        # Small: head_dim × head_dim
    (768, 768, 768),     # Medium: d_model projection
    (768, 768, 2048),    # FFN up-projection
    (2048, 768, 768),    # FFN down-projection
    (768, 2048, 768),    # SwiGLU gate
    (4096, 4096, 4096),  # Large: stress test
]


def benchmark_ops(iters: int = 10) -> Dict:
    """
    Run full benchmark suite across GPU, ANE, CPU.
    Populates the cost model table for the Placer.

    Returns:
        Dict with per-size, per-device results and recommendations.
    """
    from .ane_ops import is_available as ane_ok

    results = {}
    cost_table = {}
    best_devices = {}

    for M, K, N in _MATMUL_SIZES:
        key = f"matmul_{M}_{K}_{N}"
        results[key] = {}

        # GPU baseline
        gpu_r = benchmark_matmul_gpu(M, K, N, iters)
        results[key]["gpu"] = gpu_r

        # CPU baseline
        cpu_r = benchmark_matmul_cpu(M, K, N, iters)
        results[key]["cpu"] = cpu_r

        # ANE (if available)
        if ane_ok:
            ane_r = benchmark_matmul_ane(M, K, N, iters)
            results[key]["ane"] = ane_r

        # Determine best device
        all_results = [("gpu", gpu_r["eval_ms"]), ("cpu", cpu_r["eval_ms"])]
        if ane_ok and ane_r.get("success"):
            all_results.append(("ane", ane_r["eval_ms"]))

        best = min(all_results, key=lambda x: x[1])
        best_devices[key] = best[0]

        # Store in cost table
        flops = 2.0 * M * K * N
        cost_table[("matmul", (("M", M), ("K", K), ("N", N)))] = (
            Device(
                {"gpu": Device.DeviceKind.GPU,
                 "ane": Device.DeviceKind.ANE,
                 "cpu": Device.DeviceKind.CPU}[best[0]]
            ),
            best[1],
        )

        print(f"  {key}: best={best[0]} ({best[1]:.3f}ms)"
              f"  gpu={gpu_r['eval_ms']:.3f}ms"
              f"  ane={ane_r.get('eval_ms', 'N/A')}"
              f"  cpu={cpu_r['eval_ms']:.3f}ms")

    # Save cost table
    from .device import set_cost_table
    set_cost_table(cost_table)

    # Save to cache
    placer = Placer()
    placer.save_profile_cache()

    return {
        "results": results,
        "best_devices": best_devices,
        "cost_table_size": len(cost_table),
    }
