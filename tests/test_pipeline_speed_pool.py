"""
test_pipeline_speed_pool.py — H2 re-validation with pre-compiled ANE pool.

After pre-compilation, ANE ops should be ~4x faster (~3.5ms vs ~15ms),
allowing pipeline concurrency to show a real speedup over serial execution.
"""
import sys, os, time, json
import numpy as np
from typing import List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from qibo import PipelineScheduler, PipelineOp, gpu, ane, cpu
from qibo.ane_ops import is_available
from qibo.program_pool import QiboANEProgramPool


def build_mlp_ops_pool(pool: QiboANEProgramPool, dim: int = 256) -> List[PipelineOp]:
    """Build MLP ops with pre-compiled pool matmul callbacks."""
    A0 = np.random.randn(dim, dim).astype(np.float32)
    B0 = np.random.randn(dim, dim).astype(np.float32)
    A1 = np.random.randn(dim, dim).astype(np.float32)
    B1 = np.random.randn(dim, dim).astype(np.float32)

    def ane_mm(A, B):
        def _cb(): return pool.matmul(A, B)
        return _cb

    def cpu_norm(n):
        x = np.random.randn(n).astype(np.float32)
        def _cb(): return x / (np.sqrt(np.mean(x**2)) + 1e-6)
        return _cb

    def gpu_gelu(n):
        x = np.random.randn(n).astype(np.float32)
        def _cb(): return x * 0.5 * (1.0 + np.tanh(np.sqrt(2.0/np.pi) * (x + 0.044715 * x**3)))
        return _cb

    return [
        PipelineOp("l0_mm",  "matmul", ane, [],    ["h0"],  3.5, ane_mm(A0, B0)),
        PipelineOp("l0_act", "gelu",   ane, ["h0"],["a0"], 0.5, gpu_gelu(dim)),
        PipelineOp("l0_norm","rmsnorm",cpu, ["a0"],["n0"], 0.1, cpu_norm(dim)),
        PipelineOp("l1_mm",  "matmul", ane, ["n0"],["h1"], 3.5, ane_mm(A1, B1)),
        PipelineOp("l1_act", "gelu",   ane, ["h1"],["a1"], 0.5, gpu_gelu(dim)),
        PipelineOp("l1_norm","rmsnorm",cpu, ["a1"],["o"],  0.1, cpu_norm(dim)),
    ]


def execute_serial(ops):
    t0 = time.perf_counter()
    for op in ops:
        if op.callback: op.callback()
    return (time.perf_counter() - t0) * 1000


def execute_pipeline(sched, ops):
    stages = sched.build_pipeline(ops)
    t0 = time.perf_counter()
    for stage in stages:
        sched.execute_stage(stage)
    return (time.perf_counter() - t0) * 1000


def main():
    print("=== Qibo H2 (with pre-compiled pool) ===")
    ok = is_available()
    print(f"ANE: {ok}")

    # Precompile shapes
    pool = QiboANEProgramPool()
    pool.precompile([(256, 256, 256)])
    print(f"Pool: {len(pool)} programs\n")

    ops = build_mlp_ops_pool(pool, dim=256)
    sched = PipelineScheduler()

    iters = 30
    print(f"--- Serial ({iters} iters) ---")
    stimes = [execute_serial(ops) for _ in range(iters)]
    print(f"--- Pipeline ({iters} iters) ---")
    ptimes = [execute_pipeline(sched, ops) for _ in range(iters)]

    sm = np.mean(stimes); pm = np.mean(ptimes)
    sp50 = np.percentile(stimes, 50); pp50 = np.percentile(ptimes, 50)
    sp99 = np.percentile(stimes, 99); pp99 = np.percentile(ptimes, 99)

    print(f"\n{'='*60}")
    print(f"Mode     | Mean     | p50      | p99")
    print(f"{'-'*60}")
    print(f"Serial   | {sm:7.1f}ms | {sp50:7.1f}ms | {sp99:7.1f}ms")
    print(f"Pipeline | {pm:7.1f}ms | {pp50:7.1f}ms | {pp99:7.1f}ms")
    speedup = sm / max(pm, 0.001)
    h2_pass = pm < sm
    print(f"\nSpeedup: {speedup:.2f}x  |  PASS: {h2_pass}")

    report = {
        "serial_mean_ms": float(sm), "pipeline_mean_ms": float(pm),
        "speedup": float(speedup), "pass": bool(h2_pass),
        "note": "Pool patch_weights: 1 precompile + patch per call (~3.5ms/op vs ~15ms compile)"
    }
    path = os.path.expanduser("~/.qibo/pipeline_speed_pool_report.json")
    with open(path, "w") as f: json.dump(report, f, indent=2)
    print(f"Report: {path}")
    return h2_pass

if __name__ == "__main__":
    main()
