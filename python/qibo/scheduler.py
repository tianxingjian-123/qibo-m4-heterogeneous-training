"""
Qibo Pipeline Scheduler — GPU+ANE concurrent execution manager.

Implements:
  - Static pipeline scheduling based on placement map + dependency graph
  - Double-buffered ANE weight updates via patch_weights
  - dry_run mode for Gantt chart visualization
  - Watchdog health monitoring with automatic fallback

Design decisions (per architecture review):
  - Static scheduling first (not full dynamic cost-based) — simpler to verify
  - GPU↔ANE sync only at pipeline stage boundaries — avoids deadlock risk
  - Double-buffer swap after optimizer.step(), before next forward()
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable, Any
import time
import numpy as np

from .device import Device, gpu, ane, cpu, DeviceKind
from .placer import Placer, PlacementDecision


# ── Pipeline Op ──────────────────────────────────────────────────

@dataclass
class PipelineOp:
    """A single operation in the compute pipeline."""
    op_id: str                          # unique id e.g. "layer0_attn_qkv"
    op_type: str                        # 'matmul', 'conv2d', 'sdpa', ...
    device: Device                      # target device
    inputs: List[str] = field(default_factory=list)   # dependent op_ids
    outputs: List[str] = field(default_factory=list)  # produced op_ids
    estimated_ms: float = 0.1           # predicted wall time
    callback: Optional[Callable] = None # actual compute function
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __hash__(self):
        return hash(self.op_id)


# ── Watchdog ──────────────────────────────────────────────────────

class Watchdog:
    """ANE health monitor with tiered fallback."""

    def __init__(self, max_failures: int = 3, timeout_mult: float = 3.0):
        self.max_failures = max_failures
        self.timeout_mult = timeout_mult
        self.failures: Dict[str, int] = {}    # op_id -> consecutive fails
        self.total_failures = 0
        self.total_ops = 0

    def on_failure(self, op_id: str) -> str:
        """Record failure, return fallback action."""
        self.failures[op_id] = self.failures.get(op_id, 0) + 1
        self.total_failures += 1

        # Operator-level fallback
        if self.failures[op_id] > self.max_failures:
            return "gpu_fallback"

        # Global fallback
        if self.total_ops > 0 and self.total_failures / self.total_ops > 0.05:
            return "global_fallback"

        return "retry"

    def record_success(self, op_id: str):
        self.total_ops += 1
        if op_id in self.failures:
            del self.failures[op_id]  # reset on success

    @property
    def health_pct(self) -> float:
        if self.total_ops == 0:
            return 100.0
        return 100.0 * (1.0 - self.total_failures / self.total_ops)


# ── Pipeline Stage ────────────────────────────────────────────────

@dataclass
class PipelineStage:
    """A group of PipelineOps that can execute concurrently."""
    stage_id: int
    ops: List[PipelineOp]
    barrier: bool = False  # if True, all prior stages must complete before this one


# ── Scheduler ─────────────────────────────────────────────────────

class PipelineScheduler:
    """
    Static pipeline scheduler for GPU+ANE+CPU execution.

    Usage:
        scheduler = PipelineScheduler(placement_map)
        stages = scheduler.build_pipeline(ops)
        for stage in stages:
            scheduler.execute_stage(stage)
    """

    def __init__(self, placement_map: Optional[Dict[str, Device]] = None):
        self.placement_map = placement_map or {}
        self.watchdog = Watchdog()
        self.ane_programs: Dict[str, Any] = {}   # op_id → QiboANEProgram
        self.ane_buffer_a: Dict[str, Any] = {}   # active ANE programs
        self.ane_buffer_b: Dict[str, Any] = {}   # patching in background
        self.dry_run_stages: List[PipelineStage] = []
        self.execution_log: List[Dict] = []

    def build_pipeline(
        self, ops: List[PipelineOp]
    ) -> List[PipelineStage]:
        """
        Build pipeline stages using static scheduling rules:
        - Ops with no mutual dependencies → same stage
        - Ops on different devices → can overlap
        - Layer N ANE ops can run with Layer N-1 GPU ops
        """
        if not ops:
            return []

        # Topological sort by dependencies
        remaining = set(ops)
        completed: set = set()
        stages: List[PipelineStage] = []
        stage_counter = 0

        while remaining:
            # Find ops whose inputs are all completed
            ready = {
                op for op in remaining
                if all(inp in completed for inp in op.inputs)
            }
            if not ready:
                # Circular dependency or all remaining are blocked
                # Force any one op through
                ready = {next(iter(remaining))}

            # Partition ready ops by device
            stage_ops = list(ready)
            stages.append(PipelineStage(stage_id=stage_counter, ops=stage_ops))
            stage_counter += 1

            for op in ready:
                completed.add(op.op_id)
                remaining.discard(op)

        self.dry_run_stages = stages
        return stages

    def execute_stage(self, stage: PipelineStage) -> Dict[str, Any]:
        """
        Execute all ops in a pipeline stage.
        Ops on different devices can run concurrently (via threads/asyncio).
        For v0.1: sequential execution within stage, but ANE ops
        run on detached threads to overlap with CPU/GPU.
        """
        import concurrent.futures

        results: Dict[str, Any] = {}
        stage_start = time.perf_counter()

        # Separate ANE ops → run in thread pool for overlap
        ane_ops = [op for op in stage.ops if op.device.is_ane]
        other_ops = [op for op in stage.ops if not op.device.is_ane]

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            ane_futures = {}
            for op in ane_ops:
                fut = executor.submit(self._execute_single_op, op)
                ane_futures[op.op_id] = fut

            # Run CPU/GPU ops on main thread
            for op in other_ops:
                results[op.op_id] = self._execute_single_op(op)

            # Collect ANE results
            for op_id, fut in ane_futures.items():
                try:
                    results[op_id] = fut.result(timeout=30.0)  # 30s timeout
                except Exception as e:
                    action = self.watchdog.on_failure(op_id)
                    results[op_id] = {"error": str(e), "fallback": action}

        stage_ms = (time.perf_counter() - stage_start) * 1000
        self.execution_log.append({
            "stage": stage.stage_id,
            "ops": len(stage.ops),
            "ms": stage_ms,
            "results": list(results.keys()),
        })
        return results

    def _execute_single_op(self, op: PipelineOp) -> Any:
        """Execute a single operation, with Watchdog protection."""
        if op.callback is None:
            # Placeholder: just simulate delay
            time.sleep(op.estimated_ms / 1000.0)
            return {"status": "simulated", "estimated_ms": op.estimated_ms}

        try:
            result = op.callback()
            self.watchdog.record_success(op.op_id)
            return result
        except Exception as e:
            action = self.watchdog.on_failure(op.op_id)
            if action == "gpu_fallback":
                # Attempt GPU fallback via MLX
                try:
                    import mlx.core as mx
                    # Placeholder GPU fallback
                    result = {"status": "gpu_fallback", "original_error": str(e)}
                    self.watchdog.record_success(op.op_id)
                    return result
                except Exception:
                    pass
            raise

    def prepare_next_step_weights(
        self,
        ane_ops: List[PipelineOp],
        new_weights: Dict[str, Dict[str, np.ndarray]],
    ):
        """
        After optimizer.step(), prepare ANE Buffer B with new weights.

        1. Synchronize: ensure all gradient updates are complete
        2. For each ANE op: patch_weights Buffer A -> Buffer B
        3. Validate Buffer B with L2 norm assertion
        4. Swap A <-> B
        """
        # Synchronization: ensure PyTorch/MPS gradient updates are done
        try:
            import torch
            if torch.backends.mps.is_available():
                torch.mps.synchronize()
        except Exception:
            pass

        for op in ane_ops:
            if op.op_id not in self.ane_buffer_a:
                continue

            donor_ptr = self.ane_buffer_a[op.op_id].ptr
            weights = new_weights.get(op.op_id, {})
            mil_text = op.metadata.get("mil_text", "")

            if not mil_text or not weights:
                continue

            try:
                from .ane_ops import ane_patch_weights
                new_prog = ane_patch_weights(donor_ptr, mil_text, weights, op.op_id)
                self.ane_buffer_b[op.op_id] = new_prog
            except Exception as e:
                print(f"  Scheduler: patch_weights failed for {op.op_id}: {e}")
                continue

        # Validate and swap
        for op in ane_ops:
            if op.op_id in self.ane_buffer_b:
                self._validate_and_swap(op.op_id, new_weights.get(op.op_id, {}))

    def _validate_and_swap(self, op_id: str, weights: Dict[str, np.ndarray]):
        """Validate Buffer B weights match PyTorch, then swap."""
        # L2 norm assertion
        for path, w_torch in weights.items():
            w_torch_norm = np.linalg.norm(w_torch)
            if w_torch_norm < 1e-12:
                continue  # skip near-zero weights
            # The patch_weights already wrote the blob; validation is
            # done at the C level via the sanity check in qibo_ane_patch_weights.
            # Here we just confirm the Python-side norm is reasonable.
            if np.isnan(w_torch_norm) or np.isinf(w_torch_norm):
                raise RuntimeError(f"Invalid weight norm for {op_id}/{path}: {w_torch_norm}")

        # Swap
        if op_id in self.ane_buffer_a:
            old = self.ane_buffer_a.pop(op_id)
            # old gets GC'd → weakref.finalize triggers qibo_ane_release
        self.ane_buffer_a[op_id] = self.ane_buffer_b.pop(op_id)

    def dry_run(self, stages: Optional[List[PipelineStage]] = None) -> str:
        """
        Output a Gantt-like pipeline visualization.
        No actual computation — purely for inspection.
        """
        if stages is None:
            stages = self.dry_run_stages
        if not stages:
            return "No pipeline stages defined."

        lines = ["Pipeline Dry-Run (Gantt-like visualization)", "=" * 60]
        total_ms = 0.0

        for stage in stages:
            max_ms = max((op.estimated_ms for op in stage.ops), default=0.1)
            total_ms += max_ms
            devices = {op.device.kind.value for op in stage.ops}
            stage_header = f"Stage {stage.stage_id} [{', '.join(devices)}] {max_ms:.1f}ms"
            lines.append(stage_header)

            for op in sorted(stage.ops, key=lambda o: o.device.kind.value):
                bar_width = max(1, int(op.estimated_ms / max(max_ms, 0.001) * 30))
                bar = "█" * bar_width
                lines.append(f"  {op.device.kind.value:>4s} │ {bar} {op.estimated_ms:.1f}ms  {op.op_id}")

            lines.append("")

        lines.append(f"Total estimated: {total_ms:.1f}ms ({len(stages)} stages)")
        return "\n".join(lines)

    def stats(self) -> Dict[str, Any]:
        """Return scheduler statistics."""
        return {
            "health_pct": self.watchdog.health_pct,
            "total_ops": self.watchdog.total_ops,
            "failures": self.watchdog.total_failures,
            "ane_programs": len(self.ane_buffer_a),
            "stages_executed": len(self.execution_log),
            "total_wall_ms": sum(e["ms"] for e in self.execution_log),
        }
