"""
Qibo (岐伯) — M4 Unified Heterogeneous Training Runtime

Integrates MLX (GPU), ANE (NPU), and CPU into a seamless training system.
Provides automatic device placement via cost model and pipeline scheduling.
"""

from .device import Device, gpu, ane, cpu, auto
from .ane_ops import ane_matmul, ane_conv2d
from .placer import Placer
from .benchmark import benchmark_ops
from .scheduler import PipelineScheduler, PipelineOp, PipelineStage, Watchdog

__version__ = "0.2.0"
__all__ = [
    "Device", "gpu", "ane", "cpu", "auto",
    "ane_matmul", "ane_conv2d",
    "Placer", "PipelineScheduler", "PipelineOp", "PipelineStage",
    "Watchdog", "benchmark_ops",
]
