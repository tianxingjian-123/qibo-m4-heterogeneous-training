"""
Qibo Device abstraction — wraps MLX devices and adds ANE support.
"""

import mlx.core as mx
from dataclasses import dataclass
from enum import Enum


class DeviceKind(Enum):
    GPU = "gpu"
    ANE = "ane"
    CPU = "cpu"
    AUTO = "auto"


@dataclass(frozen=True)
class Device:
    """Represents a compute device for Qibo operations."""
    kind: DeviceKind
    index: int = 0

    def __str__(self):
        if self.kind == DeviceKind.AUTO:
            return "auto"
        return f"{self.kind.value}:{self.index}"

    def __repr__(self):
        return f"Device({self.kind.value}, {self.index})"

    @property
    def is_ane(self) -> bool:
        return self.kind == DeviceKind.ANE

    @property
    def is_gpu(self) -> bool:
        return self.kind == DeviceKind.GPU

    @property
    def is_cpu(self) -> bool:
        return self.kind == DeviceKind.CPU

    @property
    def is_auto(self) -> bool:
        return self.kind == DeviceKind.AUTO


# Singleton device references
gpu  = Device(DeviceKind.GPU, 0)
ane  = Device(DeviceKind.ANE, 0)
cpu  = Device(DeviceKind.CPU, 0)
auto = Device(DeviceKind.AUTO, 0)


def to_mlx_device(dev: Device) -> mx.Device:
    """Convert Qibo Device to MLX Device (for GPU/CPU ops)."""
    if dev.is_gpu:
        return mx.gpu
    elif dev.is_cpu:
        return mx.cpu
    else:
        # ANE not natively supported by MLX — caller must handle
        raise ValueError(f"Cannot convert {dev} to MLX Device")


# Cost model lookup: (op_type, M, K, N) -> preferred device with estimated ms
# Populated by benchmark_ops() at startup
_cost_table: dict = {}


def get_cost_table() -> dict:
    """Return the current cost model lookup table."""
    return _cost_table


def set_cost_table(table: dict):
    """Set the cost model from benchmark data."""
    global _cost_table
    _cost_table = table


def _ane_available() -> bool:
    """Lazy-check ANE availability."""
    try:
        from .ane_ops import is_available
        return is_available()
    except Exception:
        return False


def predict_device(op_type: str, **shape_kwargs) -> Device:
    """
    Predict the best device for an operation based on the cost model.

    Args:
        op_type: 'matmul', 'conv2d', 'gelu', 'silu', 'layernorm', etc.
        **shape_kwargs: shape info (M, K, N for matmul; C_in, H, W, etc. for conv)

    Returns:
        Recommended Device (gpu, ane, or cpu)
    """
    key = (op_type, tuple(sorted(shape_kwargs.items())))
    if key in _cost_table:
        best_dev, _ = _cost_table[key]
        return best_dev

    ane_ok = _ane_available()

    # Fallback heuristics based on M4 profiling
    if op_type == "matmul":
        M, K, N = shape_kwargs.get("M", 0), shape_kwargs.get("K", 0), shape_kwargs.get("N", 0)
        flops = 2.0 * M * K * N
        if flops > 16e6:  # > 16M FLOPs → ANE
            return ane if ane_ok else gpu
        elif flops > 1e6:  # Medium → GPU
            return gpu
        else:
            return cpu

    elif op_type == "conv2d":
        return ane if ane_ok else gpu

    elif op_type in ("gelu", "silu"):
        return ane if ane_ok else gpu

    elif op_type in ("layernorm", "rmsnorm", "cross_entropy"):
        return cpu  # vDSP vectorized on CPU is faster

    # Default: GPU
    return gpu
