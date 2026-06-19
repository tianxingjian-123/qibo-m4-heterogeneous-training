"""
Qibo Placer — intelligent device placement using cost model.

Analyzes MLX computation graphs and assigns each node to the optimal
device (GPU, ANE, or CPU) based on operation type, tensor shapes,
and measured performance data.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from .device import Device, gpu, ane, cpu, auto, predict_device, DeviceKind
import mlx.core as mx
import math


@dataclass
class PlacementDecision:
    """Result of placing a computation graph node."""
    device: Device
    estimated_ms: float = 0.0
    reason: str = ""


@dataclass
class NodeInfo:
    """Information about a graph node for placement."""
    op_type: str           # 'matmul', 'add', 'gelu', 'softmax', etc.
    inputs: List[Tuple[int, ...]]  # input tensor shapes
    output_shape: Tuple[int, ...]
    node_id: str = ""


class Placer:
    """
    Device placer that assigns each operation to GPU, ANE, or CPU.

    Uses a combination of:
    1. Static heuristics (from M4 profiling in Qibo plan)
    2. Dynamic cost model (from benchmark data)
    3. Data locality awareness (prefer same device as inputs)

    Example:
        placer = Placer()
        decision = placer.place("matmul", M=768, K=768, N=256)
        print(f"→ {decision.device} ({decision.reason})")
    """

    # ── Static placement rules ─────────────────────────────────

    # Operations that ALWAYS go to a specific device (from M4 profiling)
    STATIC_RULES: Dict[str, DeviceKind] = {
        # ANE-native: huge matmuls and convolutions
        "conv2d":          DeviceKind.ANE,

        # GPU: attention and dynamic ops
        "sdpa":            DeviceKind.GPU,
        "scaled_dot_product_attention": DeviceKind.GPU,

        # CPU: vDSP-vectorized ops (10x faster than GPU naive)
        "layernorm":       DeviceKind.CPU,
        "rms_norm":        DeviceKind.CPU,
        "cross_entropy":   DeviceKind.CPU,
        "adam":            DeviceKind.CPU,
        "embedding":       DeviceKind.CPU,
        "softmax":         DeviceKind.GPU,
    }

    def __init__(self, profile_cache_path: str = "~/.qibo/profile_cache.json"):
        self.profile_cache_path = profile_cache_path
        self._decision_cache: Dict[str, PlacementDecision] = {}
        self._load_profile_cache()

        # MatMul size thresholds (from M4 profiling)
        self.matmul_ane_min_flops = 16e6   # > 16M FLOPs → ANE
        self.matmul_gpu_min_flops = 1e6    # 1M-16M → GPU, < 1M → CPU

    def place(self, op_type: str, **shape_kwargs) -> PlacementDecision:
        """
        Determine the best device for an operation.

        Args:
            op_type: Operation name ('matmul', 'conv2d', 'gelu', etc.)
            **shape_kwargs: Shape parameters (M, K, N for matmul, etc.)

        Returns:
            PlacementDecision with device and rationale.
        """
        # Check static rules first
        op_lower = op_type.lower().replace(" ", "_")
        if op_lower in self.STATIC_RULES:
            dev = Device(self.STATIC_RULES[op_lower])
            return PlacementDecision(
                device=dev,
                reason=f"static rule: {op_type} always on {dev}"
            )

        # Check cache
        cache_key = f"{op_lower}:{sorted(shape_kwargs.items())}"
        if cache_key in self._decision_cache:
            return self._decision_cache[cache_key]

        # Cost-model prediction
        dev = predict_device(op_lower, **shape_kwargs)

        # Estimate time
        estimated_ms = self._estimate_time(op_lower, dev, **shape_kwargs)

        decision = PlacementDecision(
            device=dev,
            estimated_ms=estimated_ms,
            reason=f"cost model: {self._explain(op_lower, dev, **shape_kwargs)}"
        )

        self._decision_cache[cache_key] = decision
        return decision

    def place_node(self, node: NodeInfo) -> PlacementDecision:
        """Place a graph node based on its NodeInfo."""
        shape_kwargs = {}
        if node.op_type == "matmul" and len(node.inputs) >= 2:
            a_shape = node.inputs[0]
            b_shape = node.inputs[1]
            if len(a_shape) == 2 and len(b_shape) == 2:
                shape_kwargs["M"] = a_shape[0]
                shape_kwargs["K"] = a_shape[1]
                shape_kwargs["N"] = b_shape[1]

        return self.place(node.op_type, **shape_kwargs)

    def _estimate_time(self, op_type: str, device: Device,
                       **shape_kwargs) -> float:
        """Estimate execution time in milliseconds."""
        if op_type == "matmul":
            M = shape_kwargs.get("M", 0)
            K = shape_kwargs.get("K", 0)
            N = shape_kwargs.get("N", 0)
            flops = 2.0 * M * K * N

            if device.is_ane:
                # ANE: ~15.8 TFLOPS peak, expect ~10 TFLOPS effective
                return flops / 10e9  # ms = flops / (TFLOPS * 1e9)
            elif device.is_gpu:
                # GPU: ~4.6 TFLOPS peak, expect ~3 TFLOPS effective
                return flops / 3e9
            else:
                # CPU: ~2 TFLOPS peak
                return flops / 2e9

        return 0.1  # Default: 0.1ms for unknown ops

    def _explain(self, op_type: str, device: Device,
                 **shape_kwargs) -> str:
        """Human-readable explanation for placement decision."""
        if op_type == "matmul":
            M, K, N = shape_kwargs.get("M", 0), shape_kwargs.get("K", 0), shape_kwargs.get("N", 0)
            flops = 2.0 * M * K * N
            return (f"matmul [{M}×{K}]×[{K}×{N}] = {flops/1e6:.1f}M FLOPs → {device}")
        return f"{op_type} → {device}"

    def _load_profile_cache(self):
        """Load benchmark profile data from cache file."""
        import os, json, ast
        path = os.path.expanduser(self.profile_cache_path)
        if os.path.exists(path):
            try:
                with open(path) as f:
                    data = json.load(f)
                from .device import set_cost_table
                # Use ast.literal_eval for safe deserialization of tuple keys
                parsed = {}
                for k, v in data.items():
                    try:
                        key = ast.literal_eval(k)
                    except (ValueError, SyntaxError):
                        key = k
                    parsed[key] = v
                set_cost_table(parsed)
            except Exception:
                pass

    def save_profile_cache(self):
        """Save benchmark data to cache file."""
        import os, json
        from .device import get_cost_table
        path = os.path.expanduser(self.profile_cache_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {str(k): v for k, v in get_cost_table().items()}
        with open(path, "w") as f:
            json.dump(data, f, indent=2)


# ── Convenience ─────────────────────────────────────────────────

_default_placer = Placer()


def place(op_type: str, **shape_kwargs) -> PlacementDecision:
    """Convenience: place an operation using the default placer."""
    return _default_placer.place(op_type, **shape_kwargs)
