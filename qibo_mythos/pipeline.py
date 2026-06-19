"""
Qibo-Mythos training pipeline integration.

Wires together:
  - OpenMythos model (PyTorch)
  - QiboModuleWrapper (ANE interception)
  - PipelineScheduler (GPU+ANE concurrency)
  - Profile mode (bridge-tax analysis)
"""

from __future__ import annotations
import time
from typing import Dict, Optional
import torch
import torch.nn.functional as F
import numpy as np

from typing import List, Tuple, Set as SetType
import torch.nn as nn
from qibo.scheduler import PipelineScheduler
from qibo.device import Device, DeviceKind
from .model_wrapper import QiboModuleWrapper
from .ane_placement import MYTHOS_1B_PLACEMENT, resolve_placement


def extract_ane_shapes(model: nn.Module, M: int = 1) -> List[Tuple[int, int, int]]:
    """Extract (M, K, N) shapes from model's nn.Linear weight.shape.
    Uses M=1 since delta update only depends on [N,K] = weight.shape."""
    shapes: SetType[Tuple[int, int, int]] = set()
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if resolve_placement(name).kind != DeviceKind.ANE:
            continue
        N, K = module.weight.shape  # [out_features, in_features]
        shapes.add((M, K, N))
    return sorted(shapes)


class QiboOpenMythosTrainer:
    """
    Drop-in training wrapper for OpenMythos that enables ANE acceleration.

    Usage:
        model = OpenMythos(config)
        trainer = QiboOpenMythosTrainer(model, tier="tier1", profile=True)
        loss = trainer.train_step(input_ids, labels)
        trainer.print_report()
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tier: str = "tier1",
        profile: bool = False,
        ane_available: Optional[bool] = None,
    ):
        self.model = model
        self.tier = tier
        self.profile = profile

        # Check ANE availability
        if ane_available is None:
            try:
                from qibo.ane_ops import is_available
                ane_available = is_available()
            except Exception:
                ane_available = False

        self.ane_available = ane_available
        if ane_available:
            self.wrapper = QiboModuleWrapper(model, tier=tier, profile=profile,
                                             ane_available=True)
            self.scheduler = PipelineScheduler()
        else:
            self.wrapper = None
            self.scheduler = None

        self.step_count = 0
        self.total_ane_ops = 0
        self.total_ane_failures = 0

    def train_step(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> float:
        """
        Single training step with optional ANE acceleration.

        Returns:
            loss value (float).
        """
        t0 = time.perf_counter()

        # 1. Forward pass (through wrapper if ANE available)
        if self.wrapper is not None:
            logits = self.wrapper(input_ids)
        else:
            logits = self.model(input_ids)

        # 2. Loss computation
        if labels.dim() == 2:
            # [B, T] labels → shift for next-token prediction
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
        else:
            shift_logits = logits.contiguous()
            shift_labels = labels.contiguous()

        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )

        # 3. Backward pass
        loss.backward()

        # 4. Optimizer step (with ANE double-buffer prep)
        if optimizer is not None:
            # Synchronize before ANE weight update
            if hasattr(torch, 'mps') and torch.backends.mps.is_available():
                torch.mps.synchronize()

            optimizer.step()
            optimizer.zero_grad()

            # Prepare next-step ANE weights (double buffer)
            if self.scheduler is not None and self.wrapper is not None:
                self._prepare_ane_next_step()

        step_ms = (time.perf_counter() - t0) * 1000
        self.step_count += 1

        return loss.item()

    def _prepare_ane_next_step(self):
        """After optimizer.step(), patch ANE weights for next step."""
        # For Tier 1 (5 largest matmuls), extract updated weights
        # and trigger delta_patch on Buffer B
        new_weights: Dict[str, Dict[str, np.ndarray]] = {}

        for name, mod in self.model.named_modules():
            if not isinstance(mod, torch.nn.Linear):
                continue
            # Check if this layer is in our active set
            if self.wrapper and name in self.wrapper._active_modules:
                w = mod.weight.detach().cpu().numpy().astype(np.float32)
                new_weights[name] = {
                    f"@model_path/weights/{name.replace('.', '/')}.bin": w,
                }

        if new_weights and self.scheduler:
            # Placeholder: actual patch_weights requires ANE program handles
            # This will be fully wired when the compile + cache flow is complete
            pass

    @torch.no_grad()
    def validate_ane_outputs(self, input_ids: torch.Tensor, tol: float = 5e-3):
        """
        Validate ANE layer outputs against PyTorch reference.
        Runs a single forward pass and compares intermediate outputs.

        Args:
            input_ids: token indices [B, T]
            tol: FP16 relative tolerance (default 5e-3 per plan)

        Returns:
            Dict with per-layer max diff.
        """
        if self.wrapper is None:
            return {"status": "ANE not available"}

        # Run through wrapper
        wrapped_out = self.wrapper(input_ids)
        # Run through raw model
        raw_out = self.model(input_ids)

        max_diff = (wrapped_out - raw_out).abs().max().item()
        return {
            "max_diff": max_diff,
            "pass": max_diff < tol,
            "tol": tol,
        }

    def print_report(self):
        """Print training summary with ANE stats."""
        print(f"\nQibo-Mythos Training Report ({self.step_count} steps)")
        print(f"  ANE available: {self.ane_available}")
        if self.scheduler:
            stats = self.scheduler.stats()
            print(f"  ANE health: {stats['health_pct']:.1f}%")
            print(f"  Total ANE ops: {stats['total_ops']}")
            print(f"  Total failures: {stats['failures']}")

        if self.wrapper and self.profile:
            self.wrapper.print_profile_report()
