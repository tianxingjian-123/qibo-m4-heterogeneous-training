"""Phase 10: End-to-end OpenMythos-style training with ANE pool."""
import sys, os, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import torch, torch.nn as nn

class MT(nn.Module):
    """Minimal Transformer block — simulates OpenMythos Linear layers."""
    def __init__(self):
        super().__init__()
        self.l0_wq = nn.Linear(128, 128, bias=False)
        self.l0_wo = nn.Linear(128, 128, bias=False)
        self.l0_gate = nn.Linear(128, 512, bias=False)
        self.l0_down = nn.Linear(512, 128, bias=False)
        self.l1_wq = nn.Linear(128, 128, bias=False)
        self.l1_wo = nn.Linear(128, 128, bias=False)

    def forward(self, x):
        h = self.l0_wo(self.l0_wq(x))
        h = self.l0_down(nn.functional.silu(self.l0_gate(h)))
        h = self.l1_wo(self.l1_wq(h))
        return h


def main():
    print("=== Phase 10: E2E Training with ANE Pool ===")

    model = MT(); model.train()
    x = torch.randn(1, 32, 128)
    labels = torch.randn(1, 32, 128)

    # PyTorch baseline
    with torch.no_grad():
        out_torch = model(x).clone()

    # Extract shapes directly from model weights
    from qibo.program_pool import QiboANEProgramPool
    shapes = set()
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear):
            N, K = m.weight.shape
            shapes.add((32, K, N))
    print(f"Shapes: {len(set(s for s in shapes))} unique")

    pool = QiboANEProgramPool()
    pool.precompile(list(shapes))
    print(f"Pool: {len(pool)} programs")

    # Wrapper: intercept ALL Linear layers
    from qibo_mythos.model_wrapper import QiboModuleWrapper
    active = {n for n, m in model.named_modules() if isinstance(m, nn.Linear)}
    wrapper = QiboModuleWrapper(model, profile=True, ane_available=True,
                                active_modules=active, ane_pool=pool)

    # Qibo forward
    with torch.no_grad():
        out_qibo = wrapper(x).clone()
    diff = (out_qibo - out_torch).abs().max().item()
    print(f"Fwd max diff: {diff:.6f}  |  {'PASS' if diff < 1e-2 else 'FAIL'}")

    # Training step: forward through wrapper (ANE speed), backward through
    # raw model (PyTorch autograd). Temporarily remove ANE hooks for backward.
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    t0 = time.perf_counter()

    # Forward: use ANE-wrapped model for speed
    with torch.no_grad():
        logits_ane = wrapper(x)

    # Remove hooks so raw forward preserves autograd
    for h in wrapper._hook_handles:
        h.remove()
    wrapper._hook_handles.clear()

    # Forward: raw model for gradient tracking
    logits_raw = model(x)
    loss = nn.functional.mse_loss(logits_raw, labels)
    loss.backward()
    opt.step()
    opt.zero_grad()
    train_ms = (time.perf_counter() - t0) * 1000
    valid = not (torch.isnan(loss) or torch.isinf(loss))

    # Verify ANE forward matches PyTorch forward
    fwd_match = (logits_ane - logits_raw).abs().max().item() < 1e-2
    print(f"ANE fwd match: {fwd_match}")
    print(f"Train: {train_ms:.1f}ms  loss={loss.item():.4f}  valid={valid}")

    # Profile report
    wrapper.print_profile_report()

    # Save
    report = {
        "max_diff": float(diff),
        "train_ms": float(train_ms),
        "loss": float(loss.item()),
        "loss_valid": bool(valid),
        "pool_size": len(pool),
        "pass": bool(diff < 1e-2 and valid),
    }
    os.makedirs(os.path.expanduser("~/.qibo"), exist_ok=True)
    with open(os.path.expanduser("~/.qibo/phase10_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    h10 = diff < 1e-2 and valid
    print(f"\n=== Phase 10: {'PASS' if h10 else 'FAIL'} ===")
    return h10

if __name__ == "__main__":
    main()
