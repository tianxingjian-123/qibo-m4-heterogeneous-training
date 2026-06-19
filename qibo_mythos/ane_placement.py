"""
ANE placement map for OpenMythos mythos_1b variant.

Generated from analysis of:
  - open_mythos/model.py (TransformerBlock, RecurrentBlock)
  - open_mythos/attention.py (GQAttention, MLAttention)
  - open_mythos/moe.py (Expert, MoEFFN)
  - open_mythos/config.py (MythosConfig defaults)

Placement logic:
  - ANE: large matmuls (>2M params), conv2d, SiLU/GELU fusion
  - GPU: SDPA (causal mask not supported on ANE), medium matmuls
  - CPU: vDSP-accelerated ops (RMSNorm), embedding, tiny ops
"""

import re
from qibo.device import Device, DeviceKind, gpu, ane, cpu

# ── mythos_1b Placement Map ────────────────────────────────────

MYTHOS_1B_PLACEMENT = {
    # ── per forward pass (once) ──
    "embed":              cpu,    # [32000, 2048] = 65.5M params, won't fit ANE SRAM
    "lm_head":            cpu,    # [2048, 32000] = 65.5M params, tied with embed

    # ── Prelude/Coda TransformerBlocks ──
    "prelude.*.attn.wq":  ane,    # [2048, 2048] = 4.2M
    "prelude.*.attn.wk":  ane,    # [2048, 512]  = 1.0M
    "prelude.*.attn.wv":  ane,    # [2048, 512]
    "prelude.*.attn.wo":  ane,    # [2048, 2048]
    "prelude.*.ffn.gate": ane,    # [2048, 2048]
    "prelude.*.ffn.up":   ane,    # [2048, 2048]
    "prelude.*.ffn.down": ane,    # [2048, 2048]

    # ── Recurrent Block Attention ──
    "recurrent.attn.wq":  ane,    # GQA: runs every loop iteration
    "recurrent.attn.wk":  ane,
    "recurrent.attn.wv":  ane,
    "recurrent.attn.wo":  ane,

    # ── Recurrent MoE FFN (THE KEY ANE TARGETS) ──
    "recurrent.moe.shared_ffn": ane,  # merged [2048, 16384] = 33.6M — LARGEST!
    "recurrent.moe.router":     ane,  # [2048, 64] = 128K — small but ANE fused
    "recurrent.moe.experts":    ane,  # per-expert [2048, 2048] × 3 × 4 active

    # ── MLA specific (if attn_type == "mla") ──
    "recurrent.attn.q_down":    ane,  # [2048, 512]
    "recurrent.attn.q_up_nope": ane,  # [512, 1024]
    "recurrent.attn.q_up_rope": ane,  # [512, 512]
    "recurrent.attn.kv_down":   ane,  # [2048, 288]
    "recurrent.attn.kv_up":     ane,  # [256, 4096]

    # ── SDPA (always GPU — ANE ignores causal mask) ──
    "prelude.*.attn.sdpa":      gpu,
    "recurrent.attn.sdpa":      gpu,
    "coda.*.attn.sdpa":         gpu,

    # ── LoRA / ACT (tiny, GPU or CPU) ──
    "recurrent.lora.down":      gpu,    # [2048, 16]  — too small for ANE
    "recurrent.lora.B":         gpu,    # [16, 2048]
    "recurrent.act_halt":       cpu,    # [2048, 1]   — scalar

    # ── Always CPU (vDSP) ──
    "*.rms_norm":               cpu,
    "*.rope":                   cpu,
    "*.residual_add":           cpu,
}


# ── Matcher ────────────────────────────────────────────────────

def resolve_placement(module_name: str) -> Device:
    """
    Find the best placement for a named PyTorch module.
    Uses glob-style pattern matching against MYTHOS_1B_PLACEMENT.

    Args:
        module_name: PyTorch module name, e.g. "recurrent.attn.wo"

    Returns:
        Device (ane, gpu, or cpu). Defaults to gpu.
    """
    for pattern, device in MYTHOS_1B_PLACEMENT.items():
        # Convert glob pattern to regex
        regex = pattern.replace(".", r"\.").replace("*", ".*")
        if re.fullmatch(regex, module_name):
            return device
    return gpu  # fallback


# ── Priority tiers for progressive integration ──────────────────

# Tier 1: largest matmuls — test first
TIER1_LARGEST = [
    "recurrent.moe.shared_ffn",   # 33.6M params
    "prelude.0.attn.wq",          # 4.2M
    "prelude.0.attn.wo",          # 4.2M
    "recurrent.attn.wo",          # 4.2M
    "recurrent.attn.wq",          # 4.2M
]

# Tier 2: medium matmuls — add after Tier 1 verified
TIER2_MEDIUM = [
    "prelude.*.ffn.gate",
    "prelude.*.ffn.up",
    "prelude.*.ffn.down",
    "recurrent.attn.wk",
    "recurrent.attn.wv",
    "recurrent.moe.experts",
]

# Tier 3: MLA + small matmuls — add last
TIER3_SMALL = [
    "recurrent.attn.q_*",
    "recurrent.attn.kv_*",
    "recurrent.moe.router",
]
