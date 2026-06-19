"""
Qibo-Mythos — M4 ANE acceleration for OpenMythos.

Non-invasive wrapper that intercepts large Linear layers
in the OpenMythos Recurrent-Depth Transformer and routes
them to Apple Neural Engine via Qibo.
"""

from .ane_placement import MYTHOS_1B_PLACEMENT, resolve_placement
from .model_wrapper import QiboModuleWrapper
from .pipeline import QiboOpenMythosTrainer

__all__ = [
    "MYTHOS_1B_PLACEMENT",
    "resolve_placement",
    "QiboModuleWrapper",
    "QiboOpenMythosTrainer",
]
