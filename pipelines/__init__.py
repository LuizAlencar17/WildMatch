"""
WildMatch prediction pipelines: Fusion (BLIP/CLIP + LLM) and Pure Visual (BLIP/CLIP).
"""

from .base import BasePipeline
from .fusion import (
    WildMatchFusionPipeline,
    WildMatchBLIPLLMFusion,
    WildMatchCLIPLLMFusion,
)
from .visual import (
    WildMatchVisualPipeline,
    WildMatchBLIP,
    WildMatchCLIP,
)

__all__ = [
    "BasePipeline",
    "WildMatchFusionPipeline",
    "WildMatchBLIPLLMFusion",
    "WildMatchCLIPLLMFusion",
    "WildMatchVisualPipeline",
    "WildMatchBLIP",
    "WildMatchCLIP",
]
