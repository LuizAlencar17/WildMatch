"""
Backward compatibility shim for VisualDescriptionGenerator.
Core implementation has moved to src.models.vlm.
"""

from src.models.vlm import VisualDescriptionGenerator

__all__ = ["VisualDescriptionGenerator"]
