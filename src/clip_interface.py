"""
Backward compatibility shim for CLIPInterface.
Core implementation has moved to src.models.clip.
"""

from src.models.clip import CLIPInterface

__all__ = ["CLIPInterface"]
