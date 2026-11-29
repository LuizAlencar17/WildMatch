"""
Backward compatibility shim for BLIPInterface.
Core implementation has moved to src.models.blip.
"""

from src.models.blip import BLIPInterface

__all__ = ["BLIPInterface"]
