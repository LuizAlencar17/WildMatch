"""
Backward compatibility shim for BLIPMatcher.
Core implementation has moved to src.matchers.visual.
"""

from src.matchers.visual import BLIPMatcher

__all__ = ["BLIPMatcher"]
