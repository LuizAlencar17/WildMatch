"""
Backward compatibility shim for CLIPMatcher.
Core implementation has moved to src.matchers.visual.
"""

from src.matchers.visual import CLIPMatcher

__all__ = ["CLIPMatcher"]
