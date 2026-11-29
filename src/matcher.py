"""
Backward compatibility shim for SpeciesMatcher.
Core implementation has moved to src.matchers.text.
"""

from src.matchers.text import SpeciesMatcher

__all__ = ["SpeciesMatcher"]
