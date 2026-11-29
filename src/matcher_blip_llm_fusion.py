"""
Backward compatibility shim for BLIPLLMFusionMatcher.
Core implementation has moved to src.matchers.fusion.
"""

from src.matchers.fusion import BLIPLLMFusionMatcher

__all__ = ["BLIPLLMFusionMatcher"]
