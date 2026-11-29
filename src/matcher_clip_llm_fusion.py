"""
Backward compatibility shim for CLIPLLMFusionMatcher.
Core implementation has moved to src.matchers.fusion.
"""

from src.matchers.fusion import CLIPLLMFusionMatcher

__all__ = ["CLIPLLMFusionMatcher"]
