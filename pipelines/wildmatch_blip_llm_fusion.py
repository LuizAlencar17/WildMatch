"""
Backward compatibility shim for WildMatchBLIPLLMFusion.
Core implementation has moved to pipelines.fusion.
"""

from pipelines.fusion import WildMatchBLIPLLMFusion

__all__ = ["WildMatchBLIPLLMFusion"]
