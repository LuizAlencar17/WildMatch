"""
Backward compatibility shim for WildMatchCLIPLLMFusion.
Core implementation has moved to pipelines.fusion.
"""

from pipelines.fusion import WildMatchCLIPLLMFusion

__all__ = ["WildMatchCLIPLLMFusion"]
